"""3D mesh collision detection and (x, theta) configuration-space sweep engine."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Any, Callable, Literal
import multiprocessing
import os
import threading
import time
import weakref

import fcl
import numpy as np
import trimesh

from .kinematics import ElevatorArmKinematics, TwoDofKinematics

GroupName = Literal["static", "elevator", "arm"]
_GROUP_ALIASES: dict[str, GroupName] = {
    "static": "static",
    "base": "static",
    "elevator": "elevator",
    "link1": "elevator",
    "arm": "arm",
    "link2": "arm",
}


def normalize_group_name(name: str) -> GroupName:
    key = name.strip().lower()
    if key not in _GROUP_ALIASES:
        raise ValueError(f"Unknown group '{name}'. Expected static/base, elevator/link1, or arm/link2.")
    return _GROUP_ALIASES[key]


@dataclass
class PartMesh:
    """A named rigid mesh in the CAD reference world frame (meters)."""

    name: str
    group: GroupName
    mesh: trimesh.Trimesh
    occurrence_path: tuple[str, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)
    base_mesh: trimesh.Trimesh | None = field(default=None, repr=False, compare=False)
    base_transform: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.group = normalize_group_name(self.group)


@dataclass
class RobotModel:
    """Collection of meshes partitioned into static (base), elevator (link1), and arm (link2) groups."""

    parts: list[PartMesh]
    kinematics: TwoDofKinematics

    def group_parts(self, group: str) -> list[PartMesh]:
        g = normalize_group_name(group)
        return [p for p in self.parts if p.group == g]

    def summary(self) -> dict[str, int]:
        counts = {"static": 0, "elevator": 0, "arm": 0}
        for p in self.parts:
            counts[p.group] += 1
        return counts


@dataclass
class PoseCheckResult:
    """Collision and clearance evaluation at a single (x, theta) pose."""

    x_m: float
    theta_rad: float
    colliding: bool
    clearance_m: float | None
    colliding_pairs: list[tuple[str, str]]
    closest_pair: tuple[str, str] | None


@dataclass
class SweepResult:
    """Full 2D (x, theta) configuration-space sweep result (internal SI units)."""

    x_values_m: np.ndarray  # shape (Nx,)
    theta_values_rad: np.ndarray  # shape (Ntheta,)
    collision_grid: np.ndarray  # bool, shape (Nx, Ntheta)
    clearance_grid_m: np.ndarray | None  # float64, shape (Nx, Ntheta), 0.0 if colliding
    margin_violation_grid: np.ndarray  # bool, shape (Nx, Ntheta)
    clearance_margin_m: float
    colliding_pairs_grid: list[list[list[tuple[str, str]]]]  # [ix][it] -> list[(a, b)]
    closest_pair_grid: list[list[tuple[str, str] | None]] | None
    pair_collision_counts: dict[tuple[str, str], int]
    ignored_always_colliding_pairs: list[tuple[str, str]]
    elapsed_seconds: float

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.x_values_m), len(self.theta_values_rad))

    @property
    def total_poses(self) -> int:
        return int(self.collision_grid.size)

    @property
    def colliding_poses(self) -> int:
        return int(np.count_nonzero(self.collision_grid))

    @property
    def margin_violating_poses(self) -> int:
        return int(np.count_nonzero(self.margin_violation_grid))

    @property
    def safe_poses(self) -> int:
        return self.total_poses - int(
            np.count_nonzero(self.collision_grid | self.margin_violation_grid)
        )


def _matches_any(name: str, patterns: list[str]) -> bool:
    name_low = name.lower()
    for pat in patterns:
        pat_low = pat.lower()
        if fnmatch(name_low, pat_low) or pat_low in name_low:
            return True
    return False


def _pair_is_ignored(
    name_a: str,
    name_b: str,
    ignore_pairs: list[tuple[str, str]],
) -> bool:
    for pat_a, pat_b in ignore_pairs:
        if (_matches_any(name_a, [pat_a]) and _matches_any(name_b, [pat_b])) or (
            _matches_any(name_a, [pat_b]) and _matches_any(name_b, [pat_a])
        ):
            return True
    return False


_FORK_ROW_FN: Callable[[int], Any] | None = None


def _fork_eval_row_worker(idx: int) -> Any:
    assert _FORK_ROW_FN is not None
    return _FORK_ROW_FN(idx)


def _mesh_to_bvh(mesh: trimesh.Trimesh) -> fcl.BVHModel:
    """Build an FCL BVHModel from plain contiguous ndarrays (avoids TrackedArray overhead)."""
    v = np.ascontiguousarray(mesh.vertices.view(np.ndarray), dtype=np.float64)
    f = np.ascontiguousarray(mesh.faces.view(np.ndarray), dtype=np.int64)
    bvh = fcl.BVHModel()
    bvh.beginModel(num_tris_=len(f), num_vertices_=len(v))
    bvh.addSubModel(verts=v, triangles=f)
    bvh.endModel()
    return bvh


def _mesh_to_convex(mesh: trimesh.Trimesh) -> fcl.Convex:
    """Build an FCL Convex geometry for solid-containment collision checks."""
    v = np.ascontiguousarray(mesh.vertices.view(np.ndarray), dtype=np.float64)
    f = np.ascontiguousarray(mesh.faces.view(np.ndarray), dtype=np.int64)
    fs = np.concatenate((3 * np.ones((len(f), 1), dtype=np.int64), f), axis=1)
    return fcl.Convex(v, len(fs), fs.flatten())


def _is_mesh_convex(mesh: trimesh.Trimesh) -> bool:
    # A watertight genus-0 manifold triangle mesh satisfies V - E + F = 2 and 2E = 3F => 2*V_used - F == 4.
    n_faces = len(mesh.faces)
    if n_faces < 4 or (n_faces & 1) != 0:
        return False
    f_arr = mesh.faces.view(np.ndarray)
    n_verts_used = int(np.count_nonzero(np.bincount(f_arr.ravel())))
    if 2 * n_verts_used - n_faces != 4:
        return False
    # Evaluate on a transient wrapper so trimesh does not retain heavy adjacency/edge caches on `mesh`.
    tmp = trimesh.Trimesh(
        vertices=mesh.vertices.view(np.ndarray),
        faces=f_arr,
        process=False,
    )
    return bool(tmp.is_convex)


def _bounds_to_corners(b0: np.ndarray, b1: np.ndarray) -> np.ndarray:
    """Build (8, 3) corners for a 3D AABB `[b0, b1]`."""
    return np.array(
        [
            [b0[0], b0[1], b0[2]],
            [b0[0], b0[1], b1[2]],
            [b0[0], b1[1], b0[2]],
            [b0[0], b1[1], b1[2]],
            [b1[0], b0[1], b0[2]],
            [b1[0], b0[1], b1[2]],
            [b1[0], b1[1], b0[2]],
            [b1[0], b1[1], b1[2]],
        ],
        dtype=np.float64,
    )


def _transform_corners_batch(corners: np.ndarray, mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Transform `(N, 8, 3)` local AABB corners by 4x4 `mat` -> `(N, 3)` `(mins, maxs)`."""
    if len(corners) == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty
    pts = (corners @ mat[:3, :3].T) + mat[:3, 3]
    return pts.min(axis=1), pts.max(axis=1)


@dataclass
class _SharedGeomEntry:
    mesh: trimesh.Trimesh
    is_convex: bool | None = None
    col_geom: Any = None
    dist_geom: Any = None


_BASE_GEOM_LOCK = threading.Lock()
_BASE_GEOM_CACHE: weakref.WeakKeyDictionary[trimesh.Trimesh, _SharedGeomEntry] = (
    weakref.WeakKeyDictionary()
)


def _get_or_create_base_entry(mesh: trimesh.Trimesh) -> _SharedGeomEntry:
    with _BASE_GEOM_LOCK:
        entry = _BASE_GEOM_CACHE.get(mesh)
        if entry is None:
            entry = _SharedGeomEntry(mesh=mesh)
            _BASE_GEOM_CACHE[mesh] = entry
        return entry


class CollisionEngine:
    """Fast FCL-backed 3D mesh collision & clearance engine for 2-DOF mechanisms."""

    def __init__(
        self,
        model: RobotModel,
        *,
        check_arm_vs_static: bool = True,
        check_arm_vs_elevator: bool = True,
        check_elevator_vs_static: bool = False,
        ignore_parts: list[str] | None = None,
        ignore_pairs: list[tuple[str, str]] | None = None,
        ignore_distance_pairs: list[tuple[str, str]] | None = None,
        _shared_state: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.kinematics = model.kinematics
        self.check_arm_vs_static = check_arm_vs_static
        self.check_arm_vs_elevator = check_arm_vs_elevator
        self.check_elevator_vs_static = check_elevator_vs_static
        self.ignore_parts = list(ignore_parts or [])
        self.ignore_pairs = [(a, b) for a, b in (ignore_pairs or [])]
        self.ignore_distance_pairs = [(a, b) for a, b in (ignore_distance_pairs or [])]

        self._creq = fcl.CollisionRequest()
        self._dreq = fcl.DistanceRequest(enable_signed_distance=True)
        self._identity_tf = np.eye(4, dtype=np.float64)
        self._group_transforms: dict[GroupName, np.ndarray] = {
            "static": self._identity_tf,
            "elevator": self._identity_tf,
            "arm": self._identity_tf,
        }
        self._group_seq: dict[GroupName, int] = {"static": 0, "elevator": 0, "arm": 0}

        if _shared_state is not None:
            self._parts_by_group = _shared_state["parts_by_group"]
            self._part_names = _shared_state["part_names"]
            self._part_geom_keys = _shared_state["part_geom_keys"]
            self._part_local_tfs = _shared_state["part_local_tfs"]
            self._world_mins = _shared_state["world_mins"]
            self._world_maxs = _shared_state["world_maxs"]
            self._local_corners = _shared_state["local_corners"]
            self._geom_cache = _shared_state["geom_cache"]
        else:
            self._parts_by_group: dict[GroupName, list[PartMesh]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }
            self._part_names: dict[GroupName, list[str]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }
            self._part_geom_keys: dict[GroupName, list[int]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }
            self._part_local_tfs: dict[GroupName, list[np.ndarray | None]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }
            self._geom_cache: dict[int, _SharedGeomEntry] = {}
            corners_by_group: dict[GroupName, list[np.ndarray]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }
            mins_by_group: dict[GroupName, list[np.ndarray]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }
            maxs_by_group: dict[GroupName, list[np.ndarray]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }

            used_names: set[str] = set()
            for part in model.parts:
                if len(part.mesh.faces) == 0 or len(part.mesh.vertices) == 0:
                    continue
                if self.ignore_parts and _matches_any(part.name, self.ignore_parts):
                    continue

                unique_name = part.name
                suffix = 2
                while unique_name in used_names:
                    unique_name = f"{part.name} #{suffix}"
                    suffix += 1
                used_names.add(unique_name)

                wrapped = PartMesh(
                    name=unique_name,
                    group=part.group,
                    mesh=part.mesh,
                    occurrence_path=part.occurrence_path,
                    metadata=part.metadata,
                    base_mesh=part.base_mesh,
                    base_transform=part.base_transform,
                )
                grp = part.group
                self._parts_by_group[grp].append(wrapped)
                self._part_names[grp].append(unique_name)

                bounds = part.mesh.bounds
                w0 = np.asarray(bounds[0], dtype=np.float64)
                w1 = np.asarray(bounds[1], dtype=np.float64)
                mins_by_group[grp].append(w0)
                maxs_by_group[grp].append(w1)

                if part.base_mesh is not None and part.base_transform is not None:
                    gkey = id(part.base_mesh)
                    if gkey not in self._geom_cache:
                        self._geom_cache[gkey] = _get_or_create_base_entry(part.base_mesh)
                    ltf = np.asarray(part.base_transform, dtype=np.float64)
                    self._part_geom_keys[grp].append(gkey)
                    self._part_local_tfs[grp].append(ltf)
                    bb = part.base_mesh.bounds
                    base_c = _bounds_to_corners(
                        np.asarray(bb[0], dtype=np.float64),
                        np.asarray(bb[1], dtype=np.float64),
                    )
                    # Exact CAD-world OBB corners so rotated base instances avoid double-box slack.
                    cad_c = (base_c @ ltf[:3, :3].T) + ltf[:3, 3]
                    corners_by_group[grp].append(cad_c)
                else:
                    gkey = id(part.mesh)
                    if gkey not in self._geom_cache:
                        self._geom_cache[gkey] = _SharedGeomEntry(mesh=part.mesh)
                    self._part_geom_keys[grp].append(gkey)
                    self._part_local_tfs[grp].append(None)
                    corners_by_group[grp].append(_bounds_to_corners(w0, w1))

            self._world_mins: dict[GroupName, np.ndarray] = {}
            self._world_maxs: dict[GroupName, np.ndarray] = {}
            self._local_corners: dict[GroupName, np.ndarray] = {}
            for grp in ("static", "elevator", "arm"):
                if mins_by_group[grp]:
                    self._world_mins[grp] = np.vstack(mins_by_group[grp])
                    self._world_maxs[grp] = np.vstack(maxs_by_group[grp])
                    self._local_corners[grp] = np.stack(corners_by_group[grp], axis=0)
                else:
                    self._world_mins[grp] = np.empty((0, 3), dtype=np.float64)
                    self._world_maxs[grp] = np.empty((0, 3), dtype=np.float64)
                    self._local_corners[grp] = np.empty((0, 8, 3), dtype=np.float64)

        # Fresh per-engine FCL CollisionObject wrappers (lazy-populated on demand).
        self._col_objs: dict[GroupName, list[fcl.CollisionObject | None]] = {
            g: [None] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._dist_objs: dict[GroupName, list[fcl.CollisionObject | None]] = {
            g: [None] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._col_seq: dict[GroupName, list[int]] = {
            g: [-1] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._dist_seq: dict[GroupName, list[int]] = {
            g: [-1] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }

        # Precompute (N_a, N_b) ignore masks so inner loops never run fnmatch.
        self._allowed_masks: dict[tuple[GroupName, GroupName], np.ndarray | None] = {}
        self._all_ignored: dict[tuple[GroupName, GroupName], bool] = {}
        self._dist_allowed_masks: dict[tuple[GroupName, GroupName], np.ndarray | None] = {}
        self._dist_all_ignored: dict[tuple[GroupName, GroupName], bool] = {}
        all_dist_ignores = self.ignore_pairs + self.ignore_distance_pairs
        for ga, gb in (("arm", "static"), ("arm", "elevator"), ("elevator", "static")):
            na = len(self._parts_by_group[ga])
            nb = len(self._parts_by_group[gb])
            if na == 0 or nb == 0:
                self._allowed_masks[(ga, gb)] = None
                self._all_ignored[(ga, gb)] = False
                self._dist_allowed_masks[(ga, gb)] = None
                self._dist_all_ignored[(ga, gb)] = False
                continue
            names_a = self._part_names[ga]
            names_b = self._part_names[gb]

            if not self.ignore_pairs:
                self._allowed_masks[(ga, gb)] = None
                self._all_ignored[(ga, gb)] = False
            else:
                mask = np.ones((na, nb), dtype=bool)
                for ia, n_a in enumerate(names_a):
                    for ib, n_b in enumerate(names_b):
                        if _pair_is_ignored(n_a, n_b, self.ignore_pairs):
                            mask[ia, ib] = False
                n_allowed = int(np.count_nonzero(mask))
                if n_allowed == 0:
                    self._allowed_masks[(ga, gb)] = mask
                    self._all_ignored[(ga, gb)] = True
                elif n_allowed == na * nb:
                    self._allowed_masks[(ga, gb)] = None
                    self._all_ignored[(ga, gb)] = False
                else:
                    self._allowed_masks[(ga, gb)] = mask
                    self._all_ignored[(ga, gb)] = False

            if not self.ignore_distance_pairs:
                self._dist_allowed_masks[(ga, gb)] = self._allowed_masks[(ga, gb)]
                self._dist_all_ignored[(ga, gb)] = self._all_ignored[(ga, gb)]
            else:
                dmask = (
                    self._allowed_masks[(ga, gb)].copy()
                    if self._allowed_masks[(ga, gb)] is not None
                    else np.ones((na, nb), dtype=bool)
                )
                for ia, n_a in enumerate(names_a):
                    for ib, n_b in enumerate(names_b):
                        if dmask[ia, ib] and _pair_is_ignored(n_a, n_b, all_dist_ignores):
                            dmask[ia, ib] = False
                n_dallowed = int(np.count_nonzero(dmask))
                if n_dallowed == 0:
                    self._dist_allowed_masks[(ga, gb)] = dmask
                    self._dist_all_ignored[(ga, gb)] = True
                elif n_dallowed == na * nb:
                    self._dist_allowed_masks[(ga, gb)] = None
                    self._dist_all_ignored[(ga, gb)] = False
                else:
                    self._dist_allowed_masks[(ga, gb)] = dmask
                    self._dist_all_ignored[(ga, gb)] = False

    def _clone_with_ignore_pairs(
        self,
        extra_ignore_pairs: list[tuple[str, str]],
        *,
        extra_distance_pairs: list[tuple[str, str]] | None = None,
    ) -> CollisionEngine:
        """Create a lightweight CollisionEngine sharing already-built FCL geometries."""
        shared = {
            "parts_by_group": self._parts_by_group,
            "part_names": self._part_names,
            "part_geom_keys": self._part_geom_keys,
            "part_local_tfs": self._part_local_tfs,
            "world_mins": self._world_mins,
            "world_maxs": self._world_maxs,
            "local_corners": self._local_corners,
            "geom_cache": self._geom_cache,
        }
        return CollisionEngine(
            self.model,
            check_arm_vs_static=self.check_arm_vs_static,
            check_arm_vs_elevator=self.check_arm_vs_elevator,
            check_elevator_vs_static=self.check_elevator_vs_static,
            ignore_parts=self.ignore_parts,
            ignore_pairs=self.ignore_pairs + list(extra_ignore_pairs),
            ignore_distance_pairs=self.ignore_distance_pairs + list(extra_distance_pairs or []),
            _shared_state=shared,
        )

    @property
    def active_part_counts(self) -> dict[str, int]:
        return {g: len(ps) for g, ps in self._parts_by_group.items()}

    def _ensure_col_geom(self, gkey: int) -> _SharedGeomEntry:
        entry = self._geom_cache[gkey]
        if entry.col_geom is None:
            is_c = _is_mesh_convex(entry.mesh)
            geom = _mesh_to_convex(entry.mesh) if is_c else _mesh_to_bvh(entry.mesh)
            with _BASE_GEOM_LOCK:
                if entry.col_geom is None:
                    entry.is_convex = is_c
                    entry.col_geom = geom
                    if not is_c:
                        entry.dist_geom = geom
        return entry

    def _ensure_dist_geom(self, gkey: int) -> _SharedGeomEntry:
        entry = self._ensure_col_geom(gkey)
        if entry.dist_geom is None:
            bvh = _mesh_to_bvh(entry.mesh)
            with _BASE_GEOM_LOCK:
                if entry.dist_geom is None:
                    entry.dist_geom = bvh
        return entry

    def _warm_geometries(
        self,
        group_indices: dict[GroupName, set[int]] | None = None,
        *,
        need_dist: bool = False,
    ) -> None:
        """Build FCL BVH/Convex geometries in parent (threaded when large) before fork()."""
        keys_col: set[int] = set()
        keys_dist: set[int] = set()
        for grp in ("static", "elevator", "arm"):
            idxs = (
                range(len(self._parts_by_group[grp]))
                if group_indices is None
                else group_indices.get(grp, ())
            )
            gkeys = self._part_geom_keys[grp]
            for i in idxs:
                gk = gkeys[i]
                entry = self._geom_cache[gk]
                if entry.col_geom is None:
                    keys_col.add(gk)
                if need_dist and entry.dist_geom is None:
                    keys_dist.add(gk)

        to_build_col = [self._geom_cache[gk] for gk in keys_col]
        if len(to_build_col) >= 8:
            def _build_col(entry: _SharedGeomEntry) -> tuple[bool, Any]:
                is_c = _is_mesh_convex(entry.mesh)
                geom = _mesh_to_convex(entry.mesh) if is_c else _mesh_to_bvh(entry.mesh)
                return is_c, geom

            n_threads = min(8, os.cpu_count() or 4, len(to_build_col))
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                built = list(pool.map(_build_col, to_build_col))
            with _BASE_GEOM_LOCK:
                for entry, (is_c, geom) in zip(to_build_col, built):
                    if entry.col_geom is None:
                        entry.is_convex = is_c
                        entry.col_geom = geom
                        if not is_c:
                            entry.dist_geom = geom
        else:
            for gk in keys_col:
                self._ensure_col_geom(gk)

        if need_dist:
            rem_dist = [
                self._geom_cache[gk]
                for gk in keys_dist
                if self._geom_cache[gk].dist_geom is None
            ]
            if len(rem_dist) >= 8:
                n_threads = min(8, os.cpu_count() or 4, len(rem_dist))
                with ThreadPoolExecutor(max_workers=n_threads) as pool:
                    bvhs = list(pool.map(lambda e: _mesh_to_bvh(e.mesh), rem_dist))
                with _BASE_GEOM_LOCK:
                    for entry, bvh in zip(rem_dist, bvhs):
                        if entry.dist_geom is None:
                            entry.dist_geom = bvh
            else:
                for entry in rem_dist:
                    if entry.dist_geom is None:
                        bvh = _mesh_to_bvh(entry.mesh)
                        with _BASE_GEOM_LOCK:
                            if entry.dist_geom is None:
                                entry.dist_geom = bvh

        # Pre-instantiate CollisionObjects for static parts (fixed forever) and requested parts.
        for grp in ("static", "elevator", "arm"):
            idxs = (
                range(len(self._parts_by_group[grp]))
                if group_indices is None
                else group_indices.get(grp, ())
            )
            for i in idxs:
                self._get_col_obj(grp, i)
                if need_dist:
                    self._get_dist_obj(grp, i)

    def _make_fcl_transform(self, group: GroupName, idx: int) -> fcl.Transform:
        gtf = self._group_transforms[group]
        ltf = self._part_local_tfs[group][idx]
        if ltf is None:
            return fcl.Transform(gtf[:3, :3], gtf[:3, 3])
        tot = gtf @ ltf
        return fcl.Transform(tot[:3, :3], tot[:3, 3])

    def _apply_fcl_transform(self, obj: fcl.CollisionObject, group: GroupName, idx: int) -> None:
        gtf = self._group_transforms[group]
        ltf = self._part_local_tfs[group][idx]
        if ltf is None:
            obj.setRotation(gtf[:3, :3])
            obj.setTranslation(gtf[:3, 3])
        else:
            tot = gtf @ ltf
            obj.setRotation(tot[:3, :3])
            obj.setTranslation(tot[:3, 3])

    def _get_col_obj(self, group: GroupName, idx: int) -> fcl.CollisionObject:
        obj = self._col_objs[group][idx]
        seq = self._group_seq[group]
        if obj is None:
            entry = self._ensure_col_geom(self._part_geom_keys[group][idx])
            obj = fcl.CollisionObject(entry.col_geom, self._make_fcl_transform(group, idx))
            self._col_objs[group][idx] = obj
            if not entry.is_convex:
                self._dist_objs[group][idx] = obj
                self._dist_seq[group][idx] = seq
            self._col_seq[group][idx] = seq
            return obj
        if self._col_seq[group][idx] != seq:
            self._apply_fcl_transform(obj, group, idx)
            self._col_seq[group][idx] = seq
            if self._dist_objs[group][idx] is obj:
                self._dist_seq[group][idx] = seq
        return obj

    def _get_dist_obj(self, group: GroupName, idx: int) -> fcl.CollisionObject:
        dobj = self._dist_objs[group][idx]
        seq = self._group_seq[group]
        if dobj is None:
            entry = self._ensure_dist_geom(self._part_geom_keys[group][idx])
            if not entry.is_convex:
                cobj = self._get_col_obj(group, idx)
                self._dist_objs[group][idx] = cobj
                self._dist_seq[group][idx] = seq
                return cobj
            dobj = fcl.CollisionObject(entry.dist_geom, self._make_fcl_transform(group, idx))
            self._dist_objs[group][idx] = dobj
            self._dist_seq[group][idx] = seq
            return dobj
        if self._dist_seq[group][idx] != seq:
            self._apply_fcl_transform(dobj, group, idx)
            self._dist_seq[group][idx] = seq
            if self._col_objs[group][idx] is dobj:
                self._col_seq[group][idx] = seq
        return dobj

    def _set_group_transform(self, group: GroupName, transform: np.ndarray) -> None:
        self._group_transforms[group] = transform
        self._group_seq[group] += 1

    def _group_aabbs(self, group: GroupName) -> tuple[np.ndarray, np.ndarray]:
        if group == "static":
            return self._world_mins["static"], self._world_maxs["static"]
        return _transform_corners_batch(self._local_corners[group], self._group_transforms[group])

    def _check_part_pair_arrays(
        self,
        group_a: GroupName,
        group_b: GroupName,
        a_mins: np.ndarray,
        a_maxs: np.ndarray,
        b_mins: np.ndarray,
        b_maxs: np.ndarray,
        *,
        compute_clearance: bool,
        upper_bound_m: float = float("inf"),
        b_indices: np.ndarray | None = None,
        stop_on_below_ub: bool = False,
    ) -> tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]:
        """Exact vectorized part-pair AABB overlap + branch-and-bound distance check."""
        na = len(a_mins)
        nb_sub = len(b_mins)
        if na == 0 or nb_sub == 0 or self._all_ignored.get((group_a, group_b), False):
            return False, None, [], None

        mask = self._allowed_masks.get((group_a, group_b))
        if mask is not None and b_indices is not None:
            mask = mask[:, b_indices]
        dist_mask = self._dist_allowed_masks.get((group_a, group_b))
        if dist_mask is not None and b_indices is not None:
            dist_mask = dist_mask[:, b_indices]
        dist_all_ign = self._dist_all_ignored.get((group_a, group_b), False)

        names_a = self._part_names[group_a]
        names_b = self._part_names[group_b]
        creq = self._creq

        if not compute_clearance or dist_all_ign:
            ov = (
                (a_mins[:, 0:1] <= b_maxs[:, 0])
                & (b_mins[:, 0] <= a_maxs[:, 0:1])
                & (a_mins[:, 1:2] <= b_maxs[:, 1])
                & (b_mins[:, 1] <= a_maxs[:, 1:2])
                & (a_mins[:, 2:3] <= b_maxs[:, 2])
                & (b_mins[:, 2] <= a_maxs[:, 2:3])
            )
            if mask is not None:
                ov &= mask
            ii, jj_local = np.nonzero(ov)
            if len(ii) == 0:
                return False, None, [], None

            cols: list[tuple[str, str]] = []
            for i, jl in zip(ii.tolist(), jj_local.tolist()):
                j = int(b_indices[jl]) if b_indices is not None else jl
                cres = fcl.CollisionResult()
                if fcl.collide(self._get_col_obj(group_a, i), self._get_col_obj(group_b, j), creq, cres) > 0:
                    cols.append((names_a[i], names_b[j]))
            if cols:
                cols.sort()
                return True, 0.0, cols, cols[0]
            return False, None, [], None

        # Exact squared Euclidean AABB distance matrix (na, nb_sub)
        dx = np.maximum(
            0.0,
            np.maximum(a_mins[:, None, :] - b_maxs[None, :, :], b_mins[None, :, :] - a_maxs[:, None, :]),
        )
        d2 = np.einsum("ijk,ijk->ij", dx, dx)
        d2_col = np.where(mask, d2, np.inf) if mask is not None else d2

        # 1) Exact collision check on overlapping AABB pairs
        ii, jj_local = np.nonzero(d2_col == 0.0)
        if len(ii) > 0:
            cols = []
            for i, jl in zip(ii.tolist(), jj_local.tolist()):
                j = int(b_indices[jl]) if b_indices is not None else jl
                cres = fcl.CollisionResult()
                if fcl.collide(self._get_col_obj(group_a, i), self._get_col_obj(group_b, j), creq, cres) > 0:
                    cols.append((names_a[i], names_b[j]))
            if cols:
                cols.sort()
                return True, 0.0, cols, cols[0]

        # 2) Exact branch-and-bound distance over pairs tighter than upper_bound_m
        d2_dist = np.where(dist_mask, d2, np.inf) if dist_mask is not None else d2
        ub2 = upper_bound_m * upper_bound_m
        ci, cj_local = np.nonzero(d2_dist < ub2)
        if len(ci) == 0:
            return False, None, [], None

        c_d2 = d2_dist[ci, cj_local]
        order = np.argsort(c_d2)
        best_dist = upper_bound_m
        best_d2 = ub2
        best_pair: tuple[str, str] | None = None
        dreq = self._dreq

        for idx in order.tolist():
            if float(c_d2[idx]) >= best_d2:
                break
            i = int(ci[idx])
            jl = int(cj_local[idx])
            j = int(b_indices[jl]) if b_indices is not None else jl
            dres = fcl.DistanceResult()
            fcl.distance(self._get_dist_obj(group_a, i), self._get_dist_obj(group_b, j), dreq, dres)
            dv = max(0.0, float(dres.min_distance))
            if dv < best_dist:
                best_dist = dv
                best_d2 = dv * dv
                best_pair = (names_a[i], names_b[j])
                if stop_on_below_ub and dv < upper_bound_m:
                    return False, best_dist, [], best_pair

        if best_pair is None:
            return False, None, [], None
        return False, best_dist, [], best_pair

    def _check_group_pair(
        self,
        group_a: GroupName,
        group_b: GroupName,
        compute_clearance: bool,
        *,
        upper_bound_m: float = float("inf"),
    ) -> tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]:
        a_mins, a_maxs = self._group_aabbs(group_a)
        b_mins, b_maxs = self._group_aabbs(group_b)
        return self._check_part_pair_arrays(
            group_a,
            group_b,
            a_mins,
            a_maxs,
            b_mins,
            b_maxs,
            compute_clearance=compute_clearance,
            upper_bound_m=upper_bound_m,
        )

    def check_pose(
        self,
        x_m: float,
        theta_rad: float,
        *,
        compute_clearance: bool = True,
    ) -> PoseCheckResult:
        """Evaluate collision & clearance at a single (x_m, theta_rad) pose."""
        t_elev = self.kinematics.elevator_transform(x_m)
        t_arm = self.kinematics.arm_transform(x_m, theta_rad)
        self._set_group_transform("elevator", t_elev)
        self._set_group_transform("arm", t_arm)

        all_pairs: list[tuple[str, str]] = []
        best_dist: float | None = None
        best_pair: tuple[str, str] | None = None

        checks: list[tuple[GroupName, GroupName]] = []
        if self.check_arm_vs_static:
            checks.append(("arm", "static"))
        if self.check_arm_vs_elevator:
            checks.append(("arm", "elevator"))
        if self.check_elevator_vs_static:
            checks.append(("elevator", "static"))

        for ga, gb in checks:
            need_clr = compute_clearance and not all_pairs
            ub = best_dist if (need_clr and best_dist is not None) else float("inf")
            col, dist, pairs, cpair = self._check_group_pair(ga, gb, need_clr, upper_bound_m=ub)
            if col:
                all_pairs.extend(pairs)
            if dist is not None and not all_pairs:
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_pair = cpair

        colliding = len(all_pairs) > 0
        if colliding:
            best_dist = 0.0 if compute_clearance else None
            best_pair = all_pairs[0]

        return PoseCheckResult(
            x_m=x_m,
            theta_rad=theta_rad,
            colliding=colliding,
            clearance_m=best_dist,
            colliding_pairs=all_pairs,
            closest_pair=best_pair,
        )

    def _run_1d_eval(
        self,
        eval_fn: Callable[[int], tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]],
        n_items: int,
        n_workers: int,
        *,
        parallelize: bool,
    ) -> list[tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]]:
        if parallelize and n_workers > 1 and n_items >= 48 and os.name == "posix":
            global _FORK_ROW_FN
            _FORK_ROW_FN = eval_fn
            ctx = multiprocessing.get_context("fork")
            try:
                with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                    return list(
                        pool.map(
                            _fork_eval_row_worker,
                            range(n_items),
                            chunksize=max(1, n_items // (n_workers * 4)),
                        )
                    )
            finally:
                _FORK_ROW_FN = None
        return [eval_fn(i) for i in range(n_items)]

    def _find_always_within_margin_1d(
        self,
        group_a: GroupName,
        group_b: GroupName,
        a_boxes: list[tuple[np.ndarray, np.ndarray]],
        b_mins: np.ndarray,
        b_maxs: np.ndarray,
        set_pose_fn: Callable[[int], None],
        margin_m: float,
    ) -> list[tuple[str, str]]:
        """Find part pairs `(a, b)` that remain within `< margin_m` at 100% of 1D poses (joint-adjacent gaps)."""
        n = len(a_boxes)
        if n < 2 or len(b_mins) == 0 or self._dist_all_ignored.get((group_a, group_b), False):
            return []
        na = len(a_boxes[0][0])
        nb = len(b_mins)
        if na == 0 or nb == 0:
            return []

        m2 = margin_m * margin_m
        dmask = self._dist_allowed_masks.get((group_a, group_b))
        cand = dmask.copy() if dmask is not None else np.ones((na, nb), dtype=bool)

        # Fast 5-point AABB intersection eliminates 99% of pairs in <1ms.
        sample_idxs = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
        for k in sample_idxs:
            am, aM = a_boxes[k]
            dx = np.maximum(
                0.0,
                np.maximum(am[:, None, :] - b_maxs[None, :, :], b_mins[None, :, :] - aM[:, None, :]),
            )
            d2 = np.einsum("ijk,ijk->ij", dx, dx)
            cand &= d2 < m2
            if not np.any(cand):
                return []

        ci, cj = np.nonzero(cand)
        alive = list(zip(ci.tolist(), cj.tolist()))

        # Full AABB filter across all n poses on surviving candidates
        for k in range(n):
            am, aM = a_boxes[k]
            next_alive: list[tuple[int, int]] = []
            for i, j in alive:
                d_x = max(0.0, float(am[i, 0] - b_maxs[j, 0]), float(b_mins[j, 0] - aM[i, 0]))
                d_y = max(0.0, float(am[i, 1] - b_maxs[j, 1]), float(b_mins[j, 1] - aM[i, 1]))
                d_z = max(0.0, float(am[i, 2] - b_maxs[j, 2]), float(b_mins[j, 2] - aM[i, 2]))
                if (d_x * d_x + d_y * d_y + d_z * d_z) < m2:
                    next_alive.append((i, j))
            alive = next_alive
            if not alive:
                return []

        # Exact FCL distance filter across all n poses on the remaining joint-adjacent candidates
        dreq = self._dreq
        for k in range(n):
            set_pose_fn(k)
            next_alive = []
            for i, j in alive:
                dres = fcl.DistanceResult()
                fcl.distance(self._get_dist_obj(group_a, i), self._get_dist_obj(group_b, j), dreq, dres)
                if max(0.0, float(dres.min_distance)) < margin_m:
                    next_alive.append((i, j))
            alive = next_alive
            if not alive:
                return []

        names_a = self._part_names[group_a]
        names_b = self._part_names[group_b]
        return [(names_a[i], names_b[j]) for i, j in alive]

    def _find_always_within_margin_2d(
        self,
        group_a: GroupName,
        group_b: GroupName,
        nx: int,
        nt: int,
        get_boxes_fn: Callable[[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        set_pose_fn: Callable[[int, int], None],
        margin_m: float,
    ) -> list[tuple[str, str]]:
        """Find 2D part pairs that stay `< margin_m` at 100% of `(ix, it)` poses (5-corner AABB prefilter)."""
        if nx * nt < 2 or self._dist_all_ignored.get((group_a, group_b), False):
            return []
        a0, a1, b0, b1 = get_boxes_fn(0, 0)
        na, nb = len(a0), len(b0)
        if na == 0 or nb == 0:
            return []

        m2 = margin_m * margin_m
        dmask = self._dist_allowed_masks.get((group_a, group_b))
        cand = dmask.copy() if dmask is not None else np.ones((na, nb), dtype=bool)

        corners = sorted({
            (0, 0),
            (0, nt - 1),
            (nx - 1, 0),
            (nx - 1, nt - 1),
            (nx // 2, nt // 2),
        })
        for ix, it in corners:
            am, aM, bm, bM = get_boxes_fn(ix, it)
            dx = np.maximum(
                0.0,
                np.maximum(am[:, None, :] - bM[None, :, :], bm[None, :, :] - aM[:, None, :]),
            )
            d2 = np.einsum("ijk,ijk->ij", dx, dx)
            cand &= d2 < m2
            if not np.any(cand):
                return []

        ci, cj = np.nonzero(cand)
        alive = list(zip(ci.tolist(), cj.tolist()))

        # Full exact check across all (ix, it) only if any pair survived all 5 corners
        dreq = self._dreq
        for ix in range(nx):
            for it in range(nt):
                am, aM, bm, bM = get_boxes_fn(ix, it)
                aabb_alive: list[tuple[int, int]] = []
                for i, j in alive:
                    d_x = max(0.0, float(am[i, 0] - bM[j, 0]), float(bm[j, 0] - aM[i, 0]))
                    d_y = max(0.0, float(am[i, 1] - bM[j, 1]), float(bm[j, 1] - aM[i, 1]))
                    d_z = max(0.0, float(am[i, 2] - bM[j, 2]), float(bm[j, 2] - aM[i, 2]))
                    if (d_x * d_x + d_y * d_y + d_z * d_z) < m2:
                        aabb_alive.append((i, j))
                alive = aabb_alive
                if not alive:
                    return []
                set_pose_fn(ix, it)
                fcl_alive: list[tuple[int, int]] = []
                for i, j in alive:
                    dres = fcl.DistanceResult()
                    fcl.distance(self._get_dist_obj(group_a, i), self._get_dist_obj(group_b, j), dreq, dres)
                    if max(0.0, float(dres.min_distance)) < margin_m:
                        fcl_alive.append((i, j))
                alive = fcl_alive
                if not alive:
                    return []

        names_a = self._part_names[group_a]
        names_b = self._part_names[group_b]
        return [(names_a[i], names_b[j]) for i, j in alive]

    def sweep(
        self,
        x_values_m: np.ndarray,
        theta_values_rad: np.ndarray,
        *,
        compute_clearance: bool = True,
        clearance_margin_m: float = 0.0,
        check_margin_when_fast: bool = False,
        ignore_always_colliding_pairs: bool = False,
        workers: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        _filter_always_margin: bool = True,
    ) -> SweepResult:
        """Sweep a 2D (q1, q2) grid for any serial or parallel 2-DOF mechanism.

        Exploits SE(3) rigid-body invariance, vectorized part-pair AABB branch-and-bound
        pruning, lazy FCL BVH building, and multi-core fork parallelism:
        - Serial (`base -> link1 -> link2`):
          * `link2 vs link1` depends only on `q2` (N2 evaluations).
          * `link1 vs static` depends only on `q1` (N1 evaluations).
          * `link2 vs static` depends on `(q1, q2)` (pruned & parallelized).
        - Parallel (`base -> link1` and `base -> link2`):
          * `link1 vs static` depends only on `q1` (N1 evaluations).
          * `link2 vs static` depends only on `q2` (N2 evaluations).
          * `link2 vs link1` depends on `(q1, q2)` (parallelized across q1 rows).
        """
        t0 = time.perf_counter()
        xs = np.asarray(x_values_m, dtype=np.float64)
        thetas = np.asarray(theta_values_rad, dtype=np.float64)
        nx, nt = len(xs), len(thetas)
        total = nx * nt
        is_serial = self.kinematics.topology == "serial"
        is_j1_prismatic = self.kinematics.joint1.kind == "prismatic"
        margin_only = (
            (not compute_clearance)
            and check_margin_when_fast
            and (clearance_margin_m > 0.0)
        )
        need_dist = compute_clearance or margin_only
        base_ub = clearance_margin_m if margin_only else float("inf")

        if workers is None:
            cpu_cnt = os.cpu_count() or 1
            n_workers = min(cpu_cnt, 12, nx) if (os.name == "posix" and total >= 400 and nx >= 4) else 1
        else:
            n_workers = max(1, min(workers, nx))
        n_workers_1d = min(os.cpu_count() or 1, 12) if (workers is None and os.name == "posix") else (workers or 1)

        t1s = [self.kinematics.link1_transform(float(x)) for x in xs]
        t2s = [self.kinematics.link2_local_transform(float(th)) for th in thetas]

        arm_corners_local = self._local_corners["arm"]
        elev_corners_local = self._local_corners["elevator"]
        stat_mins = self._world_mins["static"]
        stat_maxs = self._world_maxs["static"]
        elev_mins_0 = self._world_mins["elevator"]
        elev_maxs_0 = self._world_maxs["elevator"]

        # Precompute arm AABBs at joint1=0 for all nt joint2 angles
        arm_b0_0: list[np.ndarray] = []
        arm_b1_0: list[np.ndarray] = []
        arm_u0_0 = np.empty((nt, 3), dtype=np.float64)
        arm_u1_0 = np.empty((nt, 3), dtype=np.float64)
        has_arm = len(arm_corners_local) > 0
        for it, t2 in enumerate(t2s):
            b0, b1 = _transform_corners_batch(arm_corners_local, t2)
            arm_b0_0.append(b0)
            arm_b1_0.append(b1)
            if has_arm:
                arm_u0_0[it] = b0.min(axis=0)
                arm_u1_0[it] = b1.max(axis=0)
            else:
                arm_u0_0[it] = 0.0
                arm_u1_0[it] = 0.0

        # 0) Auto-exclude permanent joint-proximity pairs (< clearance_margin_m at 100% of poses)
        #    from distance/margin queries so pivot/rail clearances don't flag the entire C-space.
        if (
            _filter_always_margin
            and ignore_always_colliding_pairs
            and need_dist
            and clearance_margin_m > 0.0
            and total > 1
        ):
            always_margin: list[tuple[str, str]] = []
            if is_serial:
                if self.check_arm_vs_elevator and has_arm and len(elev_mins_0) > 0:
                    self._set_group_transform("elevator", self._identity_tf)
                    always_margin.extend(
                        self._find_always_within_margin_1d(
                            "arm",
                            "elevator",
                            list(zip(arm_b0_0, arm_b1_0)),
                            elev_mins_0,
                            elev_maxs_0,
                            lambda it: self._set_group_transform("arm", t2s[it]),
                            clearance_margin_m,
                        )
                    )
                if self.check_arm_vs_static and has_arm and len(stat_mins) > 0:
                    def _get_as_2d(ix: int, it: int):
                        if is_j1_prismatic:
                            sh = t1s[ix][:3, 3]
                            return arm_b0_0[it] + sh, arm_b1_0[it] + sh, stat_mins, stat_maxs
                        b0, b1 = _transform_corners_batch(arm_corners_local, t1s[ix] @ t2s[it])
                        return b0, b1, stat_mins, stat_maxs

                    always_margin.extend(
                        self._find_always_within_margin_2d(
                            "arm",
                            "static",
                            nx,
                            nt,
                            _get_as_2d,
                            lambda ix, it: self._set_group_transform("arm", t1s[ix] @ t2s[it]),
                            clearance_margin_m,
                        )
                    )
            else:
                if self.check_arm_vs_static and has_arm and len(stat_mins) > 0:
                    always_margin.extend(
                        self._find_always_within_margin_1d(
                            "arm",
                            "static",
                            list(zip(arm_b0_0, arm_b1_0)),
                            stat_mins,
                            stat_maxs,
                            lambda it: self._set_group_transform("arm", t2s[it]),
                            clearance_margin_m,
                        )
                    )
                if self.check_arm_vs_elevator and has_arm and len(elev_corners_local) > 0:
                    def _get_ae_2d(ix: int, it: int):
                        eb0, eb1 = _transform_corners_batch(elev_corners_local, t1s[ix])
                        return arm_b0_0[it], arm_b1_0[it], eb0, eb1

                    def _set_ae_2d(ix: int, it: int) -> None:
                        self._set_group_transform("elevator", t1s[ix])
                        self._set_group_transform("arm", t2s[it])

                    always_margin.extend(
                        self._find_always_within_margin_2d(
                            "arm",
                            "elevator",
                            nx,
                            nt,
                            _get_ae_2d,
                            _set_ae_2d,
                            clearance_margin_m,
                        )
                    )
            if self.check_elevator_vs_static and len(elev_corners_local) > 0 and len(stat_mins) > 0:
                elev_boxes = [_transform_corners_batch(elev_corners_local, t_e) for t_e in t1s]
                always_margin.extend(
                    self._find_always_within_margin_1d(
                        "elevator",
                        "static",
                        elev_boxes,
                        stat_mins,
                        stat_maxs,
                        lambda ix: self._set_group_transform("elevator", t1s[ix]),
                        clearance_margin_m,
                    )
                )
            if always_margin:
                sub_engine = self._clone_with_ignore_pairs([], extra_distance_pairs=always_margin)
                rerun = sub_engine.sweep(
                    xs,
                    thetas,
                    compute_clearance=compute_clearance,
                    clearance_margin_m=clearance_margin_m,
                    check_margin_when_fast=check_margin_when_fast,
                    ignore_always_colliding_pairs=ignore_always_colliding_pairs,
                    workers=workers,
                    progress_callback=progress_callback,
                    _filter_always_margin=False,
                )
                rerun.elapsed_seconds = time.perf_counter() - t0
                return rerun

        # 1) Precompute 1D caches (parallelized when compute_clearance=True and nt/nx is large)
        ignored_always: list[tuple[str, str]] = []
        arm_elev_cache: list[tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]]
        arm_static_1d_cache: list[tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]]

        if is_serial:
            if self.check_arm_vs_elevator and has_arm and len(elev_mins_0) > 0 and not self._all_ignored[("arm", "elevator")]:
                self._set_group_transform("elevator", self._identity_tf)
                if need_dist and nt >= 48 and n_workers_1d > 1:
                    self._warm_geometries(
                        {
                            "arm": set(range(len(self._parts_by_group["arm"]))),
                            "elevator": set(range(len(self._parts_by_group["elevator"]))),
                        },
                        need_dist=True,
                    )

                def _eval_ae(it: int) -> tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]:
                    self._set_group_transform("arm", t2s[it])
                    return self._check_part_pair_arrays(
                        "arm",
                        "elevator",
                        arm_b0_0[it],
                        arm_b1_0[it],
                        elev_mins_0,
                        elev_maxs_0,
                        compute_clearance=need_dist,
                        upper_bound_m=base_ub,
                        stop_on_below_ub=margin_only,
                    )

                arm_elev_cache = self._run_1d_eval(
                    _eval_ae, nt, n_workers_1d, parallelize=(need_dist and nt >= 48)
                )
                if ignore_always_colliding_pairs and nt > 1:
                    ae_counts: Counter[tuple[str, str]] = Counter()
                    for res_ae in arm_elev_cache:
                        for p in res_ae[2]:
                            ae_counts[p] += 1
                    always_ae = sorted(p for p, c in ae_counts.items() if c == nt)
                    if always_ae:
                        sub_engine = self._clone_with_ignore_pairs(always_ae)
                        rerun = sub_engine.sweep(
                            xs,
                            thetas,
                            compute_clearance=compute_clearance,
                            clearance_margin_m=clearance_margin_m,
                            check_margin_when_fast=check_margin_when_fast,
                            ignore_always_colliding_pairs=True,
                            workers=workers,
                            progress_callback=progress_callback,
                            _filter_always_margin=False,
                        )
                        rerun.ignored_always_colliding_pairs = sorted(
                            set(always_ae) | set(rerun.ignored_always_colliding_pairs)
                        )
                        rerun.elapsed_seconds = time.perf_counter() - t0
                        return rerun
            else:
                arm_elev_cache = [(False, None, [], None)] * nt
            arm_static_1d_cache = [(False, None, [], None)] * nt
        else:
            arm_elev_cache = [(False, None, [], None)] * nt
            if self.check_arm_vs_static and has_arm and len(stat_mins) > 0 and not self._all_ignored[("arm", "static")]:
                if need_dist and nt >= 48 and n_workers_1d > 1:
                    self._warm_geometries(
                        {
                            "arm": set(range(len(self._parts_by_group["arm"]))),
                            "static": set(range(len(self._parts_by_group["static"]))),
                        },
                        need_dist=True,
                    )

                def _eval_as_1d(it: int) -> tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]:
                    self._set_group_transform("arm", t2s[it])
                    return self._check_part_pair_arrays(
                        "arm",
                        "static",
                        arm_b0_0[it],
                        arm_b1_0[it],
                        stat_mins,
                        stat_maxs,
                        compute_clearance=need_dist,
                        upper_bound_m=base_ub,
                        stop_on_below_ub=margin_only,
                    )

                arm_static_1d_cache = self._run_1d_eval(
                    _eval_as_1d, nt, n_workers_1d, parallelize=(need_dist and nt >= 48)
                )
            else:
                arm_static_1d_cache = [(False, None, [], None)] * nt

        # 2) Precompute link1 (elevator) vs static (depends ONLY on q1 in both topologies!)
        elev_static_cache: list[tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]]
        if (
            self.check_elevator_vs_static
            and len(elev_corners_local) > 0
            and len(stat_mins) > 0
            and not self._all_ignored[("elevator", "static")]
        ):
            if need_dist and nx >= 48 and n_workers_1d > 1:
                self._warm_geometries(
                    {
                        "elevator": set(range(len(self._parts_by_group["elevator"]))),
                        "static": set(range(len(self._parts_by_group["static"]))),
                    },
                    need_dist=True,
                )

            def _eval_es(ix: int) -> tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]:
                t_e = t1s[ix]
                self._set_group_transform("elevator", t_e)
                eb0, eb1 = _transform_corners_batch(elev_corners_local, t_e)
                return self._check_part_pair_arrays(
                    "elevator",
                    "static",
                    eb0,
                    eb1,
                    stat_mins,
                    stat_maxs,
                    compute_clearance=need_dist,
                    upper_bound_m=base_ub,
                    stop_on_below_ub=margin_only,
                )

            elev_static_cache = self._run_1d_eval(
                _eval_es, nx, n_workers_1d, parallelize=(need_dist and nx >= 48)
            )
        else:
            elev_static_cache = [(False, None, [], None)] * nx

        # 3) Prepare 2D sweep & pre-warm ONLY the active geometries in parent before fork()
        has_serial_as = (
            is_serial
            and self.check_arm_vs_static
            and has_arm
            and len(stat_mins) > 0
            and not self._all_ignored[("arm", "static")]
        )
        has_parallel_ae = (
            not is_serial
            and self.check_arm_vs_elevator
            and has_arm
            and len(elev_corners_local) > 0
            and not self._all_ignored[("arm", "elevator")]
        )

        if n_workers > 1 and os.name == "posix":
            if has_serial_as:
                if is_j1_prismatic:
                    shifts = np.array([t[:3, 3] for t in t1s], dtype=np.float64)
                    sh_min = shifts.min(axis=0)
                    sh_max = shifts.max(axis=0)
                    mask_as = self._allowed_masks.get(("arm", "static"))
                    active_arm: set[int] = set()
                    active_stat: set[int] = set()
                    for it in range(nt):
                        sw0 = arm_b0_0[it] + sh_min
                        sw1 = arm_b1_0[it] + sh_max
                        ov = (
                            (sw0[:, 0:1] <= stat_maxs[:, 0])
                            & (stat_mins[:, 0] <= sw1[:, 0:1])
                            & (sw0[:, 1:2] <= stat_maxs[:, 1])
                            & (stat_mins[:, 1] <= sw1[:, 1:2])
                            & (sw0[:, 2:3] <= stat_maxs[:, 2])
                            & (stat_mins[:, 2] <= sw1[:, 2:3])
                        )
                        if mask_as is not None:
                            ov &= mask_as
                        ai, sj = np.nonzero(ov)
                        if len(ai) > 0:
                            active_arm.update(ai.tolist())
                            active_stat.update(sj.tolist())

                    dist_arm: set[int] = set()
                    dist_stat: set[int] = set()
                    if need_dist:
                        # Check whether we have finite upper bounds from arm_vs_elevator or elev_vs_static
                        es_dists = [r[1] for r in elev_static_cache if not r[0] and r[1] is not None]
                        es_finite_all = (
                            self.check_elevator_vs_static
                            and len(elev_corners_local) > 0
                            and len(stat_mins) > 0
                            and all(r[0] or r[1] is not None for r in elev_static_cache)
                        )
                        es_max_ub = max(es_dists) if es_finite_all and es_dists else base_ub
                        ae_finite_all = self.check_arm_vs_elevator and len(elev_mins_0) > 0
                        if margin_only or ae_finite_all or es_finite_all:
                            for it in range(nt):
                                ae_col, ae_dist, _, _ = arm_elev_cache[it]
                                if ae_col:
                                    continue
                                ub_it = min(
                                    base_ub,
                                    ae_dist if ae_dist is not None else float("inf"),
                                    es_max_ub,
                                )
                                if not np.isfinite(ub_it):
                                    dist_arm = set(range(len(self._parts_by_group["arm"])))
                                    dist_stat = set(range(len(self._parts_by_group["static"])))
                                    break
                                sw0 = arm_b0_0[it] + sh_min
                                sw1 = arm_b1_0[it] + sh_max
                                dx = np.maximum(
                                    0.0,
                                    np.maximum(sw0[:, None, :] - stat_maxs[None, :, :], stat_mins[None, :, :] - sw1[:, None, :]),
                                )
                                d2 = np.einsum("ijk,ijk->ij", dx, dx)
                                if mask_as is not None:
                                    d2 = np.where(mask_as, d2, np.inf)
                                ci, cj = np.nonzero(d2 < (ub_it * ub_it))
                                if len(ci) > 0:
                                    dist_arm.update(ci.tolist())
                                    dist_stat.update(cj.tolist())
                        else:
                            dist_arm = set(range(len(self._parts_by_group["arm"])))
                            dist_stat = set(range(len(self._parts_by_group["static"])))

                    self._warm_geometries(
                        {"arm": active_arm, "static": active_stat}, need_dist=False
                    )
                    if need_dist and (dist_arm or dist_stat):
                        self._warm_geometries(
                            {"arm": dist_arm, "static": dist_stat}, need_dist=True
                        )
                else:
                    self._warm_geometries(
                        {
                            "arm": set(range(len(self._parts_by_group["arm"]))),
                            "static": set(range(len(self._parts_by_group["static"]))),
                        },
                        need_dist=need_dist,
                    )
            elif has_parallel_ae:
                self._warm_geometries(
                    {
                        "arm": set(range(len(self._parts_by_group["arm"]))),
                        "elevator": set(range(len(self._parts_by_group["elevator"]))),
                    },
                    need_dist=need_dist,
                )

        collision_grid = np.zeros((nx, nt), dtype=bool)
        clearance_grid = (
            np.full((nx, nt), np.nan, dtype=np.float64) if need_dist else None
        )
        pairs_grid: list[list[list[tuple[str, str]]]] = [
            [[] for _ in range(nt)] for _ in range(nx)
        ]
        closest_grid: list[list[tuple[str, str] | None]] | None = (
            [[None for _ in range(nt)] for _ in range(nx)]
            if need_dist
            else None
        )

        def _eval_row(ix: int) -> tuple[
            int,
            np.ndarray,
            np.ndarray | None,
            list[list[tuple[str, str]]],
            list[tuple[str, str] | None] | None,
        ]:
            t_elev = t1s[ix]
            shift = t_elev[:3, 3]
            es_col, es_dist, es_pairs, es_closest = elev_static_cache[ix]

            row_col = np.zeros(nt, dtype=bool)
            row_clr = np.full(nt, np.nan, dtype=np.float64) if need_dist else None
            row_pairs: list[list[tuple[str, str]]] = [[] for _ in range(nt)]
            row_closest: list[tuple[str, str] | None] | None = (
                [None for _ in range(nt)] if need_dist else None
            )

            if is_serial and has_serial_as and is_j1_prismatic:
                # Union AABB prefilter across all nt angles against all static parts at once!
                u0_row = arm_u0_0 + shift
                u1_row = arm_u1_0 + shift
                if not need_dist:
                    row_ov = (
                        (u0_row[:, 0:1] <= stat_maxs[:, 0])
                        & (stat_mins[:, 0] <= u1_row[:, 0:1])
                        & (u0_row[:, 1:2] <= stat_maxs[:, 1])
                        & (stat_mins[:, 1] <= u1_row[:, 1:2])
                        & (u0_row[:, 2:3] <= stat_maxs[:, 2])
                        & (stat_mins[:, 2] <= u1_row[:, 2:3])
                    )
                elif margin_only:
                    pad = clearance_margin_m
                    row_ov = (
                        ((u0_row[:, 0:1] - pad) <= stat_maxs[:, 0])
                        & (stat_mins[:, 0] <= (u1_row[:, 0:1] + pad))
                        & ((u0_row[:, 1:2] - pad) <= stat_maxs[:, 1])
                        & (stat_mins[:, 1] <= (u1_row[:, 1:2] + pad))
                        & ((u0_row[:, 2:3] - pad) <= stat_maxs[:, 2])
                        & (stat_mins[:, 2] <= (u1_row[:, 2:3] + pad))
                    )
            elif not is_serial and has_parallel_ae:
                self._set_group_transform("elevator", t_elev)
                elev_b0_ix, elev_b1_ix = _transform_corners_batch(elev_corners_local, t_elev)

            for it in range(nt):
                if is_serial:
                    ae_col, ae_dist, ae_pairs, ae_closest = arm_elev_cache[it]
                    if has_serial_as:
                        already_margin = margin_only and (
                            (ae_dist is not None and ae_dist < clearance_margin_m)
                            or (es_dist is not None and es_dist < clearance_margin_m)
                        )
                        need_clr = need_dist and not (ae_col or es_col or already_margin)
                        ub = base_ub
                        if need_clr:
                            if ae_dist is not None and ae_dist < ub:
                                ub = ae_dist
                            if es_dist is not None and es_dist < ub:
                                ub = es_dist

                        if is_j1_prismatic:
                            if not compute_clearance:
                                cand_j = np.flatnonzero(row_ov[it])
                                if len(cand_j) == 0:
                                    as_col, as_dist, as_pairs, as_closest = False, None, [], None
                                else:
                                    self._set_group_transform("arm", t_elev @ t2s[it])
                                    as_col, as_dist, as_pairs, as_closest = self._check_part_pair_arrays(
                                        "arm",
                                        "static",
                                        arm_b0_0[it] + shift,
                                        arm_b1_0[it] + shift,
                                        stat_mins[cand_j],
                                        stat_maxs[cand_j],
                                        compute_clearance=need_clr,
                                        upper_bound_m=ub,
                                        b_indices=cand_j,
                                        stop_on_below_ub=margin_only,
                                    )
                            else:
                                # Union AABB distance filter first to shrink candidate static parts
                                u_dx = np.maximum(
                                    0.0,
                                    np.maximum(u0_row[it] - stat_maxs, stat_mins - u1_row[it]),
                                )
                                u_d2 = np.einsum("ij,ij->i", u_dx, u_dx)
                                if need_clr and np.isfinite(ub):
                                    cand_j = np.flatnonzero(u_d2 < (ub * ub))
                                elif not need_clr:
                                    cand_j = np.flatnonzero(u_d2 == 0.0)
                                else:
                                    cand_j = None  # ub is inf, check all static parts

                                if cand_j is not None and len(cand_j) == 0:
                                    as_col, as_dist, as_pairs, as_closest = False, None, [], None
                                else:
                                    self._set_group_transform("arm", t_elev @ t2s[it])
                                    s_b0 = stat_mins if cand_j is None else stat_mins[cand_j]
                                    s_b1 = stat_maxs if cand_j is None else stat_maxs[cand_j]
                                    as_col, as_dist, as_pairs, as_closest = self._check_part_pair_arrays(
                                        "arm",
                                        "static",
                                        arm_b0_0[it] + shift,
                                        arm_b1_0[it] + shift,
                                        s_b0,
                                        s_b1,
                                        compute_clearance=need_clr,
                                        upper_bound_m=ub,
                                        b_indices=cand_j,
                                    )
                        else:
                            t_arm = t_elev @ t2s[it]
                            self._set_group_transform("arm", t_arm)
                            cur_min, cur_max = _transform_corners_batch(arm_corners_local, t_arm)
                            as_col, as_dist, as_pairs, as_closest = self._check_part_pair_arrays(
                                "arm",
                                "static",
                                cur_min,
                                cur_max,
                                stat_mins,
                                stat_maxs,
                                compute_clearance=need_clr,
                                upper_bound_m=ub,
                                stop_on_below_ub=margin_only,
                            )
                    else:
                        as_col, as_dist, as_pairs, as_closest = False, None, [], None
                else:
                    as_col, as_dist, as_pairs, as_closest = arm_static_1d_cache[it]
                    if has_parallel_ae:
                        already_margin = margin_only and (
                            (as_dist is not None and as_dist < clearance_margin_m)
                            or (es_dist is not None and es_dist < clearance_margin_m)
                        )
                        need_clr = need_dist and not (as_col or es_col or already_margin)
                        ub = base_ub
                        if need_clr:
                            if as_dist is not None and as_dist < ub:
                                ub = as_dist
                            if es_dist is not None and es_dist < ub:
                                ub = es_dist
                        self._set_group_transform("arm", t2s[it])
                        ae_col, ae_dist, ae_pairs, ae_closest = self._check_part_pair_arrays(
                            "arm",
                            "elevator",
                            arm_b0_0[it],
                            arm_b1_0[it],
                            elev_b0_ix,
                            elev_b1_ix,
                            compute_clearance=need_clr,
                            upper_bound_m=ub,
                            stop_on_below_ub=margin_only,
                        )
                    else:
                        ae_col, ae_dist, ae_pairs, ae_closest = False, None, [], None

                pose_pairs = list(as_pairs) + list(ae_pairs) + list(es_pairs)
                if pose_pairs:
                    row_col[it] = True
                    row_pairs[it] = pose_pairs
                    if row_clr is not None:
                        row_clr[it] = 0.0
                    if row_closest is not None:
                        row_closest[it] = pose_pairs[0]
                elif row_clr is not None:
                    best_d: float | None = None
                    best_p: tuple[str, str] | None = None
                    for d_val, p_val in (
                        (as_dist, as_closest),
                        (ae_dist, ae_closest),
                        (es_dist, es_closest),
                    ):
                        if d_val is not None and (best_d is None or d_val < best_d):
                            best_d = d_val
                            best_p = p_val
                    if best_d is not None:
                        row_clr[it] = best_d
                        if row_closest is not None:
                            row_closest[it] = best_p

            return ix, row_col, row_clr, row_pairs, row_closest

        done = 0
        pair_counts: Counter[tuple[str, str]] = Counter()

        def _record_row(
            ix: int,
            r_col: np.ndarray,
            r_clr: np.ndarray | None,
            r_pairs: list[list[tuple[str, str]]],
            r_closest: list[tuple[str, str] | None] | None,
        ) -> None:
            nonlocal done
            collision_grid[ix] = r_col
            if clearance_grid is not None and r_clr is not None:
                clearance_grid[ix] = r_clr
            pairs_grid[ix] = r_pairs
            if closest_grid is not None and r_closest is not None:
                closest_grid[ix] = r_closest
            for plist in r_pairs:
                for pair in set(plist):
                    pair_counts[pair] += 1
            done += nt
            if progress_callback is not None:
                progress_callback(done, total)

        if n_workers > 1 and os.name == "posix":
            global _FORK_ROW_FN
            _FORK_ROW_FN = _eval_row
            ctx = multiprocessing.get_context("fork")
            try:
                with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                    for ix, r_col, r_clr, r_pairs, r_closest in pool.map(
                        _fork_eval_row_worker, range(nx), chunksize=max(1, nx // (n_workers * 4))
                    ):
                        _record_row(ix, r_col, r_clr, r_pairs, r_closest)
            finally:
                _FORK_ROW_FN = None
        else:
            for ix in range(nx):
                _record_row(*_eval_row(ix))

        # Optional: filter out any remaining pairs that collided in 100% of poses.
        if ignore_always_colliding_pairs and total > 1:
            always_set = {pair for pair, cnt in pair_counts.items() if cnt == total}
            if always_set:
                ignored_always = sorted(always_set)
                sub_engine = self._clone_with_ignore_pairs(ignored_always)
                rerun = sub_engine.sweep(
                    xs,
                    thetas,
                    compute_clearance=compute_clearance,
                    clearance_margin_m=clearance_margin_m,
                    check_margin_when_fast=check_margin_when_fast,
                    ignore_always_colliding_pairs=False,
                    workers=workers,
                    progress_callback=progress_callback,
                    _filter_always_margin=False,
                )
                rerun.ignored_always_colliding_pairs = ignored_always
                rerun.elapsed_seconds = time.perf_counter() - t0
                return rerun

        if clearance_grid is not None and clearance_margin_m > 0.0:
            margin_violation = (~collision_grid) & np.isfinite(clearance_grid) & (clearance_grid < clearance_margin_m)
        else:
            margin_violation = np.zeros((nx, nt), dtype=bool)

        return SweepResult(
            x_values_m=xs,
            theta_values_rad=thetas,
            collision_grid=collision_grid,
            clearance_grid_m=clearance_grid if compute_clearance else None,
            margin_violation_grid=margin_violation,
            clearance_margin_m=clearance_margin_m,
            colliding_pairs_grid=pairs_grid,
            closest_pair_grid=closest_grid,
            pair_collision_counts=dict(pair_counts.most_common()),
            ignored_always_colliding_pairs=ignored_always,
            elapsed_seconds=time.perf_counter() - t0,
        )

    def build_pose_scene(self, x_m: float, theta_rad: float) -> trimesh.Scene:
        """Build a colored 3D trimesh.Scene at `(x_m, theta_rad)` highlighting collisions."""
        check = self.check_pose(x_m, theta_rad, compute_clearance=False)
        colliding_names = {n for pair in check.colliding_pairs for n in pair}

        t_elev = self.kinematics.elevator_transform(x_m)
        t_arm = self.kinematics.arm_transform(x_m, theta_rad)

        colors = {
            "static": [140, 155, 175, 220],
            "elevator": [59, 130, 246, 235],
            "arm": [16, 185, 129, 240],
            "colliding": [239, 68, 68, 255],
        }

        scene = trimesh.Scene()
        for group in ("static", "elevator", "arm"):
            transform = (
                np.eye(4)
                if group == "static"
                else t_elev if group == "elevator" else t_arm
            )
            for part in self._parts_by_group[group]:
                m = part.mesh.copy()
                m.apply_transform(transform)
                rgba = (
                    colors["colliding"]
                    if part.name in colliding_names
                    else colors[group]
                )
                m.visual.face_colors = np.tile(
                    np.asarray(rgba, dtype=np.uint8), (len(m.faces), 1)
                )
                scene.add_geometry(m, node_name=part.name, geom_name=part.name)
        return scene
