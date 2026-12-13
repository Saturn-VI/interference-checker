"""3D mesh collision detection and (x, theta) configuration-space sweep engine."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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
from scipy.spatial import ConvexHull, HalfspaceIntersection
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


class PartMesh:
    """A named rigid mesh in the CAD reference world frame (meters).

    When `base_mesh` and `base_transform` are provided, `mesh` can be omitted (`None`)
    and will only be materialized lazily if external code accesses `part.mesh`.
    """

    def __init__(
        self,
        name: str,
        group: GroupName,
        mesh: trimesh.Trimesh | None = None,
        occurrence_path: tuple[str, ...] = (),
        metadata: dict[str, str] | None = None,
        base_mesh: trimesh.Trimesh | None = None,
        base_transform: np.ndarray | None = None,
    ) -> None:
        if mesh is None and base_mesh is None:
            raise ValueError(f"PartMesh '{name}' requires either `mesh` or `base_mesh`.")
        self.name = name
        self.group: GroupName = normalize_group_name(group)
        self._mesh = mesh
        self.occurrence_path = tuple(occurrence_path)
        self.metadata: dict[str, str] = dict(metadata) if metadata is not None else {}
        self.base_mesh = base_mesh
        self.base_transform = base_transform

    @property
    def is_empty(self) -> bool:
        src = self.base_mesh if self.base_mesh is not None else self._mesh
        return src is None or len(src.faces) == 0 or len(src.vertices) == 0

    @property
    def mesh(self) -> trimesh.Trimesh:
        if self._mesh is None:
            assert self.base_mesh is not None
            if self.base_transform is None:
                self._mesh = self.base_mesh
            else:
                tf = np.asarray(self.base_transform, dtype=np.float64)
                verts = (self.base_mesh.vertices.view(np.ndarray) @ tf[:3, :3].T) + tf[:3, 3]
                self._mesh = trimesh.Trimesh(
                    vertices=verts,
                    faces=self.base_mesh.faces.view(np.ndarray),
                    process=False,
                )
        return self._mesh

    @mesh.setter
    def mesh(self, value: trimesh.Trimesh | None) -> None:
        self._mesh = value

    def __repr__(self) -> str:
        return f"PartMesh(name={self.name!r}, group={self.group!r}, occurrence_path={self.occurrence_path!r})"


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


# 26 unit directions ({-1, 0, +1}^3 \ {0}) for conservative outer 26-DOP convex polytopes.
_DOP26_RAW = np.array(
    [
        [x, y, z]
        for x in (-1, 0, 1)
        for y in (-1, 0, 1)
        for z in (-1, 0, 1)
        if (x != 0 or y != 0 or z != 0)
    ],
    dtype=np.float64,
)
_DOP26_DIRS = np.ascontiguousarray(
    _DOP26_RAW / np.linalg.norm(_DOP26_RAW, axis=1, keepdims=True)
)
_BOX_TRIS = np.array(
    [
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ],
    dtype=np.int64,
)
_PROXY_HEAVY_FACE_THRESHOLD = 800
_EYE3 = np.eye(3, dtype=np.float64)
_CORNER_SIGNS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)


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


def _transform_corners_grid(corners: np.ndarray, mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Transform `(P, 8, 3)` corners across `(M, 4, 4)` matrices -> `(M, P, 3)` `(mins, maxs)`."""
    m = len(mats)
    p = len(corners)
    if p == 0 or m == 0:
        empty = np.empty((m, p, 3), dtype=np.float64)
        return empty, empty
    pts = np.einsum("pck,mjk->mpcj", corners, mats[:, :3, :3]) + mats[:, None, None, :3, 3]
    return pts.min(axis=2), pts.max(axis=2)


def _build_box_proxy_bvh(b0: np.ndarray, b1: np.ndarray) -> tuple[fcl.BVHModel, np.ndarray]:
    """Build a 12-triangle solid AABB proxy BVH (for pairing light parts with heavy 26-DOP proxies)."""
    pad = 1e-5
    corners = _bounds_to_corners(b0 - pad, b1 + pad)
    bvh = fcl.BVHModel()
    bvh.beginModel(num_tris_=12, num_vertices_=8)
    bvh.addSubModel(verts=corners, triangles=_BOX_TRIS)
    bvh.endModel()
    return bvh, 0.5 * (b0 + b1)


def _build_dop26_proxy(
    mesh: trimesh.Trimesh, b0: np.ndarray, b1: np.ndarray
) -> tuple[fcl.BVHModel, np.ndarray | None, np.ndarray]:
    """Build a guaranteed outer 26-DOP convex polytope BVH (`M <= P(M)`).

    Every mesh vertex `v` satisfies `_DOP26_DIRS @ v <= h - 1e-5 < h`, and `center = mean(V)`
    is strictly interior to all 26 halfspaces even for degenerate flat meshes.
    Falls back to the 12-triangle AABB box proxy if Qhull fails.
    """
    v = np.asarray(mesh.vertices.view(np.ndarray), dtype=np.float64)
    center = v.mean(axis=0)
    h = (v @ _DOP26_DIRS.T).max(axis=0) + 1e-5
    try:
        hs = np.hstack((_DOP26_DIRS, -h[:, None]))
        hs_res = HalfspaceIntersection(hs, center)
        pts = np.ascontiguousarray(hs_res.intersections, dtype=np.float64)
        ch = ConvexHull(pts)
        tris = np.ascontiguousarray(ch.simplices, dtype=np.int64)
        bvh = fcl.BVHModel()
        bvh.beginModel(num_tris_=len(tris), num_vertices_=len(pts))
        bvh.addSubModel(verts=pts, triangles=tris)
        bvh.endModel()
        return bvh, h, center
    except Exception:
        bvh, box_c = _build_box_proxy_bvh(b0, b1)
        return bvh, None, box_c


@dataclass
class _SharedGeomEntry:
    mesh: trimesh.Trimesh
    n_faces: int = 0
    local_min: np.ndarray | None = None
    local_max: np.ndarray | None = None
    local_corners: np.ndarray | None = None
    obb_center_local: np.ndarray | None = None
    obb_axes_local: np.ndarray | None = None  # (3, 3) rows = orthonormal principal axes
    obb_h_local: np.ndarray | None = None
    is_convex: bool | None = None
    col_geom: Any = None
    dist_geom: Any = None
    proxy_bvh: Any = None
    proxy_h: np.ndarray | None = None  # (26,) if 26-DOP else None (uses local_min/local_max box)
    proxy_center: np.ndarray | None = None

    def __post_init__(self) -> None:
        v = np.asarray(self.mesh.vertices.view(np.ndarray), dtype=np.float64)
        self.n_faces = len(self.mesh.faces)
        b0 = np.asarray(v.min(axis=0), dtype=np.float64)
        b1 = np.asarray(v.max(axis=0), dtype=np.float64)
        self.local_min = b0
        self.local_max = b1

        c_aabb = 0.5 * (b0 + b1)
        h_aabb = 0.5 * (b1 - b0)
        aabb_corners = _bounds_to_corners(b0, b1)

        # Compute principal-axis tight OBB via covariance eigendecomposition; adopt if tighter than AABB.
        if len(v) >= 8:
            step = max(1, len(v) // 2048)
            vs = v[::step]
            vc = vs - vs.mean(axis=0)
            _, eigvecs = np.linalg.eigh(vc.T @ vc)
            # Exact projection over ALL vertices guarantees 100% containment.
            proj = v @ eigvecs
            pmin = proj.min(axis=0)
            pmax = proj.max(axis=0)
            h_pca = 0.5 * (pmax - pmin)
            vol_aabb = float(np.maximum(h_aabb, 1e-9).prod())
            vol_pca = float(np.maximum(h_pca, 1e-9).prod())
            if vol_pca < 0.92 * vol_aabb:
                c_pca = eigvecs @ (0.5 * (pmin + pmax))
                axes_pca = np.ascontiguousarray(eigvecs.T)
                self.obb_center_local = c_pca
                self.obb_axes_local = axes_pca
                self.obb_h_local = h_pca
                self.local_corners = c_pca[None, :] + ((_CORNER_SIGNS * h_pca[None, :]) @ axes_pca)
                return

        self.obb_center_local = c_aabb
        self.obb_axes_local = _EYE3
        self.obb_h_local = h_aabb
        self.local_corners = aabb_corners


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
        self._dreq = fcl.DistanceRequest(enable_signed_distance=False)
        self._identity_tf = np.eye(4, dtype=np.float64)
        self._group_transforms: dict[GroupName, np.ndarray] = {
            "static": self._identity_tf.copy(),
            "elevator": self._identity_tf.copy(),
            "arm": self._identity_tf.copy(),
        }
        self._group_rot_seq: dict[GroupName, int] = {"static": 0, "elevator": 0, "arm": 0}
        self._group_tf_seq: dict[GroupName, int] = {"static": 0, "elevator": 0, "arm": 0}

        if _shared_state is not None:
            self._parts_by_group = _shared_state["parts_by_group"]
            self._part_names = _shared_state["part_names"]
            self._part_geom_keys = _shared_state["part_geom_keys"]
            self._part_local_tfs = _shared_state["part_local_tfs"]
            self._part_inv_local_tfs = _shared_state["part_inv_local_tfs"]
            self._part_n_faces = _shared_state["part_n_faces"]
            self._world_mins = _shared_state["world_mins"]
            self._world_maxs = _shared_state["world_maxs"]
            self._local_corners = _shared_state["local_corners"]
            self._obb_c_cad = _shared_state["obb_c_cad"]
            self._obb_axes_cad = _shared_state["obb_axes_cad"]
            self._obb_h = _shared_state["obb_h"]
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
            self._part_inv_local_tfs: dict[GroupName, list[np.ndarray | None]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }
            self._part_n_faces: dict[GroupName, list[int]] = {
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
            obb_c_by_group: dict[GroupName, list[np.ndarray]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }
            obb_axes_by_group: dict[GroupName, list[np.ndarray]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }
            obb_h_by_group: dict[GroupName, list[np.ndarray]] = {
                "static": [],
                "elevator": [],
                "arm": [],
            }

            eye3 = np.eye(3, dtype=np.float64)
            used_names: set[str] = set()
            for part in model.parts:
                if part.is_empty:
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
                    mesh=part._mesh,
                    occurrence_path=part.occurrence_path,
                    metadata=part.metadata,
                    base_mesh=part.base_mesh,
                    base_transform=part.base_transform,
                )
                grp = part.group
                self._parts_by_group[grp].append(wrapped)
                self._part_names[grp].append(unique_name)

                if part.base_mesh is not None and part.base_transform is not None:
                    gkey = id(part.base_mesh)
                    entry = self._geom_cache.get(gkey)
                    if entry is None:
                        entry = _get_or_create_base_entry(part.base_mesh)
                        self._geom_cache[gkey] = entry
                    ltf = np.asarray(part.base_transform, dtype=np.float64)
                    r_loc = ltf[:3, :3]
                    t_loc = ltf[:3, 3]
                    self._part_geom_keys[grp].append(gkey)
                    self._part_local_tfs[grp].append(ltf)
                    self._part_inv_local_tfs[grp].append(np.linalg.inv(ltf))
                    self._part_n_faces[grp].append(entry.n_faces)

                    assert (
                        entry.local_min is not None
                        and entry.local_max is not None
                        and entry.local_corners is not None
                        and entry.obb_center_local is not None
                        and entry.obb_axes_local is not None
                        and entry.obb_h_local is not None
                    )
                    cad_c = (entry.local_corners @ r_loc.T) + t_loc
                    corners_by_group[grp].append(cad_c)

                    # Fast exact world AABB without materializing a transformed vertex copy:
                    # For axis-aligned / 90-deg permutation transforms (~95% of CAD parts),
                    # the 8 transformed local AABB corners have the exact same min/max as all vertices.
                    if int(np.count_nonzero(np.abs(r_loc) > 1e-12)) <= 3:
                        aabb_c = (_bounds_to_corners(entry.local_min, entry.local_max) @ r_loc.T) + t_loc
                        w0 = aabb_c.min(axis=0)
                        w1 = aabb_c.max(axis=0)
                    elif part._mesh is not None:
                        bounds = part._mesh.bounds
                        w0 = np.asarray(bounds[0], dtype=np.float64)
                        w1 = np.asarray(bounds[1], dtype=np.float64)
                    else:
                        v_base = part.base_mesh.vertices.view(np.ndarray)
                        proj = v_base @ r_loc.T
                        w0 = proj.min(axis=0) + t_loc
                        w1 = proj.max(axis=0) + t_loc
                    mins_by_group[grp].append(w0)
                    maxs_by_group[grp].append(w1)

                    col_scales = np.linalg.norm(r_loc, axis=0)
                    s0 = float(col_scales[0])
                    if s0 > 1e-12 and bool(np.allclose(col_scales, s0, rtol=1e-5, atol=1e-8)):
                        u_rot = r_loc / s0
                        obb_c_by_group[grp].append((r_loc @ entry.obb_center_local) + t_loc)
                        obb_axes_by_group[grp].append(
                            np.ascontiguousarray(entry.obb_axes_local @ u_rot.T)
                        )
                        obb_h_by_group[grp].append(entry.obb_h_local * s0)
                    else:
                        c_loc = 0.5 * (entry.local_min + entry.local_max)
                        h_raw = 0.5 * (entry.local_max - entry.local_min)
                        safe_scales = np.where(col_scales > 1e-12, col_scales, 1.0)
                        u_cols = r_loc / safe_scales[None, :]
                        obb_c_by_group[grp].append((r_loc @ c_loc) + t_loc)
                        obb_axes_by_group[grp].append(np.ascontiguousarray(u_cols.T))
                        obb_h_by_group[grp].append(h_raw * safe_scales)
                else:
                    m_obj = part.mesh
                    gkey = id(m_obj)
                    entry = self._geom_cache.get(gkey)
                    if entry is None:
                        entry = _SharedGeomEntry(mesh=m_obj)
                        self._geom_cache[gkey] = entry
                    assert (
                        entry.local_min is not None
                        and entry.local_max is not None
                        and entry.local_corners is not None
                        and entry.obb_center_local is not None
                        and entry.obb_axes_local is not None
                        and entry.obb_h_local is not None
                    )
                    w0 = entry.local_min
                    w1 = entry.local_max
                    mins_by_group[grp].append(w0)
                    maxs_by_group[grp].append(w1)
                    self._part_geom_keys[grp].append(gkey)
                    self._part_local_tfs[grp].append(None)
                    self._part_inv_local_tfs[grp].append(None)
                    self._part_n_faces[grp].append(entry.n_faces)
                    corners_by_group[grp].append(entry.local_corners)
                    obb_c_by_group[grp].append(entry.obb_center_local)
                    obb_axes_by_group[grp].append(entry.obb_axes_local)
                    obb_h_by_group[grp].append(entry.obb_h_local)

            self._world_mins: dict[GroupName, np.ndarray] = {}
            self._world_maxs: dict[GroupName, np.ndarray] = {}
            self._local_corners: dict[GroupName, np.ndarray] = {}
            self._obb_c_cad: dict[GroupName, np.ndarray] = {}
            self._obb_axes_cad: dict[GroupName, np.ndarray] = {}
            self._obb_h: dict[GroupName, np.ndarray] = {}
            for grp in ("static", "elevator", "arm"):
                if mins_by_group[grp]:
                    self._world_mins[grp] = np.vstack(mins_by_group[grp])
                    self._world_maxs[grp] = np.vstack(maxs_by_group[grp])
                    self._local_corners[grp] = np.stack(corners_by_group[grp], axis=0)
                    self._obb_c_cad[grp] = np.vstack(obb_c_by_group[grp])
                    self._obb_axes_cad[grp] = np.stack(obb_axes_by_group[grp], axis=0)
                    self._obb_h[grp] = np.vstack(obb_h_by_group[grp])
                else:
                    self._world_mins[grp] = np.empty((0, 3), dtype=np.float64)
                    self._world_maxs[grp] = np.empty((0, 3), dtype=np.float64)
                    self._local_corners[grp] = np.empty((0, 8, 3), dtype=np.float64)
                    self._obb_c_cad[grp] = np.empty((0, 3), dtype=np.float64)
                    self._obb_axes_cad[grp] = np.empty((0, 3, 3), dtype=np.float64)
                    self._obb_h[grp] = np.empty((0, 3), dtype=np.float64)

        # Fresh per-engine FCL CollisionObject wrappers & cached rotation state (lazy-populated).
        self._col_objs: dict[GroupName, list[fcl.CollisionObject | None]] = {
            g: [None] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._dist_objs: dict[GroupName, list[fcl.CollisionObject | None]] = {
            g: [None] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._proxy_objs: dict[GroupName, list[fcl.CollisionObject | None]] = {
            g: [None] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._col_rot_seq: dict[GroupName, list[int]] = {
            g: [-1] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._col_tf_seq: dict[GroupName, list[int]] = {
            g: [-1] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._dist_rot_seq: dict[GroupName, list[int]] = {
            g: [-1] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._dist_tf_seq: dict[GroupName, list[int]] = {
            g: [-1] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._proxy_rot_seq: dict[GroupName, list[int]] = {
            g: [-1] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._proxy_tf_seq: dict[GroupName, list[int]] = {
            g: [-1] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._part_rot_seq: dict[GroupName, list[int]] = {
            g: [-1] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._cached_rot: dict[GroupName, list[np.ndarray | None]] = {
            g: [None] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
        }
        self._cached_base_t: dict[GroupName, list[np.ndarray | None]] = {
            g: [None] * len(self._parts_by_group[g]) for g in ("static", "elevator", "arm")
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
            "part_inv_local_tfs": self._part_inv_local_tfs,
            "part_n_faces": self._part_n_faces,
            "world_mins": self._world_mins,
            "world_maxs": self._world_maxs,
            "local_corners": self._local_corners,
            "obb_c_cad": self._obb_c_cad,
            "obb_axes_cad": self._obb_axes_cad,
            "obb_h": self._obb_h,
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

    def _ensure_proxy_geom(self, gkey: int) -> _SharedGeomEntry:
        entry = self._geom_cache[gkey]
        if entry.proxy_bvh is None:
            assert entry.local_min is not None and entry.local_max is not None
            if entry.n_faces >= 32:
                bvh, h, center = _build_dop26_proxy(entry.mesh, entry.local_min, entry.local_max)
            else:
                bvh, center = _build_box_proxy_bvh(entry.local_min, entry.local_max)
                h = None
            with _BASE_GEOM_LOCK:
                if entry.proxy_bvh is None:
                    entry.proxy_bvh = bvh
                    entry.proxy_h = h
                    entry.proxy_center = center
        return entry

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
        """Warm FCL geometries sequentially in parent before fork() (python-fcl holds the GIL)."""
        seen_keys: set[int] = set()
        for grp in ("static", "elevator", "arm"):
            idxs = (
                range(len(self._parts_by_group[grp]))
                if group_indices is None
                else group_indices.get(grp, ())
            )
            gkeys = self._part_geom_keys[grp]
            for i in idxs:
                gk = gkeys[i]
                if gk in seen_keys:
                    continue
                seen_keys.add(gk)
                entry = self._geom_cache[gk]
                self._ensure_col_geom(gk)
                if need_dist:
                    if entry.n_faces >= _PROXY_HEAVY_FACE_THRESHOLD:
                        self._ensure_proxy_geom(gk)
                    else:
                        self._ensure_dist_geom(gk)

    def _ensure_part_rot_cache(self, group: GroupName, idx: int) -> tuple[np.ndarray, np.ndarray]:
        rseq = self._group_rot_seq[group]
        if self._part_rot_seq[group][idx] != rseq:
            gtf = self._group_transforms[group]
            gr = gtf[:3, :3]
            ltf = self._part_local_tfs[group][idx]
            if ltf is None:
                rot = gr
                base_t = np.zeros(3, dtype=np.float64)
            else:
                rot = gr @ ltf[:3, :3]
                base_t = gr @ ltf[:3, 3]
            self._cached_rot[group][idx] = rot
            self._cached_base_t[group][idx] = base_t
            self._part_rot_seq[group][idx] = rseq
            return rot, base_t
        return self._cached_rot[group][idx], self._cached_base_t[group][idx]  # type: ignore[return-value]

    def _make_fcl_transform(self, group: GroupName, idx: int) -> fcl.Transform:
        rot, base_t = self._ensure_part_rot_cache(group, idx)
        gt = self._group_transforms[group][:3, 3]
        return fcl.Transform(rot, base_t + gt)

    def _sync_obj_transform(
        self,
        obj: fcl.CollisionObject,
        group: GroupName,
        idx: int,
        rot_seq_list: list[int],
        tf_seq_list: list[int],
    ) -> None:
        rseq = self._group_rot_seq[group]
        tseq = self._group_tf_seq[group]
        rot, base_t = self._ensure_part_rot_cache(group, idx)
        if rot_seq_list[idx] != rseq:
            obj.setRotation(rot)
            rot_seq_list[idx] = rseq
        obj.setTranslation(base_t + self._group_transforms[group][:3, 3])
        tf_seq_list[idx] = tseq

    def _get_proxy_obj(self, group: GroupName, idx: int) -> tuple[fcl.CollisionObject, _SharedGeomEntry]:
        entry = self._ensure_proxy_geom(self._part_geom_keys[group][idx])
        pobj = self._proxy_objs[group][idx]
        tseq = self._group_tf_seq[group]
        if pobj is None:
            pobj = fcl.CollisionObject(entry.proxy_bvh, self._make_fcl_transform(group, idx))
            self._proxy_objs[group][idx] = pobj
            self._proxy_rot_seq[group][idx] = self._group_rot_seq[group]
            self._proxy_tf_seq[group][idx] = tseq
            return pobj, entry
        if self._proxy_tf_seq[group][idx] != tseq:
            self._sync_obj_transform(
                pobj, group, idx, self._proxy_rot_seq[group], self._proxy_tf_seq[group]
            )
        return pobj, entry

    def _get_col_obj(self, group: GroupName, idx: int) -> fcl.CollisionObject:
        obj = self._col_objs[group][idx]
        tseq = self._group_tf_seq[group]
        if obj is None:
            entry = self._ensure_col_geom(self._part_geom_keys[group][idx])
            obj = fcl.CollisionObject(entry.col_geom, self._make_fcl_transform(group, idx))
            rseq = self._group_rot_seq[group]
            self._col_objs[group][idx] = obj
            self._col_rot_seq[group][idx] = rseq
            self._col_tf_seq[group][idx] = tseq
            if not entry.is_convex:
                self._dist_objs[group][idx] = obj
                self._dist_rot_seq[group][idx] = rseq
                self._dist_tf_seq[group][idx] = tseq
            return obj
        if self._col_tf_seq[group][idx] != tseq:
            self._sync_obj_transform(
                obj, group, idx, self._col_rot_seq[group], self._col_tf_seq[group]
            )
            if self._dist_objs[group][idx] is obj:
                self._dist_rot_seq[group][idx] = self._col_rot_seq[group][idx]
                self._dist_tf_seq[group][idx] = tseq
        return obj

    def _get_dist_obj(self, group: GroupName, idx: int) -> fcl.CollisionObject:
        dobj = self._dist_objs[group][idx]
        tseq = self._group_tf_seq[group]
        if dobj is None:
            entry = self._ensure_dist_geom(self._part_geom_keys[group][idx])
            if not entry.is_convex:
                cobj = self._get_col_obj(group, idx)
                self._dist_objs[group][idx] = cobj
                self._dist_rot_seq[group][idx] = self._col_rot_seq[group][idx]
                self._dist_tf_seq[group][idx] = tseq
                return cobj
            dobj = fcl.CollisionObject(entry.dist_geom, self._make_fcl_transform(group, idx))
            self._dist_objs[group][idx] = dobj
            self._dist_rot_seq[group][idx] = self._group_rot_seq[group]
            self._dist_tf_seq[group][idx] = tseq
            return dobj
        if self._dist_tf_seq[group][idx] != tseq:
            self._sync_obj_transform(
                dobj, group, idx, self._dist_rot_seq[group], self._dist_tf_seq[group]
            )
            if self._col_objs[group][idx] is dobj:
                self._col_rot_seq[group][idx] = self._dist_rot_seq[group][idx]
                self._col_tf_seq[group][idx] = tseq
        return dobj

    def _set_group_transform(self, group: GroupName, transform: np.ndarray) -> None:
        cur = self._group_transforms[group]
        cur[:, :] = transform
        self._group_rot_seq[group] += 1
        self._group_tf_seq[group] += 1

    def _update_group_translation(self, group: GroupName, translation: np.ndarray) -> None:
        """Fast path when only a group's world translation changes (e.g. prismatic slider step)."""
        self._group_transforms[group][:3, 3] = translation
        self._group_tf_seq[group] += 1

    def _group_aabbs(self, group: GroupName) -> tuple[np.ndarray, np.ndarray]:
        if group == "static":
            return self._world_mins["static"], self._world_maxs["static"]
        return _transform_corners_batch(self._local_corners[group], self._group_transforms[group])

    def _obb_lower_bounds_d2(
        self,
        group_a: GroupName,
        ii: np.ndarray,
        group_b: GroupName,
        jj: np.ndarray,
    ) -> np.ndarray:
        """Exact vectorized dual-frame OBB squared Euclidean distance lower bound for `(ii, jj)` pairs."""
        gtf_a = self._group_transforms[group_a]
        gtf_b = self._group_transforms[group_b]
        ra, ta = gtf_a[:3, :3], gtf_a[:3, 3]
        rb, tb = gtf_b[:3, :3], gtf_b[:3, 3]

        ca = (self._obb_c_cad[group_a][ii] @ ra.T) + ta
        cb = (self._obb_c_cad[group_b][jj] @ rb.T) + tb
        ua = self._obb_axes_cad[group_a][ii] @ ra.T
        ub = self._obb_axes_cad[group_b][jj] @ rb.T
        ha = self._obb_h[group_a][ii]
        hb = self._obb_h[group_b][jj]

        d = cb - ca
        abs_c = np.abs(np.einsum("kij,klj->kil", ua, ub))

        da = np.abs(np.einsum("kij,kj->ki", ua, d))
        rb_in_a = np.einsum("kil,kl->ki", abs_c, hb)
        gap_a = np.maximum(0.0, da - ha - rb_in_a - 1e-9)
        d2_a = np.einsum("ki,ki->k", gap_a, gap_a)

        db = np.abs(np.einsum("klj,kj->kl", ub, d))
        ra_in_b = np.einsum("kil,ki->kl", abs_c, ha)
        gap_b = np.maximum(0.0, db - hb - ra_in_b - 1e-9)
        d2_b = np.einsum("kl,kl->k", gap_b, gap_b)

        return np.maximum(d2_a, d2_b)

    def _proxy_center_world(self, group: GroupName, idx: int, entry: _SharedGeomEntry) -> np.ndarray:
        assert entry.proxy_center is not None
        rot, base_t = self._ensure_part_rot_cache(group, idx)
        return (rot @ entry.proxy_center) + base_t + self._group_transforms[group][:3, 3]

    def _world_point_in_proxy(
        self, pt_world: np.ndarray, group: GroupName, idx: int, entry: _SharedGeomEntry
    ) -> bool:
        gtf = self._group_transforms[group]
        # Group transforms from TwoDofKinematics are always pure rigid SE(3).
        p_cad = gtf[:3, :3].T @ (pt_world - gtf[:3, 3])
        inv_ltf = self._part_inv_local_tfs[group][idx]
        p_loc = (inv_ltf[:3, :3] @ p_cad + inv_ltf[:3, 3]) if inv_ltf is not None else p_cad
        b0 = entry.local_min
        b1 = entry.local_max
        assert b0 is not None and b1 is not None
        px, py, pz = float(p_loc[0]), float(p_loc[1]), float(p_loc[2])
        if (
            px < float(b0[0]) - 2e-5
            or px > float(b1[0]) + 2e-5
            or py < float(b0[1]) - 2e-5
            or py > float(b1[1]) + 2e-5
            or pz < float(b0[2]) - 2e-5
            or pz > float(b1[2]) + 2e-5
        ):
            return False
        if entry.proxy_h is not None:
            return bool(((_DOP26_DIRS @ p_loc) <= (entry.proxy_h + 1e-6)).all())
        return True

    def _proxies_enclosed(
        self,
        group_a: GroupName,
        ia: int,
        entry_a: _SharedGeomEntry,
        group_b: GroupName,
        jb: int,
        entry_b: _SharedGeomEntry,
    ) -> bool:
        cb_w = self._proxy_center_world(group_b, jb, entry_b)
        if self._world_point_in_proxy(cb_w, group_a, ia, entry_a):
            return True
        ca_w = self._proxy_center_world(group_a, ia, entry_a)
        return self._world_point_in_proxy(ca_w, group_b, jb, entry_b)

    def _collide_pair_exact(
        self, group_a: GroupName, ia: int, group_b: GroupName, jb: int
    ) -> bool:
        """Exact FCL collision check (FCL BVH/Convex root pruning is already O(1) in C++)."""
        return (
            fcl.collide(
                self._get_col_obj(group_a, ia),
                self._get_col_obj(group_b, jb),
                self._creq,
                fcl.CollisionResult(),
            )
            > 0
        )

    def _distance_pair_with_ub(
        self,
        group_a: GroupName,
        ia: int,
        group_b: GroupName,
        jb: int,
        best_dist: float,
    ) -> float | None:
        """Exact Euclidean distance if `< best_dist`, else `None` (pruned by 26-DOP lower bound)."""
        if (
            self._part_n_faces[group_a][ia] >= _PROXY_HEAVY_FACE_THRESHOLD
            or self._part_n_faces[group_b][jb] >= _PROXY_HEAVY_FACE_THRESHOLD
        ):
            pobj_a, ea = self._get_proxy_obj(group_a, ia)
            pobj_b, eb = self._get_proxy_obj(group_b, jb)
            if not self._proxies_enclosed(group_a, ia, ea, group_b, jb, eb):
                dp = fcl.distance(pobj_a, pobj_b, self._dreq, fcl.DistanceResult())
                if max(0.0, float(dp) - 1e-7) >= best_dist:
                    return None
        dres = fcl.DistanceResult()
        fcl.distance(
            self._get_dist_obj(group_a, ia),
            self._get_dist_obj(group_b, jb),
            self._dreq,
            dres,
        )
        dv = max(0.0, float(dres.min_distance))
        return dv if dv < best_dist else None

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
        hint_box: list[tuple[int, int] | None] | None = None,
    ) -> tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]:
        """Exact vectorized AABB -> Dual-Frame OBB -> 26-DOP Proxy -> FCL branch-and-bound check."""
        na = len(a_mins)
        nb_sub = len(b_mins)
        if na == 0 or nb_sub == 0 or self._all_ignored.get((group_a, group_b), False):
            return False, None, [], None

        mask = self._allowed_masks.get((group_a, group_b))
        if mask is not None and b_indices is not None:
            mask = mask[:, b_indices]
        dist_mask_full = self._dist_allowed_masks.get((group_a, group_b))
        dist_mask = (
            dist_mask_full[:, b_indices]
            if (dist_mask_full is not None and b_indices is not None)
            else dist_mask_full
        )
        dist_all_ign = self._dist_all_ignored.get((group_a, group_b), False)

        names_a = self._part_names[group_a]
        names_b = self._part_names[group_b]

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

            jj = b_indices[jj_local] if b_indices is not None else jj_local
            obb_d2 = self._obb_lower_bounds_d2(group_a, ii, group_b, jj)
            keep = np.flatnonzero(obb_d2 == 0.0)
            if len(keep) == 0:
                return False, None, [], None

            cols: list[tuple[str, str]] = []
            for k in keep.tolist():
                i = int(ii[k])
                j = int(jj[k])
                if self._collide_pair_exact(group_a, i, group_b, j):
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

        # 1) Exact collision check on overlapping AABB pairs (with Dual-Frame OBB + 26-DOP pruning)
        ii, jj_local = np.nonzero(d2_col == 0.0)
        if len(ii) > 0:
            jj = b_indices[jj_local] if b_indices is not None else jj_local
            obb_d2 = self._obb_lower_bounds_d2(group_a, ii, group_b, jj)
            keep = np.flatnonzero(obb_d2 == 0.0)
            if len(keep) > 0:
                cols = []
                for k in keep.tolist():
                    i = int(ii[k])
                    j = int(jj[k])
                    if self._collide_pair_exact(group_a, i, group_b, j):
                        cols.append((names_a[i], names_b[j]))
                if cols:
                    cols.sort()
                    return True, 0.0, cols, cols[0]

        # 2) Exact branch-and-bound distance over pairs tighter than upper_bound_m
        best_dist = upper_bound_m
        best_d2 = best_dist * best_dist
        best_pair: tuple[str, str] | None = None
        best_ij: tuple[int, int] | None = None
        tested_hint: tuple[int, int] | None = None

        # Spatial-coherence warm start: evaluate previous cell's closest pair FIRST to drop `best_dist`
        # from +inf down to a tight exact upper bound in 1 FCL call before scanning all candidates!
        if hint_box is not None and hint_box[0] is not None and not stop_on_below_ub:
            hi, hj = hint_box[0]
            if 0 <= hi < na and 0 <= hj < len(names_b):
                if dist_mask_full is None or bool(dist_mask_full[hi, hj]):
                    dv_h = self._distance_pair_with_ub(group_a, hi, group_b, hj, best_dist)
                    tested_hint = (hi, hj)
                    if dv_h is not None:
                        best_dist = dv_h
                        best_d2 = dv_h * dv_h
                        best_pair = (names_a[hi], names_b[hj])
                        best_ij = (hi, hj)

        d2_dist = np.where(dist_mask, d2, np.inf) if dist_mask is not None else d2
        ci, cj_local = np.nonzero(d2_dist < best_d2)
        if len(ci) == 0:
            if hint_box is not None and best_ij is not None:
                hint_box[0] = best_ij
            if best_pair is None:
                return False, None, [], None
            return False, best_dist, [], best_pair

        cj = b_indices[cj_local] if b_indices is not None else cj_local
        c_d2 = np.maximum(
            d2_dist[ci, cj_local],
            self._obb_lower_bounds_d2(group_a, ci, group_b, cj),
        )
        keep_d = np.flatnonzero(c_d2 < best_d2)
        if len(keep_d) == 0:
            if hint_box is not None and best_ij is not None:
                hint_box[0] = best_ij
            if best_pair is None:
                return False, None, [], None
            return False, best_dist, [], best_pair

        ci = ci[keep_d]
        cj = cj[keep_d]
        c_d2 = c_d2[keep_d]
        order = np.argsort(c_d2)

        for idx in order.tolist():
            if float(c_d2[idx]) >= best_d2:
                break
            i = int(ci[idx])
            j = int(cj[idx])
            if tested_hint is not None and i == tested_hint[0] and j == tested_hint[1]:
                continue
            dv = self._distance_pair_with_ub(group_a, i, group_b, j, best_dist)
            if dv is not None:
                best_dist = dv
                best_d2 = dv * dv
                best_pair = (names_a[i], names_b[j])
                best_ij = (i, j)
                if stop_on_below_ub and dv < upper_bound_m:
                    return False, best_dist, [], best_pair

        if hint_box is not None and best_ij is not None:
            hint_box[0] = best_ij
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
        report: Callable[[int, int], None] | None = None,
    ) -> list[tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]]:
        out: list[tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]] = []
        if parallelize and n_workers > 1 and n_items >= 48 and os.name == "posix":
            global _FORK_ROW_FN
            _FORK_ROW_FN = eval_fn
            ctx = multiprocessing.get_context("fork")
            try:
                with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                    for res in pool.map(
                        _fork_eval_row_worker,
                        range(n_items),
                        chunksize=max(1, n_items // (n_workers * 4)),
                    ):
                        out.append(res)
                        if report is not None:
                            report(len(out), n_items)
                return out
            finally:
                _FORK_ROW_FN = None
        for i in range(n_items):
            out.append(eval_fn(i))
            if report is not None:
                report(i + 1, n_items)
        return out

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
        for k in range(n):
            set_pose_fn(k)
            next_alive = []
            for i, j in alive:
                if self._distance_pair_with_ub(group_a, i, group_b, j, margin_m) is not None:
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
                    if self._distance_pair_with_ub(group_a, i, group_b, j, margin_m) is not None:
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
        stage_callback: Callable[[str, int, int], None] | None = None,
        live_grid: np.ndarray | None = None,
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

        Progress hooks (all optional, safe to call from another thread's perspective):
        - `progress_callback(done_poses, total_poses)` while the 2D grid is evaluated.
        - `stage_callback(phase, done, total)` during the 1D precompute phases that run
          before any pose is reported (`phase` in `"link2_link1"`, `"link2_static"`,
          `"link1_static"`).
        - `live_grid`: an `(nx, nt)` int8 array filled in as rows/columns finish
          (-1 = pending, 0 = safe, 1 = collision, 2 = within margin) for live previews.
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

        def _phase_reporter(phase: str) -> Callable[[int, int], None] | None:
            if stage_callback is None:
                return None
            return lambda done_i, total_i: stage_callback(phase, done_i, total_i)

        use_angle_major = is_serial and self.check_arm_vs_static and is_j1_prismatic
        par_dim = nt if (use_angle_major and len(self._local_corners["arm"]) > 0 and len(self._world_mins["static"]) > 0) else nx
        if workers is None:
            cpu_cnt = os.cpu_count() or 1
            n_workers = (
                min(cpu_cnt, 12, par_dim)
                if (os.name == "posix" and total >= 400 and par_dim >= 4)
                else 1
            )
        else:
            n_workers = max(1, min(workers, par_dim))
        n_workers_1d = min(os.cpu_count() or 1, 12) if (workers is None and os.name == "posix") else (workers or 1)

        t1s_arr = self.kinematics.link1_transforms_batch(xs)
        t2s_arr = self.kinematics.link2_local_transforms_batch(thetas)
        t1s = [t1s_arr[i] for i in range(nx)]
        t2s = [t2s_arr[i] for i in range(nt)]
        shifts = np.ascontiguousarray(t1s_arr[:, :3, 3])

        arm_corners_local = self._local_corners["arm"]
        elev_corners_local = self._local_corners["elevator"]
        stat_mins = self._world_mins["static"]
        stat_maxs = self._world_maxs["static"]
        elev_mins_0 = self._world_mins["elevator"]
        elev_maxs_0 = self._world_maxs["elevator"]

        # Precompute arm AABBs at joint1=0 for all nt joint2 angles in one vectorized batch
        has_arm = len(arm_corners_local) > 0
        if has_arm and nt > 0:
            arm_b0_grid, arm_b1_grid = _transform_corners_grid(arm_corners_local, t2s_arr)
            arm_b0_0 = [arm_b0_grid[it] for it in range(nt)]
            arm_b1_0 = [arm_b1_grid[it] for it in range(nt)]
            arm_u0_0 = arm_b0_grid.min(axis=1)
            arm_u1_0 = arm_b1_grid.max(axis=1)
        else:
            empty_part_box = np.empty((0, 3), dtype=np.float64)
            arm_b0_0 = [empty_part_box for _ in range(nt)]
            arm_b1_0 = [empty_part_box for _ in range(nt)]
            arm_u0_0 = np.zeros((nt, 3), dtype=np.float64)
            arm_u1_0 = np.zeros((nt, 3), dtype=np.float64)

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
                    stage_callback=stage_callback,
                    live_grid=live_grid,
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

                ae_hint: list[tuple[int, int] | None] = [None]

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
                        hint_box=ae_hint,
                    )

                arm_elev_cache = self._run_1d_eval(
                    _eval_ae, nt, n_workers_1d, parallelize=(need_dist and nt >= 48),
                    report=_phase_reporter("link2_link1"),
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
                            stage_callback=stage_callback,
                            live_grid=live_grid,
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

                as1d_hint: list[tuple[int, int] | None] = [None]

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
                        hint_box=as1d_hint,
                    )

                arm_static_1d_cache = self._run_1d_eval(
                    _eval_as_1d, nt, n_workers_1d, parallelize=(need_dist and nt >= 48),
                    report=_phase_reporter("link2_static"),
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

            es_hint: list[tuple[int, int] | None] = [None]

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
                    hint_box=es_hint,
                )

            elev_static_cache = self._run_1d_eval(
                _eval_es, nx, n_workers_1d, parallelize=(need_dist and nx >= 48),
                report=_phase_reporter("link1_static"),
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

        if live_grid is not None:
            live_grid.fill(-1)  # also resets the preview when an internal re-run starts over

        def _live_values(v_col: np.ndarray, v_clr: np.ndarray | None) -> np.ndarray:
            vals = v_col.astype(np.int8)
            if v_clr is not None and clearance_margin_m > 0.0:
                with np.errstate(invalid="ignore"):
                    vals[(~v_col) & (v_clr < clearance_margin_m)] = 2
            return vals

        es_has_any_pairs = any(bool(r[2]) for r in elev_static_cache)
        sh_min = shifts.min(axis=0) if nx > 0 else np.zeros(3, dtype=np.float64)
        sh_max = shifts.max(axis=0) if nx > 0 else np.zeros(3, dtype=np.float64)
        mask_as = self._allowed_masks.get(("arm", "static"))
        dist_mask_as = self._dist_allowed_masks.get(("arm", "static"))
        dist_all_ign_as = self._dist_all_ignored.get(("arm", "static"), False)
        names_arm = self._part_names["arm"]
        names_stat = self._part_names["static"]
        arm_obb_c = self._obb_c_cad["arm"]
        stat_obb_c = self._obb_c_cad["static"]
        arm_obb_axes = self._obb_axes_cad["arm"]
        stat_obb_axes = self._obb_axes_cad["static"]
        arm_obb_h = self._obb_h["arm"]
        stat_obb_h = self._obb_h["static"]

        def _column_swept_d2_tight(
            b0_it: np.ndarray,
            b1_it: np.ndarray,
            r_t2: np.ndarray,
            t2_trans: np.ndarray,
            cand_i: np.ndarray,
            cand_j: np.ndarray,
        ) -> np.ndarray:
            """Compute exact `(nx, M)` max(world-AABB, dual-frame OBB) squared lower bound across all `nx` heights."""
            a0_m = b0_it[cand_i][None, :, :] + shifts[:, None, :]
            a1_m = b1_it[cand_i][None, :, :] + shifts[:, None, :]
            b0_m = stat_mins[cand_j][None, :, :]
            b1_m = stat_maxs[cand_j][None, :, :]
            dx_w = np.maximum(0.0, np.maximum(a0_m - b1_m, b0_m - a1_m))
            d2_w = np.einsum("xmk,xmk->xm", dx_w, dx_w)

            ca_0 = (arm_obb_c[cand_i] @ r_t2.T) + t2_trans
            cb = stat_obb_c[cand_j]
            ua = arm_obb_axes[cand_i] @ r_t2.T
            ub_axes = stat_obb_axes[cand_j]
            ha = arm_obb_h[cand_i]
            hb = stat_obb_h[cand_j]

            abs_c = np.abs(np.einsum("mij,mlj->mil", ua, ub_axes))
            thresh_a = ha + np.einsum("mil,ml->mi", abs_c, hb) + 1e-9
            thresh_b = hb + np.einsum("mil,mi->ml", abs_c, ha) + 1e-9

            d0 = cb - ca_0
            d0_a = np.einsum("mij,mj->mi", ua, d0)
            sh_a = np.einsum("mij,xj->xmi", ua, shifts)
            gap_a = np.maximum(0.0, np.abs(d0_a[None, :, :] - sh_a) - thresh_a[None, :, :])
            d2_a = np.einsum("xmi,xmi->xm", gap_a, gap_a)

            d0_b = np.einsum("mlj,mj->ml", ub_axes, d0)
            sh_b = np.einsum("mlj,xj->xml", ub_axes, shifts)
            gap_b = np.maximum(0.0, np.abs(d0_b[None, :, :] - sh_b) - thresh_b[None, :, :])
            d2_b = np.einsum("xml,xml->xm", gap_b, gap_b)

            return np.maximum(d2_w, np.maximum(d2_a, d2_b))

        def _eval_col_prismatic(it: int) -> tuple[
            int,
            np.ndarray,
            np.ndarray | None,
            list[tuple[int, list[tuple[str, str]]]],
            list[tuple[str, str] | None] | None,
        ]:
            """Angle-major column evaluator for `serial` + `prismatic` joint1.

            Sweeps all `nx` elevator heights for fixed angle `it` using a single `(nx, M)` constant-rotation
            AABB + Dual-Frame OBB lower-bound tensor and translation-only FCL updates.
            """
            ae_col, ae_dist, ae_pairs, ae_closest = arm_elev_cache[it]
            ae_already_margin = margin_only and (ae_dist is not None and ae_dist < clearance_margin_m)
            t2 = t2s[it]
            r_t2 = t2[:3, :3]
            t2_trans = t2[:3, 3]
            b0_it = arm_b0_0[it]
            b1_it = arm_b1_0[it]

            col_col = np.zeros(nx, dtype=bool)
            col_clr = np.full(nx, np.nan, dtype=np.float64) if need_dist else None
            col_sparse_pairs: list[tuple[int, list[tuple[str, str]]]] = []
            col_closest: list[tuple[str, str] | None] | None = (
                [None] * nx if need_dist else None
            )

            if not compute_clearance:
                pad = clearance_margin_m if (margin_only and not dist_all_ign_as) else 0.0
                sw0 = (b0_it + sh_min) - pad
                sw1 = (b1_it + sh_max) + pad
                sw_ov = (
                    (sw0[:, 0:1] <= stat_maxs[:, 0])
                    & (stat_mins[:, 0] <= sw1[:, 0:1])
                    & (sw0[:, 1:2] <= stat_maxs[:, 1])
                    & (stat_mins[:, 1] <= sw1[:, 1:2])
                    & (sw0[:, 2:3] <= stat_maxs[:, 2])
                    & (stat_mins[:, 2] <= sw1[:, 2:3])
                )
                if mask_as is not None:
                    sw_ov &= mask_as
                cand_i, cand_j = np.nonzero(sw_ov)
                n_cand = len(cand_i)

                if n_cand == 0:
                    if ae_pairs or es_has_any_pairs or need_dist:
                        for ix in range(nx):
                            _, es_dist, es_pairs, es_closest = elev_static_cache[ix]
                            if ae_pairs or es_pairs:
                                pose_pairs = list(ae_pairs) + list(es_pairs)
                                col_col[ix] = True
                                col_sparse_pairs.append((ix, pose_pairs))
                                if col_clr is not None:
                                    col_clr[ix] = 0.0
                                if col_closest is not None:
                                    col_closest[ix] = pose_pairs[0]
                            elif col_clr is not None and col_closest is not None:
                                best_d = ae_dist
                                best_p = ae_closest
                                if es_dist is not None and (best_d is None or es_dist < best_d):
                                    best_d = es_dist
                                    best_p = es_closest
                                if best_d is not None:
                                    col_clr[ix] = best_d
                                    col_closest[ix] = best_p
                    return it, col_col, col_clr, col_sparse_pairs, col_closest

                d2_tight = _column_swept_d2_tight(b0_it, b1_it, r_t2, t2_trans, cand_i, cand_j)
                col_cand_mask = d2_tight == 0.0
                any_col_row = col_cand_mask.any(axis=1)

                do_margin_dist = margin_only and not dist_all_ign_as and not ae_col and not ae_already_margin
                if do_margin_dist:
                    if dist_mask_as is not None:
                        d_allow = dist_mask_as[cand_i, cand_j]
                        d2_dist_m = np.where(d_allow[None, :], d2_tight, np.inf)
                    else:
                        d2_dist_m = d2_tight
                    any_dist_row = (d2_dist_m < (base_ub * base_ub)).any(axis=1)
                else:
                    d2_dist_m = d2_tight
                    any_dist_row = np.zeros(nx, dtype=bool)

                if not bool(any_col_row.any()) and not bool(any_dist_row.any()):
                    if ae_pairs or es_has_any_pairs or need_dist:
                        for ix in range(nx):
                            _, es_dist, es_pairs, es_closest = elev_static_cache[ix]
                            if ae_pairs or es_pairs:
                                pose_pairs = list(ae_pairs) + list(es_pairs)
                                col_col[ix] = True
                                col_sparse_pairs.append((ix, pose_pairs))
                                if col_clr is not None:
                                    col_clr[ix] = 0.0
                                if col_closest is not None:
                                    col_closest[ix] = pose_pairs[0]
                            elif col_clr is not None and col_closest is not None:
                                best_d = ae_dist
                                best_p = ae_closest
                                if es_dist is not None and (best_d is None or es_dist < best_d):
                                    best_d = es_dist
                                    best_p = es_closest
                                if best_d is not None:
                                    col_clr[ix] = best_d
                                    col_closest[ix] = best_p
                    return it, col_col, col_clr, col_sparse_pairs, col_closest

                self._set_group_transform("arm", t2)
                cand_i_list = cand_i.tolist()
                cand_j_list = cand_j.tolist()
                last_margin_m = -1

                for ix in range(nx):
                    es_col, es_dist, es_pairs, es_closest = elev_static_cache[ix]
                    as_pairs: list[tuple[str, str]] = []
                    as_dist: float | None = None
                    as_closest: tuple[str, str] | None = None
                    arm_translated = False

                    if any_col_row[ix]:
                        self._update_group_translation("arm", t2_trans + shifts[ix])
                        arm_translated = True
                        for m in np.flatnonzero(col_cand_mask[ix]).tolist():
                            ia = cand_i_list[m]
                            jb = cand_j_list[m]
                            if self._collide_pair_exact("arm", ia, "static", jb):
                                as_pairs.append((names_arm[ia], names_stat[jb]))
                        if len(as_pairs) > 1:
                            as_pairs.sort()

                    if as_pairs or ae_pairs or es_pairs:
                        pose_pairs = as_pairs + list(ae_pairs) + list(es_pairs)
                        col_col[ix] = True
                        col_sparse_pairs.append((ix, pose_pairs))
                        if col_clr is not None:
                            col_clr[ix] = 0.0
                        if col_closest is not None:
                            col_closest[ix] = pose_pairs[0]
                        continue

                    if do_margin_dist and any_dist_row[ix] and not es_col:
                        es_already_margin = es_dist is not None and es_dist < clearance_margin_m
                        if not es_already_margin:
                            ub = base_ub
                            if ae_dist is not None and ae_dist < ub:
                                ub = ae_dist
                            if es_dist is not None and es_dist < ub:
                                ub = es_dist
                            ub2 = ub * ub
                            row_d2 = d2_dist_m[ix]
                            if not arm_translated:
                                self._update_group_translation("arm", t2_trans + shifts[ix])

                            # Spatial-coherence 1-call short-circuit on previous row's margin-violating pair
                            found_margin = False
                            tested_m = -1
                            if last_margin_m >= 0 and float(row_d2[last_margin_m]) < ub2:
                                tested_m = last_margin_m
                                ia = cand_i_list[tested_m]
                                jb = cand_j_list[tested_m]
                                dv = self._distance_pair_with_ub("arm", ia, "static", jb, ub)
                                if dv is not None:
                                    as_dist = dv
                                    as_closest = (names_arm[ia], names_stat[jb])
                                    found_margin = True

                            if not found_margin:
                                ms = np.flatnonzero(row_d2 < ub2)
                                if len(ms) > 0:
                                    order = ms[np.argsort(row_d2[ms])]
                                    for m in order.tolist():
                                        if m == tested_m:
                                            continue
                                        ia = cand_i_list[m]
                                        jb = cand_j_list[m]
                                        dv = self._distance_pair_with_ub("arm", ia, "static", jb, ub)
                                        if dv is not None:
                                            as_dist = dv
                                            as_closest = (names_arm[ia], names_stat[jb])
                                            last_margin_m = m
                                            break

                    if col_clr is not None:
                        best_d = as_dist
                        best_p = as_closest
                        if ae_dist is not None and (best_d is None or ae_dist < best_d):
                            best_d = ae_dist
                            best_p = ae_closest
                        if es_dist is not None and (best_d is None or es_dist < best_d):
                            best_d = es_dist
                            best_p = es_closest
                        if best_d is not None:
                            col_clr[ix] = best_d
                            if col_closest is not None:
                                col_closest[ix] = best_p

                return it, col_col, col_clr, col_sparse_pairs, col_closest

            # Exact clearance mode (`compute_clearance=True`):
            # Warm-start with previous height's closest pair BEFORE union-AABB filtering so `ub` is tight!
            u0_col = arm_u0_0[it] + shifts
            u1_col = arm_u1_0[it] + shifts
            self._set_group_transform("arm", t2)
            col_hint: list[tuple[int, int] | None] = [None]
            na_arm = len(names_arm)
            nb_stat = len(names_stat)
            for ix in range(nx):
                es_col, es_dist, es_pairs, es_closest = elev_static_cache[ix]
                need_clr = not (ae_col or es_col)
                ub = base_ub
                if need_clr:
                    if ae_dist is not None and ae_dist < ub:
                        ub = ae_dist
                    if es_dist is not None and es_dist < ub:
                        ub = es_dist

                sh = shifts[ix]
                self._update_group_translation("arm", t2_trans + sh)

                seed_dist: float | None = None
                seed_pair: tuple[str, str] | None = None
                if need_clr and not dist_all_ign_as and col_hint[0] is not None:
                    hi, hj = col_hint[0]
                    if 0 <= hi < na_arm and 0 <= hj < nb_stat:
                        if dist_mask_as is None or bool(dist_mask_as[hi, hj]):
                            dv_seed = self._distance_pair_with_ub("arm", hi, "static", hj, ub)
                            if dv_seed is not None:
                                seed_dist = dv_seed
                                seed_pair = (names_arm[hi], names_stat[hj])
                                ub = dv_seed

                u_dx = np.maximum(
                    0.0,
                    np.maximum(u0_col[ix] - stat_maxs, stat_mins - u1_col[ix]),
                )
                u_d2 = np.einsum("ij,ij->i", u_dx, u_dx)
                if need_clr and np.isfinite(ub):
                    # Include `<= 0.0` so overlapping static parts are ALWAYS checked for collision even if `ub == 0`!
                    cand_j = np.flatnonzero((u_d2 < (ub * ub)) | (u_d2 == 0.0))
                elif not need_clr:
                    cand_j = np.flatnonzero(u_d2 == 0.0)
                else:
                    cand_j = None

                if cand_j is not None and len(cand_j) == 0:
                    as_col, as_dist, as_pairs, as_closest = False, seed_dist, [], seed_pair
                else:
                    s_b0 = stat_mins if cand_j is None else stat_mins[cand_j]
                    s_b1 = stat_maxs if cand_j is None else stat_maxs[cand_j]
                    as_col, as_dist, as_pairs, as_closest = self._check_part_pair_arrays(
                        "arm",
                        "static",
                        b0_it + sh,
                        b1_it + sh,
                        s_b0,
                        s_b1,
                        compute_clearance=need_clr,
                        upper_bound_m=ub,
                        b_indices=cand_j,
                        hint_box=col_hint,
                    )
                    if not as_col and as_dist is None and seed_dist is not None:
                        as_dist = seed_dist
                        as_closest = seed_pair

                if as_pairs or ae_pairs or es_pairs:
                    pose_pairs = list(as_pairs) + list(ae_pairs) + list(es_pairs)
                    col_col[ix] = True
                    col_sparse_pairs.append((ix, pose_pairs))
                    if col_clr is not None:
                        col_clr[ix] = 0.0
                    if col_closest is not None:
                        col_closest[ix] = pose_pairs[0]
                elif col_clr is not None:
                    best_d = as_dist
                    best_p = as_closest
                    if ae_dist is not None and (best_d is None or ae_dist < best_d):
                        best_d = ae_dist
                        best_p = ae_closest
                    if es_dist is not None and (best_d is None or es_dist < best_d):
                        best_d = es_dist
                        best_p = es_closest
                    if best_d is not None:
                        col_clr[ix] = best_d
                        if col_closest is not None:
                            col_closest[ix] = best_p

            return it, col_col, col_clr, col_sparse_pairs, col_closest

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
            row_hint: list[tuple[int, int] | None] = [None]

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
                                        hint_box=row_hint,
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
                                hint_box=row_hint,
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
                            hint_box=row_hint,
                        )
                    else:
                        ae_col, ae_dist, ae_pairs, ae_closest = False, None, [], None

                if as_pairs or ae_pairs or es_pairs:
                    pose_pairs = list(as_pairs) + list(ae_pairs) + list(es_pairs)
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

        def _record_col(
            it: int,
            c_col: np.ndarray,
            c_clr: np.ndarray | None,
            c_sparse_pairs: list[tuple[int, list[tuple[str, str]]]],
            c_closest: list[tuple[str, str] | None] | None,
        ) -> None:
            nonlocal done
            collision_grid[:, it] = c_col
            if clearance_grid is not None and c_clr is not None:
                clearance_grid[:, it] = c_clr
            for ix, plist in c_sparse_pairs:
                pairs_grid[ix][it] = plist
                for pair in set(plist):
                    pair_counts[pair] += 1
            if closest_grid is not None and c_closest is not None:
                for ix in range(nx):
                    val = c_closest[ix]
                    if val is not None:
                        closest_grid[ix][it] = val
            if live_grid is not None:
                live_grid[:, it] = _live_values(c_col, c_clr)
            done += nx
            if progress_callback is not None:
                progress_callback(done, total)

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
            if live_grid is not None:
                live_grid[ix] = _live_values(r_col, r_clr)
            done += nt
            if progress_callback is not None:
                progress_callback(done, total)

        if is_serial and has_serial_as and is_j1_prismatic:
            if n_workers > 1 and os.name == "posix":
                global _FORK_ROW_FN
                _FORK_ROW_FN = _eval_col_prismatic
                ctx = multiprocessing.get_context("fork")
                try:
                    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                        for it, c_col, c_clr, c_sparse, c_closest in pool.map(
                            _fork_eval_row_worker, range(nt), chunksize=max(1, nt // (n_workers * 4))
                        ):
                            _record_col(it, c_col, c_clr, c_sparse, c_closest)
                finally:
                    _FORK_ROW_FN = None
            else:
                for it in range(nt):
                    _record_col(*_eval_col_prismatic(it))
        elif n_workers > 1 and os.name == "posix":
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
                    stage_callback=stage_callback,
                    live_grid=live_grid,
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
