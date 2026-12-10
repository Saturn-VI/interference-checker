"""3D mesh collision detection and (x, theta) configuration-space sweep engine."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Callable, Literal
import multiprocessing
import os
import time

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


_FORK_ROW_FN: Callable[[int], tuple] | None = None


def _fork_eval_row_worker(ix: int) -> tuple:
    assert _FORK_ROW_FN is not None
    return _FORK_ROW_FN(ix)


class _BVHCollisionManager(trimesh.collision.CollisionManager):
    """CollisionManager that always builds `fcl.BVHModel` geometries.

    Works around a `python-fcl` `fcl.Convex` GJK distance bug on off-origin convex
    meshes where `min_distance_other(A, B) != min_distance_other(B, A)`.
    """

    def _get_fcl_obj(self, mesh: trimesh.Trimesh):
        return trimesh.collision.mesh_to_BVH(mesh)


class CollisionEngine:
    """Fast FCL-backed 3D mesh collision & clearance engine for elevator + arm."""

    def __init__(
        self,
        model: RobotModel,
        *,
        check_arm_vs_static: bool = True,
        check_arm_vs_elevator: bool = True,
        check_elevator_vs_static: bool = False,
        ignore_parts: list[str] | None = None,
        ignore_pairs: list[tuple[str, str]] | None = None,
    ) -> None:
        self.model = model
        self.kinematics = model.kinematics
        self.check_arm_vs_static = check_arm_vs_static
        self.check_arm_vs_elevator = check_arm_vs_elevator
        self.check_elevator_vs_static = check_elevator_vs_static
        self.ignore_parts = list(ignore_parts or [])
        self.ignore_pairs = [(a, b) for a, b in (ignore_pairs or [])]

        self._parts_by_group: dict[GroupName, list[PartMesh]] = {
            "static": [],
            "elevator": [],
            "arm": [],
        }
        self._managers: dict[GroupName, trimesh.collision.CollisionManager] = {
            "static": trimesh.collision.CollisionManager(),
            "elevator": trimesh.collision.CollisionManager(),
            "arm": trimesh.collision.CollisionManager(),
        }
        # Exact BVH managers for non-colliding Euclidean distance queries (avoids python-fcl's
        # asymmetric libccd distance bug on fcl.Convex while keeping solid-containment collisions).
        self._dist_managers: dict[GroupName, _BVHCollisionManager] = {
            "static": _BVHCollisionManager(),
            "elevator": _BVHCollisionManager(),
            "arm": _BVHCollisionManager(),
        }
        self._single_managers: dict[str, _BVHCollisionManager] = {}
        self._part_group: dict[str, GroupName] = {}
        self._part_aabbs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._group_transforms: dict[GroupName, np.ndarray] = {
            "static": np.eye(4, dtype=np.float64),
            "elevator": np.eye(4, dtype=np.float64),
            "arm": np.eye(4, dtype=np.float64),
        }
        self._filtered_distance_plans: dict[
            tuple[GroupName, GroupName],
            tuple[
                trimesh.collision.CollisionManager | None,
                list[tuple[str, trimesh.collision.CollisionManager]],
            ],
        ] = {}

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
            )
            self._parts_by_group[part.group].append(wrapped)
            self._managers[part.group].add_object(unique_name, part.mesh)
            self._dist_managers[part.group].add_object(unique_name, part.mesh)
            self._part_group[unique_name] = part.group
            bounds = part.mesh.bounds
            self._part_aabbs[unique_name] = (
                np.asarray(bounds[0], dtype=np.float64),
                np.asarray(bounds[1], dtype=np.float64),
            )

            if self.ignore_pairs or part.group == "static":
                sm = _BVHCollisionManager()
                sm.add_object(unique_name, part.mesh)
                self._single_managers[unique_name] = sm

        # Precompute vectorized static AABB arrays for exact branch-and-bound pruning.
        static_parts = self._parts_by_group["static"]
        if static_parts:
            self._static_mins = np.vstack([self._part_aabbs[p.name][0] for p in static_parts])
            self._static_maxs = np.vstack([self._part_aabbs[p.name][1] for p in static_parts])
        else:
            self._static_mins = np.empty((0, 3), dtype=np.float64)
            self._static_maxs = np.empty((0, 3), dtype=np.float64)

        # Precompute arm mesh vertices in a compact array (or per-part AABB corners) for fast rotated AABBs.
        arm_parts = self._parts_by_group["arm"]
        if arm_parts:
            corners = []
            for p in arm_parts:
                b0, b1 = self._part_aabbs[p.name]
                for cx in (b0[0], b1[0]):
                    for cy in (b0[1], b1[1]):
                        for cz in (b0[2], b1[2]):
                            corners.append((cx, cy, cz))
            self._arm_aabb_corners = np.asarray(corners, dtype=np.float64)
        else:
            self._arm_aabb_corners = np.empty((0, 3), dtype=np.float64)

    @property
    def active_part_counts(self) -> dict[str, int]:
        return {g: len(ps) for g, ps in self._parts_by_group.items()}

    def _get_filtered_distance_plan(
        self, group_a: GroupName, group_b: GroupName
    ) -> tuple[
        trimesh.collision.CollisionManager | None,
        list[tuple[str, trimesh.collision.CollisionManager]],
    ]:
        """Build O(|ignored_parts_in_a|) BVH managers for exact distance excluding ignore_pairs."""
        key = (group_a, group_b)
        cached = self._filtered_distance_plans.get(key)
        if cached is not None:
            return cached

        parts_a = self._parts_by_group[group_a]
        parts_b = self._parts_by_group[group_b]

        ignored_partners: dict[str, set[str]] = {}
        for pa in parts_a:
            bad_b = {
                pb.name
                for pb in parts_b
                if _pair_is_ignored(pa.name, pb.name, self.ignore_pairs)
            }
            if bad_b:
                ignored_partners[pa.name] = bad_b

        clean_a_parts = [pa for pa in parts_a if pa.name not in ignored_partners]
        clean_a_mgr: trimesh.collision.CollisionManager | None = None
        tf_a = self._group_transforms[group_a]
        tf_b = self._group_transforms[group_b]
        if clean_a_parts:
            clean_a_mgr = _BVHCollisionManager()
            for pa in clean_a_parts:
                clean_a_mgr.add_object(pa.name, pa.mesh, transform=tf_a)

        per_a_b_mgrs: list[tuple[str, trimesh.collision.CollisionManager]] = []
        for pa_name, bad_b in ignored_partners.items():
            allowed_b = [pb for pb in parts_b if pb.name not in bad_b]
            if not allowed_b:
                continue
            bm = _BVHCollisionManager()
            for pb in allowed_b:
                bm.add_object(pb.name, pb.mesh, transform=tf_b)
            per_a_b_mgrs.append((pa_name, bm))

        plan = (clean_a_mgr, per_a_b_mgrs)
        self._filtered_distance_plans[key] = plan
        return plan

    def _set_group_transform(self, group: GroupName, transform: np.ndarray) -> None:
        self._group_transforms[group] = transform
        mgr = self._managers[group]
        dmgr = self._dist_managers[group]
        for part in self._parts_by_group[group]:
            mgr.set_transform(part.name, transform)
            dmgr.set_transform(part.name, transform)
            if part.name in self._single_managers:
                self._single_managers[part.name].set_transform(part.name, transform)
        for (ga, gb), (clean_a_mgr, per_a_b_mgrs) in self._filtered_distance_plans.items():
            if ga == group and clean_a_mgr is not None:
                for name in list(clean_a_mgr._objs.keys()):
                    clean_a_mgr.set_transform(name, transform)
            if gb == group:
                for _, bm in per_a_b_mgrs:
                    for name in list(bm._objs.keys()):
                        bm.set_transform(name, transform)

    def _transformed_arm_aabb(self, mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = (self._arm_aabb_corners @ mat[:3, :3].T) + mat[:3, 3]
        return pts.min(axis=0), pts.max(axis=0)

    def _aabb_corners(self, b0: np.ndarray, b1: np.ndarray) -> np.ndarray:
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

    def _check_arm_vs_static_pruned(
        self,
        t_arm: np.ndarray,
        arm_min: np.ndarray,
        arm_max: np.ndarray,
        *,
        compute_clearance: bool,
        upper_bound_m: float,
    ) -> tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]:
        """Exact branch-and-bound AABB-pruned arm-vs-static collision & distance check."""
        static_parts = self._parts_by_group["static"]
        arm_parts = self._parts_by_group["arm"]
        if not static_parts or not arm_parts:
            return False, None, [], None

        # Vectorized exact Euclidean distance from arm AABB to every static part AABB.
        dx = np.maximum(0.0, np.maximum(arm_min - self._static_maxs, self._static_mins - arm_max))
        aabb_dists = np.linalg.norm(dx, axis=1)

        # 1) Collision check: only possible if at least one static AABB overlaps arm AABB.
        overlap_idx = np.flatnonzero(aabb_dists == 0.0)
        transform_set = False
        if len(overlap_idx) > 0:
            self._set_group_transform("arm", t_arm)
            transform_set = True
            is_col, raw_pairs = self._managers["arm"].in_collision_other(
                self._managers["static"], return_names=True
            )
            filtered_pairs: list[tuple[str, str]] = []
            if is_col:
                for a_name, b_name in sorted(raw_pairs):
                    if not _pair_is_ignored(a_name, b_name, self.ignore_pairs):
                        filtered_pairs.append((a_name, b_name))
            if filtered_pairs:
                return True, 0.0, filtered_pairs, filtered_pairs[0]

        if not compute_clearance:
            return False, None, [], None

        # 2) Exact branch-and-bound clearance: skip any static part with AABB dist >= upper_bound_m!
        cand_idx = np.flatnonzero(aabb_dists < upper_bound_m)
        if len(cand_idx) == 0:
            return False, None, [], None

        if not transform_set:
            self._set_group_transform("arm", t_arm)

        # Evaluate candidate static parts in ascending AABB distance order, tightening bound.
        order = cand_idx[np.argsort(aabb_dists[cand_idx])]
        best_dist = upper_bound_m
        best_pair: tuple[str, str] | None = None
        arm_dmgr = self._dist_managers["arm"]

        for j in order:
            if float(aabb_dists[j]) >= best_dist:
                break
            sp = static_parts[int(j)]
            sm_s = self._single_managers[sp.name]
            d_val, pair_names = arm_dmgr.min_distance_other(sm_s, return_names=True)
            if self.ignore_pairs and _pair_is_ignored(
                pair_names[0], pair_names[1], self.ignore_pairs
            ):
                # Rare fallback when this specific static part has an ignored arm partner
                for ap in arm_parts:
                    if _pair_is_ignored(ap.name, sp.name, self.ignore_pairs):
                        continue
                    d_ap = float(self._single_managers[ap.name].min_distance_other(sm_s))
                    if d_ap < best_dist:
                        best_dist = d_ap
                        best_pair = (ap.name, sp.name)
            else:
                d_f = max(0.0, float(d_val))
                if d_f < best_dist:
                    best_dist = d_f
                    best_pair = (pair_names[0], pair_names[1])

        if best_pair is None:
            return False, None, [], None
        return False, best_dist, [], best_pair

    def _check_group_pair(
        self,
        group_a: GroupName,
        group_b: GroupName,
        compute_clearance: bool,
    ) -> tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]:
        parts_a = self._parts_by_group[group_a]
        parts_b = self._parts_by_group[group_b]
        if not parts_a or not parts_b:
            return False, None, [], None

        mgr_a = self._managers[group_a]
        mgr_b = self._managers[group_b]

        is_col, raw_pairs = mgr_a.in_collision_other(mgr_b, return_names=True)
        filtered_pairs: list[tuple[str, str]] = []
        if is_col:
            for a_name, b_name in sorted(raw_pairs):
                if not _pair_is_ignored(a_name, b_name, self.ignore_pairs):
                    filtered_pairs.append((a_name, b_name))

        if filtered_pairs:
            return True, 0.0, filtered_pairs, filtered_pairs[0]

        if not compute_clearance:
            return False, None, [], None

        dmgr_a = self._dist_managers[group_a]
        dmgr_b = self._dist_managers[group_b]
        dist, closest = dmgr_a.min_distance_other(dmgr_b, return_names=True)
        if not self.ignore_pairs or not _pair_is_ignored(
            closest[0], closest[1], self.ignore_pairs
        ):
            return False, max(0.0, float(dist)), [], (closest[0], closest[1])

        # Fast BVH fallback when the globally closest pair happened to be ignored:
        # split group_a into parts with no ignored partners vs the few parts with ignored partners.
        clean_a_mgr, per_a_b_mgrs = self._get_filtered_distance_plan(group_a, group_b)
        best_dist = float("inf")
        best_pair: tuple[str, str] | None = None
        if clean_a_mgr is not None:
            d_clean, p_clean = clean_a_mgr.min_distance_other(dmgr_b, return_names=True)
            if d_clean < best_dist:
                best_dist = float(d_clean)
                best_pair = (p_clean[0], p_clean[1])
        for pa_name, bm in per_a_b_mgrs:
            sm_a = self._single_managers[pa_name]
            d_pa, p_pa = sm_a.min_distance_other(bm, return_names=True)
            if d_pa < best_dist:
                best_dist = float(d_pa)
                best_pair = (p_pa[0], p_pa[1])
        if best_pair is None:
            return False, None, [], None
        return False, max(0.0, best_dist), [], best_pair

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
            col, dist, pairs, cpair = self._check_group_pair(ga, gb, compute_clearance)
            if col:
                all_pairs.extend(pairs)
            if dist is not None:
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

    def sweep(
        self,
        x_values_m: np.ndarray,
        theta_values_rad: np.ndarray,
        *,
        compute_clearance: bool = True,
        clearance_margin_m: float = 0.0,
        ignore_always_colliding_pairs: bool = False,
        workers: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> SweepResult:
        """Sweep a 2D (q1, q2) grid for any serial or parallel 2-DOF mechanism.

        Exploits SE(3) rigid-body invariance, exact AABB branch-and-bound pruning,
        and multi-core row parallelism:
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
        is_serial = self.kinematics.topology == "serial"
        is_j1_prismatic = self.kinematics.joint1.kind == "prismatic"

        # 1) Precompute 1D caches
        ignored_always: list[tuple[str, str]] = []
        arm_elev_cache: list[
            tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]
        ] = []
        arm_static_1d_cache: list[
            tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]
        ] = []

        if is_serial:
            # Serial: arm vs elevator depends ONLY on q2 (for both prismatic & revolute joint1!).
            if self.check_arm_vs_elevator:
                identity = np.eye(4, dtype=np.float64)
                self._set_group_transform("elevator", identity)
                ae_counts: Counter[tuple[str, str]] = Counter()
                for theta in thetas:
                    t2 = self.kinematics.link2_local_transform(float(theta))
                    self._set_group_transform("arm", t2)
                    res_ae = self._check_group_pair("arm", "elevator", compute_clearance)
                    arm_elev_cache.append(res_ae)
                    for p in set(res_ae[2]):
                        ae_counts[p] += 1

                if ignore_always_colliding_pairs and nt > 1:
                    always_ae = sorted(p for p, c in ae_counts.items() if c == nt)
                    if always_ae:
                        ignored_always.extend(always_ae)
                        sub_engine = CollisionEngine(
                            self.model,
                            check_arm_vs_static=self.check_arm_vs_static,
                            check_arm_vs_elevator=self.check_arm_vs_elevator,
                            check_elevator_vs_static=self.check_elevator_vs_static,
                            ignore_parts=self.ignore_parts,
                            ignore_pairs=self.ignore_pairs + always_ae,
                        )
                        rerun = sub_engine.sweep(
                            xs,
                            thetas,
                            compute_clearance=compute_clearance,
                            clearance_margin_m=clearance_margin_m,
                            ignore_always_colliding_pairs=True,
                            workers=workers,
                            progress_callback=progress_callback,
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
            # Parallel: link2 vs static depends ONLY on q2!
            arm_elev_cache = [(False, None, [], None)] * nt
            if self.check_arm_vs_static:
                for theta in thetas:
                    t2 = self.kinematics.link2_local_transform(float(theta))
                    self._set_group_transform("arm", t2)
                    arm_static_1d_cache.append(
                        self._check_group_pair("arm", "static", compute_clearance)
                    )
            else:
                arm_static_1d_cache = [(False, None, [], None)] * nt

        # 2) Precompute link1 (elevator) vs static (depends ONLY on q1 in both topologies!).
        elev_static_cache: list[
            tuple[bool, float | None, list[tuple[str, str]], tuple[str, str] | None]
        ] = []
        if self.check_elevator_vs_static:
            for x in xs:
                t_elev = self.kinematics.link1_transform(float(x))
                self._set_group_transform("elevator", t_elev)
                elev_static_cache.append(
                    self._check_group_pair("elevator", "static", compute_clearance)
                )
        else:
            elev_static_cache = [(False, None, [], None)] * nx

        # 3) Sweep the 2D coupling pair over (q1, q2) and combine results.
        collision_grid = np.zeros((nx, nt), dtype=bool)
        clearance_grid = (
            np.full((nx, nt), np.nan, dtype=np.float64) if compute_clearance else None
        )
        pairs_grid: list[list[list[tuple[str, str]]]] = [
            [[] for _ in range(nt)] for _ in range(nx)
        ]
        closest_grid: list[list[tuple[str, str] | None]] | None = (
            [[None for _ in range(nt)] for _ in range(nx)]
            if compute_clearance
            else None
        )

        link2_local_tfs = [self.kinematics.link2_local_transform(float(th)) for th in thetas]
        has_arm_and_static = (
            is_serial
            and self.check_arm_vs_static
            and len(self._parts_by_group["arm"]) > 0
            and len(self._parts_by_group["static"]) > 0
        )
        arm_aabbs_0 = (
            [self._transformed_arm_aabb(t2) for t2 in link2_local_tfs]
            if has_arm_and_static
            else []
        )
        arm_corners_0 = (
            [self._aabb_corners(b0, b1) for b0, b1 in arm_aabbs_0]
            if (has_arm_and_static and not is_j1_prismatic)
            else []
        )

        def _eval_row(ix: int) -> tuple[
            int,
            np.ndarray,
            np.ndarray | None,
            list[list[tuple[str, str]]],
            list[tuple[str, str] | None] | None,
        ]:
            x = float(xs[ix])
            t_elev = self.kinematics.link1_transform(x)
            shift = t_elev[:3, 3]
            es_col, es_dist, es_pairs, es_closest = elev_static_cache[ix]

            if not is_serial and self.check_arm_vs_elevator:
                self._set_group_transform("elevator", t_elev)

            row_col = np.zeros(nt, dtype=bool)
            row_clr = np.full(nt, np.nan, dtype=np.float64) if compute_clearance else None
            row_pairs: list[list[tuple[str, str]]] = [[] for _ in range(nt)]
            row_closest: list[tuple[str, str] | None] | None = (
                [None for _ in range(nt)] if compute_clearance else None
            )

            for it in range(nt):
                if is_serial:
                    ae_col, ae_dist, ae_pairs, ae_closest = arm_elev_cache[it]
                    if has_arm_and_static:
                        ub = float("inf")
                        if compute_clearance and not (ae_col or es_col):
                            if ae_dist is not None and ae_dist < ub:
                                ub = ae_dist
                            if es_dist is not None and es_dist < ub:
                                ub = es_dist
                        if is_j1_prismatic:
                            b0, b1 = arm_aabbs_0[it]
                            cur_min, cur_max = b0 + shift, b1 + shift
                        else:
                            cpts = (arm_corners_0[it] @ t_elev[:3, :3].T) + shift
                            cur_min, cur_max = cpts.min(axis=0), cpts.max(axis=0)
                        as_col, as_dist, as_pairs, as_closest = self._check_arm_vs_static_pruned(
                            t_elev @ link2_local_tfs[it],
                            cur_min,
                            cur_max,
                            compute_clearance=(compute_clearance and not (ae_col or es_col)),
                            upper_bound_m=ub,
                        )
                    else:
                        as_col, as_dist, as_pairs, as_closest = False, None, [], None
                else:
                    # Parallel: link2 vs static is cached in 1D; link2 vs link1 is the 2D check!
                    as_col, as_dist, as_pairs, as_closest = arm_static_1d_cache[it]
                    if self.check_arm_vs_elevator:
                        self._set_group_transform("arm", link2_local_tfs[it])
                        ae_col, ae_dist, ae_pairs, ae_closest = self._check_group_pair(
                            "arm",
                            "elevator",
                            compute_clearance=(compute_clearance and not (as_col or es_col)),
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

        total = nx * nt
        done = 0
        pair_counts: Counter[tuple[str, str]] = Counter()

        # Use fork-based multi-core execution on POSIX for medium/large sweeps.
        if workers is None:
            cpu_cnt = os.cpu_count() or 1
            n_workers = min(cpu_cnt, 12, nx) if (os.name == "posix" and total >= 400 and nx >= 4) else 1
        else:
            n_workers = max(1, min(workers, nx))

        if n_workers > 1 and os.name == "posix":
            global _FORK_ROW_FN
            _FORK_ROW_FN = _eval_row
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                for ix, r_col, r_clr, r_pairs, r_closest in pool.map(
                    _fork_eval_row_worker, range(nx), chunksize=max(1, nx // (n_workers * 4))
                ):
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
            _FORK_ROW_FN = None
        else:
            for ix in range(nx):
                _, r_col, r_clr, r_pairs, r_closest = _eval_row(ix)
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

        # Optional: filter out any remaining pairs that collided in 100% of poses.
        if ignore_always_colliding_pairs and total > 1:
            always_set = {pair for pair, cnt in pair_counts.items() if cnt == total}
            if always_set:
                ignored_always = sorted(always_set)
                sub_engine = CollisionEngine(
                    self.model,
                    check_arm_vs_static=self.check_arm_vs_static,
                    check_arm_vs_elevator=self.check_arm_vs_elevator,
                    check_elevator_vs_static=self.check_elevator_vs_static,
                    ignore_parts=self.ignore_parts,
                    ignore_pairs=self.ignore_pairs + ignored_always,
                )
                rerun = sub_engine.sweep(
                    xs,
                    thetas,
                    compute_clearance=compute_clearance,
                    clearance_margin_m=clearance_margin_m,
                    ignore_always_colliding_pairs=False,
                    workers=workers,
                    progress_callback=progress_callback,
                )
                rerun.ignored_always_colliding_pairs = ignored_always
                rerun.elapsed_seconds = time.perf_counter() - t0
                return rerun

        if clearance_grid is not None and clearance_margin_m > 0.0:
            margin_violation = (~collision_grid) & (clearance_grid < clearance_margin_m)
        else:
            margin_violation = np.zeros((nx, nt), dtype=bool)

        return SweepResult(
            x_values_m=xs,
            theta_values_rad=thetas,
            collision_grid=collision_grid,
            clearance_grid_m=clearance_grid,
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
