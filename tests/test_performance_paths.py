"""Exactness tests for the performance fast paths.

Covers the NumPy STL loader, vectorized kinematics, lazy `PartMesh`, gzip job storage, and
(most importantly) brute-force ground truth for the pruned sweep engine: AABB / dual-frame OBB /
26-DOP proxy lower bounds, the enclosed-proxy guard, hint warm-starts, and the angle-major
prismatic path. The reference uses raw FCL over *every* pair with no pruning at all.
"""

from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path

import fcl
import numpy as np
import pytest
import trimesh
import trimesh.transformations as tft

import interference_checker.onshape as onshape_mod
from interference_checker.collision import (
    _PROXY_HEAVY_FACE_THRESHOLD,
    CollisionEngine,
    PartMesh,
    RobotModel,
    _is_mesh_convex,
)
from interference_checker.kinematics import JointSpec, TwoDofKinematics
from interference_checker.onshape import _load_stl_bytes


# ---------------------------------------------------------------------------
# NumPy binary STL loader
# ---------------------------------------------------------------------------


def _triangle_soup(m: trimesh.Trimesh) -> np.ndarray:
    return np.asarray(m.vertices)[np.asarray(m.faces)]


def test_load_stl_bytes_matches_trimesh_binary_and_ascii() -> None:
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.37)
    mesh.apply_translation([0.1, -2.5, 3.0])

    raw_bin = mesh.export(file_type="stl")
    ours = _load_stl_bytes(raw_bin)
    ref = trimesh.load(trimesh.util.wrap_as_stream(raw_bin), file_type="stl")
    assert len(ours.vertices) == len(ref.vertices)
    assert len(ours.faces) == len(ref.faces)
    assert np.array_equal(_triangle_soup(ours), _triangle_soup(ref))
    assert np.array_equal(ours.bounds, ref.bounds)

    raw_ascii = mesh.export(file_type="stl_ascii").encode("utf-8")
    ours_a = _load_stl_bytes(raw_ascii)
    ref_a = trimesh.load(trimesh.util.wrap_as_stream(raw_ascii), file_type="stl")
    assert len(ours_a.faces) == len(ref_a.faces)
    assert np.allclose(_triangle_soup(ours_a), _triangle_soup(ref_a))


def _binary_stl(tris: np.ndarray) -> bytes:
    tris = np.asarray(tris, dtype=np.float32).reshape(-1, 3, 3)
    out = bytearray(b"\0" * 80 + struct.pack("<I", len(tris)))
    for t in tris:
        out += struct.pack("<3f", 0.0, 0.0, 0.0) + t.tobytes() + b"\0\0"
    return bytes(out)


def test_load_stl_bytes_negative_zero_and_hash_collision_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two triangles sharing an edge, with one shared vertex written as -0.0 in the second triangle.
    tris = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[-0.0, 0.0, -0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        ]
    )
    raw = _binary_stl(tris)
    m = _load_stl_bytes(raw)
    assert len(m.faces) == 2
    assert len(m.vertices) == 4  # -0.0 merged with +0.0
    soup = _triangle_soup(m)
    assert np.array_equal(soup, tris)
    assert not np.signbit(soup[soup == 0.0]).any()  # canonical +0.0 everywhere

    # Force every hash to collide -> must fall back to exact np.unique dedup with identical output.
    mesh = trimesh.creation.icosphere(subdivisions=2)
    raw_ico = mesh.export(file_type="stl")
    expected = _load_stl_bytes(raw_ico)
    for name in ("_STL_HASH_C0", "_STL_HASH_C1", "_STL_HASH_C2"):
        monkeypatch.setattr(onshape_mod, name, np.uint64(0))
    fallback = _load_stl_bytes(raw_ico)
    assert len(fallback.vertices) == len(expected.vertices)
    assert np.array_equal(_triangle_soup(fallback), _triangle_soup(expected))


# ---------------------------------------------------------------------------
# Vectorized kinematics + lazy PartMesh
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("kind", ["prismatic", "revolute"])
def test_transforms_batch_matches_scalar_transform(kind: str, invert: bool) -> None:
    js = JointSpec(
        "J",
        kind,  # type: ignore[arg-type]
        np.array([0.3, -0.8, 0.52]),
        pivot=np.array([0.11, -0.2, 0.93]),
        initial_value_si=0.37,
        invert=invert,
    )
    vals = np.linspace(-4.0, 4.0, 41)
    batch = js.transforms_batch(vals)
    assert batch.shape == (41, 4, 4)
    for v, mat in zip(vals, batch):
        assert np.allclose(mat, js.transform(float(v)), atol=1e-12, rtol=0.0)
    assert js.transforms_batch(np.array([])).shape == (0, 4, 4)

    kin = TwoDofKinematics(joint1=js, joint2=js, topology="serial")
    assert np.allclose(kin.link1_transforms_batch(vals), batch, atol=0.0)
    assert np.allclose(kin.link2_local_transforms_batch(vals), batch, atol=0.0)


def test_lazy_part_mesh_materialization() -> None:
    base = trimesh.creation.box(extents=(0.1, 0.2, 0.3))
    T = tft.rotation_matrix(0.7, [0.2, 0.5, 0.8], point=[0.3, 0.1, 0.0])
    T[:3, 3] += [1.0, -2.0, 0.5]
    p = PartMesh("lazy", "arm", mesh=None, base_mesh=base, base_transform=T)
    assert p._mesh is None
    assert p.is_empty is False
    expected = np.asarray(base.vertices) @ T[:3, :3].T + T[:3, 3]
    assert np.allclose(p.mesh.vertices, expected, atol=1e-15)
    assert np.array_equal(p.mesh.faces, base.faces)
    assert p._mesh is not None  # cached after first access

    p_identity = PartMesh("ident", "static", mesh=None, base_mesh=base)
    assert p_identity.mesh is base

    assert PartMesh("empty", "static", mesh=trimesh.Trimesh()).is_empty is True
    with pytest.raises(ValueError):
        PartMesh("bad", "static", mesh=None)


# ---------------------------------------------------------------------------
# Brute-force ground truth for the pruned sweep engine
# ---------------------------------------------------------------------------


def _scene_parts() -> list[PartMesh]:
    """Heavy non-convex torus rings (shared base mesh, rotated non-axis-aligned instances) that a convex
    heavy sphere + thin rod on the arm passes straight *through the hole* of (exercises the proxy
    enclosure guard), plus light boxes for the box-proxy / Convex paths."""
    torus = trimesh.creation.torus(major_radius=0.2, minor_radius=0.03, major_sections=64, minor_sections=32)
    hook = trimesh.creation.torus(major_radius=0.05, minor_radius=0.012, major_sections=48, minor_sections=24)
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    assert len(torus.faces) >= _PROXY_HEAVY_FACE_THRESHOLD
    assert len(sphere.faces) >= _PROXY_HEAVY_FACE_THRESHOLD
    assert len(hook.faces) >= _PROXY_HEAVY_FACE_THRESHOLD

    def pose(angle: float, axis, t, extra: float = 0.0, extra_axis=(0.0, 0.0, 1.0)) -> np.ndarray:
        m = tft.rotation_matrix(extra, extra_axis) @ tft.rotation_matrix(angle, axis)
        m[:3, 3] = t
        return m

    def box(ext, center) -> trimesh.Trimesh:
        b = trimesh.creation.box(extents=ext)
        b.apply_translation(center)
        return b

    return [
        # Static: ring with its hole along ~x (slightly yawed), second instance of the same base mesh tilted
        # elsewhere, plus a floor plate.
        PartMesh("Ring A", "static", None, base_mesh=torus, base_transform=pose(math.pi / 2, [0, 1, 0], [0.3, 0.0, 0.5], 0.12)),
        PartMesh("Ring B", "static", None, base_mesh=torus, base_transform=pose(0.9, [1, 0.3, 0], [-0.15, 0.32, 0.62])),
        PartMesh("Floor", "static", box((1.4, 1.4, 0.02), (0.0, 0.0, 0.12))),
        # Elevator carriage: light box behind the pivot + heavy non-convex hook sharing nothing.
        PartMesh("Carriage", "elevator", box((0.04, 0.12, 0.12), (-0.035, 0.0, 0.5))),
        PartMesh("Hook", "elevator", None, base_mesh=hook, base_transform=pose(0.4, [0, 0, 1], [-0.05, -0.12, 0.45])),
        # Arm: thin rod along +x from the pivot through Ring A's hole, heavy convex tip sphere at the hole centre.
        PartMesh("Rod", "arm", box((0.30, 0.02, 0.02), (0.20, 0.0, 0.5))),
        PartMesh("Tip", "arm", None, base_mesh=sphere, base_transform=pose(0.3, [1, 1, 0], [0.30, 0.0, 0.5])),
        PartMesh("Arm Hook", "arm", None, base_mesh=hook, base_transform=pose(0.8, [0, 1, 1], [0.15, 0.0, 0.53])),
    ]


_KINEMATICS = {
    # serial + prismatic joint1 -> angle-major `_eval_col_prismatic` path
    "serial_prismatic_revolute": (
        TwoDofKinematics(
            joint1=JointSpec("Elev", "prismatic", np.array([0.0, 0.0, 1.0])),
            joint2=JointSpec("Arm", "revolute", np.array([0.08, 1.0, 0.05]), pivot=np.array([0.0, 0.0, 0.5])),
            topology="serial",
        ),
        np.linspace(0.0, 0.24, 7),
        np.linspace(-math.pi, math.pi, 13),
    ),
    # serial + revolute joint1 -> row-major `_eval_row` path
    "serial_revolute_revolute": (
        TwoDofKinematics(
            joint1=JointSpec("Turret", "revolute", np.array([0.0, 0.1, 1.0]), pivot=np.array([0.0, 0.0, 0.5])),
            joint2=JointSpec("Arm", "revolute", np.array([0.08, 1.0, 0.05]), pivot=np.array([0.0, 0.0, 0.5])),
            topology="serial",
        ),
        np.linspace(-0.6, 0.6, 6),
        np.linspace(-math.pi, math.pi, 11),
    ),
    # parallel topology -> arm-vs-elevator depends on both joints
    "parallel_prismatic_revolute": (
        TwoDofKinematics(
            joint1=JointSpec("Elev", "prismatic", np.array([0.0, 0.0, 1.0])),
            joint2=JointSpec("Arm", "revolute", np.array([0.08, 1.0, 0.05]), pivot=np.array([0.0, 0.0, 0.5])),
            topology="parallel",
        ),
        np.linspace(-0.1, 0.2, 6),
        np.linspace(-math.pi, math.pi, 11),
    ),
}

_CHECKED_GROUP_PAIRS = (("arm", "static"), ("arm", "elevator"), ("elevator", "static"))


class _BruteForce:
    """Unpruned reference: raw FCL on every part pair at every pose."""

    def __init__(self, parts: list[PartMesh], kin: TwoDofKinematics) -> None:
        self.kin = kin
        self.by_group: dict[str, list[PartMesh]] = {"static": [], "elevator": [], "arm": []}
        for p in parts:
            self.by_group[p.group].append(p)
        self.col_geom: dict[str, object] = {}
        self.dist_geom: dict[str, object] = {}
        for p in parts:
            m = p.mesh
            v = np.asarray(m.vertices, dtype=np.float64)
            f = np.asarray(m.faces, dtype=np.int64)
            bvh = fcl.BVHModel()
            bvh.beginModel(len(v), len(f))
            bvh.addSubModel(v, f)
            bvh.endModel()
            self.dist_geom[p.name] = bvh
            if _is_mesh_convex(m):  # same Convex-for-collision policy as the engine (solid containment)
                fs = np.concatenate((np.full((len(f), 1), 3, dtype=np.int64), f), axis=1)
                self.col_geom[p.name] = fcl.Convex(v, len(fs), fs.ravel())
            else:
                self.col_geom[p.name] = bvh

    def _tf(self, group: str, q1: float, q2: float) -> fcl.Transform:
        if group == "static":
            m = np.eye(4)
        elif group == "elevator":
            m = self.kin.link1_transform(q1)
        else:
            m = self.kin.link2_transform(q1, q2)
        return fcl.Transform(m[:3, :3], m[:3, 3])

    def pose(self, q1: float, q2: float) -> tuple[set[tuple[str, str]], float]:
        pairs: set[tuple[str, str]] = set()
        best = math.inf
        tfs = {g: self._tf(g, q1, q2) for g in self.by_group}
        for ga, gb in _CHECKED_GROUP_PAIRS:
            for pa in self.by_group[ga]:
                for pb in self.by_group[gb]:
                    ca = fcl.CollisionObject(self.col_geom[pa.name], tfs[ga])
                    cb = fcl.CollisionObject(self.col_geom[pb.name], tfs[gb])
                    if fcl.collide(ca, cb, fcl.CollisionRequest(), fcl.CollisionResult()):
                        pairs.add(tuple(sorted((pa.name, pb.name))))
                        continue
                    da = fcl.CollisionObject(self.dist_geom[pa.name], tfs[ga])
                    db = fcl.CollisionObject(self.dist_geom[pb.name], tfs[gb])
                    d = fcl.distance(da, db, fcl.DistanceRequest(), fcl.DistanceResult())
                    best = min(best, max(0.0, float(d)))
        return pairs, (0.0 if pairs else best)


@pytest.fixture(scope="module")
def _ground_truth() -> dict[str, tuple]:
    out = {}
    parts = _scene_parts()
    for key, (kin, q1s, q2s) in _KINEMATICS.items():
        bf = _BruteForce(parts, kin)
        pairs = [[bf.pose(float(a), float(b)) for b in q2s] for a in q1s]
        out[key] = (kin, q1s, q2s, pairs)
    return out


def _engine(kin: TwoDofKinematics) -> CollisionEngine:
    return CollisionEngine(
        RobotModel(parts=_scene_parts(), kinematics=kin),
        check_arm_vs_static=True,
        check_arm_vs_elevator=True,
        check_elevator_vs_static=True,
    )


def _sorted_pairs(cell) -> set[tuple[str, str]]:
    return {tuple(sorted(p)) for p in cell}


_MARGIN_M = 0.02


@pytest.mark.parametrize("workers", [1, None])
@pytest.mark.parametrize("key", list(_KINEMATICS))
def test_sweep_matches_brute_force_ground_truth(_ground_truth, key: str, workers: int | None) -> None:
    kin, q1s, q2s, truth = _ground_truth[key]
    exp_col = np.array([[bool(c[0]) for c in row] for row in truth])
    exp_clr = np.array([[c[1] for c in row] for row in truth])
    exp_margin = (~exp_col) & (exp_clr < _MARGIN_M)
    # The scene must exercise every outcome for the comparison to mean anything.
    assert exp_col.any() and (~exp_col).any() and exp_margin.any() and (~exp_col & ~exp_margin).any()

    # 1) Binary fast mode
    res_bin = _engine(kin).sweep(q1s, q2s, compute_clearance=False, workers=workers)
    assert np.array_equal(res_bin.collision_grid, exp_col)
    for i in range(len(q1s)):
        for j in range(len(q2s)):
            assert _sorted_pairs(res_bin.colliding_pairs_grid[i][j]) == truth[i][j][0], (i, j)

    # 2) Fast margin-band mode (exact lower-bound pruning + stop-on-below-margin)
    res_mar = _engine(kin).sweep(
        q1s,
        q2s,
        compute_clearance=False,
        clearance_margin_m=_MARGIN_M,
        check_margin_when_fast=True,
        workers=workers,
    )
    assert np.array_equal(res_mar.collision_grid, exp_col)
    assert np.array_equal(res_mar.margin_violation_grid, exp_margin)

    # 3) Exact Euclidean clearance mode
    res_clr = _engine(kin).sweep(
        q1s, q2s, compute_clearance=True, clearance_margin_m=_MARGIN_M, workers=workers
    )
    assert np.array_equal(res_clr.collision_grid, exp_col)
    assert res_clr.clearance_grid_m is not None
    assert np.allclose(res_clr.clearance_grid_m, exp_clr, atol=1e-9, rtol=0.0)
    assert np.array_equal(res_clr.margin_violation_grid, exp_margin)
    for i in range(len(q1s)):
        for j in range(len(q2s)):
            assert _sorted_pairs(res_clr.colliding_pairs_grid[i][j]) == truth[i][j][0], (i, j)


@pytest.mark.parametrize("workers", [1, None])
def test_enclosed_proxy_guard_keeps_lower_bounds_exact(workers: int | None) -> None:
    """A small heavy sphere sits inside the narrow tunnel of a *fat* torus (major < 2 * minor): the torus 26-DOP
    proxy fully encloses the sphere proxy, and FCL's surface-to-surface proxy distance (~minor - r = 0.05) is
    much LARGER than the true clearance (hole radius - r ~= 0.01). Without the enclosure guard, any finite
    upper bound in between (the 0.03 margin, or the ~0.02 arm-vs-elevator distance) would wrongly prune it."""
    fat_torus = trimesh.creation.torus(major_radius=0.10, minor_radius=0.07, major_sections=64, minor_sections=32)
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.02)
    tunnel_pose = tft.rotation_matrix(math.pi / 2, [0, 1, 0])
    tunnel_pose[:3, 3] = [0.3, 0.0, 0.5]
    sphere_pose = np.eye(4)
    sphere_pose[:3, 3] = [0.3, 0.0, 0.5]
    peg = trimesh.creation.box(extents=(0.01, 0.01, 0.01))
    peg.apply_translation([0.35, 0.0, 0.5])  # ~0.02 beyond the sphere, inside the same tunnel
    parts = [
        PartMesh("Fat Torus", "static", None, base_mesh=fat_torus, base_transform=tunnel_pose),
        PartMesh("Peg", "elevator", peg),
        PartMesh("Ball", "arm", None, base_mesh=sphere, base_transform=sphere_pose),
    ]
    kin = TwoDofKinematics(
        joint1=JointSpec("Elev", "prismatic", np.array([0.0, 0.0, 1.0])),
        joint2=JointSpec("Arm", "revolute", np.array([0.0, 1.0, 0.0]), pivot=np.array([0.0, 0.0, 0.5])),
        topology="serial",
    )
    q1s = np.linspace(-0.004, 0.004, 3)
    q2s = np.linspace(-0.015, 0.015, 5)
    margin = 0.03

    bf = _BruteForce(parts, kin)
    truth = [[bf.pose(float(a), float(b)) for b in q2s] for a in q1s]
    exp_clr = np.array([[c[1] for c in row] for row in truth])
    assert not any(c[0] for row in truth for c in row)
    assert (exp_clr < margin).all() and (exp_clr > 0.0).all()

    def eng() -> CollisionEngine:
        return CollisionEngine(
            RobotModel(parts=parts, kinematics=kin),
            check_arm_vs_static=True,
            check_arm_vs_elevator=True,
            check_elevator_vs_static=False,
        )

    res_mar = eng().sweep(
        q1s, q2s, compute_clearance=False, clearance_margin_m=margin, check_margin_when_fast=True, workers=workers
    )
    assert res_mar.margin_violation_grid.all()

    res_clr = eng().sweep(q1s, q2s, compute_clearance=True, clearance_margin_m=margin, workers=workers)
    assert np.allclose(res_clr.clearance_grid_m, exp_clr, atol=1e-9, rtol=0.0)


# ---------------------------------------------------------------------------
# gzip job storage endpoints
# ---------------------------------------------------------------------------


def test_gzip_job_endpoints(tmp_path: Path) -> None:
    import interference_checker.server as srv
    from interference_checker.server import SweepJob, create_app

    app = create_app(cache_dir=str(tmp_path / "gz_cache"))
    client = app.test_client()
    srv._JOBS["gzjob"] = SweepJob(
        job_id="gzjob",
        status="done",
        done_response_gz=gzip.compress(b'{"a":1}'),
        viewer_html_gz=gzip.compress(b"<html><body>viewer</body></html>"),
    )
    try:
        r = client.get("/api/jobs/gzjob", headers={"Accept-Encoding": "gzip, deflate"})
        assert r.status_code == 200
        assert r.headers.get("Content-Encoding") == "gzip"
        assert "Accept-Encoding" in r.headers.get("Vary", "")
        assert gzip.decompress(r.get_data()) == b'{"a":1}'

        r_plain = client.get("/api/jobs/gzjob")
        assert r_plain.status_code == 200
        assert "Content-Encoding" not in r_plain.headers
        assert r_plain.get_json() == {"a": 1}

        rv = client.get("/viewer/gzjob", headers={"Accept-Encoding": "gzip"})
        assert rv.status_code == 200
        assert rv.headers.get("Content-Encoding") == "gzip"
        assert gzip.decompress(rv.get_data()) == b"<html><body>viewer</body></html>"

        rv_plain = client.get("/viewer/gzjob")
        assert rv_plain.get_data() == b"<html><body>viewer</body></html>"
    finally:
        srv._JOBS.pop("gzjob", None)


# ---------------------------------------------------------------------------
# Progress hooks: precompute stage reporting + live preview grid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", list(_KINEMATICS))
@pytest.mark.parametrize("mode", ["binary", "margin", "exact"])
def test_live_grid_and_stage_callback_match_final_result(key: str, mode: str) -> None:
    kin, q1s, q2s = _KINEMATICS[key]
    kw = {
        "binary": dict(compute_clearance=False),
        "margin": dict(compute_clearance=False, clearance_margin_m=_MARGIN_M, check_margin_when_fast=True),
        "exact": dict(compute_clearance=True, clearance_margin_m=_MARGIN_M),
    }[mode]
    stages: list[tuple[str, int, int]] = []
    progress: list[tuple[int, int]] = []
    live = np.full((len(q1s), len(q2s)), 7, dtype=np.int8)
    res = _engine(kin).sweep(
        q1s,
        q2s,
        workers=1,
        ignore_always_colliding_pairs=True,
        progress_callback=lambda d, t: progress.append((d, t)),
        stage_callback=lambda ph, d, t: stages.append((ph, d, t)),
        live_grid=live,
        **kw,
    )
    expected = np.where(res.collision_grid, 1, np.where(res.margin_violation_grid, 2, 0))
    assert np.array_equal(live, expected)
    assert progress and progress[-1][0] == progress[-1][1] == res.total_poses

    # Every precompute phase reports monotonically up to its total, before poses are reported.
    by_phase: dict[str, list[tuple[int, int]]] = {}
    for ph, d, t in stages:
        by_phase.setdefault(ph, []).append((d, t))
    assert by_phase, "expected at least one precompute phase"
    expected_phases = {"link2_link1", "link1_static"} if kin.topology == "serial" else {"link2_static", "link1_static"}
    assert set(by_phase) == expected_phases
    for seq in by_phase.values():
        assert [d for d, _ in seq] == list(range(1, seq[0][1] + 1))
