"""Tests for CollisionEngine and sweep invariance."""

import math
import numpy as np
import trimesh

from interference_checker.collision import CollisionEngine, PartMesh, RobotModel
from interference_checker.demo import build_demo_robot
from interference_checker.kinematics import ElevatorArmKinematics


def test_sweep_matches_single_pose_checks() -> None:
    model = build_demo_robot()
    engine = CollisionEngine(
        model,
        check_arm_vs_static=True,
        check_arm_vs_elevator=True,
        check_elevator_vs_static=True,
    )

    xs = np.linspace(0.0, 0.85, 6)
    thetas = np.linspace(math.radians(-60.0), math.radians(180.0), 9)
    sweep = engine.sweep(xs, thetas, compute_clearance=True, clearance_margin_m=0.005)

    assert sweep.shape == (6, 9)
    assert sweep.colliding_poses > 0
    assert sweep.safe_poses > 0
    assert sweep.clearance_grid_m is not None

    for ix, x in enumerate(xs):
        for it, th in enumerate(thetas):
            single = engine.check_pose(float(x), float(th), compute_clearance=True)
            assert bool(sweep.collision_grid[ix, it]) == single.colliding
            assert single.clearance_m is not None
            assert np.isclose(sweep.clearance_grid_m[ix, it], single.clearance_m, atol=1e-5)


def test_ignore_pairs_and_always_colliding_filter() -> None:
    # Arm hub constantly overlaps carriage bearing, while arm tip only hits a static obstacle at theta=0.
    static_obs = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    static_obs.apply_translation((0.5, 0.0, 0.0))

    carriage_bearing = trimesh.creation.box(extents=(0.08, 0.08, 0.08))
    arm_hub = trimesh.creation.box(extents=(0.06, 0.06, 0.06))  # Always overlaps bearing at origin
    arm_tip = trimesh.creation.box(extents=(0.12, 0.08, 0.08))
    arm_tip.apply_translation((0.5, 0.0, 0.0))

    kin = ElevatorArmKinematics(
        elevator_axis=np.array([0.0, 0.0, 1.0]),
        arm_pivot=np.array([0.0, 0.0, 0.0]),
        arm_axis=np.array([0.0, -1.0, 0.0]),
    )
    model = RobotModel(
        parts=[
            PartMesh("Static Obstacle", "static", static_obs),
            PartMesh("Carriage Bearing", "elevator", carriage_bearing),
            PartMesh("Arm Hub", "arm", arm_hub),
            PartMesh("Arm Tip", "arm", arm_tip),
        ],
        kinematics=kin,
    )

    xs = np.array([0.0, 0.5])
    thetas = np.array([0.0, math.pi / 2.0])

    # Without ignoring, every pose collides because of Arm Hub <-> Carriage Bearing.
    eng_raw = CollisionEngine(model)
    res_raw = eng_raw.sweep(xs, thetas, compute_clearance=True)
    assert res_raw.colliding_poses == 4

    # With ignore_always_colliding_pairs=True, only (x=0, theta=0) collides (Arm Tip <-> Static Obstacle).
    res_auto = eng_raw.sweep(
        xs, thetas, compute_clearance=True, ignore_always_colliding_pairs=True
    )
    assert res_auto.ignored_always_colliding_pairs == [("Arm Hub", "Carriage Bearing")]
    assert res_auto.colliding_poses == 1
    assert bool(res_auto.collision_grid[0, 0]) is True
    assert bool(res_auto.collision_grid[1, 0]) is False
    assert bool(res_auto.collision_grid[0, 1]) is False
    assert res_auto.clearance_grid_m is not None
    assert res_auto.clearance_grid_m[1, 0] > 0.35

    # Explicit ignore_parts also works cleanly.
    eng_ign = CollisionEngine(model, ignore_parts=["*Bearing*"])
    res_ign = eng_ign.sweep(xs, thetas, compute_clearance=True)
    assert res_ign.colliding_poses == 1


def test_build_pose_scene() -> None:
    model = build_demo_robot()
    engine = CollisionEngine(model)
    scene = engine.build_pose_scene(0.0, math.radians(-45.0))
    assert len(scene.geometry) == len(model.parts)


def test_shared_base_mesh_and_parallel_1d_and_full_ignore() -> None:
    """Verify base_mesh BVH deduplication, lazy clearance, 1D fork sweep, and ignore_pairs."""
    base_box = trimesh.creation.box(extents=(0.12, 0.08, 0.06))
    tf_s1 = trimesh.transformations.translation_matrix((0.45, 0.0, 0.15))
    tf_s2 = trimesh.transformations.compose_matrix(
        angles=(0.3, -0.2, 0.5), translate=(0.50, 0.10, 0.55)
    )
    tf_arm = trimesh.transformations.translation_matrix((0.35, 0.0, 0.28))

    def _xform(m: trimesh.Trimesh, tf: np.ndarray) -> trimesh.Trimesh:
        c = m.copy()
        c.apply_transform(tf)
        return c

    kin = ElevatorArmKinematics(
        elevator_axis=np.array([0.0, 0.0, 1.0]),
        arm_pivot=np.array([0.10, 0.0, 0.28]),
        arm_axis=np.array([0.0, -1.0, 0.0]),
    )
    elev_mesh = trimesh.creation.box(extents=(0.05, 0.14, 0.14))
    elev_mesh.apply_translation((0.02, 0.0, 0.28))

    # Model with shared base_mesh + base_transform vs unshared meshes
    shared_model = RobotModel(
        parts=[
            PartMesh("Static A", "static", _xform(base_box, tf_s1), base_mesh=base_box, base_transform=tf_s1),
            PartMesh("Static B", "static", _xform(base_box, tf_s2), base_mesh=base_box, base_transform=tf_s2),
            PartMesh("Elevator", "elevator", elev_mesh),
            PartMesh("Arm", "arm", _xform(base_box, tf_arm), base_mesh=base_box, base_transform=tf_arm),
        ],
        kinematics=kin,
    )
    plain_model = RobotModel(
        parts=[
            PartMesh("Static A", "static", _xform(base_box, tf_s1)),
            PartMesh("Static B", "static", _xform(base_box, tf_s2)),
            PartMesh("Elevator", "elevator", elev_mesh.copy()),
            PartMesh("Arm", "arm", _xform(base_box, tf_arm)),
        ],
        kinematics=kin,
    )

    eng_shared = CollisionEngine(shared_model, check_arm_vs_static=True, check_arm_vs_elevator=True, check_elevator_vs_static=True)
    eng_plain = CollisionEngine(plain_model, check_arm_vs_static=True, check_arm_vs_elevator=True, check_elevator_vs_static=True)

    # Trigger binary check first, then exact clearance with nt=52 (>=48 triggers 1D fork parallel!)
    xs = np.linspace(0.0, 0.6, 5)
    thetas = np.linspace(-math.pi / 2, math.pi / 2, 52)
    res_bin = eng_shared.sweep(xs, thetas, compute_clearance=False)
    res_shared = eng_shared.sweep(xs, thetas, compute_clearance=True)
    res_plain = eng_plain.sweep(xs, thetas, compute_clearance=True, workers=1)

    assert np.array_equal(res_bin.collision_grid, res_shared.collision_grid)
    assert np.array_equal(res_shared.collision_grid, res_plain.collision_grid)
    assert res_shared.clearance_grid_m is not None and res_plain.clearance_grid_m is not None
    assert np.allclose(res_shared.clearance_grid_m, res_plain.clearance_grid_m, atol=1e-5)

    # Ignoring all pairs between arm and static skips arm-vs-static cleanly
    eng_ign_all = CollisionEngine(
        shared_model,
        check_arm_vs_static=True,
        check_arm_vs_elevator=False,
        check_elevator_vs_static=False,
        ignore_pairs=[("Arm", "Static*")],
    )
    res_ign_all = eng_ign_all.sweep(xs[:3], thetas[:5], compute_clearance=True)
    assert res_ign_all.colliding_poses == 0
    assert res_ign_all.clearance_grid_m is not None
    assert np.all(np.isnan(res_ign_all.clearance_grid_m))


def test_fast_margin_matches_exact_clearance_margin() -> None:
    """Fast binary + clearance offset must match exact clearance margin_violation_grid identically."""
    model = build_demo_robot()
    engine = CollisionEngine(
        model,
        check_arm_vs_static=True,
        check_arm_vs_elevator=True,
        check_elevator_vs_static=True,
    )
    xs = np.linspace(0.0, 0.85, 11)
    thetas = np.linspace(math.radians(-60.0), math.radians(180.0), 17)
    margin_m = 0.0127  # 0.5 in

    res_exact = engine.sweep(xs, thetas, compute_clearance=True, clearance_margin_m=margin_m, workers=1)
    res_fast_m = engine.sweep(
        xs,
        thetas,
        compute_clearance=False,
        clearance_margin_m=margin_m,
        check_margin_when_fast=True,
        workers=1,
    )
    assert res_fast_m.clearance_grid_m is None
    assert res_fast_m.margin_violating_poses > 0
    assert np.array_equal(res_fast_m.collision_grid, res_exact.collision_grid)
    assert np.array_equal(res_fast_m.margin_violation_grid, res_exact.margin_violation_grid)


def test_always_within_margin_joint_gap_is_filtered() -> None:
    """Joint-adjacent parts sitting < margin apart at 100% of angles must not flag the entire map."""
    # Carriage plate sits at y = -0.05..0.0, arm hub sits at y = 0.002..0.042 (constant 2mm axial gap at all theta!)
    carriage_plate = trimesh.creation.box(extents=(0.08, 0.05, 0.08))
    carriage_plate.apply_translation((0.0, -0.025, 0.0))

    arm_hub = trimesh.creation.box(extents=(0.06, 0.04, 0.06))
    arm_hub.apply_translation((0.0, 0.022, 0.0))

    arm_tip = trimesh.creation.box(extents=(0.10, 0.04, 0.04))
    arm_tip.apply_translation((0.40, 0.022, 0.0))

    # Static obstacle near theta=0 at x=0 (only violates margin / collides near (x=0, theta=0))
    static_obs = trimesh.creation.box(extents=(0.08, 0.08, 0.08))
    static_obs.apply_translation((0.495, 0.022, 0.0))  # 5mm gap at (x=0, theta=0)

    kin = ElevatorArmKinematics(
        elevator_axis=np.array([0.0, 0.0, 1.0]),
        arm_pivot=np.array([0.0, 0.0, 0.0]),
        arm_axis=np.array([0.0, -1.0, 0.0]),
    )
    model = RobotModel(
        parts=[
            PartMesh("Static Obstacle", "static", static_obs),
            PartMesh("Carriage Plate", "elevator", carriage_plate),
            PartMesh("Arm Hub", "arm", arm_hub),
            PartMesh("Arm Tip", "arm", arm_tip),
        ],
        kinematics=kin,
    )
    engine = CollisionEngine(model, check_arm_vs_static=True, check_arm_vs_elevator=True)
    xs = np.linspace(0.0, 0.5, 6)
    thetas = np.linspace(0.0, math.pi, 7)
    margin_m = 0.01  # 10mm margin (> 2mm joint gap, > 5mm obstacle gap at (0,0))

    res = engine.sweep(
        xs,
        thetas,
        compute_clearance=False,
        clearance_margin_m=margin_m,
        check_margin_when_fast=True,
        ignore_always_colliding_pairs=True,
        workers=1,
    )
    # Without auto-filtering the 2mm joint gap, all 42 poses would be margin-violated.
    # With auto-filtering, (x=0, theta=0) violates margin due to Static Obstacle, while far poses are safe!
    assert bool(res.margin_violation_grid[0, 0]) is True
    assert bool(res.margin_violation_grid[5, 6]) is False
    assert res.safe_poses > 30



