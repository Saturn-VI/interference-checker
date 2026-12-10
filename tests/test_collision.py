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
