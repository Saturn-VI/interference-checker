"""Tests for ElevatorArmKinematics."""

import math
import numpy as np
import pytest

from interference_checker.kinematics import ElevatorArmKinematics


def test_identity_at_initial_pose() -> None:
    kin = ElevatorArmKinematics(
        elevator_axis=np.array([0.0, 0.0, 2.0]),  # non-unit should normalize
        arm_pivot=np.array([0.1, 0.0, 0.3]),
        arm_axis=np.array([0.0, -1.0, 0.0]),
        initial_x_m=0.25,
        initial_theta_rad=math.radians(30.0),
    )
    assert np.allclose(kin.elevator_transform(0.25), np.eye(4))
    assert np.allclose(kin.arm_transform(0.25, math.radians(30.0)), np.eye(4))


def test_combined_translation_and_rotation() -> None:
    pivot = np.array([0.1, 0.0, 0.3])
    kin = ElevatorArmKinematics(
        elevator_axis=np.array([0.0, 0.0, 1.0]),
        arm_pivot=pivot,
        arm_axis=np.array([0.0, -1.0, 0.0]),  # +theta lifts +X toward +Z
        initial_x_m=0.0,
        initial_theta_rad=0.0,
    )

    # Point 0.5m along +X from pivot
    tip = pivot + np.array([0.5, 0.0, 0.0])
    t_arm = kin.arm_transform(x_m=0.4, theta_rad=math.pi / 2.0)

    # Pivot itself should only translate up by 0.4m
    moved_pivot = (t_arm @ np.append(pivot, 1.0))[:3]
    assert np.allclose(moved_pivot, pivot + np.array([0.0, 0.0, 0.4]), atol=1e-9)

    # Tip should rotate to +Z above moved pivot
    moved_tip = (t_arm @ np.append(tip, 1.0))[:3]
    expected_tip = pivot + np.array([0.0, 0.0, 0.4 + 0.5])
    assert np.allclose(moved_tip, expected_tip, atol=1e-9)


def test_invert_flags() -> None:
    kin = ElevatorArmKinematics(
        elevator_axis=np.array([0.0, 0.0, 1.0]),
        arm_pivot=np.array([0.0, 0.0, 0.0]),
        arm_axis=np.array([0.0, 1.0, 0.0]),
        invert_x=True,
        invert_theta=True,
    )
    assert np.allclose(kin.elevator_transform(0.5)[:3, 3], [0.0, 0.0, -0.5])
    pt = np.array([1.0, 0.0, 0.0, 1.0])
    # Rotating +90 deg around +Y maps +X to -Z; inverted maps +X to +Z
    moved = (kin.arm_transform(0.0, math.pi / 2.0) @ pt)[:3]
    assert np.allclose(moved, [0.0, 0.0, 1.0], atol=1e-9)


def test_zero_axis_raises() -> None:
    with pytest.raises(ValueError):
        ElevatorArmKinematics(
            elevator_axis=np.zeros(3),
            arm_pivot=np.zeros(3),
            arm_axis=np.array([0.0, 1.0, 0.0]),
        )
