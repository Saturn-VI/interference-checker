"""Built-in synthetic elevator + pivoting arm robot CAD model for testing and demos."""

from __future__ import annotations

import numpy as np
import trimesh

from .collision import PartMesh, RobotModel
from .kinematics import ElevatorArmKinematics


def _box_at(extents: tuple[float, float, float], center: tuple[float, float, float]) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(center)
    return m


def build_demo_robot() -> RobotModel:
    """Create a realistic FRC-style chassis + elevator mast + carriage + pivoting arm (meters).

    Coordinate frame (SI meters):
      +X: robot forward
      +Y: robot left
      +Z: robot up

    At CAD reference pose (x = 0 m, theta = 0 rad):
      - Elevator translates along +Z from 0.0 m to 0.90 m (0 to ~35.4 in).
      - Arm pivots around Y-axis at pivot (0.08, 0.0, 0.28).
      - At theta = 0 deg, arm points straight forward (+X).
      - Positive theta rotates arm upward/back over the robot (around -Y, or +Y with right-hand rule).
        Here we use arm_axis = [0, -1, 0] so +theta rotates +X toward +Z (upward!).
    """
    parts: list[PartMesh] = [
        # --- Static chassis, bumpers, front intake hood, elevator outer mast & top crossbar ---
        PartMesh(
            name="Chassis Baseplate",
            group="static",
            mesh=_box_at((0.70, 0.65, 0.08), (0.0, 0.0, 0.06)),
        ),
        PartMesh(
            name="Front Bumper",
            group="static",
            mesh=_box_at((0.10, 0.78, 0.14), (0.40, 0.0, 0.12)),
        ),
        PartMesh(
            name="Rear Electronics Box",
            group="static",
            mesh=_box_at((0.26, 0.50, 0.24), (-0.20, 0.0, 0.22)),
        ),
        PartMesh(
            name="Elevator Mast Left",
            group="static",
            mesh=_box_at((0.06, 0.05, 1.15), (0.0, 0.18, 0.68)),
        ),
        PartMesh(
            name="Elevator Mast Right",
            group="static",
            mesh=_box_at((0.06, 0.05, 1.15), (0.0, -0.18, 0.68)),
        ),
        PartMesh(
            name="Elevator Top Crossbar",
            group="static",
            mesh=_box_at((0.07, 0.42, 0.06), (0.0, 0.0, 1.24)),
        ),
        # --- Moving elevator carriage (1:1 along +Z) ---
        PartMesh(
            name="Elevator Carriage Plate",
            group="elevator",
            mesh=_box_at((0.04, 0.28, 0.16), (0.045, 0.0, 0.28)),
        ),
        # --- Pivoting arm + end-effector claw (mounted on carriage pivot at x=0.10, z=0.28) ---
        PartMesh(
            name="Arm Main Tube",
            group="arm",
            mesh=_box_at((0.44, 0.05, 0.05), (0.32, 0.0, 0.28)),
        ),
        PartMesh(
            name="Arm Claw End-Effector",
            group="arm",
            mesh=_box_at((0.14, 0.22, 0.10), (0.56, 0.0, 0.28)),
        ),
    ]

    kin = ElevatorArmKinematics(
        elevator_axis=np.array([0.0, 0.0, 1.0]),
        arm_pivot=np.array([0.10, 0.0, 0.28]),
        arm_axis=np.array([0.0, -1.0, 0.0]),  # +theta lifts arm from +X toward +Z
        initial_x_m=0.0,
        initial_theta_rad=0.0,
    )
    return RobotModel(parts=parts, kinematics=kin)
