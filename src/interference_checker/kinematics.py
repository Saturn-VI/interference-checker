"""SE(3) kinematics for a single-stage linear elevator with a pivoting arm."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import trimesh.transformations as tf


def _normalize(vec: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError(f"{name} must be a non-zero 3D vector, got {vec}")
    return arr / norm


@dataclass(frozen=True)
class ElevatorArmKinematics:
    """Rigid-body kinematics for a 1-stage elevator + single-joint pivoting arm.

    All internal coordinates and quantities are in SI units (meters and radians),
    expressed in the assembly world coordinate frame at the CAD reference pose
    `(initial_x_m, initial_theta_rad)`.
    """

    elevator_axis: np.ndarray
    arm_pivot: np.ndarray
    arm_axis: np.ndarray
    initial_x_m: float = 0.0
    initial_theta_rad: float = 0.0
    invert_x: bool = False
    invert_theta: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "elevator_axis", _normalize(self.elevator_axis, "elevator_axis")
        )
        object.__setattr__(
            self, "arm_pivot", np.asarray(self.arm_pivot, dtype=np.float64).reshape(3)
        )
        object.__setattr__(self, "arm_axis", _normalize(self.arm_axis, "arm_axis"))

    def elevator_delta_m(self, x_m: float) -> float:
        sign = -1.0 if self.invert_x else 1.0
        return sign * (float(x_m) - self.initial_x_m)

    def arm_delta_rad(self, theta_rad: float) -> float:
        sign = -1.0 if self.invert_theta else 1.0
        return sign * (float(theta_rad) - self.initial_theta_rad)

    def elevator_transform(self, x_m: float) -> np.ndarray:
        """4x4 world transform moving the elevator from CAD pose to height `x_m`."""
        dx = self.elevator_delta_m(x_m)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, 3] = dx * self.elevator_axis
        return mat

    def arm_local_rotation(self, theta_rad: float) -> np.ndarray:
        """4x4 transform rotating the arm around `arm_pivot` at CAD elevator height."""
        dtheta = self.arm_delta_rad(theta_rad)
        return tf.rotation_matrix(dtheta, self.arm_axis, point=self.arm_pivot)

    def arm_transform(self, x_m: float, theta_rad: float) -> np.ndarray:
        """4x4 world transform moving the arm from CAD pose to `(x_m, theta_rad)`."""
        t_elev = self.elevator_transform(x_m)
        r_arm = self.arm_local_rotation(theta_rad)
        return t_elev @ r_arm

    def current_arm_pivot(self, x_m: float) -> np.ndarray:
        """World-space position of the arm pivot at elevator height `x_m`."""
        return self.arm_pivot + self.elevator_delta_m(x_m) * self.elevator_axis
