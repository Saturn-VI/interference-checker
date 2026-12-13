"""Generalized SE(3) kinematics for any 2-DOF mechanism (prismatic/revolute, serial/parallel)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
import trimesh.transformations as tf

JointKind = Literal["prismatic", "revolute"]
TopologyKind = Literal["serial", "parallel"]


def _normalize(vec: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError(f"{name} must be a non-zero 3D vector, got {vec}")
    return arr / norm


@dataclass(frozen=True)
class JointSpec:
    """Single 1-DOF joint (prismatic slider or revolute hinge) in world SI coordinates.

    - For `prismatic`: `initial_value_si` is meters, `axis` is unit translation direction.
    - For `revolute`: `initial_value_si` is radians, `axis` is unit rotation axis,
      `pivot` is a 3D point on the rotation axis in meters at the CAD reference pose.
    """

    name: str
    kind: JointKind
    axis: np.ndarray
    pivot: np.ndarray = None  # type: ignore[assignment]
    initial_value_si: float = 0.0
    invert: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("prismatic", "revolute"):
            raise ValueError(f"Unsupported joint kind '{self.kind}'. Must be 'prismatic' or 'revolute'.")
        object.__setattr__(self, "axis", _normalize(self.axis, f"{self.name}.axis"))
        piv = np.zeros(3, dtype=np.float64) if self.pivot is None else np.asarray(self.pivot, dtype=np.float64).reshape(3)
        object.__setattr__(self, "pivot", piv)

    def delta_si(self, value_si: float) -> float:
        sign = -1.0 if self.invert else 1.0
        return sign * (float(value_si) - self.initial_value_si)

    def transform(self, value_si: float) -> np.ndarray:
        """4x4 SE(3) transform moving from CAD reference pose to `value_si`."""
        dq = self.delta_si(value_si)
        if self.kind == "prismatic":
            mat = np.eye(4, dtype=np.float64)
            mat[:3, 3] = dq * self.axis
            return mat
        return tf.rotation_matrix(dq, self.axis, point=self.pivot)

    def transforms_batch(self, values_si: np.ndarray) -> np.ndarray:
        """Vectorized `(N, 4, 4)` SE(3) transforms for an array of `values_si`."""
        vals = np.asarray(values_si, dtype=np.float64).ravel()
        n = len(vals)
        mats = np.zeros((n, 4, 4), dtype=np.float64)
        mats[:, 3, 3] = 1.0
        if n == 0:
            return mats
        sign = -1.0 if self.invert else 1.0
        dqs = sign * (vals - self.initial_value_si)
        ax = self.axis
        if self.kind == "prismatic":
            mats[:, 0, 0] = 1.0
            mats[:, 1, 1] = 1.0
            mats[:, 2, 2] = 1.0
            mats[:, :3, 3] = dqs[:, None] * ax[None, :]
            return mats

        # Vectorized Rodrigues rotation formula around `self.axis` through `self.pivot`.
        c = np.cos(dqs)
        s = np.sin(dqs)
        omc = 1.0 - c
        ux, uy, uz = float(ax[0]), float(ax[1]), float(ax[2])
        r = mats[:, :3, :3]
        r[:, 0, 0] = c + ux * ux * omc
        r[:, 0, 1] = ux * uy * omc - uz * s
        r[:, 0, 2] = ux * uz * omc + uy * s
        r[:, 1, 0] = uy * ux * omc + uz * s
        r[:, 1, 1] = c + uy * uy * omc
        r[:, 1, 2] = uy * uz * omc - ux * s
        r[:, 2, 0] = uz * ux * omc - uy * s
        r[:, 2, 1] = uz * uy * omc + ux * s
        r[:, 2, 2] = c + uz * uz * omc
        piv = self.pivot
        mats[:, :3, 3] = piv[None, :] - (r @ piv)
        return mats


@dataclass(frozen=True)
class TwoDofKinematics:
    """Generalized 2-DOF rigid-body kinematics supporting any combination of
    prismatic & revolute joints in either serial (`base -> link1 -> link2`)
    or parallel (`base -> link1` and `base -> link2`) topology.

    Examples:
      - Arm on elevator:   serial(prismatic, revolute)
      - Double arm:        serial(revolute, revolute)
      - Double elevator:   serial(prismatic, prismatic)
      - Turret + elevator: serial(revolute, prismatic)
      - Two independent mechanisms on one chassis: parallel(any, any)
    """

    joint1: JointSpec
    joint2: JointSpec
    topology: TopologyKind = "serial"

    def __post_init__(self) -> None:
        if self.topology not in ("serial", "parallel"):
            raise ValueError(f"Unsupported topology '{self.topology}'. Must be 'serial' or 'parallel'.")

    def link1_transform(self, q1_si: float) -> np.ndarray:
        """4x4 world transform for link1 (e.g. elevator carriage / shoulder link)."""
        return self.joint1.transform(q1_si)

    def link1_transforms_batch(self, q1_vals_si: np.ndarray) -> np.ndarray:
        """Vectorized `(N1, 4, 4)` world transforms for link1."""
        return self.joint1.transforms_batch(q1_vals_si)

    def link2_local_transform(self, q2_si: float) -> np.ndarray:
        """4x4 transform for joint2 alone at joint1's CAD reference pose."""
        return self.joint2.transform(q2_si)

    def link2_local_transforms_batch(self, q2_vals_si: np.ndarray) -> np.ndarray:
        """Vectorized `(N2, 4, 4)` local transforms for joint2."""
        return self.joint2.transforms_batch(q2_vals_si)

    def link2_transform(self, q1_si: float, q2_si: float) -> np.ndarray:
        """4x4 world transform for link2 (e.g. pivoting arm / forearm / stage 2)."""
        t2 = self.joint2.transform(q2_si)
        if self.topology == "serial":
            return self.joint1.transform(q1_si) @ t2
        return t2

    # Backwards-compatible aliases for single-stage elevator + arm callers
    @property
    def elevator_axis(self) -> np.ndarray:
        return self.joint1.axis

    @property
    def arm_pivot(self) -> np.ndarray:
        return self.joint2.pivot

    @property
    def arm_axis(self) -> np.ndarray:
        return self.joint2.axis

    @property
    def initial_x_m(self) -> float:
        return self.joint1.initial_value_si

    @property
    def initial_theta_rad(self) -> float:
        return self.joint2.initial_value_si

    @property
    def invert_x(self) -> bool:
        return self.joint1.invert

    @property
    def invert_theta(self) -> bool:
        return self.joint2.invert

    def elevator_delta_m(self, x_m: float) -> float:
        return self.joint1.delta_si(x_m)

    def arm_delta_rad(self, theta_rad: float) -> float:
        return self.joint2.delta_si(theta_rad)

    def elevator_transform(self, x_m: float) -> np.ndarray:
        return self.link1_transform(x_m)

    def arm_local_rotation(self, theta_rad: float) -> np.ndarray:
        return self.link2_local_transform(theta_rad)

    def arm_transform(self, x_m: float, theta_rad: float) -> np.ndarray:
        return self.link2_transform(x_m, theta_rad)

    def current_arm_pivot(self, x_m: float) -> np.ndarray:
        if self.topology == "serial":
            t1 = self.link1_transform(x_m)
            return (t1 @ np.append(self.joint2.pivot, 1.0))[:3]
        return self.joint2.pivot.copy()


class ElevatorArmKinematics(TwoDofKinematics):
    """Convenience constructor for a single-stage linear elevator + pivoting arm."""

    def __init__(
        self,
        elevator_axis: np.ndarray,
        arm_pivot: np.ndarray,
        arm_axis: np.ndarray,
        initial_x_m: float = 0.0,
        initial_theta_rad: float = 0.0,
        invert_x: bool = False,
        invert_theta: bool = False,
    ) -> None:
        j1 = JointSpec(
            name="Elevator",
            kind="prismatic",
            axis=np.asarray(elevator_axis, dtype=np.float64),
            pivot=np.zeros(3, dtype=np.float64),
            initial_value_si=float(initial_x_m),
            invert=bool(invert_x),
        )
        j2 = JointSpec(
            name="Arm",
            kind="revolute",
            axis=np.asarray(arm_axis, dtype=np.float64),
            pivot=np.asarray(arm_pivot, dtype=np.float64),
            initial_value_si=float(initial_theta_rad),
            invert=bool(invert_theta),
        )
        super().__init__(joint1=j1, joint2=j2, topology="serial")
