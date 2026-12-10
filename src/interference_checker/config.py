"""Configuration schema, YAML loading/saving, and unit conversion utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
import math
import yaml


LengthUnit = Literal["m", "mm", "cm", "in", "ft"]
AngleUnit = Literal["deg", "rad"]

_LENGTH_TO_METERS: dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
}

_ANGLE_TO_RADIANS: dict[str, float] = {
    "rad": 1.0,
    "radian": 1.0,
    "radians": 1.0,
    "deg": math.pi / 180.0,
    "degree": math.pi / 180.0,
    "degrees": math.pi / 180.0,
}


def length_to_meters(value: float, unit: str) -> float:
    key = unit.strip().lower()
    if key not in _LENGTH_TO_METERS:
        raise ValueError(f"Unsupported length unit '{unit}'. Supported: m, cm, mm, in, ft")
    return float(value) * _LENGTH_TO_METERS[key]


def meters_to_length(value: float, unit: str) -> float:
    key = unit.strip().lower()
    if key not in _LENGTH_TO_METERS:
        raise ValueError(f"Unsupported length unit '{unit}'. Supported: m, cm, mm, in, ft")
    return float(value) / _LENGTH_TO_METERS[key]


def angle_to_radians(value: float, unit: str) -> float:
    key = unit.strip().lower()
    if key not in _ANGLE_TO_RADIANS:
        raise ValueError(f"Unsupported angle unit '{unit}'. Supported: deg, rad")
    return float(value) * _ANGLE_TO_RADIANS[key]


def radians_to_angle(value: float, unit: str) -> float:
    key = unit.strip().lower()
    if key not in _ANGLE_TO_RADIANS:
        raise ValueError(f"Unsupported angle unit '{unit}'. Supported: deg, rad")
    return float(value) / _ANGLE_TO_RADIANS[key]


def joint_to_si(value: float, unit: str, kind: str) -> float:
    if kind == "prismatic":
        return length_to_meters(value, unit)
    return angle_to_radians(value, unit)


def si_to_joint(value: float, unit: str, kind: str) -> float:
    if kind == "prismatic":
        return meters_to_length(value, unit)
    return radians_to_angle(value, unit)


def default_unit_for_kind(kind: str, fallback: str) -> str:
    """Return `fallback` if it matches `kind`, else `'in'` (prismatic) or `'deg'` (revolute)."""
    low = fallback.strip().lower()
    if kind == "prismatic":
        return fallback if low in _LENGTH_TO_METERS else "in"
    return fallback if low in _ANGLE_TO_RADIANS else "deg"


@dataclass
class UnitsConfig:
    x: str = "in"
    theta: str = "deg"
    clearance: str = "in"
    mesh: str = "m"  # Unit of local STL/OBJ files (Onshape API is always meters)


@dataclass
class OnshapeSourceConfig:
    url: str = ""
    base_url: str = "https://cad.onshape.com"
    configuration: str | None = None
    elevator_mate: str = ""
    arm_mate: str = ""
    include_hidden: bool = False
    include_standard_content: bool = False
    cache_dir: str = ".onshape_cache"
    batch_partstudio_export: bool = True
    stl_angle_tolerance: float = 0.1
    stl_chord_tolerance: float = 0.002
    # Optional explicit grouping overrides (substring/glob patterns matched against full occurrence name)
    static_patterns: list[str] = field(default_factory=list)
    elevator_patterns: list[str] = field(default_factory=list)
    arm_patterns: list[str] = field(default_factory=list)


@dataclass
class LocalSourceConfig:
    static: list[str] = field(default_factory=list)
    elevator: list[str] = field(default_factory=list)
    arm: list[str] = field(default_factory=list)


@dataclass
class KinematicsConfig:
    # In meters (world coordinates of the CAD at initial_x, initial_theta).
    # When using Onshape API with mates specified, these are auto-populated if omitted.
    # Supports any 2-DOF mechanism: joint1 (elevator/shoulder/etc.) + joint2 (arm/elbow/stage2/etc.).
    joint1_kind: Literal["auto", "prismatic", "revolute"] = "auto"
    joint2_kind: Literal["auto", "prismatic", "revolute"] = "auto"
    topology: Literal["auto", "serial", "parallel"] = "auto"
    joint1_label: str = ""
    joint2_label: str = ""
    elevator_axis: list[float] | None = None
    joint1_pivot: list[float] | None = None  # Used when joint1 is revolute in local mode
    arm_pivot: list[float] | None = None
    arm_axis: list[float] | None = None
    # Reference pose of the CAD meshes in user units (units.x and units.theta).
    # If None with Onshape API, read automatically from /matevalues (defaulting to 0.0).
    initial_x: float | None = None
    initial_theta: float | None = None
    invert_x: bool = False
    invert_theta: bool = False


@dataclass
class SweepConfig:
    x_min: float = 0.0
    x_max: float = 30.0
    x_steps: int = 31
    theta_min: float = -90.0
    theta_max: float = 180.0
    theta_steps: int = 91


@dataclass
class CollisionConfig:
    check_arm_vs_static: bool = True
    check_arm_vs_elevator: bool = True
    check_elevator_vs_static: bool = False
    compute_clearance: bool = True
    clearance_margin: float = 0.0  # In units.clearance
    ignore_parts: list[str] = field(default_factory=list)
    ignore_pairs: list[list[str]] = field(default_factory=list)
    ignore_always_colliding_pairs: bool = False


@dataclass
class OutputConfig:
    directory: str = "output"
    prefix: str = "collision_map"
    write_png: bool = True
    write_html: bool = True
    write_csv: bool = True
    write_json: bool = True


@dataclass
class AppConfig:
    source: Literal["onshape", "local"] = "onshape"
    units: UnitsConfig = field(default_factory=UnitsConfig)
    onshape: OnshapeSourceConfig = field(default_factory=OnshapeSourceConfig)
    local: LocalSourceConfig = field(default_factory=LocalSourceConfig)
    kinematics: KinematicsConfig = field(default_factory=KinematicsConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    collision: CollisionConfig = field(default_factory=CollisionConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        if not isinstance(data, dict):
            raise ValueError("Configuration root must be a mapping")

        def _merge(dc_cls: type, section: dict[str, Any] | None) -> Any:
            if not section:
                return dc_cls()
            valid = set(dc_cls.__dataclass_fields__.keys())
            unknown = set(section.keys()) - valid
            if unknown:
                raise ValueError(f"Unknown keys in {dc_cls.__name__}: {sorted(unknown)}")
            return dc_cls(**section)

        source = data.get("source", "onshape")
        if source not in ("onshape", "local"):
            raise ValueError(f"Invalid source '{source}'. Must be 'onshape' or 'local'.")

        return cls(
            source=source,
            units=_merge(UnitsConfig, data.get("units")),
            onshape=_merge(OnshapeSourceConfig, data.get("onshape")),
            local=_merge(LocalSourceConfig, data.get("local")),
            kinematics=_merge(KinematicsConfig, data.get("kinematics")),
            sweep=_merge(SweepConfig, data.get("sweep")),
            collision=_merge(CollisionConfig, data.get("collision")),
            output=_merge(OutputConfig, data.get("output")),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> AppConfig:
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
