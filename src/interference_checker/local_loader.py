"""Load local CAD mesh files (STL, OBJ, GLB, PLY, 3MF) into a RobotModel."""

from __future__ import annotations

from glob import glob
from pathlib import Path

import trimesh

from .collision import GroupName, PartMesh, RobotModel
from .onshape import _load_stl_file
from .config import (
    AppConfig,
    default_unit_for_kind,
    joint_to_si,
    length_to_meters,
)
from .kinematics import JointSpec, TwoDofKinematics

_MESH_EXTENSIONS = {".stl", ".obj", ".glb", ".gltf", ".ply", ".3mf", ".off"}


def _expand_mesh_paths(entries: list[str], base_dir: Path) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for raw in entries:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = base_dir / candidate

        matched: list[Path] = []
        if any(ch in str(raw) for ch in ("*", "?", "[")):
            matched = [Path(p) for p in sorted(glob(str(candidate), recursive=True))]
        elif candidate.is_dir():
            matched = sorted(
                p
                for p in candidate.rglob("*")
                if p.is_file() and p.suffix.lower() in _MESH_EXTENSIONS
            )
        else:
            if not candidate.exists():
                raise FileNotFoundError(f"Mesh path not found: {candidate}")
            matched = [candidate]

        for p in matched:
            rp = p.resolve()
            if rp not in seen and p.is_file() and p.suffix.lower() in _MESH_EXTENSIONS:
                seen.add(rp)
                paths.append(rp)
    return paths


def _load_mesh_file(path: Path, group: GroupName, scale_to_meters: float) -> list[PartMesh]:
    loaded = _load_stl_file(path) if path.suffix.lower() == ".stl" else trimesh.load(path, force=None)
    parts: list[PartMesh] = []

    if isinstance(loaded, trimesh.Scene):
        for name, geom in loaded.geometry.items():
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                continue
            mesh = geom.copy()
            # Apply scene graph transform if the node exists
            nodes = loaded.graph.geometry_nodes.get(name, [])
            if nodes:
                for idx, node in enumerate(nodes):
                    mat, _ = loaded.graph.get(node)
                    inst = mesh.copy()
                    inst.apply_transform(mat)
                    if scale_to_meters != 1.0:
                        inst.apply_scale(scale_to_meters)
                    part_label = f"{path.stem}/{name}" if len(nodes) == 1 else f"{path.stem}/{name}#{idx+1}"
                    parts.append(
                        PartMesh(
                            name=part_label,
                            group=group,
                            mesh=inst,
                            metadata={"source_file": str(path)},
                        )
                    )
            else:
                if scale_to_meters != 1.0:
                    mesh.apply_scale(scale_to_meters)
                parts.append(
                    PartMesh(
                        name=f"{path.stem}/{name}",
                        group=group,
                        mesh=mesh,
                        metadata={"source_file": str(path)},
                    )
                )
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
        if scale_to_meters != 1.0:
            mesh.apply_scale(scale_to_meters)
        parts.append(
            PartMesh(
                name=path.stem,
                group=group,
                mesh=mesh,
                metadata={"source_file": str(path)},
            )
        )
    else:
        raise ValueError(f"Unsupported mesh content in {path}: {type(loaded).__name__}")

    return parts


def load_local_model(config: AppConfig, base_dir: str | Path = ".") -> RobotModel:
    """Load static, elevator, and arm meshes from local files specified in `config`."""
    base = Path(base_dir).resolve()
    scale = length_to_meters(1.0, config.units.mesh)

    j1_kind = "prismatic" if config.kinematics.joint1_kind == "auto" else config.kinematics.joint1_kind
    j2_kind = "revolute" if config.kinematics.joint2_kind == "auto" else config.kinematics.joint2_kind
    topology = "serial" if config.kinematics.topology == "auto" else config.kinematics.topology

    if config.kinematics.elevator_axis is None:
        raise ValueError("kinematics.elevator_axis (joint 1 axis) is required for local mesh mode")
    if config.kinematics.arm_axis is None:
        raise ValueError("kinematics.arm_axis (joint 2 axis) is required for local mesh mode")
    if j1_kind == "revolute" and config.kinematics.joint1_pivot is None:
        raise ValueError("kinematics.joint1_pivot is required when joint1_kind='revolute'")
    if j2_kind == "revolute" and config.kinematics.arm_pivot is None:
        raise ValueError("kinematics.arm_pivot (joint 2 pivot) is required when joint2_kind='revolute'")

    u1 = default_unit_for_kind(j1_kind, config.units.x)
    u2 = default_unit_for_kind(j2_kind, config.units.theta)
    initial_q1_si = joint_to_si(
        0.0 if config.kinematics.initial_x is None else config.kinematics.initial_x,
        u1,
        j1_kind,
    )
    initial_q2_si = joint_to_si(
        0.0 if config.kinematics.initial_theta is None else config.kinematics.initial_theta,
        u2,
        j2_kind,
    )

    kin = TwoDofKinematics(
        joint1=JointSpec(
            name=config.kinematics.joint1_label or ("Elevator" if j1_kind == "prismatic" else "Joint 1"),
            kind=j1_kind,
            axis=config.kinematics.elevator_axis,
            pivot=config.kinematics.joint1_pivot or [0.0, 0.0, 0.0],
            initial_value_si=initial_q1_si,
            invert=config.kinematics.invert_x,
        ),
        joint2=JointSpec(
            name=config.kinematics.joint2_label or ("Arm" if j2_kind == "revolute" else "Joint 2"),
            kind=j2_kind,
            axis=config.kinematics.arm_axis,
            pivot=config.kinematics.arm_pivot or [0.0, 0.0, 0.0],
            initial_value_si=initial_q2_si,
            invert=config.kinematics.invert_theta,
        ),
        topology=topology,
    )

    parts: list[PartMesh] = []
    group_specs: list[tuple[GroupName, list[str]]] = [
        ("static", config.local.static),
        ("elevator", config.local.elevator),
        ("arm", config.local.arm),
    ]
    for group, entries in group_specs:
        for mesh_path in _expand_mesh_paths(entries, base):
            parts.extend(_load_mesh_file(mesh_path, group, scale))

    if not parts:
        raise ValueError(
            "No mesh files were loaded. Check local.static / local.elevator / local.arm paths."
        )

    return RobotModel(parts=parts, kinematics=kin)
