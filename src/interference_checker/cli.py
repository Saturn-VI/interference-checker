"""Command-line interface for interference-checker."""

from __future__ import annotations

from pathlib import Path
import sys

import click
import numpy as np

from .collision import CollisionEngine, RobotModel, SweepResult
from .config import (
    AppConfig,
    UnitsConfig,
    default_unit_for_kind,
    joint_to_si,
    length_to_meters,
    meters_to_length,
    si_to_joint,
)
from .demo import build_demo_robot
from .local_loader import load_local_model
from .onshape import inspect_onshape_assembly, load_onshape_model
from .outputs import export_all_outputs


_CONFIG_TEMPLATE_ONSHAPE = """# Interference Checker configuration (Onshape Assembly API mode)
# Set ONSHAPE_ACCESS_KEY and ONSHAPE_SECRET_KEY in your environment or a .env file.
source: onshape

units:
  x: in          # Elevator linear travel units: m, cm, mm, in, ft
  theta: deg     # Arm angle units: deg, rad
  clearance: in  # Clearance / safety margin output units

onshape:
  url: "https://cad.onshape.com/documents/<DID>/w/<WID>/e/<EID>"
  # Optional assembly configuration string, e.g. "List_abc=Default"
  configuration: null
  # Names (or substrings) of your Slider mate (elevator) and Revolute mate (arm).
  # Leave blank to auto-detect if your assembly has exactly one Slider and one Revolute mate.
  elevator_mate: ""
  arm_mate: ""
  include_hidden: false
  include_standard_content: false
  cache_dir: ".onshape_cache"
  stl_angle_tolerance: 0.1
  stl_chord_tolerance: 0.002
  # Optional explicit part/subassembly name patterns (glob or substring) to override mate-graph grouping:
  static_patterns: []
  elevator_patterns: []
  arm_patterns: []

kinematics:
  # Leave null to auto-extract from Onshape mates & current mate values.
  # Override here (in meters) if your mates are inside subassemblies or you want custom axes:
  elevator_axis: null
  arm_pivot: null
  arm_axis: null
  initial_x: null
  initial_theta: null
  invert_x: false
  invert_theta: false

sweep:
  x_min: 0.0
  x_max: 36.0
  x_steps: 37
  theta_min: -90.0
  theta_max: 180.0
  theta_steps: 91

collision:
  check_arm_vs_static: true
  check_arm_vs_elevator: true
  check_elevator_vs_static: false
  compute_clearance: true
  clearance_margin: 0.25   # Flag poses closer than 0.25 in (in units.clearance)
  # Glob or substring patterns of parts to exclude (e.g., bearings, bolts, shafts):
  ignore_parts:
    - "*Bearing*"
    - "*Bolt*"
    - "*Screw*"
    - "*Washer*"
    - "*Nut*"
  # Specific part pairs to ignore (e.g., [["*Arm Hub*", "*Carriage*"]]):
  ignore_pairs: []
  # If true, automatically ignore any part pair that collides at 100% of swept poses (joint press-fits):
  ignore_always_colliding_pairs: false

output:
  directory: "output"
  prefix: "collision_map"
  write_png: true
  write_html: true
  write_csv: true
  write_json: true
"""

_CONFIG_TEMPLATE_LOCAL = """# Interference Checker configuration (Local STL/OBJ/GLB mode)
# Export your Static/Chassis, Elevator Carriage, and Arm from Onshape in the SAME assembly coordinate frame.
source: local

units:
  x: in
  theta: deg
  clearance: in
  mesh: m        # Units used when exporting your STL/OBJ files (m, mm, in)

local:
  static:
    - "cad/static.stl"
  elevator:
    - "cad/elevator.stl"
  arm:
    - "cad/arm.stl"

kinematics:
  # Vectors in meters (world frame of the exported CAD at initial_x, initial_theta):
  elevator_axis: [0.0, 0.0, 1.0]
  arm_pivot: [0.10, 0.0, 0.28]
  arm_axis: [0.0, -1.0, 0.0]
  initial_x: 0.0
  initial_theta: 0.0
  invert_x: false
  invert_theta: false

sweep:
  x_min: 0.0
  x_max: 36.0
  x_steps: 37
  theta_min: -90.0
  theta_max: 180.0
  theta_steps: 91

collision:
  check_arm_vs_static: true
  check_arm_vs_elevator: true
  check_elevator_vs_static: false
  compute_clearance: true
  clearance_margin: 0.25
  ignore_parts: []
  ignore_pairs: []
  ignore_always_colliding_pairs: false

output:
  directory: "output"
  prefix: "collision_map"
  write_png: true
  write_html: true
  write_csv: true
  write_json: true
"""


def _load_model_from_config(cfg: AppConfig, config_path: Path) -> RobotModel:
    if cfg.source == "onshape":
        def _dl_cb(done: int, total: int, name: str) -> None:
            click.echo(f"  [mesh {done}/{total}] {name}", err=True)

        click.echo("Loading assembly & meshes from Onshape...", err=True)
        model, inspection = load_onshape_model(cfg, progress_callback=_dl_cb)
        for w in inspection.warnings:
            click.secho(f"Warning: {w}", fg="yellow", err=True)
        return model
    click.echo("Loading local CAD meshes...", err=True)
    return load_local_model(cfg, base_dir=config_path.parent)


def _print_sweep_summary(result: SweepResult, units: UnitsConfig) -> None:
    tot = max(1, result.total_poses)
    click.echo("")
    click.secho("Sweep Complete", fg="green", bold=True)
    click.echo(f"  Grid size:        {result.shape[0]} x {result.shape[1]} ({result.total_poses} poses)")
    click.echo(f"  Elapsed:          {result.elapsed_seconds:.2f} s")
    click.echo(
        f"  Safe poses:       {result.safe_poses} ({100.0 * result.safe_poses / tot:.1f}%)"
    )
    if result.clearance_margin_m > 0:
        margin_u = meters_to_length(result.clearance_margin_m, units.clearance)
        click.echo(
            f"  Within margin:    {result.margin_violating_poses} "
            f"(< {margin_u:.3g} {units.clearance})"
        )
    click.echo(
        f"  Colliding poses:  {result.colliding_poses} ({100.0 * result.colliding_poses / tot:.1f}%)"
    )

    if result.ignored_always_colliding_pairs:
        click.secho("  Auto-ignored always-colliding pairs:", fg="yellow")
        for a, b in result.ignored_always_colliding_pairs:
            click.echo(f"    - {a} <-> {b}")

    if result.pair_collision_counts:
        click.echo("  Top colliding part pairs:")
        for (a, b), cnt in list(result.pair_collision_counts.items())[:8]:
            pct = 100.0 * cnt / tot
            click.echo(f"    - {a} <-> {b}: {cnt}/{tot} ({pct:.1f}%)")
            if cnt == tot and tot > 1:
                click.secho(
                    f"      Tip: This pair collided at 100% of poses (likely a joint/bearing contact). "
                    "Add it to collision.ignore_pairs or enable collision.ignore_always_colliding_pairs.",
                    fg="yellow",
                )


@click.group()
@click.version_option()
def main() -> None:
    """Automatically generate (x, theta) collision maps for an arm on an elevator."""


@main.command("init-config")
@click.argument("path", default="config.yaml", type=click.Path(dir_okay=False))
@click.option(
    "--source",
    type=click.Choice(["onshape", "local"]),
    default="onshape",
    show_default=True,
    help="CAD source template to generate.",
)
@click.option("--force", is_flag=True, help="Overwrite existing config file.")
def init_config_cmd(path: str, source: str, force: bool) -> None:
    """Write a starter YAML configuration file."""
    target = Path(path)
    if target.exists() and not force:
        raise click.ClickException(
            f"{target} already exists. Pass --force to overwrite."
        )
    template = _CONFIG_TEMPLATE_ONSHAPE if source == "onshape" else _CONFIG_TEMPLATE_LOCAL
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template, encoding="utf-8")
    click.secho(f"Wrote {source} config template to {target}", fg="green")


@main.command("inspect-onshape")
@click.option("--url", default=None, help="Onshape assembly URL.")
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Existing config YAML (overrides --url if omitted).",
)
@click.option("--elevator-mate", default="", help="Elevator slider mate name.")
@click.option("--arm-mate", default="", help="Arm revolute mate name.")
def inspect_onshape_cmd(
    url: str | None,
    config_path: str | None,
    elevator_mate: str,
    arm_mate: str,
) -> None:
    """Inspect an Onshape assembly's mates, kinematics, and part grouping without downloading STLs."""
    if config_path:
        cfg = AppConfig.from_yaml(config_path)
    else:
        cfg = AppConfig(source="onshape")
    if url:
        cfg.onshape.url = url
    if elevator_mate:
        cfg.onshape.elevator_mate = elevator_mate
    if arm_mate:
        cfg.onshape.arm_mate = arm_mate
    if not cfg.onshape.url:
        raise click.ClickException("Provide --url or --config with onshape.url set.")

    inspection = inspect_onshape_assembly(cfg)

    click.secho("Movable Mates (non-fastened):", fg="cyan", bold=True)
    movable = [m for m in inspection.mates if not m.suppressed and m.mate_type.upper() != "FASTENED"]
    fastened_cnt = sum(1 for m in inspection.mates if not m.suppressed and m.mate_type.upper() == "FASTENED")
    for m in movable:
        tags = []
        if inspection.elevator_mate and m.mate_id == inspection.elevator_mate.mate_id and m.scope_prefix == inspection.elevator_mate.scope_prefix:
            tags.append("ELEVATOR")
        if inspection.arm_mate and m.mate_id == inspection.arm_mate.mate_id and m.scope_prefix == inspection.arm_mate.scope_prefix:
            tags.append("ARM")
        tag_str = f" [{', '.join(tags)}]" if tags else ""
        val_parts = []
        if m.translation_z is not None:
            val_parts.append(f"z={m.translation_z:.4f} m")
        if m.rotation_z is not None:
            val_parts.append(f"rot={np.degrees(m.rotation_z):.1f} deg")
        val_str = f" ({', '.join(val_parts)})" if val_parts else ""
        click.echo(f"  - [{m.scope_name}] {m.name} ({m.mate_type}){val_str}{tag_str}")
    click.echo(f"  (+ {fastened_cnt} active FASTENED mates)")

    click.echo("")
    click.secho("Detected Kinematics (world frame, meters):", fg="cyan", bold=True)
    if inspection.kinematics is not None:
        k = inspection.kinematics
        u1 = default_unit_for_kind(k.joint1.kind, cfg.units.x)
        u2 = default_unit_for_kind(k.joint2.kind, cfg.units.theta)
        click.echo(f"  topology:      {k.topology}")
        click.echo(
            f"  joint1 ({k.joint1.kind}): {k.joint1.name}  axis={np.round(k.joint1.axis, 4).tolist()}  "
            f"pivot={np.round(k.joint1.pivot, 4).tolist()}  "
            f"initial={si_to_joint(k.joint1.initial_value_si, u1, k.joint1.kind):.3f} {u1}"
        )
        click.echo(
            f"  joint2 ({k.joint2.kind}): {k.joint2.name}  axis={np.round(k.joint2.axis, 4).tolist()}  "
            f"pivot={np.round(k.joint2.pivot, 4).tolist()}  "
            f"initial={si_to_joint(k.joint2.initial_value_si, u2, k.joint2.kind):.3f} {u2}"
        )
    else:
        click.secho("  Could not auto-detect complete kinematics.", fg="yellow")

    click.echo("")
    click.secho("Part Grouping:", fg="cyan", bold=True)
    for grp in ("static", "elevator", "arm"):
        items = [o for o in inspection.occurrences if o.group == grp]
        click.echo(f"  [{grp}] ({len(items)} parts)")
        for o in items[:30]:
            click.echo(f"    - {o.full_name}")
        if len(items) > 30:
            click.echo(f"    ... and {len(items) - 30} more")

    if inspection.warnings:
        click.echo("")
        for w in inspection.warnings:
            click.secho(f"Warning: {w}", fg="yellow")


@main.command("run")
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--fast", is_flag=True, help="Skip clearance distance calculation (binary collision only).")
@click.option(
    "--ignore-always-colliding",
    is_flag=True,
    help="Automatically ignore any part pair that collides at 100% of poses.",
)
def run_cmd(config_path: str, fast: bool, ignore_always_colliding: bool) -> None:
    """Run the (x, theta) collision sweep and generate maps & data files."""
    cfg_file = Path(config_path)
    cfg = AppConfig.from_yaml(cfg_file)
    model = _load_model_from_config(cfg, cfg_file)

    ignore_pairs = [(p[0], p[1]) for p in cfg.collision.ignore_pairs if len(p) == 2]
    engine = CollisionEngine(
        model,
        check_arm_vs_static=cfg.collision.check_arm_vs_static,
        check_arm_vs_elevator=cfg.collision.check_arm_vs_elevator,
        check_elevator_vs_static=cfg.collision.check_elevator_vs_static,
        ignore_parts=cfg.collision.ignore_parts,
        ignore_pairs=ignore_pairs,
    )
    counts = engine.active_part_counts
    click.echo(
        f"Active parts: static={counts['static']}, elevator={counts['elevator']}, arm={counts['arm']}",
        err=True,
    )

    kin = model.kinematics
    u1 = default_unit_for_kind(kin.joint1.kind, cfg.units.x)
    u2 = default_unit_for_kind(kin.joint2.kind, cfg.units.theta)
    xs_m = np.linspace(
        joint_to_si(cfg.sweep.x_min, u1, kin.joint1.kind),
        joint_to_si(cfg.sweep.x_max, u1, kin.joint1.kind),
        cfg.sweep.x_steps,
    )
    thetas_rad = np.linspace(
        joint_to_si(cfg.sweep.theta_min, u2, kin.joint2.kind),
        joint_to_si(cfg.sweep.theta_max, u2, kin.joint2.kind),
        cfg.sweep.theta_steps,
    )
    compute_clearance = cfg.collision.compute_clearance and not fast
    margin_m = length_to_meters(cfg.collision.clearance_margin, cfg.units.clearance)

    with click.progressbar(length=len(xs_m) * len(thetas_rad), label="Sweeping (x, theta)") as bar:
        last_done = 0

        def _prog(done: int, total: int) -> None:
            nonlocal last_done
            bar.update(max(0, done - last_done))
            last_done = done

        result = engine.sweep(
            xs_m,
            thetas_rad,
            compute_clearance=compute_clearance,
            clearance_margin_m=margin_m,
            ignore_always_colliding_pairs=(
                cfg.collision.ignore_always_colliding_pairs or ignore_always_colliding
            ),
            progress_callback=_prog,
        )

    _print_sweep_summary(result, cfg.units)

    written = export_all_outputs(
        result,
        cfg.units,
        cfg.output.directory,
        cfg.output.prefix,
        model=model,
        ignore_parts=cfg.collision.ignore_parts,
        do_png=cfg.output.write_png,
        do_html=cfg.output.write_html,
        do_csv=cfg.output.write_csv,
        do_json=cfg.output.write_json,
    )
    click.echo("")
    click.secho("Outputs written:", fg="cyan", bold=True)
    for kind, p in written.items():
        click.echo(f"  {kind:4s}: {p}")


@main.command("preview-pose")
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--x", "x_val", type=float, required=True, help="Elevator position x (in config units.x).")
@click.option("--theta", "theta_val", type=float, required=True, help="Arm angle theta (in config units.theta).")
@click.option("--out", "out_glb", type=click.Path(dir_okay=False), default="output/pose.glb", show_default=True, help="Path to export colored 3D GLB scene.")
@click.option("--show", is_flag=True, help="Open interactive 3D trimesh window if GUI is available.")
def preview_pose_cmd(
    config_path: str,
    x_val: float,
    theta_val: float,
    out_glb: str,
    show: bool,
) -> None:
    """Inspect a single (x, theta) pose and export a color-coded 3D GLB scene."""
    cfg_file = Path(config_path)
    cfg = AppConfig.from_yaml(cfg_file)
    model = _load_model_from_config(cfg, cfg_file)

    ignore_pairs = [(p[0], p[1]) for p in cfg.collision.ignore_pairs if len(p) == 2]
    engine = CollisionEngine(
        model,
        check_arm_vs_static=cfg.collision.check_arm_vs_static,
        check_arm_vs_elevator=cfg.collision.check_arm_vs_elevator,
        check_elevator_vs_static=cfg.collision.check_elevator_vs_static,
        ignore_parts=cfg.collision.ignore_parts,
        ignore_pairs=ignore_pairs,
    )

    kin = model.kinematics
    u1 = default_unit_for_kind(kin.joint1.kind, cfg.units.x)
    u2 = default_unit_for_kind(kin.joint2.kind, cfg.units.theta)
    x_m = joint_to_si(x_val, u1, kin.joint1.kind)
    theta_rad = joint_to_si(theta_val, u2, kin.joint2.kind)
    res = engine.check_pose(x_m, theta_rad, compute_clearance=True)

    status = "COLLISION" if res.colliding else "SAFE"
    color = "red" if res.colliding else "green"
    click.secho(
        f"Pose ({kin.joint1.name}={x_val} {u1}, {kin.joint2.name}={theta_val} {u2}): {status}",
        fg=color,
        bold=True,
    )
    if res.clearance_m is not None:
        clr_u = meters_to_length(res.clearance_m, cfg.units.clearance)
        click.echo(f"  Clearance: {clr_u:.4f} {cfg.units.clearance}")
    if res.colliding_pairs:
        click.echo("  Colliding pairs:")
        for a, b in res.colliding_pairs:
            click.echo(f"    - {a} <-> {b}")
    elif res.closest_pair:
        click.echo(f"  Closest pair: {res.closest_pair[0]} <-> {res.closest_pair[1]}")

    scene = engine.build_pose_scene(x_m, theta_rad)
    out_path = Path(out_glb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(out_path)
    click.echo(f"  3D scene exported to: {out_path}")
    if show:
        scene.show()


@main.command("demo")
@click.option("--out", "out_dir", default="output/demo", show_default=True, help="Output directory.")
@click.option("--x-steps", default=31, show_default=True, type=int)
@click.option("--theta-steps", default=73, show_default=True, type=int)
@click.option("--margin", default=0.5, show_default=True, type=float, help="Safety clearance margin (inches).")
def demo_cmd(out_dir: str, x_steps: int, theta_steps: int, margin: float) -> None:
    """Run an offline demo with a synthetic 3D elevator + arm robot model."""
    units = UnitsConfig(x="in", theta="deg", clearance="in", mesh="m")
    model = build_demo_robot()
    engine = CollisionEngine(
        model,
        check_arm_vs_static=True,
        check_arm_vs_elevator=True,
        check_elevator_vs_static=False,
    )

    xs_m = np.linspace(0.0, length_to_meters(34.0, "in"), x_steps)
    thetas_rad = np.linspace(np.radians(-90.0), np.radians(210.0), theta_steps)
    margin_m = length_to_meters(margin, "in")

    click.echo("Running synthetic elevator + arm collision sweep...", err=True)
    result = engine.sweep(
        xs_m,
        thetas_rad,
        compute_clearance=True,
        clearance_margin_m=margin_m,
    )
    _print_sweep_summary(result, units)

    written = export_all_outputs(
        result,
        units,
        out_dir,
        prefix="demo_collision_map",
        model=model,
    )

    # Export a sample 3D colliding pose GLB if any pose collided.
    col_indices = np.argwhere(result.collision_grid)
    if len(col_indices) > 0:
        ix, it = col_indices[len(col_indices) // 2]
        scene = engine.build_pose_scene(float(xs_m[ix]), float(thetas_rad[it]))
        glb_path = Path(out_dir) / "sample_colliding_pose.glb"
        scene.export(glb_path)
        written["glb"] = glb_path

    click.echo("")
    click.secho("Demo outputs written:", fg="cyan", bold=True)
    for kind, p in written.items():
        click.echo(f"  {kind:4s}: {p}")


@main.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host (use 0.0.0.0 for Docker/tunnel).")
@click.option("--port", default=8002, show_default=True, type=int, help="Bind port.")
@click.option("--threads", default=8, show_default=True, type=int, help="Gunicorn worker threads.")
@click.option("--cache-dir", default=".onshape_cache", show_default=True, help="Persistent Onshape mesh cache directory.")
@click.option("--dev", is_flag=True, help="Run Flask development server instead of Gunicorn.")
def serve_cmd(host: str, port: int, threads: int, cache_dir: str, dev: bool) -> None:
    """Launch the Onshape Element Right Panel extension web server (Flask + Gunicorn)."""
    from .server import create_app

    app = create_app(cache_dir=cache_dir)
    click.secho(
        f"Starting Onshape Element Right Panel server at http://{host}:{port}/panel",
        fg="cyan",
        bold=True,
    )
    if dev:
        app.run(host=host, port=port, threaded=True)
        return

    from gunicorn.app.base import BaseApplication

    class _StandaloneGunicorn(BaseApplication):
        def __init__(self, wsgi_app, options: dict) -> None:
            self.wsgi_app = wsgi_app
            self.options = options
            super().__init__()

        def load_config(self) -> None:
            for k, v in self.options.items():
                if k in self.cfg.settings and v is not None:
                    self.cfg.set(k.lower(), v)

        def load(self):
            return self.wsgi_app

    _StandaloneGunicorn(
        app,
        {
            "bind": f"{host}:{port}",
            "workers": 1,
            "threads": threads,
            "worker_class": "gthread",
            "timeout": 180,
            "accesslog": "-",
        },
    ).run()


if __name__ == "__main__":
    main()
