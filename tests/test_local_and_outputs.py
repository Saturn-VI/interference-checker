"""Tests for local STL loading, output exports (PNG/HTML/CSV/JSON), and CLI commands."""

from pathlib import Path
import csv
import json
from click.testing import CliRunner

from interference_checker.cli import main
from interference_checker.config import AppConfig, UnitsConfig
from interference_checker.demo import build_demo_robot
from interference_checker.local_loader import load_local_model


def test_local_loader_and_cli_run_and_preview(tmp_path: Path) -> None:
    # Export demo robot parts to local STL files
    demo_model = build_demo_robot()
    cad_dir = tmp_path / "cad"
    for grp in ("static", "elevator", "arm"):
        (cad_dir / grp).mkdir(parents=True)
        for idx, part in enumerate(demo_model.group_parts(grp)):
            part.mesh.export(cad_dir / grp / f"{idx}_{part.name.replace(' ', '_')}.stl")

    cfg = AppConfig(source="local")
    cfg.units = UnitsConfig(x="in", theta="deg", clearance="in", mesh="m")
    cfg.local.static = ["cad/static"]
    cfg.local.elevator = ["cad/elevator"]
    cfg.local.arm = ["cad/arm"]
    cfg.kinematics.elevator_axis = [0.0, 0.0, 1.0]
    cfg.kinematics.arm_pivot = [0.10, 0.0, 0.28]
    cfg.kinematics.arm_axis = [0.0, -1.0, 0.0]
    cfg.sweep.x_min = 0.0
    cfg.sweep.x_max = 30.0
    cfg.sweep.x_steps = 7
    cfg.sweep.theta_min = -60.0
    cfg.sweep.theta_max = 180.0
    cfg.sweep.theta_steps = 13
    cfg.collision.clearance_margin = 0.5
    cfg.output.directory = str(tmp_path / "out")
    cfg.output.prefix = "test_map"

    cfg_path = tmp_path / "config.yaml"
    cfg.to_yaml(cfg_path)

    loaded = load_local_model(AppConfig.from_yaml(cfg_path), base_dir=tmp_path)
    assert loaded.summary() == demo_model.summary()

    runner = CliRunner()
    res = runner.invoke(main, ["run", str(cfg_path)])
    assert res.exit_code == 0, res.output

    out_dir = tmp_path / "out"
    png = out_dir / "test_map.png"
    html = out_dir / "test_map.html"
    csv_path = out_dir / "test_map.csv"
    json_path = out_dir / "test_map.json"
    assert png.is_file() and png.stat().st_size > 5000
    html_text = html.read_text(encoding="utf-8")
    assert html.is_file() and "3D Robot Visualizer" in html_text
    assert "minimizeStraightSegments" in html_text
    assert "createWebGLVisualizer" in html_text
    assert '"v_b64":' in html_text
    assert csv_path.is_file()
    assert json_path.is_file()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["summary"]["total_poses"] == 7 * 13
    assert data["summary"]["colliding_poses"] > 0
    assert data["summary"]["safe_poses"] > 0
    assert len(data["safe_theta_intervals_by_x"]) == 7

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 1 + 7 * 13

    # Preview a specific pose to GLB
    glb_path = tmp_path / "pose.glb"
    prev = runner.invoke(
        main,
        ["preview-pose", str(cfg_path), "--x", "0", "--theta", "-45", "--out", str(glb_path)],
    )
    assert prev.exit_code == 0, prev.output
    assert glb_path.is_file() and glb_path.stat().st_size > 1000


def test_cli_init_config_and_demo(tmp_path: Path) -> None:
    runner = CliRunner()
    cfg_file = tmp_path / "starter.yaml"
    r1 = runner.invoke(main, ["init-config", str(cfg_file), "--source", "onshape"])
    assert r1.exit_code == 0, r1.output
    parsed = AppConfig.from_yaml(cfg_file)
    assert parsed.source == "onshape"

    demo_out = tmp_path / "demo_out"
    r2 = runner.invoke(
        main,
        ["demo", "--out", str(demo_out), "--x-steps", "9", "--theta-steps", "19"],
    )
    assert r2.exit_code == 0, r2.output
    assert (demo_out / "demo_collision_map.png").is_file()
    assert (demo_out / "demo_collision_map.html").is_file()
    assert (demo_out / "demo_collision_map.csv").is_file()
    assert (demo_out / "demo_collision_map.json").is_file()
    assert (demo_out / "sample_colliding_pose.glb").is_file()


def test_outputs_vectorized_helpers_edge_cases() -> None:
    import numpy as np
    import trimesh
    from interference_checker.collision import SweepResult
    from interference_checker.outputs import (
        _cluster_decimate,
        _compute_safe_theta_intervals,
        build_json_payload,
    )

    # Safe theta intervals across empty, all-safe, all-unsafe, and alternating patterns
    xs = np.array([0.0, 1.0, 2.0, 3.0])
    thetas = np.array([-10.0, 0.0, 10.0, 20.0, 30.0])
    unsafe = np.array(
        [
            [False, False, False, False, False],  # all safe
            [True, True, True, True, True],       # all unsafe
            [False, True, False, False, True],    # [-10,-10], [10,20]
            [True, False, True, False, False],    # [0,0], [20,30]
        ],
        dtype=bool,
    )
    rows = _compute_safe_theta_intervals(xs, thetas, unsafe)
    assert rows[0]["safe_theta_intervals"] == [[-10.0, 30.0]]
    assert rows[1]["safe_theta_intervals"] == []
    assert rows[2]["safe_theta_intervals"] == [[-10.0, -10.0], [10.0, 20.0]]
    assert rows[3]["safe_theta_intervals"] == [[0.0, 0.0], [20.0, 30.0]]

    # Cluster decimate both 21-bit fast path and >21-bit fallback
    sphere = trimesh.creation.icosphere(subdivisions=2)
    dv, df = _cluster_decimate(
        np.asarray(sphere.vertices, dtype=np.float32),
        np.asarray(sphere.faces, dtype=np.int32),
        voxel=0.25,
    )
    assert len(dv) > 0 and len(df) > 0
    # Huge span forces fallback to axis=0 np.unique
    verts_huge = np.asarray(sphere.vertices, dtype=np.float64).copy()
    verts_huge[0, 0] += 1e7
    dv2, df2 = _cluster_decimate(verts_huge, np.asarray(sphere.faces, dtype=np.int32), voxel=0.1)
    assert len(dv2) > 0 and len(df2) > 0

    # build_json_payload with NaN values in clearance_grid
    clr = np.full((4, 5), 0.05, dtype=np.float64)
    clr[1, 2] = np.nan
    res = SweepResult(
        x_values_m=xs,
        theta_values_rad=np.radians(thetas),
        collision_grid=unsafe,
        clearance_grid_m=clr,
        margin_violation_grid=np.zeros((4, 5), dtype=bool),
        clearance_margin_m=0.0,
        colliding_pairs_grid=[[[] for _ in range(5)] for _ in range(4)],
        closest_pair_grid=[[("A", "B") for _ in range(5)] for _ in range(4)],
        pair_collision_counts={},
        ignored_always_colliding_pairs=[],
        elapsed_seconds=0.1,
    )
    payload = build_json_payload(res, UnitsConfig())
    assert payload["clearance_grid"][1][2] is None
    assert payload["clearance_grid"][0][0] is not None

