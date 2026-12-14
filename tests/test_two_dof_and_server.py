"""Tests for generalized 2-DOF mechanisms (double arm, double elevator, parallel) and Flask extension server."""

from __future__ import annotations

import math
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh

from interference_checker.collision import CollisionEngine, PartMesh, RobotModel
from interference_checker.config import AppConfig, UnitsConfig
from interference_checker.kinematics import JointSpec, TwoDofKinematics
from interference_checker.onshape import inspect_onshape_assembly
from interference_checker.outputs import build_json_payload, build_visualizer_payload, write_html
from interference_checker.server import create_app
from test_onshape import _BatchedFakeOnshapeClient, _identity_flat, _sample_assembly_payload


def _box_at(extents, center) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(center)
    return m


def test_double_arm_serial_revolute_revolute(tmp_path: Path) -> None:
    """2-joint planar arm (Shoulder + Elbow) sweeping past a static post."""
    kin = TwoDofKinematics(
        joint1=JointSpec("Shoulder", "revolute", np.array([0, -1, 0]), pivot=np.array([0.0, 0.0, 0.2])),
        joint2=JointSpec("Elbow", "revolute", np.array([0, -1, 0]), pivot=np.array([0.4, 0.0, 0.2])),
        topology="serial",
    )
    model = RobotModel(
        parts=[
            PartMesh("Static Post", "static", _box_at((0.12, 0.12, 0.4), (0.55, 0.0, 0.65))),
            PartMesh("Upper Arm", "link1", _box_at((0.36, 0.06, 0.06), (0.20, 0.0, 0.20))),
            PartMesh("Forearm", "link2", _box_at((0.34, 0.05, 0.05), (0.60, 0.0, 0.20))),
        ],
        kinematics=kin,
    )
    engine = CollisionEngine(model, check_arm_vs_static=True, check_arm_vs_elevator=True, check_elevator_vs_static=True)

    q1s = np.linspace(0.0, math.radians(120.0), 7)
    q2s = np.linspace(math.radians(-90.0), math.radians(90.0), 7)
    sweep = engine.sweep(q1s, q2s, compute_clearance=True, workers=1)

    assert sweep.colliding_poses > 0
    assert sweep.safe_poses > 0
    assert sweep.clearance_grid_m is not None
    # Verify pruned sweep matches single-pose exact FCL at every cell
    for i, q1 in enumerate(q1s):
        for j, q2 in enumerate(q2s):
            single = engine.check_pose(float(q1), float(q2), compute_clearance=True)
            assert bool(sweep.collision_grid[i, j]) == single.colliding
            assert np.isclose(sweep.clearance_grid_m[i, j], single.clearance_m, atol=1e-5)

    units = UnitsConfig(x="deg", theta="deg", clearance="in")
    payload = build_json_payload(sweep, units, kinematics=kin)
    assert payload["axes"]["q1_unit"] == "deg"
    assert payload["axes"]["q2_unit"] == "deg"
    assert payload["axes"]["q1_kind"] == "revolute"
    assert payload["axes"]["q2_kind"] == "revolute"
    viz = build_visualizer_payload(model, units)
    assert viz["kinematics"]["joint1"]["kind"] == "revolute"
    assert viz["kinematics"]["joint2"]["kind"] == "revolute"
    html_path = write_html(sweep, units, tmp_path / "double_arm.html", model=model)
    assert "Shoulder" in html_path.read_text(encoding="utf-8")


def test_double_elevator_serial_prismatic_prismatic() -> None:
    """2-axis X-Z gantry / double elevator (Prismatic Z + Prismatic X)."""
    kin = TwoDofKinematics(
        joint1=JointSpec("Vertical Stage", "prismatic", np.array([0, 0, 1])),
        joint2=JointSpec("Horizontal Carriage", "prismatic", np.array([1, 0, 0])),
        topology="serial",
    )
    model = RobotModel(
        parts=[
            PartMesh("Obstacle", "static", _box_at((0.2, 0.2, 0.2), (0.4, 0.0, 0.4))),
            PartMesh("Stage 1", "link1", _box_at((0.08, 0.2, 0.08), (0.0, 0.0, 0.0))),
            PartMesh("Carriage", "link2", _box_at((0.12, 0.12, 0.12), (0.0, 0.0, 0.0))),
        ],
        kinematics=kin,
    )
    engine = CollisionEngine(model, check_arm_vs_static=True, check_arm_vs_elevator=False, check_elevator_vs_static=False)
    zs = np.linspace(0.0, 0.6, 7)
    xs = np.linspace(0.0, 0.6, 7)
    sweep = engine.sweep(zs, xs, compute_clearance=True, workers=1)

    # At z=0.4, x=0.4 carriage sits dead-center on Obstacle -> colliding!
    assert bool(sweep.collision_grid[4, 4]) is True
    assert bool(sweep.collision_grid[0, 0]) is False
    for i, z in enumerate(zs):
        for j, x in enumerate(xs):
            single = engine.check_pose(float(z), float(x), compute_clearance=True)
            assert bool(sweep.collision_grid[i, j]) == single.colliding


def test_parallel_independent_mechanisms_and_onshape_autodetect() -> None:
    """Two independent mechanisms on the same chassis (parallel topology) colliding with each other."""
    kin = TwoDofKinematics(
        joint1=JointSpec("Elevator", "prismatic", np.array([0, 0, 1])),
        joint2=JointSpec("Intake Pivot", "revolute", np.array([0, -1, 0]), pivot=np.array([0.4, 0.0, 0.0])),
        topology="parallel",
    )
    model = RobotModel(
        parts=[
            PartMesh("Chassis", "static", _box_at((0.6, 0.4, 0.05), (0.2, 0.0, -0.2))),
            PartMesh("Elevator Carriage", "link1", _box_at((0.15, 0.2, 0.10), (0.15, 0.0, 0.10))),
            PartMesh("Intake Arm", "link2", _box_at((0.35, 0.15, 0.06), (0.22, 0.0, 0.0))),
        ],
        kinematics=kin,
    )
    engine = CollisionEngine(model, check_arm_vs_static=True, check_arm_vs_elevator=True, check_elevator_vs_static=True)
    xs = np.linspace(0.0, 0.5, 6)
    ths = np.linspace(0.0, math.radians(90.0), 6)
    sweep = engine.sweep(xs, ths, compute_clearance=True, workers=1)

    assert sweep.colliding_poses > 0
    assert sweep.safe_poses > 0
    for i, x in enumerate(xs):
        for j, th in enumerate(ths):
            single = engine.check_pose(float(x), float(th), compute_clearance=True)
            assert bool(sweep.collision_grid[i, j]) == single.colliding
            assert np.isclose(sweep.clearance_grid_m[i, j], single.clearance_m, atol=1e-5)

    # Verify Onshape mate-graph auto-detects parallel topology when both mates connect to fixed base!
    asm = {
        "rootAssembly": {
            "documentId": "d1",
            "documentMicroversion": "m1",
            "elementId": "e1",
            "instances": [
                {"id": "base", "name": "Chassis <1>", "type": "Part", "documentId": "d1", "documentMicroversion": "m1", "elementId": "ps", "partId": "P0"},
                {"id": "elev", "name": "Elevator <1>", "type": "Part", "documentId": "d1", "documentMicroversion": "m1", "elementId": "ps", "partId": "P1"},
                {"id": "intake", "name": "Intake <1>", "type": "Part", "documentId": "d1", "documentMicroversion": "m1", "elementId": "ps", "partId": "P2"},
            ],
            "occurrences": [
                {"path": ["base"], "transform": _identity_flat(0, 0, 0), "fixed": True},
                {"path": ["elev"], "transform": _identity_flat(0, 0, 0.2), "fixed": False},
                {"path": ["intake"], "transform": _identity_flat(0.4, 0, 0.1), "fixed": False},
            ],
            "features": [
                {
                    "id": "m1",
                    "featureType": "mate",
                    "suppressed": False,
                    "featureData": {
                        "name": "Elev Slider",
                        "mateType": "SLIDER",
                        "matedEntities": [
                            {"matedOccurrence": ["elev"], "matedCS": {"origin": [0, 0, 0], "xAxis": [1, 0, 0], "yAxis": [0, 1, 0], "zAxis": [0, 0, 1]}},
                            {"matedOccurrence": ["base"], "matedCS": {"origin": [0, 0, 0], "xAxis": [1, 0, 0], "yAxis": [0, 1, 0], "zAxis": [0, 0, 1]}},
                        ],
                    },
                },
                {
                    "id": "m2",
                    "featureType": "mate",
                    "suppressed": False,
                    "featureData": {
                        "name": "Intake Pivot",
                        "mateType": "REVOLUTE",
                        "matedEntities": [
                            {"matedOccurrence": ["intake"], "matedCS": {"origin": [0, 0, 0], "xAxis": [1, 0, 0], "yAxis": [0, 0, 1], "zAxis": [0, -1, 0]}},
                            {"matedOccurrence": ["base"], "matedCS": {"origin": [0.4, 0, 0.1], "xAxis": [1, 0, 0], "yAxis": [0, 0, 1], "zAxis": [0, -1, 0]}},
                        ],
                    },
                },
            ],
        },
        "subAssemblies": [],
        "parts": [
            {"documentId": "d1", "elementId": "ps", "partId": "P0", "bodyType": "solid"},
            {"documentId": "d1", "elementId": "ps", "partId": "P1", "bodyType": "solid"},
            {"documentId": "d1", "elementId": "ps", "partId": "P2", "bodyType": "solid"},
        ],
    }
    cfg = AppConfig(source="onshape")
    cfg.onshape.url = "https://cad.onshape.com/documents/d1a2b3/w/c4d5e6/e/e1f2a3"
    cfg.onshape.elevator_mate = "Elev Slider"
    cfg.onshape.arm_mate = "Intake Pivot"
    fake = _BatchedFakeOnshapeClient(asm, [])
    insp = inspect_onshape_assembly(cfg, client=fake)
    assert insp.topology == "parallel"
    assert insp.kinematics is not None and insp.kinematics.topology == "parallel"
    grps = {o.instance_name: o.group for o in insp.occurrences}
    assert grps == {"Chassis <1>": "static", "Elevator <1>": "elevator", "Intake <1>": "arm"}


def test_flask_element_right_panel_end_to_end(tmp_path: Path) -> None:
    """Test /panel, /api/inspect, /api/sweep, /api/jobs/{id}, /viewer/{id}, and /api/set-pose."""
    asm, mvs = _sample_assembly_payload()

    class _MockServerClient(_BatchedFakeOnshapeClient):
        def __init__(self) -> None:
            super().__init__(asm, mvs)
            self.set_calls: list[list[dict]] = []

        def set_mate_values(self, ref, mate_values):
            self.set_calls.append(mate_values)
            return {"ok": True}

    fake_client = _MockServerClient()
    app = create_app(cache_dir=str(tmp_path / "srv_cache"))
    client = app.test_client()

    # Panel HTML + Onshape iframe CSP header + logo asset
    r_panel = client.get("/panel")
    assert r_panel.status_code == 200
    assert "frame-ancestors" in r_panel.headers["Content-Security-Policy"]
    assert "onshape.com" in r_panel.headers["Content-Security-Policy"]
    assert "2-DOF Interference Checker" in r_panel.get_data(as_text=True)

    r_logo = client.get("/logo.svg")
    assert r_logo.status_code == 200
    assert "svg" in r_logo.mimetype
    assert "<svg" in r_logo.get_data(as_text=True)

    with patch("interference_checker.server._make_onshape_client", return_value=fake_client):
        # Inspect assembly via Onshape iframe query params
        r_insp = client.get(
            "/api/inspect",
            query_string={"documentId": "a1b2c3", "workspaceId": "d4e5f6", "elementId": "112233"},
        )
        assert r_insp.status_code == 200, r_insp.get_data(as_text=True)
        insp_data = r_insp.get_json()
        assert insp_data["topology"] == "serial"
        assert len(insp_data["movable_mates"]) == 2
        assert insp_data["selected_joint1"] == "m_slider"
        assert insp_data["selected_joint2"] == "m_rev"

        # Start async sweep job
        r_sw = client.post(
            "/api/sweep",
            json={
                "documentId": "a1b2c3",
                "workspaceId": "d4e5f6",
                "elementId": "112233",
                "joint1_mate": "m_slider",
                "joint2_mate": "m_rev",
                "q1_min": 0.0,
                "q1_max": 10.0,
                "q1_steps": 5,
                "q2_min": -45.0,
                "q2_max": 45.0,
                "q2_steps": 5,
                "fast": True,
            },
        )
        assert r_sw.status_code == 200, r_sw.get_data(as_text=True)
        job_id = r_sw.get_json()["job_id"]

        # Poll until done
        final = None
        for _ in range(50):
            rj = client.get(f"/api/jobs/{job_id}")
            assert rj.status_code == 200
            final = rj.get_json()
            if final["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert final is not None and final["status"] == "done", final
        assert final["payload"]["summary"]["total_poses"] == 25
        assert final["can_drive_mates"] is True

        # Pop-out full 3D WebGL viewer
        r_view = client.get(final["viewer_url"])
        assert r_view.status_code == 200
        assert "createWebGLVisualizer" in r_view.get_data(as_text=True)

        # Move live Onshape assembly to selected pose
        r_pose = client.post(
            "/api/set-pose",
            json={
                "documentId": "a1b2c3",
                "workspaceId": "d4e5f6",
                "elementId": "112233",
                "job_id": job_id,
                "q1": 5.0,
                "q2": 30.0,
            },
        )
        assert r_pose.status_code == 200, r_pose.get_data(as_text=True)
        assert len(fake_client.set_calls) == 1
        assert len(fake_client.set_calls[0]) == 2


def test_mate_limits_extraction_and_inspect_ranges(tmp_path: Path) -> None:
    """Verify Onshape /features mate limit extraction (both v6 flat and v1 wrapped) & /api/inspect range tags."""
    from interference_checker.onshape import _extract_mate_limits_from_features

    features_payload = {
        "features": [
            {
                "featureId": "m_slider",
                "parameters": [
                    {"parameterId": "mateType", "value": "SLIDER"},
                    {"parameterId": "limitsEnabled", "value": True},
                    {"parameterId": "limitZMin", "isNull": False, "expression": "-25 in", "value": 0.0},
                    {"parameterId": "limitZMax", "isNull": False, "expression": "0 in", "value": 0.0},
                ],
            },
            {
                "featureId": "m_rev",
                "parameters": [
                    {"message": {"parameterId": "mateType", "value": "REVOLUTE"}},
                    {"message": {"parameterId": "limitsEnabled", "value": True}},
                    {"message": {"parameterId": "limitAxialZMin", "isNull": False, "expression": "-45 deg", "value": 0.0}},
                    {"message": {"parameterId": "limitAxialZMax", "isNull": False, "expression": "135 deg", "value": 0.0}},
                ],
            },
            {
                "featureId": "m_disabled",
                "parameters": [
                    {"parameterId": "mateType", "value": "SLIDER"},
                    {"parameterId": "limitsEnabled", "value": False},
                    {"parameterId": "limitZMin", "isNull": False, "expression": "0 in", "value": 0.0},
                    {"parameterId": "limitZMax", "isNull": False, "expression": "10 in", "value": 0.0},
                ],
            },
        ]
    }
    lims = _extract_mate_limits_from_features(features_payload)
    assert "m_disabled" not in lims
    assert np.isclose(lims["m_slider"][0], -0.635, atol=1e-6)
    assert np.isclose(lims["m_slider"][1], 0.0, atol=1e-6)
    assert np.isclose(lims["m_rev"][0], -math.pi / 4.0, atol=1e-6)
    assert np.isclose(lims["m_rev"][1], 3.0 * math.pi / 4.0, atol=1e-6)

    asm, mvs = _sample_assembly_payload()

    class _LimitsFakeClient(_BatchedFakeOnshapeClient):
        def get_assembly_features(self, **kwargs):
            return features_payload

    app = create_app(cache_dir=str(tmp_path / "lim_cache"))
    client = app.test_client()
    with patch("interference_checker.server._make_onshape_client", return_value=_LimitsFakeClient(asm, mvs)):
        r = client.get(
            "/api/inspect",
            query_string={"documentId": "a1b2c3", "workspaceId": "d4e5f6", "elementId": "112233"},
        )
        assert r.status_code == 200, r.get_data(as_text=True)
        mates = {m["id"]: m for m in r.get_json()["movable_mates"]}
        assert mates["m_slider"]["limit_min"] == -25.0
        assert mates["m_slider"]["limit_max"] == 0.0
        assert "-25..0 in" in mates["m_slider"]["label"]
        assert mates["m_rev"]["limit_min"] == -45.0
        assert mates["m_rev"]["limit_max"] == 135.0
        assert "-45..135 deg" in mates["m_rev"]["label"]


def test_session_persistence_across_restart_and_bounded_json(tmp_path: Path) -> None:
    """OAuth sessions survive worker restarts via disk store, and oversized JSON falls back cleanly."""
    import interference_checker.server as srv
    from interference_checker.onshape import OnshapeClient, _PayloadTooLargeError

    cache_dir = tmp_path / "persist_cache"
    app1 = create_app(cache_dir=str(cache_dir))
    srv._SESSIONS["test_sid_123"] = srv.OAuthSession(
        access_token="tok_abc",
        refresh_token="ref_xyz",
        expires_at=time.time() + 3600,
    )
    srv._save_persisted_sessions()
    assert (cache_dir / "_sessions.json").is_file()

    # Simulate worker restart wiping in-memory dicts
    srv._SESSIONS.clear()
    app2 = create_app(cache_dir=str(cache_dir))
    c2 = app2.test_client()
    r = c2.get("/api/auth/status", headers={"X-Session-Token": "test_sid_123"})
    assert r.status_code == 200
    assert r.get_json()["authenticated"] is True
    assert r.get_json()["mode"] == "oauth"

    # Verify _request_json_bounded aborts streaming if payload exceeds max_bytes
    class _FakeStreamResp:
        headers: dict[str, str] = {}
        closed = False

        def iter_content(self, chunk_size: int = 1024):
            yield b"x" * 200
            yield b"y" * 200

        def close(self) -> None:
            self.closed = True

    cli = OnshapeClient(access_token="dummy")
    fake_resp = _FakeStreamResp()
    with patch.object(cli, "_request", return_value=fake_resp):
        try:
            cli._request_json_bounded("/fake", max_bytes=250)
            raise AssertionError("Expected _PayloadTooLargeError")
        except _PayloadTooLargeError:
            assert fake_resp.closed is True


def test_excluded_ranges_wraparound_and_step_metadata(tmp_path: Path) -> None:
    """Verify excluded axis ranges mark cells colliding and axes metadata exposes step & wrap flags."""
    asm, mvs = _sample_assembly_payload()
    fake_client = _BatchedFakeOnshapeClient(asm, mvs)
    app = create_app(cache_dir=str(tmp_path / "ex_cache"))
    client = app.test_client()

    with patch("interference_checker.server._make_onshape_client", return_value=fake_client):
        r_sw = client.post(
            "/api/sweep",
            json={
                "documentId": "a1b2c3",
                "workspaceId": "d4e5f6",
                "elementId": "112233",
                "joint1_mate": "m_slider",
                "joint2_mate": "m_rev",
                "q1_min": 0.0,
                "q1_max": 10.0,
                "q1_steps": 6,
                "q2_min": -180.0,
                "q2_max": 180.0,
                "q2_steps": 13,
                "wrap_q1": True,  # ignored because joint1 is prismatic
                "wrap_q2": True,  # honored because joint2 is revolute
                "exclude_q1": "8..10",
                "exclude_q2": "150..-150",  # wraparound exclusion covers >=150 and <=-150
                "fast": True,
                "clearance_margin": 0.0,
            },
        )
        assert r_sw.status_code == 200, r_sw.get_data(as_text=True)
        job_id = r_sw.get_json()["job_id"]

        final = None
        for _ in range(60):
            rj = client.get(f"/api/jobs/{job_id}")
            assert rj.status_code == 200
            final = rj.get_json()
            if final["status"] in ("done", "error"):
                break
            time.sleep(0.05)

        assert final is not None and final["status"] == "done", final
        p = final["payload"]
        assert p["axes"]["q1_step"] == 2.0
        assert p["axes"]["q2_step"] == 30.0
        assert p["axes"]["q1_wrap"] is False
        assert p["axes"]["q2_wrap"] is True
        assert p["axes"]["q1_excluded"] == [[8.0, 10.0]]
        assert p["axes"]["q2_excluded"] == [[150.0, -150.0]]

        # Rows with q1 in [8, 10] (indices 4, 5) must be 100% colliding
        assert all(v == 1 for v in p["collision_grid"][4])
        assert all(v == 1 for v in p["collision_grid"][5])
        # Cols with q2 in [-180, -150] (indices 0, 1) and [150, 180] (indices 11, 12) must be 100% colliding
        for ix in range(6):
            for it in (0, 1, 11, 12):
                assert p["collision_grid"][ix][it] == 1
        assert any("Excluded range" in lbl for lbl in p["pair_labels"])





def test_assembly_definition_cache_microversion_and_identity() -> None:
    """Sweeps reuse the definition fetched by /api/inspect only while the document microversion is
    unchanged, never across users, and immutable (microversion) refs skip the freshness probe."""
    import json as _json

    import interference_checker.server as srv
    from interference_checker.onshape import parse_onshape_url

    asm, _ = _sample_assembly_payload()

    class _Client:
        def __init__(self) -> None:
            self.def_calls = 0
            self.mv_calls = 0
            self.current_mv = "mv1"

        def get_assembly_definition_bytes(self, ref, **kwargs) -> bytes:
            self.def_calls += 1
            body = dict(asm)
            body["rootAssembly"] = dict(asm["rootAssembly"], documentMicroversion=self.current_mv)
            return _json.dumps(body).encode()

        def get_current_microversion(self, ref) -> str:
            self.mv_calls += 1
            return self.current_mv

    srv._ASM_CACHE.clear()
    ref_w = parse_onshape_url("https://cad.onshape.com/documents/a1b2/w/c3d4/e/e5f6")
    c = _Client()
    a1 = srv._fetch_assembly_json(c, ref_w, "s:alice")
    assert c.def_calls == 1
    a2 = srv._get_assembly_json(c, ref_w, "s:alice")
    assert (c.def_calls, c.mv_calls) == (1, 1)
    assert a2 == a1

    # Another user never sees alice's cached definition.
    srv._get_assembly_json(c, ref_w, "s:bob")
    assert c.def_calls == 2

    # Any document edit (new microversion) forces a fresh fetch.
    c.current_mv = "mv2"
    a3 = srv._get_assembly_json(c, ref_w, "s:alice")
    assert c.def_calls == 3
    assert a3["rootAssembly"]["documentMicroversion"] == "mv2"

    # Immutable microversion refs are reused without probing.
    ref_m = parse_onshape_url("https://cad.onshape.com/documents/a1b2/m/ffff/e/e5f6")
    srv._fetch_assembly_json(c, ref_m, "s:alice")
    probes = c.mv_calls
    srv._get_assembly_json(c, ref_m, "s:alice")
    assert c.mv_calls == probes and c.def_calls == 4

    # Clients without a freshness probe always refetch.
    class _NoProbe:
        def __init__(self) -> None:
            self.def_calls = 0

        def get_assembly_definition_bytes(self, ref, **kwargs) -> bytes:
            self.def_calls += 1
            return _json.dumps(asm).encode()

    np_c = _NoProbe()
    srv._fetch_assembly_json(np_c, ref_w, "apikey")
    srv._get_assembly_json(np_c, ref_w, "apikey")
    assert np_c.def_calls == 2
    assert len(srv._ASM_CACHE) <= srv._ASM_CACHE_MAX
    srv._ASM_CACHE.clear()


def test_job_status_live_preview(tmp_path: Path) -> None:
    import gzip as _gzip
    import json as _json

    import interference_checker.server as srv

    app = create_app(cache_dir=str(tmp_path / "live_cache"))
    client = app.test_client()
    grid = np.array([[-1, 0, 1], [2, -1, 0]], dtype=np.int8)
    srv._JOBS["livejob"] = srv.SweepJob(job_id="livejob", status="sweeping", progress=0.6, live_grid=grid)
    try:
        plain = client.get("/api/jobs/livejob").get_json()
        assert "live" not in plain  # only sent on request

        r = client.get("/api/jobs/livejob?live=1", headers={"Accept-Encoding": "gzip"})
        assert r.headers.get("Content-Encoding") == "gzip"
        body = _json.loads(_gzip.decompress(r.get_data()))
        assert body["live"] == {"shape": [2, 3], "cells": "012301"}
        assert body["status"] == "sweeping"

        r2 = client.get("/api/jobs/livejob?live=1")
        assert r2.get_json()["live"]["cells"] == "012301"
    finally:
        srv._JOBS.pop("livejob", None)


def test_live_preview_shows_excluded_ranges_and_axis_meta(tmp_path: Path) -> None:
    """Excluded cells turn red in the live grid only once the scan reaches them, and `meta=1` returns
    axis values/labels matching the final payload so the panel can draw in the final map's frame."""
    import interference_checker.server as srv

    app = create_app(cache_dir=str(tmp_path / "live_ex_cache"))
    client = app.test_client()
    grid = np.full((2, 3), -1, dtype=np.int8)
    grid[1, 0] = 0
    grid[1, 1] = 0
    ex = np.zeros((2, 3), dtype=bool)
    ex[:, 0] = True
    meta = {"x_values": [0.0, 1.0], "theta_values": [-90.0, 0.0, 90.0], "axes": {"q1_label": "Elev"}}
    srv._JOBS["exjob"] = srv.SweepJob(
        job_id="exjob", status="sweeping", live_grid=grid, live_exclude=ex, live_meta=meta
    )
    try:
        body = client.get("/api/jobs/exjob?live=1").get_json()
        assert body["live"]["cells"] == "000" + "210"  # pending excluded cell stays pending
        assert "meta" not in body["live"]
        assert client.get("/api/jobs/exjob?live=1&meta=1").get_json()["live"]["meta"] == meta
    finally:
        srv._JOBS.pop("exjob", None)

    # End to end: nothing is shown before the scan starts; excluded cells are red once scanned.
    asm, mvs = _sample_assembly_payload()
    seen: list[dict] = []
    orig_sweep = CollisionEngine.sweep

    def spy_sweep(self, *a, **kw):
        job = next(j for j in srv._JOBS.values() if j.live_grid is kw.get("live_grid"))
        url = f"/api/jobs/{job.job_id}?live=1&meta=1"
        seen.append(client.get(url).get_json()["live"])
        res = orig_sweep(self, *a, **kw)
        seen.append(client.get(url).get_json()["live"])
        return res

    with patch("interference_checker.server._make_onshape_client", return_value=_BatchedFakeOnshapeClient(asm, mvs)), \
            patch.object(CollisionEngine, "sweep", spy_sweep):
        r = client.post(
            "/api/sweep",
            json={
                "documentId": "a1b2c3", "workspaceId": "d4e5f6", "elementId": "112233",
                "joint1_mate": "m_slider", "joint2_mate": "m_rev",
                "q1_min": 0.0, "q1_max": 10.0, "q1_steps": 6,
                "q2_min": -180.0, "q2_max": 180.0, "q2_steps": 13,
                "wrap_q2": True, "exclude_q1": "8..10", "exclude_q2": "150..-150", "fast": True,
                "clearance_margin": 0.0,
            },
        )
        job_id = r.get_json()["job_id"]
        final = None
        for _ in range(80):
            final = client.get(f"/api/jobs/{job_id}").get_json()
            if final["status"] in ("done", "error"):
                break
            time.sleep(0.05)
    assert final is not None and final["status"] == "done", final
    assert set(seen[0]["cells"]) == {"0"}  # nothing pre-painted
    live = seen[1]
    assert live["shape"] == [6, 13]
    rows = [live["cells"][i * 13:(i + 1) * 13] for i in range(6)]
    assert rows[4] == rows[5] == "2" * 13
    for row in rows[:4]:
        assert row[0] == row[1] == row[11] == row[12] == "2"
        assert "0" not in row  # every cell scanned
    p = final["payload"]
    assert live["meta"]["x_values"] == p["x_values"]
    assert live["meta"]["theta_values"] == p["theta_values"]
    for k in ("q1_label", "q2_label", "q1_unit", "q2_unit", "q1_wrap", "q2_wrap", "q1_excluded", "q2_excluded"):
        assert live["meta"]["axes"][k] == p["axes"][k], k
