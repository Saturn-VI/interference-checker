"""Tests for Onshape URL parsing, assembly graph grouping, mate extraction, and mesh caching."""

from pathlib import Path
import io
import math
import numpy as np
import pytest
import trimesh

from interference_checker.config import AppConfig
from interference_checker.onshape import (
    inspect_onshape_assembly,
    load_onshape_model,
    parse_onshape_url,
)


def _identity_flat(tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> list[float]:
    m = np.eye(4)
    m[:3, 3] = [tx, ty, tz]
    return m.reshape(-1).tolist()


def _rotated_flat(angle_rad: float, axis, point, tx: float, ty: float, tz: float) -> list[float]:
    import trimesh.transformations as tft

    m = tft.rotation_matrix(angle_rad, axis, point=point) @ np.array(
        [[1, 0, 0, tx], [0, 1, 0, ty], [0, 0, 1, tz], [0, 0, 0, 1]], dtype=np.float64
    )
    return m.reshape(-1).tolist()


def _box_stl_bytes(extents=(0.1, 0.1, 0.1)) -> bytes:
    mesh = trimesh.creation.box(extents=extents)
    buf = io.BytesIO()
    mesh.export(buf, file_type="stl")
    return buf.getvalue()


class _FakeOnshapeClient:
    def __init__(self, assembly_json: dict, mate_values: list[dict]) -> None:
        self._asm = assembly_json
        self._mv = mate_values
        self.stl_downloads = 0

    def get_assembly_definition(self, ref, *, configuration=None, include_non_solids=False):
        return self._asm

    def get_mate_values(self, ref, *, configuration=None):
        return self._mv

    def download_part_stl(self, **kwargs) -> bytes:
        self.stl_downloads += 1
        return _box_stl_bytes()


def _sample_assembly_payload() -> tuple[dict, list[dict]]:
    # Root has:
    # - Chassis Subassembly (inst_chassis) with 2 parts: frame + bumper
    # - Elevator Carriage part (inst_elev)
    # - Arm Tube part (inst_arm) + Arm Claw part (inst_claw) fastened to inst_arm
    # Mates:
    # - Slider ("Elevator Slider") between inst_elev and [inst_chassis, p_frame]
    # - Revolute ("Arm Pivot") between inst_arm and inst_elev
    # - Fastened ("Claw Mount") between inst_claw and inst_arm
    asm = {
        "rootAssembly": {
            "documentId": "doc1",
            "documentMicroversion": "mv1",
            "elementId": "asm1",
            "instances": [
                {
                    "id": "inst_chassis",
                    "name": "Chassis Subassembly <1>",
                    "type": "Assembly",
                    "documentId": "doc1",
                    "documentMicroversion": "mv1",
                    "elementId": "sub_chassis",
                },
                {
                    "id": "inst_elev",
                    "name": "Elevator Carriage <1>",
                    "type": "Part",
                    "documentId": "doc1",
                    "documentMicroversion": "mv1",
                    "elementId": "ps1",
                    "partId": "P_ELEV",
                },
                {
                    "id": "inst_arm",
                    "name": "Arm Tube <1>",
                    "type": "Part",
                    "documentId": "doc1",
                    "documentMicroversion": "mv1",
                    "elementId": "ps1",
                    "partId": "P_ARM",
                },
                {
                    "id": "inst_claw",
                    "name": "Arm Claw <1>",
                    "type": "Part",
                    "documentId": "doc1",
                    "documentMicroversion": "mv1",
                    "elementId": "ps1",
                    "partId": "P_ARM",  # Same partId as arm tube to test deduplication!
                },
            ],
            "occurrences": [
                {"path": ["inst_chassis"], "transform": _identity_flat(0, 0, 0), "fixed": True},
                {"path": ["inst_chassis", "p_frame"], "transform": _identity_flat(0, 0, 0.1), "fixed": True},
                {"path": ["inst_chassis", "p_bumper"], "transform": _identity_flat(0.4, 0, 0.1), "fixed": False},
                {"path": ["inst_elev"], "transform": _identity_flat(0.05, 0, 0.30), "fixed": False},
                # Arm rotated +20 deg about the Arm Pivot axis (0, -1, 0) through (0.10, 0, 0.30)
                {
                    "path": ["inst_arm"],
                    "transform": _rotated_flat(math.radians(20.0), [0, -1, 0], [0.10, 0, 0.30], 0.30, 0, 0.30),
                    "fixed": False,
                },
                {"path": ["inst_claw"], "transform": _identity_flat(0.55, 0, 0.30), "fixed": False},
            ],
            "features": [
                {
                    "id": "m_slider",
                    "featureType": "mate",
                    "suppressed": False,
                    "featureData": {
                        "name": "Elevator Slider",
                        "mateType": "SLIDER",
                        "matedEntities": [
                            {
                                "matedOccurrence": ["inst_elev"],
                                "matedCS": {
                                    "origin": [0.0, 0.0, 0.0],
                                    "xAxis": [1.0, 0.0, 0.0],
                                    "yAxis": [0.0, 1.0, 0.0],
                                    "zAxis": [0.0, 0.0, 1.0],
                                },
                            },
                            {
                                "matedOccurrence": ["inst_chassis", "p_frame"],
                                "matedCS": {
                                    "origin": [0.0, 0.0, 0.0],
                                    "xAxis": [1.0, 0.0, 0.0],
                                    "yAxis": [0.0, 1.0, 0.0],
                                    "zAxis": [0.0, 0.0, 1.0],
                                },
                            },
                        ],
                    },
                },
                {
                    "id": "m_rev",
                    "featureType": "mate",
                    "suppressed": False,
                    "featureData": {
                        "name": "Arm Pivot",
                        "mateType": "REVOLUTE",
                        "matedEntities": [
                            {
                                "matedOccurrence": ["inst_arm"],
                                "matedCS": {
                                    "origin": [-0.20, 0.0, 0.0],
                                    "xAxis": [1.0, 0.0, 0.0],
                                    "yAxis": [0.0, 0.0, 1.0],
                                    "zAxis": [0.0, -1.0, 0.0],
                                },
                            },
                            {
                                "matedOccurrence": ["inst_elev"],
                                "matedCS": {
                                    "origin": [0.05, 0.0, 0.0],
                                    "xAxis": [1.0, 0.0, 0.0],
                                    "yAxis": [0.0, 0.0, 1.0],
                                    "zAxis": [0.0, -1.0, 0.0],
                                },
                            },
                        ],
                    },
                },
                {
                    "id": "m_fast",
                    "featureType": "mate",
                    "suppressed": False,
                    "featureData": {
                        "name": "Claw Mount",
                        "mateType": "FASTENED",
                        "matedEntities": [
                            {"matedOccurrence": ["inst_claw"]},
                            {"matedOccurrence": ["inst_arm"]},
                        ],
                    },
                },
            ],
        },
        "subAssemblies": [
            {
                "documentId": "doc1",
                "documentMicroversion": "mv1",
                "elementId": "sub_chassis",
                "instances": [
                    {
                        "id": "p_frame",
                        "name": "Frame <1>",
                        "type": "Part",
                        "documentId": "doc1",
                        "documentMicroversion": "mv1",
                        "elementId": "ps_ch",
                        "partId": "P_FRAME",
                    },
                    {
                        "id": "p_bumper",
                        "name": "Front Bumper <1>",
                        "type": "Part",
                        "documentId": "doc1",
                        "documentMicroversion": "mv1",
                        "elementId": "ps_ch",
                        "partId": "P_BUMPER",
                    },
                ],
                "features": [],
            }
        ],
        "parts": [
            {"documentId": "doc1", "elementId": "ps_ch", "partId": "P_FRAME", "bodyType": "solid"},
            {"documentId": "doc1", "elementId": "ps_ch", "partId": "P_BUMPER", "bodyType": "solid"},
            {"documentId": "doc1", "elementId": "ps1", "partId": "P_ELEV", "bodyType": "solid"},
            {"documentId": "doc1", "elementId": "ps1", "partId": "P_ARM", "bodyType": "solid"},
        ],
    }
    # Geometrically consistent with the mated CS frames above (elevator 0.20 m above the frame).
    mate_values = [
        {"mateId": "m_slider", "mateName": "Elevator Slider", "translationZ": 0.20},
        {"mateId": "m_rev", "mateName": "Arm Pivot", "rotationZ": math.radians(20.0)},
    ]
    return asm, mate_values


def test_parse_onshape_url() -> None:
    ref = parse_onshape_url(
        "https://cad.onshape.com/documents/abcdef0123456789abcdef01/w/111122223333444455556666/e/999988887777666655554444"
    )
    assert ref.base_url == "https://cad.onshape.com"
    assert ref.did == "abcdef0123456789abcdef01"
    assert ref.wvm == "w"
    assert ref.wvmid == "111122223333444455556666"
    assert ref.eid == "999988887777666655554444"

    with pytest.raises(ValueError):
        parse_onshape_url("https://example.com/not-onshape")


def test_inspect_and_load_onshape_assembly(tmp_path: Path) -> None:
    asm, mvs = _sample_assembly_payload()
    client = _FakeOnshapeClient(asm, mvs)

    cfg = AppConfig(source="onshape")
    cfg.onshape.url = "https://cad.onshape.com/documents/a1b2/w/c3d4/e/e5f6"
    cfg.onshape.cache_dir = str(tmp_path / "cache")

    insp = inspect_onshape_assembly(cfg, client=client)
    assert insp.elevator_mate is not None and insp.elevator_mate.name == "Elevator Slider"
    assert insp.arm_mate is not None and insp.arm_mate.name == "Arm Pivot"
    assert insp.kinematics is not None
    assert np.allclose(insp.kinematics.elevator_axis, [0.0, 0.0, 1.0])
    # Arm pivot = inst_elev transform (0.05, 0, 0.30) + matedCS origin (0.05, 0, 0) = (0.10, 0, 0.30)
    assert np.allclose(insp.kinematics.arm_pivot, [0.10, 0.0, 0.30])
    assert np.allclose(insp.kinematics.arm_axis, [0.0, -1.0, 0.0])
    assert np.isclose(insp.kinematics.initial_x_m, 0.20)
    assert np.isclose(insp.kinematics.initial_theta_rad, math.radians(20.0))
    # Locally derived mate values match the (slow) server-side /matevalues path
    insp_api = inspect_onshape_assembly(cfg, client=client, fetch_mate_values=True)
    assert np.isclose(insp_api.kinematics.initial_x_m, insp.kinematics.initial_x_m, atol=1e-12)
    assert np.isclose(insp_api.kinematics.initial_theta_rad, insp.kinematics.initial_theta_rad, atol=1e-12)

    groups = {occ.full_name: occ.group for occ in insp.occurrences}
    assert groups["Chassis Subassembly <1> / Frame <1>"] == "static"
    assert groups["Chassis Subassembly <1> / Front Bumper <1>"] == "static"
    assert groups["Elevator Carriage <1>"] == "elevator"
    assert groups["Arm Tube <1>"] == "arm"
    assert groups["Arm Claw <1>"] == "arm"

    # First load downloads 4 unique parts (P_ARM shared by 2 occurrences -> deduplicated!)
    model1, _ = load_onshape_model(cfg, client=client)
    assert len(model1.parts) == 5
    assert client.stl_downloads == 4

    # Second load hits disk cache -> 0 new downloads!
    model2, _ = load_onshape_model(cfg, client=client)
    assert len(model2.parts) == 5
    assert client.stl_downloads == 4


def _box_tessellated_body(part_id: str, extents=(0.1, 0.1, 0.1)) -> dict:
    mesh = trimesh.creation.box(extents=extents)
    facets = []
    for tri in mesh.triangles:
        facets.append(
            {
                "vertices": [
                    {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}
                    for v in tri
                ]
            }
        )
    return {"id": part_id, "faces": [{"facets": facets}]}


class _BatchedFakeOnshapeClient(_FakeOnshapeClient):
    def __init__(self, assembly_json: dict, mate_values: list[dict]) -> None:
        super().__init__(assembly_json, mate_values)
        self.partstudio_batch_calls = 0
        self.single_part_tess_calls = 0

    def download_partstudio_tessellated_faces(self, *, eid: str, **kwargs) -> dict:
        self.partstudio_batch_calls += 1
        if eid == "ps_ch":
            return {
                "bodies": [
                    _box_tessellated_body("P_FRAME"),
                    _box_tessellated_body("P_BUMPER"),
                ]
            }
        if eid == "ps1":
            return {
                "bodies": [
                    _box_tessellated_body("P_ELEV"),
                    _box_tessellated_body("P_ARM"),
                ]
            }
        return {"bodies": []}

    def download_part_tessellated_faces(self, *, part_id: str, **kwargs) -> dict:
        self.single_part_tess_calls += 1
        return {"bodies": [_box_tessellated_body(part_id)]}


def test_batched_partstudio_tessellatedfaces_export(tmp_path: Path) -> None:
    asm, mvs = _sample_assembly_payload()
    client = _BatchedFakeOnshapeClient(asm, mvs)

    cfg = AppConfig(source="onshape")
    cfg.onshape.url = "https://cad.onshape.com/documents/a1b2/w/c3d4/e/e5f6"
    cfg.onshape.cache_dir = str(tmp_path / "cache_batch")
    cfg.onshape.batch_partstudio_export = True

    # 4 unique parts live in 2 Part Studios (ps_ch: P_FRAME+P_BUMPER, ps1: P_ELEV+P_ARM)
    # -> Only 2 batched API calls total, 0 STL downloads!
    model1, _ = load_onshape_model(cfg, client=client)
    assert len(model1.parts) == 5
    assert client.partstudio_batch_calls == 2
    assert client.single_part_tess_calls == 0
    assert client.stl_downloads == 0
    for p in model1.parts:
        assert len(p.mesh.faces) == 12

    # Second load hits disk cache -> 0 new API calls!
    model2, _ = load_onshape_model(cfg, client=client)
    assert len(model2.parts) == 5
    assert client.partstudio_batch_calls == 2
    assert client.stl_downloads == 0


def test_tessellated_body_formats_and_mem_cache_invalidation(tmp_path: Path) -> None:
    from interference_checker.onshape import (
        _mem_cache_get,
        _mem_cache_put,
        _tessellated_body_to_trimesh,
        clear_mesh_cache,
    )

    box = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
    verts = box.vertices
    faces = box.faces

    # 1) Indexed dict facetPoints + indices
    m_idx_dict = _tessellated_body_to_trimesh(
        {
            "id": "b1",
            "facetPoints": [{"x": float(v[0]), "y": float(v[1]), "z": float(v[2])} for v in verts],
            "faces": [{"facets": [{"indices": [int(a), int(b), int(c)]} for a, b, c in faces]}],
        }
    )
    assert len(m_idx_dict.faces) == len(faces)

    # 2) Flat numeric fallback_points + indices
    m_idx_flat = _tessellated_body_to_trimesh(
        {"id": "b2", "faces": [{"facets": [{"indices": [int(a), int(b), int(c)]} for a, b, c in faces]}]},
        fallback_points=verts.reshape(-1).tolist(),
    )
    assert len(m_idx_flat.faces) == len(faces)

    # 3) List-of-lists explicit vertices
    m_vtx_list = _tessellated_body_to_trimesh(
        {
            "id": "b3",
            "faces": [
                {
                    "facets": [
                        {"vertices": [verts[a].tolist(), verts[b].tolist(), verts[c].tolist()]}
                        for a, b, c in faces
                    ]
                }
            ],
        }
    )
    assert len(m_vtx_list.faces) == len(faces)

    # 4) In-memory STL cache hit & invalidation when file changes on disk
    clear_mesh_cache()
    stl_path = tmp_path / "part.stl"
    stl_path.write_bytes(_box_stl_bytes((0.1, 0.1, 0.1)))
    assert _mem_cache_get(stl_path) is None
    _mem_cache_put(stl_path, box)
    assert _mem_cache_get(stl_path) is box

    # Rewrite file with different content/size -> cache must miss!
    big_box = trimesh.creation.icosphere(subdivisions=2)
    buf = io.BytesIO()
    big_box.export(buf, file_type="stl")
    stl_path.write_bytes(buf.getvalue())
    assert _mem_cache_get(stl_path) is None
    clear_mesh_cache()




# ---------------------------------------------------------------------------
# Local mate values / limits from the assembly definition (no /matevalues or /features calls)
# ---------------------------------------------------------------------------


def _cs_dict(frame: np.ndarray) -> dict:
    return {
        "origin": frame[:3, 3].tolist(),
        "xAxis": frame[:3, 0].tolist(),
        "yAxis": frame[:3, 1].tolist(),
        "zAxis": frame[:3, 2].tolist(),
    }


def _random_rigid(rng: np.random.Generator) -> np.ndarray:
    import trimesh.transformations as tft

    m = tft.random_rotation_matrix(rng.random(3))
    m[:3, 3] = rng.uniform(-1.0, 1.0, 3)
    return m


@pytest.mark.parametrize("seed", range(5))
def test_derive_mate_values_matches_constructed_pose(seed: int) -> None:
    """Build two occurrences whose mated CS frames differ by exactly (translationZ=d, rotationZ=theta)
    and check the locally derived values recover them for every movable mate type, incl. near +-pi."""
    import trimesh.transformations as tft

    from interference_checker.onshape import _derive_mate_values

    rng = np.random.default_rng(seed)
    for theta in (rng.uniform(-math.pi, math.pi), math.pi - 1e-6, -math.pi + 1e-6, 0.0):
        d = float(rng.uniform(-0.5, 0.5))
        occ0, occ1 = _random_rigid(rng), _random_rigid(rng)
        cs1_local = _random_rigid(rng)
        world1 = occ1 @ cs1_local
        world0 = world1 @ tft.rotation_matrix(theta, [0, 0, 1]) @ tft.translation_matrix([0, 0, d])
        cs0_local = np.linalg.inv(occ0) @ world0
        ents = [
            {"matedOccurrence": ["a"], "matedCS": _cs_dict(cs0_local)},
            {"matedOccurrence": ["b"], "matedCS": _cs_dict(cs1_local)},
        ]
        occs = {("p", "a"): occ0, ("p", "b"): occ1}
        tz, rz = _derive_mate_values("CYLINDRICAL", ents, ("p",), occs)
        assert math.isclose(tz, d, abs_tol=1e-9)
        assert math.isclose(math.remainder(rz - theta, 2 * math.pi), 0.0, abs_tol=1e-9)
        assert _derive_mate_values("SLIDER", ents, ("p",), occs)[1] is None
        assert _derive_mate_values("REVOLUTE", ents, ("p",), occs)[0] is None
        assert _derive_mate_values("FASTENED", ents, ("p",), occs) == (None, None)
        assert _derive_mate_values("SLIDER", ents[:1], ("p",), occs) == (None, None)


class _CountingClient(_FakeOnshapeClient):
    def __init__(self, assembly_json: dict, mate_values: list[dict]) -> None:
        super().__init__(assembly_json, mate_values)
        self.calls: list[str] = []
        self.features_payload: dict = {"features": []}

    def get_assembly_definition(self, ref, **kwargs):
        self.calls.append("definition")
        return self._asm

    def get_mate_values(self, ref, **kwargs):
        self.calls.append("matevalues")
        return self._mv

    def get_assembly_features(self, **kwargs):
        self.calls.append("features")
        return self.features_payload


def test_inspect_uses_one_api_call_with_definition_limits_and_rigid_rule() -> None:
    import copy

    asm, mvs = _sample_assembly_payload()
    asm = copy.deepcopy(asm)
    feats = asm["rootAssembly"]["features"]
    feats[0]["featureData"]["mateLimits"] = {"limitZMin": -0.6, "limitZMax": 0.01}
    feats[1]["featureData"]["mateLimits"] = {"limitAxialZMin": -1.0}
    feats[2]["featureData"]["mateLimits"] = {}
    # A revolute mate inside a RIGID subassembly: /matevalues omits these, so must we.
    sub = asm["subAssemblies"][0]
    sub["isRigid"] = True
    sub["features"] = [
        {
            "id": "m_sub_rev",
            "featureType": "mate",
            "suppressed": False,
            "featureData": {
                "name": "Bumper Hinge",
                "mateType": "REVOLUTE",
                "mateLimits": {},
                "matedEntities": [
                    {"matedOccurrence": ["p_bumper"], "matedCS": _cs_dict(np.eye(4))},
                    {"matedOccurrence": ["p_frame"], "matedCS": _cs_dict(np.eye(4))},
                ],
            },
        }
    ]

    client = _CountingClient(asm, mvs)
    cfg = AppConfig(source="onshape")
    cfg.onshape.url = "https://cad.onshape.com/documents/a1b2/w/c3d4/e/e5f6"
    insp = inspect_onshape_assembly(cfg, client=client, fetch_mate_limits=True)
    assert client.calls == ["definition"]

    by_name = {m.name: m for m in insp.mates}
    assert (by_name["Elevator Slider"].limit_min_si, by_name["Elevator Slider"].limit_max_si) == (-0.6, 0.01)
    assert (by_name["Arm Pivot"].limit_min_si, by_name["Arm Pivot"].limit_max_si) == (-1.0, None)
    assert np.isclose(by_name["Elevator Slider"].translation_z, 0.20)
    assert np.isclose(by_name["Arm Pivot"].rotation_z, math.radians(20.0))
    assert by_name["Bumper Hinge"].rotation_z is None  # rigid ancestor -> no value, like /matevalues

    # Making the subassembly flexible exposes its value.
    sub["isRigid"] = False
    insp_flex = inspect_onshape_assembly(cfg, client=_CountingClient(asm, mvs))
    assert {m.name: m for m in insp_flex.mates}["Bumper Hinge"].rotation_z == 0.0

    # Pre-fetched definition -> zero API calls.
    c0 = _CountingClient(asm, mvs)
    inspect_onshape_assembly(cfg, client=c0, fetch_mate_limits=True, assembly_json=asm)
    assert c0.calls == []


def test_inspect_falls_back_to_features_without_definition_limits() -> None:
    asm, mvs = _sample_assembly_payload()  # no `mateLimits` keys at all (older payload shape)
    client = _CountingClient(asm, mvs)
    client.features_payload = {
        "features": [
            {
                "featureId": "m_slider",
                "parameters": [
                    {"parameterId": "mateType", "value": "SLIDER"},
                    {"parameterId": "limitsEnabled", "value": True},
                    {"parameterId": "limitZMin", "isNull": False, "expression": "-25 in", "value": 0.0},
                    {"parameterId": "limitZMax", "isNull": False, "expression": "0 in", "value": 0.0},
                ],
            }
        ]
    }
    cfg = AppConfig(source="onshape")
    cfg.onshape.url = "https://cad.onshape.com/documents/a1b2/w/c3d4/e/e5f6"
    insp = inspect_onshape_assembly(cfg, client=client, fetch_mate_limits=True)
    assert client.calls == ["definition", "features"]
    slider = next(m for m in insp.mates if m.name == "Elevator Slider")
    assert np.isclose(slider.limit_min_si, -0.635) and np.isclose(slider.limit_max_si, 0.0)
