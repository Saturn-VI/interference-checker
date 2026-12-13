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
                {"path": ["inst_arm"], "transform": _identity_flat(0.30, 0, 0.30), "fixed": False},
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
    mate_values = [
        {"mateId": "m_slider", "mateName": "Elevator Slider", "translationZ": 0.15},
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
    assert np.isclose(insp.kinematics.initial_x_m, 0.15)
    assert np.isclose(insp.kinematics.initial_theta_rad, math.radians(20.0))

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


