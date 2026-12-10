"""Onshape REST API client, assembly parser, mate kinematics extractor, and mesh loader."""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse
import hashlib
import io
import os
import re
import time

import numpy as np
import requests
import trimesh

from .collision import GroupName, PartMesh, RobotModel
from .config import AppConfig, angle_to_radians, length_to_meters
from .kinematics import ElevatorArmKinematics


_ONSHAPE_URL_RE = re.compile(
    r"/documents/(?P<did>[0-9a-fA-F]+)/(?P<wvm>[wvm])/(?P<wvmid>[0-9a-fA-F]+)/e/(?P<eid>[0-9a-fA-F]+)"
)


@dataclass(frozen=True)
class OnshapeDocumentRef:
    base_url: str
    did: str
    wvm: str
    wvmid: str
    eid: str


def parse_onshape_url(url: str, default_base_url: str = "https://cad.onshape.com") -> OnshapeDocumentRef:
    """Parse an Onshape document/assembly URL into `(base_url, did, wvm, wvmid, eid)`."""
    parsed = urlparse(url.strip())
    match = _ONSHAPE_URL_RE.search(parsed.path)
    if not match:
        raise ValueError(
            f"Could not parse Onshape URL: '{url}'. Expected format like "
            "'https://cad.onshape.com/documents/<did>/w/<wid>/e/<eid>'."
        )
    base = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else default_base_url
    return OnshapeDocumentRef(
        base_url=base.rstrip("/"),
        did=match.group("did"),
        wvm=match.group("wvm"),
        wvmid=match.group("wvmid"),
        eid=match.group("eid"),
    )


def _load_dotenv_if_present(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


class OnshapeAPIError(RuntimeError):
    """Raised when an Onshape REST API call fails."""


class OnshapeClient:
    """Minimal, reliable Onshape REST API v6 client with safe 307 redirect handling."""

    def __init__(
        self,
        access_key: str | None = None,
        secret_key: str | None = None,
        base_url: str = "https://cad.onshape.com",
        timeout: float = 60.0,
    ) -> None:
        _load_dotenv_if_present()
        self.access_key = access_key or os.environ.get("ONSHAPE_ACCESS_KEY", "")
        self.secret_key = secret_key or os.environ.get("ONSHAPE_SECRET_KEY", "")
        if not self.access_key or not self.secret_key:
            raise OnshapeAPIError(
                "Onshape API credentials not found. Set ONSHAPE_ACCESS_KEY and "
                "ONSHAPE_SECRET_KEY environment variables (or add them to a .env file)."
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._base_host = urlparse(self.base_url).hostname or "cad.onshape.com"
        self._session = requests.Session()
        self._session.auth = (self.access_key, self.secret_key)

    def _is_trusted_redirect_host(self, url: str) -> bool:
        host = (urlparse(url).hostname or "").lower()
        base_host = self._base_host.lower()
        return host == base_host or host.endswith(".onshape.com")

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        accept: str = "application/json",
        max_retries: int = 4,
    ) -> requests.Response:
        url = path if path.startswith("http") else f"{self.base_url}{path}"
        headers = {"Accept": accept}

        for attempt in range(max_retries + 1):
            resp = requests.request(
                method,
                url,
                params=params,
                headers=headers,
                auth=(self.access_key, self.secret_key),
                timeout=self.timeout,
                allow_redirects=False,
            )

            # Follow up to 5 redirects while preserving Basic Auth for Onshape hosts.
            redirects = 0
            while resp.status_code in (301, 302, 303, 307, 308) and "Location" in resp.headers:
                redirects += 1
                if redirects > 5:
                    raise OnshapeAPIError(f"Too many redirects requesting {url}")
                target = resp.headers["Location"]
                auth = (
                    (self.access_key, self.secret_key)
                    if self._is_trusted_redirect_host(target)
                    else None
                )
                resp = requests.get(
                    target,
                    headers=headers,
                    auth=auth,
                    timeout=self.timeout,
                    allow_redirects=False,
                )

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else (0.5 * (2**attempt))
                time.sleep(min(delay, 10.0))
                continue

            if resp.status_code >= 400:
                snippet = resp.text[:400] if resp.text else ""
                raise OnshapeAPIError(
                    f"Onshape API {method} {path} failed with HTTP {resp.status_code}: {snippet}"
                )
            return resp

        raise OnshapeAPIError(f"Onshape API {method} {path} failed after {max_retries} retries")

    def get_assembly_definition(
        self,
        ref: OnshapeDocumentRef,
        *,
        configuration: str | None = None,
        include_non_solids: bool = False,
    ) -> dict[str, Any]:
        path = f"/api/v6/assemblies/d/{ref.did}/{ref.wvm}/{ref.wvmid}/e/{ref.eid}"
        params: dict[str, Any] = {
            "includeMateFeatures": "true",
            "includeMateConnectors": "true",
            "includeNonSolids": "true" if include_non_solids else "false",
        }
        if configuration:
            params["configuration"] = configuration
        return self._request("GET", path, params=params).json()

    def get_mate_values(
        self,
        ref: OnshapeDocumentRef,
        *,
        configuration: str | None = None,
    ) -> list[dict[str, Any]]:
        path = f"/api/v6/assemblies/d/{ref.did}/{ref.wvm}/{ref.wvmid}/e/{ref.eid}/matevalues"
        params: dict[str, Any] = {}
        if configuration:
            params["configuration"] = configuration
        try:
            data = self._request("GET", path, params=params).json()
            return list(data.get("mateValues", []))
        except OnshapeAPIError:
            # Some read-only / version contexts may not return matevalues; caller falls back to 0.
            return []

    def download_partstudio_tessellated_faces(
        self,
        *,
        did: str,
        wvm: str,
        wvmid: str,
        eid: str,
        configuration: str | None = None,
        link_document_id: str | None = None,
        angle_tolerance: float = 0.1,
        chord_tolerance: float = 0.002,
    ) -> dict[str, Any]:
        """Batch-fetch tessellated faces for all parts in a Part Studio in 1 API call (no 307 redirect)."""
        path = f"/api/v6/partstudios/d/{did}/{wvm}/{wvmid}/e/{eid}/tessellatedfaces"
        params: dict[str, Any] = {
            "angleTolerance": angle_tolerance,
            "chordTolerance": chord_tolerance,
            "outputVertexNormals": "false",
            "outputFacetNormals": "false",
            "outputFaceAppearances": "false",
        }
        if configuration:
            params["configuration"] = configuration
        if link_document_id and link_document_id != did:
            params["linkDocumentId"] = link_document_id
        return self._request("GET", path, params=params, accept="application/json").json()

    def download_part_tessellated_faces(
        self,
        *,
        did: str,
        wvm: str,
        wvmid: str,
        eid: str,
        part_id: str,
        configuration: str | None = None,
        link_document_id: str | None = None,
        angle_tolerance: float = 0.1,
        chord_tolerance: float = 0.002,
    ) -> dict[str, Any]:
        """Fetch tessellated faces for a single part in 1 API call (no 307 redirect)."""
        encoded_pid = quote(part_id, safe="")
        path = f"/api/v6/parts/d/{did}/{wvm}/{wvmid}/e/{eid}/partid/{encoded_pid}/tessellatedfaces"
        params: dict[str, Any] = {
            "angleTolerance": angle_tolerance,
            "chordTolerance": chord_tolerance,
            "outputVertexNormals": "false",
            "outputFacetNormals": "false",
            "outputFaceAppearances": "false",
        }
        if configuration:
            params["configuration"] = configuration
        if link_document_id and link_document_id != did:
            params["linkDocumentId"] = link_document_id
        return self._request("GET", path, params=params, accept="application/json").json()

    def download_part_stl(
        self,
        *,
        did: str,
        wvm: str,
        wvmid: str,
        eid: str,
        part_id: str,
        configuration: str | None = None,
        link_document_id: str | None = None,
        angle_tolerance: float = 0.1,
        chord_tolerance: float = 0.002,
    ) -> bytes:
        encoded_pid = quote(part_id, safe="")
        path = f"/api/v6/parts/d/{did}/{wvm}/{wvmid}/e/{eid}/partid/{encoded_pid}/stl"
        params: dict[str, Any] = {
            "mode": "binary",
            "units": "meter",
            "angleTolerance": angle_tolerance,
            "chordTolerance": chord_tolerance,
        }
        if configuration:
            params["configuration"] = configuration
        if link_document_id and link_document_id != did:
            params["linkDocumentId"] = link_document_id
        resp = self._request(
            "GET",
            path,
            params=params,
            accept="application/octet-stream",
        )
        return resp.content


@dataclass
class MateInfo:
    mate_id: str
    name: str
    mate_type: str
    suppressed: bool
    occurrences: list[tuple[str, ...]]
    world_origin: np.ndarray | None = None
    world_z_axis: np.ndarray | None = None
    translation_z: float | None = None
    rotation_z: float | None = None
    scope_prefix: tuple[str, ...] = ()
    scope_name: str = "<ROOT>"


@dataclass
class LeafOccurrence:
    path: tuple[str, ...]
    full_name: str
    instance_name: str
    did: str
    wvm: str
    wvmid: str
    eid: str
    part_id: str
    configuration: str | None
    transform: np.ndarray
    fixed: bool
    hidden: bool
    is_standard_content: bool
    group: GroupName = "static"


@dataclass
class AssemblyInspection:
    mates: list[MateInfo]
    occurrences: list[LeafOccurrence]
    elevator_mate: MateInfo | None
    arm_mate: MateInfo | None
    kinematics: ElevatorArmKinematics | None
    warnings: list[str] = field(default_factory=list)


def _row_major_4x4(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size != 16:
        raise ValueError(f"Expected 16-element transform, got {arr.size}")
    return arr.reshape((4, 4))


def _mated_cs_to_world(
    mated_cs: dict[str, Any], occ_transform: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    origin_local = np.asarray(mated_cs["origin"], dtype=np.float64).reshape(3)
    z_local = np.asarray(mated_cs["zAxis"], dtype=np.float64).reshape(3)
    origin_h = occ_transform @ np.array([origin_local[0], origin_local[1], origin_local[2], 1.0])
    z_world = occ_transform[:3, :3] @ z_local
    norm = float(np.linalg.norm(z_world))
    if norm > 1e-12:
        z_world = z_world / norm
    return origin_h[:3], z_world


def _matches_pattern_list(text: str, patterns: list[str]) -> bool:
    low = text.lower()
    for pat in patterns:
        p = pat.lower()
        if fnmatch(low, p) or p in low:
            return True
    return False


def _find_mate_by_name(mates: list[MateInfo], query: str, preferred_types: set[str]) -> MateInfo | None:
    active = [m for m in mates if not m.suppressed]
    # Prefer shallower scopes (root mates first, then direct subassembly mates, etc.).
    ordered = sorted(active, key=lambda m: (len(m.scope_prefix), m.name.lower()))
    if query:
        q = query.strip().lower()
        # 1) Exact match by mate_id
        for m in ordered:
            if m.mate_id.lower() == q:
                return m
        # 2) Exact match by mate name (preferring preferred_types first, then shallower scope)
        for m in ordered:
            if m.name.lower() == q and m.mate_type.upper() in preferred_types:
                return m
        for m in ordered:
            if m.name.lower() == q:
                return m
        # 3) Match against "<scope> / <name>" or substring of name
        for m in ordered:
            scoped = f"{m.scope_name} / {m.name}".lower()
            if q in scoped and m.mate_type.upper() in preferred_types:
                return m
        for m in ordered:
            scoped = f"{m.scope_name} / {m.name}".lower()
            if q in scoped:
                return m
        movable = [m for m in ordered if m.mate_type.upper() != "FASTENED"]
        raise ValueError(
            f"Mate '{query}' not found in assembly. Available movable mates: "
            + ", ".join(f"[{m.scope_name}] {m.name} ({m.mate_type})" for m in movable[:20])
        )

    # Auto-detect if there is a single candidate at root, or globally across the assembly.
    root_candidates = [
        m for m in ordered if len(m.scope_prefix) == 0 and m.mate_type.upper() in preferred_types
    ]
    if len(root_candidates) == 1:
        return root_candidates[0]
    all_candidates = [m for m in ordered if m.mate_type.upper() in preferred_types]
    if len(all_candidates) == 1:
        return all_candidates[0]
    return None


def _parse_assembly_structure(
    assembly_json: dict[str, Any],
    mate_values: list[dict[str, Any]],
    *,
    include_hidden: bool = False,
    include_standard_content: bool = False,
) -> tuple[list[LeafOccurrence], list[MateInfo], dict[tuple[str, ...], np.ndarray], list[tuple[tuple[str, ...], tuple[str, ...]]]]:
    """Parse Onshape getAssemblyDefinition JSON into leaf part occurrences, mates, and rigid links."""
    root = assembly_json["rootAssembly"]
    sub_defs = assembly_json.get("subAssemblies", [])

    # Index subassembly definitions by (did, microversion, eid, configuration) and fallback (did, eid).
    sub_by_exact: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    sub_by_de: dict[tuple[str, str], dict[str, Any]] = {}
    for sa in sub_defs:
        did = sa.get("documentId", "")
        dmv = sa.get("documentMicroversion", "")
        eid = sa.get("elementId", "")
        cfg = sa.get("fullConfiguration") or sa.get("configuration") or ""
        sub_by_exact[(did, dmv, eid, cfg)] = sa
        sub_by_de[(did, eid)] = sa

    # Index part metadata (bodyType, isStandardContent).
    part_meta: dict[tuple[str, str, str], dict[str, Any]] = {}
    for p in assembly_json.get("parts", []):
        key = (p.get("documentId", ""), p.get("elementId", ""), p.get("partId", ""))
        part_meta[key] = p

    # Index occurrences by path tuple.
    occ_map: dict[tuple[str, ...], dict[str, Any]] = {}
    occ_transforms: dict[tuple[str, ...], np.ndarray] = {}
    for occ in root.get("occurrences", []):
        path = tuple(occ.get("path", []))
        occ_map[path] = occ
        occ_transforms[path] = _row_major_4x4(occ["transform"])

    # Mate value lookup keyed by (ownerOccurrencePath, featureId) — Onshape v6 format —
    # with fallback by bare mateId/featureId for simpler/legacy payloads.
    mv_by_scoped_id: dict[tuple[tuple[str, ...], str], dict[str, Any]] = {}
    mv_by_id: dict[str, dict[str, Any]] = {}
    for mv in mate_values:
        fid = str(mv.get("featureId") or mv.get("mateId") or "")
        if not fid:
            continue
        owner_path = tuple(mv.get("ownerOccurrencePath", []))
        mv_by_scoped_id[(owner_path, fid)] = mv
        if fid not in mv_by_id:
            mv_by_id[fid] = mv

    leaves: list[LeafOccurrence] = []
    mates: list[MateInfo] = []
    mate_group_links: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def _collect_features(
        asm_obj: dict[str, Any], prefix: tuple[str, ...], name_prefix: list[str]
    ) -> None:
        scope_label = " / ".join(name_prefix) if name_prefix else "<ROOT>"
        for feat in asm_obj.get("features", []):
            ftype = feat.get("featureType", "")
            suppressed = bool(feat.get("suppressed", False))
            fdata = feat.get("featureData", {})

            if ftype == "mate":
                m_id = str(feat.get("id", ""))
                m_name = str(fdata.get("name", m_id))
                m_type = str(fdata.get("mateType", "UNKNOWN"))
                entities = fdata.get("matedEntities", [])
                occ_paths: list[tuple[str, ...]] = []
                world_origin: np.ndarray | None = None
                world_z: np.ndarray | None = None

                for ent in entities:
                    rel_path = tuple(ent.get("matedOccurrence", []))
                    full_path = prefix + rel_path
                    occ_paths.append(full_path)

                # Prefer world CS from the second matedEntity (typically the parent/fixed reference),
                # falling back to the first entity if needed.
                for idx in (1, 0):
                    if idx < len(entities):
                        ent = entities[idx]
                        full_path = prefix + tuple(ent.get("matedOccurrence", []))
                        mated_cs = ent.get("matedCS")
                        if mated_cs and full_path in occ_transforms:
                            world_origin, world_z = _mated_cs_to_world(
                                mated_cs, occ_transforms[full_path]
                            )
                            break

                mv = mv_by_scoped_id.get((prefix, m_id)) or (
                    mv_by_id.get(m_id) if not prefix else {}
                ) or {}
                mates.append(
                    MateInfo(
                        mate_id=m_id,
                        name=m_name,
                        mate_type=m_type,
                        suppressed=suppressed,
                        occurrences=occ_paths,
                        world_origin=world_origin,
                        world_z_axis=world_z,
                        translation_z=(
                            float(mv["translationZ"])
                            if "translationZ" in mv and mv["translationZ"] is not None
                            else None
                        ),
                        rotation_z=(
                            float(mv["rotationZ"])
                            if "rotationZ" in mv and mv["rotationZ"] is not None
                            else None
                        ),
                        scope_prefix=prefix,
                        scope_name=scope_label,
                    )
                )
            elif ftype == "mateGroup" and not suppressed:
                group_occs = [
                    prefix + tuple(o.get("occurrence", []))
                    for o in fdata.get("occurrences", [])
                    if o.get("occurrence")
                ]
                for i in range(len(group_occs) - 1):
                    mate_group_links.append((group_occs[i], group_occs[i + 1]))

    def _walk(asm_obj: dict[str, Any], path_prefix: tuple[str, ...], name_prefix: list[str]) -> None:
        _collect_features(asm_obj, path_prefix, name_prefix)

        for inst in asm_obj.get("instances", []):
            if inst.get("suppressed", False):
                continue
            inst_id = str(inst["id"])
            inst_name = str(inst.get("name", inst_id))
            inst_type = str(inst.get("type", ""))
            cur_path = path_prefix + (inst_id,)
            cur_names = name_prefix + [inst_name]

            if inst_type == "Assembly":
                did = inst.get("documentId", "")
                dmv = inst.get("documentMicroversion", "")
                eid = inst.get("elementId", "")
                cfg = inst.get("fullConfiguration") or inst.get("configuration") or ""
                sub = sub_by_exact.get((did, dmv, eid, cfg)) or sub_by_de.get((did, eid))
                if sub is not None:
                    _walk(sub, cur_path, cur_names)
            elif inst_type == "Part":
                occ = occ_map.get(cur_path)
                if occ is None:
                    continue
                hidden = bool(occ.get("hidden", False))
                if hidden and not include_hidden:
                    continue

                did = str(inst.get("documentId", root.get("documentId", "")))
                eid = str(inst.get("elementId", ""))
                part_id = str(inst.get("partId", ""))
                meta = part_meta.get((did, eid, part_id), {})
                is_std = bool(inst.get("isStandardContent", meta.get("isStandardContent", False)))
                if is_std and not include_standard_content:
                    continue
                body_type = str(meta.get("bodyType", "solid")).lower()
                if body_type not in ("solid", ""):
                    continue

                if inst.get("documentMicroversion"):
                    wvm, wvmid = "m", str(inst["documentMicroversion"])
                elif inst.get("documentVersion"):
                    wvm, wvmid = "v", str(inst["documentVersion"])
                else:
                    wvm, wvmid = "m", str(root.get("documentMicroversion", ""))

                cfg = inst.get("fullConfiguration") or inst.get("configuration")
                if cfg == "default":
                    cfg = None

                leaves.append(
                    LeafOccurrence(
                        path=cur_path,
                        full_name=" / ".join(cur_names),
                        instance_name=inst_name,
                        did=did,
                        wvm=wvm,
                        wvmid=wvmid,
                        eid=eid,
                        part_id=part_id,
                        configuration=cfg,
                        transform=occ_transforms[cur_path],
                        fixed=bool(occ.get("fixed", False)),
                        hidden=hidden,
                        is_standard_content=is_std,
                    )
                )

    _walk(root, (), [])
    return leaves, mates, occ_transforms, mate_group_links


def _assign_groups(
    leaves: list[LeafOccurrence],
    all_occurrence_paths: set[tuple[str, ...]],
    mates: list[MateInfo],
    mate_group_links: list[tuple[tuple[str, ...], tuple[str, ...]]],
    elevator_mate: MateInfo | None,
    arm_mate: MateInfo | None,
    *,
    static_patterns: list[str],
    elevator_patterns: list[str],
    arm_patterns: list[str],
) -> list[str]:
    """Partition leaf parts into static / elevator / arm via kinematic graph + pattern overrides.

    The connectivity graph is built over ALL assembly occurrence paths (including hidden parts
    and standard content fasteners) so mates bridged through bolts/bearings/hidden references
    keep kinematic groups intact even when those bridge parts are excluded from collision checks.
    """
    warnings: list[str] = []
    leaf_paths = [lf.path for lf in leaves]
    all_nodes: set[tuple[str, ...]] = set(all_occurrence_paths) | set(leaf_paths)
    # Also include every path referenced by active mates and mateGroups so suppressed/virtual
    # sub-occurrences (e.g. a bearing inside a rigid bearing block or a hidden bridge part)
    # still participate in rigid subassembly cliques and mate connectivity.
    for m in mates:
        if not m.suppressed:
            for p in m.occurrences:
                if p:
                    all_nodes.add(p)
    for p1, p2 in mate_group_links:
        if p1:
            all_nodes.add(p1)
        if p2:
            all_nodes.add(p2)

    # Identify leaf nodes in the full occurrence tree (nodes that are not a strict prefix of another node).
    parent_prefixes: set[tuple[str, ...]] = set()
    for p in all_nodes:
        for k in range(1, len(p)):
            parent_prefixes.add(p[:k])
    full_leaf_nodes = sorted(p for p in all_nodes if p not in parent_prefixes)
    full_leaf_set = set(full_leaf_nodes)

    def _expand_to_nodes(path: tuple[str, ...]) -> list[tuple[str, ...]]:
        if path in full_leaf_set:
            return [path]
        descendants = [
            lp for lp in full_leaf_nodes if len(lp) >= len(path) and lp[: len(path)] == path
        ]
        if descendants:
            return descendants
        return [path] if path in all_nodes else []

    # Build adjacency graph among all leaf occurrences using rigid mates EXCEPT cut mates.
    adj: dict[tuple[str, ...], set[tuple[str, ...]]] = defaultdict(set)

    def _connect_clique(nodes: list[tuple[str, ...]]) -> None:
        if len(nodes) < 2:
            return
        anchor = nodes[0]
        for other in nodes[1:]:
            adj[anchor].add(other)
            adj[other].add(anchor)

    active_cut_keys = {
        (m.scope_prefix, m.mate_id) for m in (elevator_mate, arm_mate) if m is not None
    }
    cut_scopes = {
        m.scope_prefix for m in (elevator_mate, arm_mate) if m is not None
    }

    def _is_ancestor_of_cut_scope(prefix: tuple[str, ...]) -> bool:
        plen = len(prefix)
        return any(len(cs) >= plen and cs[:plen] == prefix for cs in cut_scopes)

    # Every subassembly that does NOT contain (directly or nested) a cut mate is rigid.
    by_rigid_sub: dict[tuple[str, ...], list[tuple[str, ...]]] = defaultdict(list)
    for lp in full_leaf_nodes:
        for k in range(1, len(lp)):
            sub_prefix = lp[:k]
            if not _is_ancestor_of_cut_scope(sub_prefix):
                by_rigid_sub[sub_prefix].append(lp)
                break
    for nodes in by_rigid_sub.values():
        _connect_clique(nodes)

    # Connect mateGroup members.
    for p1, p2 in mate_group_links:
        l1, l2 = _expand_to_nodes(p1), _expand_to_nodes(p2)
        if l1 and l2:
            adj[l1[0]].add(l2[0])
            adj[l2[0]].add(l1[0])

    # Connect rigid mates (FASTENED) only — non-rigid mates (PARALLEL, PLANAR, SLIDER, etc.)
    # allow relative motion and must not fuse separate kinematic stages together.
    for m in mates:
        if m.suppressed or (m.scope_prefix, m.mate_id) in active_cut_keys:
            continue
        if m.mate_type.upper() != "FASTENED":
            continue
        if len(m.occurrences) < 2:
            continue
        l0 = _expand_to_nodes(m.occurrences[0])
        l1 = _expand_to_nodes(m.occurrences[1])
        if l0 and l1:
            adj[l0[0]].add(l1[0])
            adj[l1[0]].add(l0[0])

    # Find connected components across all nodes.
    comp_id: dict[tuple[str, ...], int] = {}
    comps: list[set[tuple[str, ...]]] = []
    for lp in full_leaf_nodes:
        if lp in comp_id:
            continue
        cid = len(comps)
        comp: set[tuple[str, ...]] = set()
        q = deque([lp])
        comp_id[lp] = cid
        while q:
            cur = q.popleft()
            comp.add(cur)
            for nb in adj[cur]:
                if nb not in comp_id:
                    comp_id[nb] = cid
                    q.append(nb)
        comps.append(comp)

    # Map components to static / elevator / arm using cut mates.
    comp_group: dict[int, GroupName] = {}

    def _mate_comp_pair(m: MateInfo | None) -> tuple[int, int] | None:
        if m is None or len(m.occurrences) < 2:
            return None
        l0 = _expand_to_nodes(m.occurrences[0])
        l1 = _expand_to_nodes(m.occurrences[1])
        if not l0 or not l1 or l0[0] not in comp_id or l1[0] not in comp_id:
            return None
        return comp_id[l0[0]], comp_id[l1[0]]

    elev_pair = _mate_comp_pair(elevator_mate)
    arm_pair = _mate_comp_pair(arm_mate)

    fixed_comps = {comp_id[lf.path] for lf in leaves if lf.fixed and lf.path in comp_id}

    if elev_pair and arm_pair:
        e0, e1 = elev_pair
        a0, a1 = arm_pair
        shared = {e0, e1} & {a0, a1}
        if len(shared) == 1:
            elev_comp = next(iter(shared))
            static_comp = e1 if e0 == elev_comp else e0
            arm_comp = a1 if a0 == elev_comp else a0
            comp_group[static_comp] = "static"
            comp_group[elev_comp] = "elevator"
            comp_group[arm_comp] = "arm"
        else:
            # Fallback using fixed/grounded component if shared component wasn't cleanly linked.
            if e0 in fixed_comps and e1 not in fixed_comps:
                comp_group[e0] = "static"
                comp_group[e1] = "elevator"
            elif e1 in fixed_comps and e0 not in fixed_comps:
                comp_group[e1] = "static"
                comp_group[e0] = "elevator"
            else:
                comp_group[e1] = "static"
                comp_group[e0] = "elevator"
                warnings.append(
                    "Could not uniquely determine elevator vs static side from mates; "
                    "verify grouping with `inspect-onshape` or set explicit patterns."
                )
            if a0 not in comp_group and a1 in comp_group:
                comp_group[a0] = "arm"
            elif a1 not in comp_group and a0 in comp_group:
                comp_group[a1] = "arm"
            elif a0 not in comp_group:
                comp_group[a0] = "arm"
    elif elev_pair or arm_pair:
        warnings.append(
            "Only one of elevator_mate / arm_mate could be resolved in the mate graph; "
            "explicit static_patterns / elevator_patterns / arm_patterns are recommended."
        )

    for lf in leaves:
        lf.group = comp_group.get(comp_id.get(lf.path, -1), "static")

    # Apply explicit user pattern overrides (arm > elevator > static precedence).
    if static_patterns or elevator_patterns or arm_patterns:
        for lf in leaves:
            if arm_patterns and _matches_pattern_list(lf.full_name, arm_patterns):
                lf.group = "arm"
            elif elevator_patterns and _matches_pattern_list(lf.full_name, elevator_patterns):
                lf.group = "elevator"
            elif static_patterns and _matches_pattern_list(lf.full_name, static_patterns):
                lf.group = "static"

    # Warn if any group ended up empty.
    counts = {"static": 0, "elevator": 0, "arm": 0}
    for lf in leaves:
        counts[lf.group] += 1
    for grp, cnt in counts.items():
        if cnt == 0:
            warnings.append(
                f"Group '{grp}' has 0 parts assigned. Set onshape.{grp}_patterns or "
                "verify elevator_mate / arm_mate names."
            )

    return warnings


def _resolve_kinematics(
    config: AppConfig,
    elevator_mate: MateInfo | None,
    arm_mate: MateInfo | None,
    warnings: list[str],
) -> ElevatorArmKinematics | None:
    elev_axis = (
        np.asarray(config.kinematics.elevator_axis, dtype=np.float64)
        if config.kinematics.elevator_axis is not None
        else (elevator_mate.world_z_axis if elevator_mate is not None else None)
    )
    arm_pivot = (
        np.asarray(config.kinematics.arm_pivot, dtype=np.float64)
        if config.kinematics.arm_pivot is not None
        else (arm_mate.world_origin if arm_mate is not None else None)
    )
    arm_axis = (
        np.asarray(config.kinematics.arm_axis, dtype=np.float64)
        if config.kinematics.arm_axis is not None
        else (arm_mate.world_z_axis if arm_mate is not None else None)
    )

    if elev_axis is None or arm_pivot is None or arm_axis is None:
        missing = []
        if elev_axis is None:
            missing.append("elevator_axis / elevator_mate")
        if arm_pivot is None:
            missing.append("arm_pivot / arm_mate")
        if arm_axis is None:
            missing.append("arm_axis / arm_mate")
        warnings.append("Missing kinematics parameters: " + ", ".join(missing))
        return None

    if config.kinematics.initial_x is not None:
        init_x_m = length_to_meters(config.kinematics.initial_x, config.units.x)
    elif elevator_mate is not None and elevator_mate.translation_z is not None:
        # When invert_x flips the mate's sign convention, negate the auto-read mate value too
        # so the CAD reference pose maps to x = -translationZ (e.g. z=-25 in along -Z -> x=+25 in along +Z).
        init_x_m = (
            -elevator_mate.translation_z
            if config.kinematics.invert_x
            else elevator_mate.translation_z
        )
    else:
        init_x_m = 0.0

    if config.kinematics.initial_theta is not None:
        init_theta_rad = angle_to_radians(config.kinematics.initial_theta, config.units.theta)
    elif arm_mate is not None and arm_mate.rotation_z is not None:
        init_theta_rad = (
            -arm_mate.rotation_z
            if config.kinematics.invert_theta
            else arm_mate.rotation_z
        )
    else:
        init_theta_rad = 0.0

    return ElevatorArmKinematics(
        elevator_axis=elev_axis,
        arm_pivot=arm_pivot,
        arm_axis=arm_axis,
        initial_x_m=init_x_m,
        initial_theta_rad=init_theta_rad,
        invert_x=config.kinematics.invert_x,
        invert_theta=config.kinematics.invert_theta,
    )


def inspect_onshape_assembly(
    config: AppConfig,
    client: OnshapeClient | None = None,
) -> AssemblyInspection:
    """Fetch assembly metadata + mates from Onshape without downloading STL meshes."""
    if not config.onshape.url:
        raise ValueError("onshape.url must be set in configuration")
    ref = parse_onshape_url(config.onshape.url, default_base_url=config.onshape.base_url)
    api = client or OnshapeClient(base_url=ref.base_url)

    asm_json = api.get_assembly_definition(
        ref,
        configuration=config.onshape.configuration,
    )
    mate_values = api.get_mate_values(
        ref,
        configuration=config.onshape.configuration,
    )

    leaves, mates, occ_transforms, mate_group_links = _parse_assembly_structure(
        asm_json,
        mate_values,
        include_hidden=config.onshape.include_hidden,
        include_standard_content=config.onshape.include_standard_content,
    )

    elevator_mate = _find_mate_by_name(
        mates, config.onshape.elevator_mate, {"SLIDER", "CYLINDRICAL"}
    )
    arm_mate = _find_mate_by_name(
        mates, config.onshape.arm_mate, {"REVOLUTE", "CYLINDRICAL"}
    )

    warnings = _assign_groups(
        leaves,
        set(occ_transforms.keys()),
        mates,
        mate_group_links,
        elevator_mate,
        arm_mate,
        static_patterns=config.onshape.static_patterns,
        elevator_patterns=config.onshape.elevator_patterns,
        arm_patterns=config.onshape.arm_patterns,
    )
    kin = _resolve_kinematics(config, elevator_mate, arm_mate, warnings)

    return AssemblyInspection(
        mates=mates,
        occurrences=leaves,
        elevator_mate=elevator_mate,
        arm_mate=arm_mate,
        kinematics=kin,
        warnings=warnings,
    )


def _tessellated_body_to_trimesh(
    body: dict[str, Any],
    fallback_points: list[Any] | None = None,
) -> trimesh.Trimesh:
    """Convert an Onshape tessellatedfaces body JSON object into a `trimesh.Trimesh` (meters)."""
    raw_pts = body.get("facetPoints") or fallback_points or []
    indexed_verts: list[tuple[float, float, float]] = []
    if raw_pts:
        if isinstance(raw_pts[0], dict):
            indexed_verts = [
                (float(p["x"]), float(p["y"]), float(p["z"])) for p in raw_pts
            ]
        elif isinstance(raw_pts[0], (list, tuple)):
            indexed_verts = [
                (float(p[0]), float(p[1]), float(p[2])) for p in raw_pts
            ]
        else:
            # Flat [x0, y0, z0, x1, y1, z1, ...]
            arr = np.asarray(raw_pts, dtype=np.float64).reshape(-1, 3)
            indexed_verts = [tuple(row) for row in arr]

    tri_verts: list[tuple[float, float, float]] = []
    tri_indices: list[tuple[int, int, int]] = []

    for face in body.get("faces", []):
        for facet in face.get("facets", []):
            verts = facet.get("vertices")
            if verts and len(verts) == 3:
                for v in verts:
                    if isinstance(v, dict):
                        tri_verts.append((float(v["x"]), float(v["y"]), float(v["z"])))
                    else:
                        tri_verts.append((float(v[0]), float(v[1]), float(v[2])))
            else:
                idxs = facet.get("indices")
                if idxs and len(idxs) == 3 and indexed_verts:
                    tri_indices.append((int(idxs[0]), int(idxs[1]), int(idxs[2])))

    if tri_verts:
        v_arr = np.asarray(tri_verts, dtype=np.float64)
        f_arr = np.arange(len(v_arr), dtype=np.int64).reshape(-1, 3)
        return trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=True)
    if tri_indices and indexed_verts:
        v_arr = np.asarray(indexed_verts, dtype=np.float64)
        f_arr = np.asarray(tri_indices, dtype=np.int64)
        return trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=True)
    return trimesh.Trimesh()


def _parse_tessellated_bodies(payload: Any) -> dict[str, trimesh.Trimesh]:
    """Parse an Onshape `/tessellatedfaces` JSON response into `{part_id: Trimesh}`."""
    if isinstance(payload, dict):
        bodies = payload.get("bodies", [])
        shared_pts = payload.get("facetPoints")
    elif isinstance(payload, list):
        bodies = payload
        shared_pts = None
    else:
        return {}

    out: dict[str, trimesh.Trimesh] = {}
    for body in bodies:
        bid = str(body.get("id", ""))
        if not bid:
            continue
        mesh = _tessellated_body_to_trimesh(body, shared_pts)
        if len(mesh.faces) > 0:
            out[bid] = mesh
    return out


def _stl_cache_path(
    cache_dir: Path,
    occ: LeafOccurrence,
    angle_tol: float,
    chord_tol: float,
) -> Path:
    key_str = f"{occ.did}|{occ.wvm}|{occ.wvmid}|{occ.eid}|{occ.part_id}|{occ.configuration or ''}|{angle_tol}|{chord_tol}"
    digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"{digest}.stl"


def load_onshape_model(
    config: AppConfig,
    client: OnshapeClient | None = None,
    progress_callback: Any | None = None,
) -> tuple[RobotModel, AssemblyInspection]:
    """Load an Onshape Assembly into a ready-to-sweep `RobotModel`, caching part STLs."""
    ref = parse_onshape_url(config.onshape.url, default_base_url=config.onshape.base_url)
    api = client or OnshapeClient(base_url=ref.base_url)
    inspection = inspect_onshape_assembly(config, client=api)

    if inspection.kinematics is None:
        raise ValueError(
            "Could not determine elevator/arm kinematics from Onshape assembly. "
            + "; ".join(inspection.warnings)
        )

    cache_dir = Path(config.onshape.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Skip occurrences matching collision.ignore_parts before downloading STLs.
    active_occurrences = [
        occ
        for occ in inspection.occurrences
        if not (
            config.collision.ignore_parts
            and _matches_pattern_list(occ.full_name, config.collision.ignore_parts)
        )
    ]

    # Deduplicate part downloads across repeated occurrences.
    mesh_cache: dict[Path, trimesh.Trimesh] = {}
    unique_jobs: dict[Path, LeafOccurrence] = {}
    for occ in active_occurrences:
        cpath = _stl_cache_path(
            cache_dir,
            occ,
            config.onshape.stl_angle_tolerance,
            config.onshape.stl_chord_tolerance,
        )
        if cpath not in unique_jobs:
            unique_jobs[cpath] = occ

    total_unique = len(unique_jobs)
    done_count = 0

    # 1) Load any parts already present in the disk cache (0 API calls).
    uncached_jobs: dict[Path, LeafOccurrence] = {}
    for cpath, occ in unique_jobs.items():
        if cpath.is_file():
            raw = cpath.read_bytes()
            loaded = trimesh.load(io.BytesIO(raw), file_type="stl")
            if isinstance(loaded, trimesh.Scene):
                geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
                mesh = trimesh.util.concatenate(geoms) if geoms else trimesh.Trimesh()
            else:
                mesh = loaded
            mesh_cache[cpath] = mesh
            done_count += 1
            if progress_callback is not None:
                progress_callback(done_count, total_unique, occ.instance_name)
        else:
            uncached_jobs[cpath] = occ

    # 2) Batch-fetch uncached parts grouped by Part Studio via /tessellatedfaces
    #    (1 API call per Part Studio, no 307 redirects — ~5x-100x fewer API calls than per-part STL).
    can_batch = (
        config.onshape.batch_partstudio_export
        and hasattr(api, "download_partstudio_tessellated_faces")
        and hasattr(api, "download_part_tessellated_faces")
    )
    fallback_stl_jobs: dict[Path, LeafOccurrence] = {}

    if uncached_jobs and can_batch:
        by_studio: dict[tuple[str, str, str, str, str | None], list[tuple[Path, LeafOccurrence]]] = defaultdict(list)
        for cpath, occ in uncached_jobs.items():
            studio_key = (occ.did, occ.wvm, occ.wvmid, occ.eid, occ.configuration)
            by_studio[studio_key].append((cpath, occ))

        def _fetch_studio(
            studio_key: tuple[str, str, str, str, str | None],
            items: list[tuple[Path, LeafOccurrence]],
        ) -> tuple[list[tuple[Path, str, trimesh.Trimesh]], list[tuple[Path, LeafOccurrence]]]:
            did, wvm, wvmid, eid, cfg = studio_key
            resolved: list[tuple[Path, str, trimesh.Trimesh]] = []
            missing: list[tuple[Path, LeafOccurrence]] = []
            try:
                if len(items) == 1:
                    _, single_occ = items[0]
                    payload = api.download_part_tessellated_faces(
                        did=did,
                        wvm=wvm,
                        wvmid=wvmid,
                        eid=eid,
                        part_id=single_occ.part_id,
                        configuration=cfg,
                        link_document_id=ref.did,
                        angle_tolerance=config.onshape.stl_angle_tolerance,
                        chord_tolerance=config.onshape.stl_chord_tolerance,
                    )
                else:
                    payload = api.download_partstudio_tessellated_faces(
                        did=did,
                        wvm=wvm,
                        wvmid=wvmid,
                        eid=eid,
                        configuration=cfg,
                        link_document_id=ref.did,
                        angle_tolerance=config.onshape.stl_angle_tolerance,
                        chord_tolerance=config.onshape.stl_chord_tolerance,
                    )
                bodies = _parse_tessellated_bodies(payload)
            except Exception:
                return [], items

            for cpath, occ in items:
                mesh = bodies.get(occ.part_id)
                if mesh is not None and len(mesh.faces) > 0:
                    buf = io.BytesIO()
                    mesh.export(buf, file_type="stl")
                    cpath.write_bytes(buf.getvalue())
                    resolved.append((cpath, occ.instance_name, mesh))
                else:
                    missing.append((cpath, occ))
            return resolved, missing

        workers = min(5, max(1, len(by_studio)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_fetch_studio, sk, items) for sk, items in by_studio.items()
            ]
            for fut in as_completed(futures):
                resolved, missing = fut.result()
                for cpath, inst_name, mesh in resolved:
                    mesh_cache[cpath] = mesh
                    done_count += 1
                    if progress_callback is not None:
                        progress_callback(done_count, total_unique, inst_name)
                for cpath, occ in missing:
                    fallback_stl_jobs[cpath] = occ
    else:
        fallback_stl_jobs = uncached_jobs

    # 3) Per-part STL fallback for any remaining parts (or when batch_partstudio_export=False).
    if fallback_stl_jobs:
        def _fetch_one_stl(cpath: Path, occ: LeafOccurrence) -> tuple[Path, str, trimesh.Trimesh]:
            raw = api.download_part_stl(
                did=occ.did,
                wvm=occ.wvm,
                wvmid=occ.wvmid,
                eid=occ.eid,
                part_id=occ.part_id,
                configuration=occ.configuration,
                link_document_id=ref.did,
                angle_tolerance=config.onshape.stl_angle_tolerance,
                chord_tolerance=config.onshape.stl_chord_tolerance,
            )
            cpath.write_bytes(raw)
            loaded = trimesh.load(io.BytesIO(raw), file_type="stl")
            if isinstance(loaded, trimesh.Scene):
                geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
                mesh = trimesh.util.concatenate(geoms) if geoms else trimesh.Trimesh()
            else:
                mesh = loaded
            return cpath, occ.instance_name, mesh

        workers = min(5, max(1, len(fallback_stl_jobs)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_fetch_one_stl, cp, oc) for cp, oc in fallback_stl_jobs.items()
            ]
            for fut in as_completed(futures):
                cpath, inst_name, mesh = fut.result()
                mesh_cache[cpath] = mesh
                done_count += 1
                if progress_callback is not None:
                    progress_callback(done_count, total_unique, inst_name)

    parts: list[PartMesh] = []
    for occ in active_occurrences:
        cpath = _stl_cache_path(
            cache_dir,
            occ,
            config.onshape.stl_angle_tolerance,
            config.onshape.stl_chord_tolerance,
        )
        base_mesh = mesh_cache[cpath]
        if len(base_mesh.faces) == 0:
            continue
        inst_mesh = base_mesh.copy()
        inst_mesh.apply_transform(occ.transform)
        parts.append(
            PartMesh(
                name=occ.full_name,
                group=occ.group,
                mesh=inst_mesh,
                occurrence_path=occ.path,
                metadata={
                    "part_id": occ.part_id,
                    "did": occ.did,
                    "eid": occ.eid,
                },
            )
        )

    return RobotModel(parts=parts, kinematics=inspection.kinematics), inspection
