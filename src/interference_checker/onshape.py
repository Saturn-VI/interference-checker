"""Onshape REST API client, assembly parser, mate kinematics extractor, and mesh loader."""

from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from fnmatch import fnmatch
from operator import itemgetter
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse
import hashlib
import io
import json
import math
import os
import re
import struct
import threading
import time

import numpy as np
import requests
import trimesh

from .collision import GroupName, PartMesh, RobotModel
from .config import AppConfig, default_unit_for_kind, joint_to_si
from .kinematics import JointKind, JointSpec, TopologyKind, TwoDofKinematics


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


class _PayloadTooLargeError(OnshapeAPIError):
    """Raised when a streamed JSON tessellation response exceeds the safe memory cap."""


class OnshapeClient:
    """Minimal, reliable Onshape REST API v6 client supporting Basic Auth API keys or OAuth2 Bearer tokens."""

    def __init__(
        self,
        access_key: str | None = None,
        secret_key: str | None = None,
        *,
        access_token: str | None = None,
        base_url: str = "https://cad.onshape.com",
        timeout: float = 60.0,
    ) -> None:
        self.access_token = access_token
        if not self.access_token:
            _load_dotenv_if_present()
            self.access_key = access_key or os.environ.get("ONSHAPE_ACCESS_KEY", "")
            self.secret_key = secret_key or os.environ.get("ONSHAPE_SECRET_KEY", "")
            if not self.access_key or not self.secret_key:
                raise OnshapeAPIError(
                    "Onshape API credentials not found. Set ONSHAPE_ACCESS_KEY and "
                    "ONSHAPE_SECRET_KEY environment variables (or authenticate via OAuth2)."
                )
        else:
            self.access_key = ""
            self.secret_key = ""
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._base_host = urlparse(self.base_url).hostname or "cad.onshape.com"
        self._local = threading.local()

    def _http(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._local.session = sess
        return sess

    def _is_trusted_redirect_host(self, url: str) -> bool:
        host = (urlparse(url).hostname or "").lower()
        base_host = self._base_host.lower()
        return host == base_host or host.endswith(".onshape.com")

    def _auth_kwargs(self, url: str, headers: dict[str, str]) -> tuple[dict[str, str], tuple[str, str] | None]:
        hdrs = dict(headers)
        if self.access_token:
            if self._is_trusted_redirect_host(url):
                hdrs["Authorization"] = f"Bearer {self.access_token}"
            return hdrs, None
        auth = (self.access_key, self.secret_key) if self._is_trusted_redirect_host(url) else None
        return hdrs, auth

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any | None = None,
        accept: str = "application/json",
        max_retries: int = 4,
        timeout: float | None = None,
        stream: bool = False,
    ) -> requests.Response:
        url = path if path.startswith("http") else f"{self.base_url}{path}"
        base_headers = {"Accept": accept}
        if json_body is not None:
            base_headers["Content-Type"] = "application/json"
        req_timeout = self.timeout if timeout is None else timeout
        http = self._http()

        for attempt in range(max_retries + 1):
            hdrs, auth = self._auth_kwargs(url, base_headers)
            resp = http.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=hdrs,
                auth=auth,
                timeout=req_timeout,
                allow_redirects=False,
                stream=stream,
            )

            # Follow up to 5 redirects while preserving Auth for trusted Onshape hosts.
            redirects = 0
            while resp.status_code in (301, 302, 303, 307, 308) and "Location" in resp.headers:
                resp.close()
                redirects += 1
                if redirects > 5:
                    raise OnshapeAPIError(f"Too many redirects requesting {url}")
                target = resp.headers["Location"]
                r_hdrs, r_auth = self._auth_kwargs(target, {"Accept": accept})
                resp = http.get(
                    target,
                    headers=r_hdrs,
                    auth=r_auth,
                    timeout=req_timeout,
                    allow_redirects=False,
                    stream=stream,
                )

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                resp.close()
                delay = float(retry_after) if retry_after and retry_after.isdigit() else (0.5 * (2**attempt))
                time.sleep(min(delay, 10.0))
                continue

            if resp.status_code >= 400:
                snippet = resp.text[:400] if resp.text else ""
                resp.close()
                raise OnshapeAPIError(
                    f"Onshape API {method} {path} failed with HTTP {resp.status_code}: {snippet}"
                )
            return resp

        raise OnshapeAPIError(f"Onshape API {method} {path} failed after {max_retries} retries")

    def _request_json_bounded(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        max_bytes: int = 12 * 1024 * 1024,
        timeout: float = 25.0,
        max_retries: int = 1,
    ) -> Any:
        """Stream a JSON response up to `max_bytes`; abort early so huge tessellations fall back to binary STL."""
        resp = self._request(
            "GET",
            path,
            params=params,
            accept="application/json",
            max_retries=max_retries,
            timeout=timeout,
            stream=True,
        )
        try:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                raise _PayloadTooLargeError(f"Tessellation JSON exceeds {max_bytes} bytes ({cl} bytes)")
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=131072):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise _PayloadTooLargeError(f"Tessellation JSON exceeded {max_bytes} bytes while streaming")
                chunks.append(chunk)
            raw = b"".join(chunks)
            chunks.clear()
        finally:
            resp.close()
        return json.loads(raw)

    def get_assembly_definition_bytes(
        self,
        ref: OnshapeDocumentRef,
        *,
        configuration: str | None = None,
        include_non_solids: bool = False,
    ) -> bytes:
        """Raw assembly definition JSON bytes (mate features + limits included; no mate connectors)."""
        path = f"/api/v6/assemblies/d/{ref.did}/{ref.wvm}/{ref.wvmid}/e/{ref.eid}"
        params: dict[str, Any] = {
            "includeMateFeatures": "true",
            "includeNonSolids": "true" if include_non_solids else "false",
        }
        if configuration:
            params["configuration"] = configuration
        return self._request("GET", path, params=params).content

    def get_assembly_definition(
        self,
        ref: OnshapeDocumentRef,
        *,
        configuration: str | None = None,
        include_non_solids: bool = False,
    ) -> dict[str, Any]:
        return json.loads(
            self.get_assembly_definition_bytes(
                ref, configuration=configuration, include_non_solids=include_non_solids
            )
        )

    def get_current_microversion(self, ref: OnshapeDocumentRef) -> str | None:
        """Current document microversion for a workspace/version ref (tiny, fast freshness probe)."""
        path = f"/api/v6/documents/d/{ref.did}/{ref.wvm}/{ref.wvmid}/currentmicroversion"
        data = self._request("GET", path, max_retries=1).json()
        mv = data.get("microversion") if isinstance(data, dict) else None
        return str(mv) if mv else None

    def get_assembly_features(
        self,
        *,
        did: str,
        wvm: str,
        wvmid: str,
        eid: str,
        configuration: str | None = None,
        link_document_id: str | None = None,
    ) -> dict[str, Any]:
        """Fetch full assembly feature definitions (including mate limits)."""
        path = f"/api/v6/assemblies/d/{did}/{wvm}/{wvmid}/e/{eid}/features"
        params: dict[str, Any] = {}
        if configuration:
            params["configuration"] = configuration
        if link_document_id and link_document_id != did:
            params["linkDocumentId"] = link_document_id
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

    def set_mate_values(
        self,
        ref: OnshapeDocumentRef,
        mate_values: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Update mate values in a live Onshape workspace (for driving the CAD viewport from the panel)."""
        if ref.wvm != "w":
            raise OnshapeAPIError("Can only update mate values in a workspace (w), not a version/microversion.")
        path = f"/api/v6/assemblies/d/{ref.did}/w/{ref.wvmid}/e/{ref.eid}/matevalues"
        return self._request("POST", path, json_body={"mateValues": mate_values}).json()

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
        return self._request_json_bounded(path, params=params)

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
        return self._request_json_bounded(path, params=params)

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
    limit_min_si: float | None = None
    limit_max_si: float | None = None
    scope_prefix: tuple[str, ...] = ()
    scope_name: str = "<ROOT>"
    scope_doc_ref: tuple[str, str, str, str, str | None] | None = None  # (did, wvm, wvmid, eid, cfg)
    # True when the assembly definition carried a `mateLimits` field for this mate (even if empty).
    limits_from_definition: bool = False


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
    kinematics: TwoDofKinematics | None
    topology: TopologyKind = "serial"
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


def _mated_cs_frame(mated_cs: dict[str, Any], occ_transform: np.ndarray) -> np.ndarray:
    frame = np.eye(4, dtype=np.float64)
    frame[:3, 0] = np.asarray(mated_cs["xAxis"], dtype=np.float64).reshape(3)
    frame[:3, 1] = np.asarray(mated_cs["yAxis"], dtype=np.float64).reshape(3)
    frame[:3, 2] = np.asarray(mated_cs["zAxis"], dtype=np.float64).reshape(3)
    frame[:3, 3] = np.asarray(mated_cs["origin"], dtype=np.float64).reshape(3)
    return occ_transform @ frame


# Mate types whose current DOF values are derived locally (the only ones the sweep/panel consume).
_DERIVED_VALUE_MATE_TYPES = {"SLIDER": (True, False), "REVOLUTE": (False, True), "CYLINDRICAL": (True, True)}


def _derive_mate_values(
    mate_type: str,
    entities: list[dict[str, Any]],
    prefix: tuple[str, ...],
    occ_transforms: dict[tuple[str, ...], np.ndarray],
) -> tuple[float | None, float | None]:
    """Compute Onshape `/matevalues` `translationZ` / `rotationZ` locally from the definition.

    The mate value is the pose of the first mated CS expressed in the second mated CS
    (`F1^-1 @ F0`): translation along its Z axis and rotation about it. This reproduces
    `/matevalues` bit-for-bit (to ~1e-12) without the slow server-side mate solve.
    """
    want = _DERIVED_VALUE_MATE_TYPES.get(mate_type.upper())
    if want is None or len(entities) < 2:
        return None, None
    frames = []
    for ent in entities[:2]:
        cs = ent.get("matedCS")
        path = prefix + tuple(ent.get("matedOccurrence", []))
        if not cs or path not in occ_transforms:
            return None, None
        frames.append(_mated_cs_frame(cs, occ_transforms[path]))
    f0, f1 = frames
    rel_rot = f1[:3, :3].T @ f0[:3, :3]
    rel_t = f1[:3, :3].T @ (f0[:3, 3] - f1[:3, 3])
    tz = float(rel_t[2]) if want[0] else None
    rz = float(math.atan2(rel_rot[1, 0], rel_rot[0, 0])) if want[1] else None
    return tz, rz


def _limits_from_definition(mate_type: str, mate_limits: dict[str, Any]) -> tuple[float | None, float | None]:
    """Read enabled SI mate limits from a definition `featureData.mateLimits` dict."""
    mt = mate_type.upper()
    if mt == "SLIDER":
        keys = ("limitZMin", "limitZMax")
    elif mt in ("REVOLUTE", "CYLINDRICAL"):
        # Cylindrical mates are exposed as rotational joints in the panel, so use the axial limits.
        keys = ("limitAxialZMin", "limitAxialZMax")
    else:
        return None, None
    out: list[float | None] = []
    for k in keys:
        v = mate_limits.get(k)
        out.append(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None)
    return out[0], out[1]


def _matches_pattern_list(text: str, patterns: list[str]) -> bool:
    low = text.lower()
    for pat in patterns:
        p = pat.lower()
        if fnmatch(low, p) or p in low:
            return True
    return False


_QTY_EXPR_RE = re.compile(
    r"^\s*(?P<num>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(?P<unit>[A-Za-z°\"]*)\s*$"
)

_EXPR_UNIT_MAP: dict[str, tuple[str, str]] = {
    "m": ("prismatic", "m"),
    "meter": ("prismatic", "m"),
    "meters": ("prismatic", "m"),
    "cm": ("prismatic", "cm"),
    "centimeter": ("prismatic", "cm"),
    "centimeters": ("prismatic", "cm"),
    "mm": ("prismatic", "mm"),
    "millimeter": ("prismatic", "mm"),
    "millimeters": ("prismatic", "mm"),
    "in": ("prismatic", "in"),
    "inch": ("prismatic", "in"),
    "inches": ("prismatic", "in"),
    '"': ("prismatic", "in"),
    "ft": ("prismatic", "ft"),
    "foot": ("prismatic", "ft"),
    "feet": ("prismatic", "ft"),
    "deg": ("revolute", "deg"),
    "degree": ("revolute", "deg"),
    "degrees": ("revolute", "deg"),
    "°": ("revolute", "deg"),
    "rad": ("revolute", "rad"),
    "radian": ("revolute", "rad"),
    "radians": ("revolute", "rad"),
}


def _unwrap_btm(obj: dict[str, Any]) -> dict[str, Any]:
    """Handle both Onshape v6 flat BTM objects and v1 `{"message": {...}}` wrappers."""
    inner = obj.get("message")
    return inner if isinstance(inner, dict) else obj


def _parse_btm_nullable_quantity_si(param: dict[str, Any], kind: JointKind) -> float | None:
    """Parse an Onshape BTMParameterNullableQuantity parameter into SI (meters or radians)."""
    msg = _unwrap_btm(param)
    if msg.get("isNull") is True:
        return None
    expr = str(msg.get("expression") or "").strip()
    null_val = str(msg.get("nullValue") or "").strip()
    if not expr and null_val:
        return None

    # 1) Prefer exact numeric expression with explicit unit (e.g. "-25 in", "180 deg", "0 mm")
    if expr:
        m = _QTY_EXPR_RE.match(expr)
        if m:
            num = float(m.group("num"))
            u_raw = m.group("unit").strip().lower()
            if u_raw in _EXPR_UNIT_MAP:
                u_kind, norm_unit = _EXPR_UNIT_MAP[u_raw]
                if u_kind == kind:
                    return joint_to_si(num, norm_unit, kind)
            elif not u_raw:
                # Bare "0" or unitless number -> use parameter's units field if present, else SI
                u_param = str(msg.get("units") or "").strip().lower()
                if u_param in _EXPR_UNIT_MAP and _EXPR_UNIT_MAP[u_param][0] == kind:
                    return joint_to_si(num, _EXPR_UNIT_MAP[u_param][1], kind)
                return num

    # 2) Fallback to evaluated numeric `value` + `units` (covers expressions like `#max_travel`)
    val = msg.get("value")
    if val is None:
        return None
    fval = float(val)
    u_param = str(msg.get("units") or "").strip().lower()
    if u_param in _EXPR_UNIT_MAP and _EXPR_UNIT_MAP[u_param][0] == kind:
        return joint_to_si(fval, _EXPR_UNIT_MAP[u_param][1], kind)
    # In Onshape v6, empty `units` on an evaluated quantity means SI (meters / radians)
    return fval


def _extract_mate_limits_from_features(features_payload: dict[str, Any]) -> dict[str, tuple[float | None, float | None]]:
    """Extract `{featureId: (limit_min_si, limit_max_si)}` from an Onshape `/features` response."""
    limits_by_id: dict[str, tuple[float | None, float | None]] = {}
    for raw_feat in features_payload.get("features", []):
        feat = _unwrap_btm(raw_feat)
        fid = str(feat.get("featureId") or feat.get("id") or "")
        if not fid:
            continue
        params = feat.get("parameters") or []
        by_pid: dict[str, dict[str, Any]] = {}
        for raw_p in params:
            pmsg = _unwrap_btm(raw_p)
            pid = str(pmsg.get("parameterId") or "")
            if pid:
                by_pid[pid] = pmsg

        enabled_p = by_pid.get("limitsEnabled")
        if not enabled_p or not bool(enabled_p.get("value", False)):
            continue

        mate_type_p = by_pid.get("mateType")
        mt = str(mate_type_p.get("value") or "").upper() if mate_type_p else ""

        # Determine whether to read linear (limitZMin/Max) or angular (limitAxialZMin/Max)
        if mt == "SLIDER" or ("limitZMin" in by_pid or "limitZMax" in by_pid) and mt != "REVOLUTE":
            lmin = _parse_btm_nullable_quantity_si(by_pid["limitZMin"], "prismatic") if "limitZMin" in by_pid else None
            lmax = _parse_btm_nullable_quantity_si(by_pid["limitZMax"], "prismatic") if "limitZMax" in by_pid else None
            if lmin is not None or lmax is not None:
                limits_by_id[fid] = (lmin, lmax)
        elif mt in ("REVOLUTE", "CYLINDRICAL", "") and ("limitAxialZMin" in by_pid or "limitAxialZMax" in by_pid):
            lmin = _parse_btm_nullable_quantity_si(by_pid["limitAxialZMin"], "revolute") if "limitAxialZMin" in by_pid else None
            lmax = _parse_btm_nullable_quantity_si(by_pid["limitAxialZMax"], "revolute") if "limitAxialZMax" in by_pid else None
            if lmin is not None or lmax is not None:
                limits_by_id[fid] = (lmin, lmax)
    return limits_by_id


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
    mate_values: list[dict[str, Any]] | None = None,
    *,
    include_hidden: bool = False,
    include_standard_content: bool = False,
) -> tuple[list[LeafOccurrence], list[MateInfo], dict[tuple[str, ...], np.ndarray], list[tuple[tuple[str, ...], tuple[str, ...]]]]:
    """Parse Onshape getAssemblyDefinition JSON into leaf part occurrences, mates, and rigid links.

    When `mate_values` is `None`, mate DOF values are derived locally from the definition's mated
    coordinate systems (`_derive_mate_values`) for every mate whose ancestor subassemblies are all
    flexible — exactly the set `/matevalues` reports — so no extra API call is needed.
    """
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
    for mv in mate_values or ():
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
        asm_obj: dict[str, Any],
        prefix: tuple[str, ...],
        name_prefix: list[str],
        scope_doc_ref: tuple[str, str, str, str, str | None],
        in_rigid: bool,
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

                if mate_values is None:
                    if in_rigid or suppressed:
                        d_tz, d_rz = None, None
                    else:
                        d_tz, d_rz = _derive_mate_values(m_type, entities, prefix, occ_transforms)
                    mv = {}
                    if d_tz is not None:
                        mv["translationZ"] = d_tz
                    if d_rz is not None:
                        mv["rotationZ"] = d_rz
                else:
                    mv = mv_by_scoped_id.get((prefix, m_id)) or (
                        mv_by_id.get(m_id) if not prefix else {}
                    ) or {}
                raw_limits = fdata.get("mateLimits")
                has_def_limits = isinstance(raw_limits, dict)
                lim_min, lim_max = (
                    _limits_from_definition(m_type, raw_limits) if has_def_limits else (None, None)
                )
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
                        scope_doc_ref=scope_doc_ref,
                        limit_min_si=lim_min,
                        limit_max_si=lim_max,
                        limits_from_definition=has_def_limits,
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

    def _walk(
        asm_obj: dict[str, Any],
        path_prefix: tuple[str, ...],
        name_prefix: list[str],
        scope_doc_ref: tuple[str, str, str, str, str | None],
        in_rigid: bool = False,
    ) -> None:
        _collect_features(asm_obj, path_prefix, name_prefix, scope_doc_ref, in_rigid)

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
                dv = inst.get("documentVersion", "")
                eid = inst.get("elementId", "")
                cfg = inst.get("fullConfiguration") or inst.get("configuration") or ""
                sub = sub_by_exact.get((did, dmv, eid, cfg)) or sub_by_de.get((did, eid))
                if sub is not None:
                    sub_wvm = "m" if dmv else ("v" if dv else "m")
                    sub_wvmid = dmv or dv or str(root.get("documentMicroversion", ""))
                    sub_cfg = None if cfg in ("", "default") else cfg
                    _walk(
                        sub,
                        cur_path,
                        cur_names,
                        (did, sub_wvm, sub_wvmid, eid, sub_cfg),
                        in_rigid or bool(sub.get("isRigid", False)),
                    )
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

    root_doc_ref = (
        str(root.get("documentId", "")),
        "m",
        str(root.get("documentMicroversion", "")),
        str(root.get("elementId", "")),
        None,
    )
    _walk(root, (), [], root_doc_ref)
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
    requested_topology: str = "auto",
) -> tuple[list[str], TopologyKind]:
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
    detected_topology: TopologyKind = (
        "parallel" if requested_topology == "parallel" else "serial"
    )

    if elev_pair and arm_pair:
        e0, e1 = elev_pair
        a0, a1 = arm_pair
        shared = {e0, e1} & {a0, a1}
        if len(shared) == 1:
            shared_comp = next(iter(shared))
            other_e = e1 if e0 == shared_comp else e0
            other_a = a1 if a0 == shared_comp else a0

            # Auto-detect parallel (both joints attach directly to grounded base) vs serial
            # (joint1 moves link1, and joint2 connects link1 -> link2).
            is_parallel = (
                requested_topology == "parallel"
                or (
                    requested_topology == "auto"
                    and shared_comp in fixed_comps
                    and other_e not in fixed_comps
                    and other_a not in fixed_comps
                )
            )
            if is_parallel:
                detected_topology = "parallel"
                comp_group[shared_comp] = "static"
                comp_group[other_e] = "elevator"
                comp_group[other_a] = "arm"
            else:
                detected_topology = "serial"
                comp_group[other_e] = "static"
                comp_group[shared_comp] = "elevator"
                comp_group[other_a] = "arm"
        else:
            # Disjoint mate pairs (e.g. separate un-bridged subassemblies on a chassis -> parallel, or fallback)
            if requested_topology == "parallel":
                detected_topology = "parallel"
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
                    "Could not uniquely determine joint 1 moving vs static side from mates; "
                    "verify grouping with `inspect-onshape` or set explicit patterns."
                )
            if a0 in fixed_comps and a1 not in fixed_comps:
                comp_group[a0] = "static"
                comp_group[a1] = "arm"
                if requested_topology == "auto":
                    detected_topology = "parallel"
            elif a1 in fixed_comps and a0 not in fixed_comps:
                comp_group[a1] = "static"
                comp_group[a0] = "arm"
                if requested_topology == "auto":
                    detected_topology = "parallel"
            elif a0 not in comp_group and a1 in comp_group:
                comp_group[a0] = "arm"
            elif a1 not in comp_group and a0 in comp_group:
                comp_group[a1] = "arm"
            elif a0 not in comp_group:
                comp_group[a0] = "arm"
    elif elev_pair or arm_pair:
        warnings.append(
            "Only one of joint 1 / joint 2 mates could be resolved in the mate graph; "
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

    return warnings, detected_topology


def _infer_joint_kind(configured: str, mate: MateInfo | None, default: JointKind) -> JointKind:
    if configured in ("prismatic", "revolute"):
        return configured  # type: ignore[return-value]
    if mate is not None:
        mt = mate.mate_type.upper()
        if mt == "SLIDER":
            return "prismatic"
        if mt == "REVOLUTE":
            return "revolute"
        if mt == "CYLINDRICAL":
            if mate.rotation_z is not None and mate.translation_z is None:
                return "revolute"
            if mate.translation_z is not None and mate.rotation_z is None:
                return "prismatic"
    return default


def _resolve_kinematics(
    config: AppConfig,
    joint1_mate: MateInfo | None,
    joint2_mate: MateInfo | None,
    topology: TopologyKind,
    warnings: list[str],
) -> TwoDofKinematics | None:
    j1_kind = _infer_joint_kind(config.kinematics.joint1_kind, joint1_mate, "prismatic")
    j2_kind = _infer_joint_kind(config.kinematics.joint2_kind, joint2_mate, "revolute")

    j1_axis = (
        np.asarray(config.kinematics.elevator_axis, dtype=np.float64)
        if config.kinematics.elevator_axis is not None
        else (joint1_mate.world_z_axis if joint1_mate is not None else None)
    )
    j1_pivot = (
        np.asarray(config.kinematics.joint1_pivot, dtype=np.float64)
        if config.kinematics.joint1_pivot is not None
        else (
            joint1_mate.world_origin
            if (joint1_mate is not None and joint1_mate.world_origin is not None)
            else np.zeros(3, dtype=np.float64)
        )
    )
    j2_pivot = (
        np.asarray(config.kinematics.arm_pivot, dtype=np.float64)
        if config.kinematics.arm_pivot is not None
        else (
            joint2_mate.world_origin
            if (joint2_mate is not None and joint2_mate.world_origin is not None)
            else (np.zeros(3, dtype=np.float64) if j2_kind == "prismatic" else None)
        )
    )
    j2_axis = (
        np.asarray(config.kinematics.arm_axis, dtype=np.float64)
        if config.kinematics.arm_axis is not None
        else (joint2_mate.world_z_axis if joint2_mate is not None else None)
    )

    if j1_axis is None or j2_axis is None or (j2_kind == "revolute" and j2_pivot is None):
        missing = []
        if j1_axis is None:
            missing.append("joint1 axis / elevator_mate")
        if j2_kind == "revolute" and j2_pivot is None:
            missing.append("joint2 pivot / arm_mate")
        if j2_axis is None:
            missing.append("joint2 axis / arm_mate")
        warnings.append("Missing kinematics parameters: " + ", ".join(missing))
        return None

    u1 = default_unit_for_kind(j1_kind, config.units.x)
    u2 = default_unit_for_kind(j2_kind, config.units.theta)

    if config.kinematics.initial_x is not None:
        init_q1_si = joint_to_si(config.kinematics.initial_x, u1, j1_kind)
    elif joint1_mate is not None:
        raw_val = joint1_mate.translation_z if j1_kind == "prismatic" else joint1_mate.rotation_z
        if raw_val is not None:
            init_q1_si = -raw_val if config.kinematics.invert_x else raw_val
        else:
            init_q1_si = 0.0
    else:
        init_q1_si = 0.0

    if config.kinematics.initial_theta is not None:
        init_q2_si = joint_to_si(config.kinematics.initial_theta, u2, j2_kind)
    elif joint2_mate is not None:
        raw_val = joint2_mate.translation_z if j2_kind == "prismatic" else joint2_mate.rotation_z
        if raw_val is not None:
            init_q2_si = -raw_val if config.kinematics.invert_theta else raw_val
        else:
            init_q2_si = 0.0
    else:
        init_q2_si = 0.0

    label1 = config.kinematics.joint1_label or (joint1_mate.name if joint1_mate else "Joint 1")
    label2 = config.kinematics.joint2_label or (joint2_mate.name if joint2_mate else "Joint 2")

    return TwoDofKinematics(
        joint1=JointSpec(
            name=label1,
            kind=j1_kind,
            axis=j1_axis,
            pivot=j1_pivot,
            initial_value_si=init_q1_si,
            invert=config.kinematics.invert_x,
        ),
        joint2=JointSpec(
            name=label2,
            kind=j2_kind,
            axis=j2_axis,
            pivot=j2_pivot if j2_pivot is not None else np.zeros(3, dtype=np.float64),
            initial_value_si=init_q2_si,
            invert=config.kinematics.invert_theta,
        ),
        topology=topology,
    )


def _populate_mate_limits(
    mates: list[MateInfo],
    ref: OnshapeDocumentRef,
    client: Any,
    *,
    configuration: str | None = None,
    max_depth: int = 1,
) -> None:
    """Populate `limit_min_si` / `limit_max_si` on movable mates via `/assemblies/.../features`.

    Only queries root + unique direct (depth <= max_depth) subassemblies that contain movable
    mates, keeping API call overhead tiny (~1-5 calls total) while skipping deep vendor gearboxes.
    """
    if not hasattr(client, "get_assembly_features"):
        return

    targets: dict[tuple[str, str, str, str, str | None], list[MateInfo]] = defaultdict(list)
    for m in mates:
        if m.suppressed or len(m.scope_prefix) > max_depth:
            continue
        if m.mate_type.upper() not in ("SLIDER", "REVOLUTE", "CYLINDRICAL"):
            continue
        if len(m.scope_prefix) == 0:
            key = (ref.did, ref.wvm, ref.wvmid, ref.eid, configuration)
        elif m.scope_doc_ref is not None and m.scope_doc_ref[0] and m.scope_doc_ref[2] and m.scope_doc_ref[3]:
            key = m.scope_doc_ref
        else:
            continue
        targets[key].append(m)

    for (did, wvm, wvmid, eid, cfg), scope_mates in targets.items():
        try:
            feats_json = client.get_assembly_features(
                did=did,
                wvm=wvm,
                wvmid=wvmid,
                eid=eid,
                configuration=cfg,
                link_document_id=ref.did,
            )
            limits_by_id = _extract_mate_limits_from_features(feats_json)
        except Exception:
            continue
        for m in scope_mates:
            lim = limits_by_id.get(m.mate_id)
            if lim is not None:
                m.limit_min_si, m.limit_max_si = lim


def inspect_onshape_assembly(
    config: AppConfig,
    client: OnshapeClient | None = None,
    *,
    fetch_mate_limits: bool = False,
    fetch_mate_values: bool = False,
    assembly_json: dict[str, Any] | None = None,
) -> AssemblyInspection:
    """Fetch assembly metadata + mates from Onshape without downloading STL meshes.

    Costs exactly ONE Onshape API call (the assembly definition) by default, or zero when a
    pre-fetched `assembly_json` is supplied: mate values are derived from the definition's mated
    coordinate systems and mate limits come from its `mateLimits` fields. `fetch_mate_values=True`
    restores the slow server-side `/matevalues` call (~7 s on large robots).
    """
    if not config.onshape.url:
        raise ValueError("onshape.url must be set in configuration")
    ref = parse_onshape_url(config.onshape.url, default_base_url=config.onshape.base_url)
    api = client or OnshapeClient(base_url=ref.base_url)

    asm_json = (
        assembly_json
        if assembly_json is not None
        else api.get_assembly_definition(
            ref,
            configuration=config.onshape.configuration,
        )
    )
    mate_values = (
        api.get_mate_values(ref, configuration=config.onshape.configuration)
        if fetch_mate_values
        else None
    )

    leaves, mates, occ_transforms, mate_group_links = _parse_assembly_structure(
        asm_json,
        mate_values,
        include_hidden=config.onshape.include_hidden,
        include_standard_content=config.onshape.include_standard_content,
    )

    # Older API payloads without `featureData.mateLimits` fall back to per-scope `/features` calls.
    if fetch_mate_limits and not any(m.limits_from_definition for m in mates):
        _populate_mate_limits(
            mates,
            ref,
            api,
            configuration=config.onshape.configuration,
        )

    j1_pref = (
        {"REVOLUTE", "CYLINDRICAL"}
        if config.kinematics.joint1_kind == "revolute"
        else {"SLIDER", "CYLINDRICAL"}
        if config.kinematics.joint1_kind == "prismatic"
        else {"SLIDER", "REVOLUTE", "CYLINDRICAL"}
    )
    j2_pref = (
        {"SLIDER", "CYLINDRICAL"}
        if config.kinematics.joint2_kind == "prismatic"
        else {"REVOLUTE", "CYLINDRICAL"}
        if config.kinematics.joint2_kind == "revolute"
        else {"REVOLUTE", "SLIDER", "CYLINDRICAL"}
    )
    # Preserve single-slider / single-revolute auto-detection when no mate names are specified.
    if not config.onshape.elevator_mate and config.kinematics.joint1_kind == "auto":
        j1_pref = {"SLIDER", "CYLINDRICAL"}
    if not config.onshape.arm_mate and config.kinematics.joint2_kind == "auto":
        j2_pref = {"REVOLUTE", "CYLINDRICAL"}

    elevator_mate = _find_mate_by_name(mates, config.onshape.elevator_mate, j1_pref)
    arm_mate = _find_mate_by_name(mates, config.onshape.arm_mate, j2_pref)

    warnings, detected_topology = _assign_groups(
        leaves,
        set(occ_transforms.keys()),
        mates,
        mate_group_links,
        elevator_mate,
        arm_mate,
        static_patterns=config.onshape.static_patterns,
        elevator_patterns=config.onshape.elevator_patterns,
        arm_patterns=config.onshape.arm_patterns,
        requested_topology=config.kinematics.topology,
    )
    kin = _resolve_kinematics(config, elevator_mate, arm_mate, detected_topology, warnings)

    return AssemblyInspection(
        mates=mates,
        occurrences=leaves,
        elevator_mate=elevator_mate,
        arm_mate=arm_mate,
        kinematics=kin,
        topology=detected_topology,
        warnings=warnings,
    )


_MESH_MEM_CACHE_LOCK = threading.Lock()
_MESH_MEM_CACHE: OrderedDict[tuple[str, int, int], tuple[trimesh.Trimesh, int]] = OrderedDict()
_MESH_MEM_CACHE_BYTES = 0
_MESH_MEM_CACHE_MAX_BYTES = (
    int(os.environ.get("INTERFERENCE_CHECKER_MESH_CACHE_MB", "160")) * 1024 * 1024
)


def clear_mesh_cache() -> None:
    """Clear the in-memory decoded Onshape STL mesh cache."""
    global _MESH_MEM_CACHE_BYTES
    with _MESH_MEM_CACHE_LOCK:
        _MESH_MEM_CACHE.clear()
        _MESH_MEM_CACHE_BYTES = 0


def _mesh_nbytes(mesh: trimesh.Trimesh) -> int:
    return int(mesh.vertices.nbytes + mesh.faces.nbytes)


def _mem_cache_get(cpath: Path) -> trimesh.Trimesh | None:
    try:
        st = cpath.stat()
    except OSError:
        return None
    key = (str(cpath.resolve()), st.st_mtime_ns, st.st_size)
    with _MESH_MEM_CACHE_LOCK:
        item = _MESH_MEM_CACHE.get(key)
        if item is None:
            return None
        _MESH_MEM_CACHE.move_to_end(key)
        return item[0]


def _mem_cache_put(cpath: Path, mesh: trimesh.Trimesh) -> None:
    global _MESH_MEM_CACHE_BYTES
    try:
        st = cpath.stat()
    except OSError:
        return
    key = (str(cpath.resolve()), st.st_mtime_ns, st.st_size)
    nbytes = max(1, _mesh_nbytes(mesh))
    if nbytes > _MESH_MEM_CACHE_MAX_BYTES:
        return
    with _MESH_MEM_CACHE_LOCK:
        old = _MESH_MEM_CACHE.pop(key, None)
        if old is not None:
            _MESH_MEM_CACHE_BYTES -= old[1]
        _MESH_MEM_CACHE[key] = (mesh, nbytes)
        _MESH_MEM_CACHE_BYTES += nbytes
        while _MESH_MEM_CACHE_BYTES > _MESH_MEM_CACHE_MAX_BYTES and len(_MESH_MEM_CACHE) > 1:
            _, (_, evicted_bytes) = _MESH_MEM_CACHE.popitem(last=False)
            _MESH_MEM_CACHE_BYTES -= evicted_bytes


_STL_BIN_DTYPE = np.dtype(
    [("normals", "<f4", (3,)), ("verts", "<f4", (3, 3)), ("attr", "<u2")]
)
_STL_HASH_C0 = np.uint64(0x9E3779B185EBCA87)
_STL_HASH_C1 = np.uint64(0xC2B2AE3D27D4EB4F)
_STL_HASH_C2 = np.uint64(0x165667B19E3779F9)
_STL_VOID12 = np.dtype((np.void, 12))


def _load_stl_bytes(raw: bytes) -> trimesh.Trimesh:
    """Fast direct NumPy binary STL parser with bit-exact vertex deduplication (ASCII fallback)."""
    n_bytes = len(raw)
    if n_bytes >= 84:
        (n_tris,) = struct.unpack_from("<I", raw, 80)
        if 84 + n_tris * 50 == n_bytes:
            if n_tris == 0:
                return trimesh.Trimesh()
            if not (raw[:5].lower() == b"solid" and b"facet" in raw[:256].lower()):
                data = np.frombuffer(raw, dtype=_STL_BIN_DTYPE, offset=84, count=n_tris)
                v_raw = np.array(data["verts"].reshape(-1, 3), dtype=np.float32, copy=True)
                # Normalize IEEE-754 -0.0 -> +0.0 before bit-exact deduplication.
                v_raw += np.float32(0.0)
                u = v_raw.view(np.uint32)
                with np.errstate(over="ignore"):
                    h = (
                        (u[:, 0].astype(np.uint64) * _STL_HASH_C0)
                        ^ (u[:, 1].astype(np.uint64) * _STL_HASH_C1)
                        ^ (u[:, 2].astype(np.uint64) * _STL_HASH_C2)
                    )
                order = np.argsort(h)
                ho = h[order]
                uo = u[order]
                same_v = (
                    (uo[1:, 0] == uo[:-1, 0])
                    & (uo[1:, 1] == uo[:-1, 1])
                    & (uo[1:, 2] == uo[:-1, 2])
                )
                same_h = ho[1:] == ho[:-1]
                if np.array_equal(same_v, same_h):
                    diff = np.empty(len(order), dtype=bool)
                    diff[0] = True
                    diff[1:] = ~same_h
                    verts = v_raw[order[diff]].astype(np.float64)
                    inv = np.empty(len(order), dtype=np.int64)
                    inv[order] = np.cumsum(diff, dtype=np.int64) - 1
                else:
                    keys = v_raw.view(_STL_VOID12).ravel()
                    _, first_idx, inv = np.unique(
                        keys, return_index=True, return_inverse=True
                    )
                    verts = v_raw[first_idx].astype(np.float64)
                faces = inv.reshape(-1, 3)
                return trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    loaded = trimesh.load(io.BytesIO(raw), file_type="stl")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        return trimesh.util.concatenate(geoms) if geoms else trimesh.Trimesh()
    return loaded


def _load_stl_file(cpath: Path) -> trimesh.Trimesh:
    return _load_stl_bytes(cpath.read_bytes())


def _parse_point_array(raw_pts: Any) -> np.ndarray | None:
    if not raw_pts:
        return None
    first = raw_pts[0]
    if isinstance(first, dict):
        get_xyz = itemgetter("x", "y", "z")
        return np.array(list(map(get_xyz, raw_pts)), dtype=np.float64)
    if isinstance(first, (list, tuple)):
        return np.asarray(raw_pts, dtype=np.float64)
    return np.asarray(raw_pts, dtype=np.float64).reshape(-1, 3)


def _tessellated_body_to_trimesh(
    body: dict[str, Any],
    fallback_points: list[Any] | None = None,
) -> trimesh.Trimesh:
    """Convert an Onshape tessellatedfaces body JSON object into a `trimesh.Trimesh` (meters)."""
    raw_pts = body.get("facetPoints") or fallback_points
    pts_arr = _parse_point_array(raw_pts)

    faces_data = body.get("faces", ())
    facets = [facet for face in faces_data for facet in face.get("facets", ())]
    if not facets:
        return trimesh.Trimesh()

    # Fast vectorized paths for homogeneous Onshape facet payloads.
    f0 = facets[0]
    if "vertices" in f0 and f0["vertices"]:
        try:
            v0 = f0["vertices"][0]
            if isinstance(v0, dict):
                get_xyz = itemgetter("x", "y", "z")
                verts_flat = [get_xyz(v) for facet in facets for v in facet["vertices"]]
            else:
                verts_flat = [(v[0], v[1], v[2]) for facet in facets for v in facet["vertices"]]
            if len(verts_flat) == 3 * len(facets):
                v_arr = np.asarray(verts_flat, dtype=np.float64)
                f_arr = np.arange(len(v_arr), dtype=np.int64).reshape(-1, 3)
                return trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=True)
        except (KeyError, IndexError, TypeError):
            pass
    elif "indices" in f0 and f0["indices"] and pts_arr is not None:
        try:
            f_arr = np.asarray([facet["indices"] for facet in facets], dtype=np.int64)
            if f_arr.ndim == 2 and f_arr.shape[1] == 3:
                return trimesh.Trimesh(vertices=pts_arr, faces=f_arr, process=True)
        except (KeyError, ValueError, TypeError):
            pass

    # Fallback for mixed or non-triangle facets.
    tri_verts: list[tuple[float, float, float]] = []
    tri_indices: list[tuple[int, int, int]] = []
    for facet in facets:
        verts = facet.get("vertices")
        if verts and len(verts) == 3:
            for v in verts:
                if isinstance(v, dict):
                    tri_verts.append((float(v["x"]), float(v["y"]), float(v["z"])))
                else:
                    tri_verts.append((float(v[0]), float(v[1]), float(v[2])))
        else:
            idxs = facet.get("indices")
            if idxs and len(idxs) == 3 and pts_arr is not None:
                tri_indices.append((int(idxs[0]), int(idxs[1]), int(idxs[2])))

    if tri_verts:
        v_arr = np.asarray(tri_verts, dtype=np.float64)
        f_arr = np.arange(len(v_arr), dtype=np.int64).reshape(-1, 3)
        return trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=True)
    if tri_indices and pts_arr is not None:
        return trimesh.Trimesh(
            vertices=pts_arr,
            faces=np.asarray(tri_indices, dtype=np.int64),
            process=True,
        )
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
    *,
    assembly_json: dict[str, Any] | None = None,
) -> tuple[RobotModel, AssemblyInspection]:
    """Load an Onshape Assembly into a ready-to-sweep `RobotModel`, caching part STLs."""
    ref = parse_onshape_url(config.onshape.url, default_base_url=config.onshape.base_url)
    api = client or OnshapeClient(base_url=ref.base_url)
    inspection = inspect_onshape_assembly(config, client=api, assembly_json=assembly_json)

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
    occ_cpaths: list[tuple[LeafOccurrence, Path]] = []
    unique_jobs: dict[Path, LeafOccurrence] = {}
    for occ in active_occurrences:
        cpath = _stl_cache_path(
            cache_dir,
            occ,
            config.onshape.stl_angle_tolerance,
            config.onshape.stl_chord_tolerance,
        )
        occ_cpaths.append((occ, cpath))
        if cpath not in unique_jobs:
            unique_jobs[cpath] = occ

    total_unique = len(unique_jobs)
    done_count = 0

    # 1) Hit in-memory decoded mesh cache first, then load disk-cached STLs in parallel.
    disk_jobs: dict[Path, LeafOccurrence] = {}
    uncached_jobs: dict[Path, LeafOccurrence] = {}
    for cpath, occ in unique_jobs.items():
        mem_mesh = _mem_cache_get(cpath)
        if mem_mesh is not None:
            mesh_cache[cpath] = mem_mesh
            done_count += 1
            if progress_callback is not None:
                progress_callback(done_count, total_unique, occ.instance_name)
        elif cpath.is_file():
            disk_jobs[cpath] = occ
        else:
            uncached_jobs[cpath] = occ

    if disk_jobs:
        if len(disk_jobs) >= 8:
            disk_workers = min(8, os.cpu_count() or 4, len(disk_jobs))
            with ThreadPoolExecutor(max_workers=disk_workers) as pool:
                fut_map = {
                    pool.submit(_load_stl_file, cp): (cp, oc)
                    for cp, oc in disk_jobs.items()
                }
                for fut in as_completed(fut_map):
                    cp, oc = fut_map[fut]
                    mesh = fut.result()
                    _mem_cache_put(cp, mesh)
                    mesh_cache[cp] = mesh
                    done_count += 1
                    if progress_callback is not None:
                        progress_callback(done_count, total_unique, oc.instance_name)
        else:
            for cp, oc in disk_jobs.items():
                mesh = _load_stl_file(cp)
                _mem_cache_put(cp, mesh)
                mesh_cache[cp] = mesh
                done_count += 1
                if progress_callback is not None:
                    progress_callback(done_count, total_unique, oc.instance_name)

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
                del payload
            except Exception:
                return [], items

            for cpath, occ in items:
                mesh = bodies.pop(occ.part_id, None)
                if mesh is not None and len(mesh.faces) > 0:
                    buf = io.BytesIO()
                    mesh.export(buf, file_type="stl")
                    cpath.write_bytes(buf.getvalue())
                    _mem_cache_put(cpath, mesh)
                    resolved.append((cpath, occ.instance_name, mesh))
                else:
                    missing.append((cpath, occ))
            bodies.clear()
            return resolved, missing

        # Limit concurrent JSON studio parses to 3 to keep peak RAM bounded on small servers.
        workers = min(3, max(1, len(by_studio)))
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
            mesh = _load_stl_bytes(raw)
            _mem_cache_put(cpath, mesh)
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
    for occ, cpath in occ_cpaths:
        base_mesh = mesh_cache[cpath]
        if len(base_mesh.faces) == 0 or len(base_mesh.vertices) == 0:
            continue
        parts.append(
            PartMesh(
                name=occ.full_name,
                group=occ.group,
                mesh=None,
                occurrence_path=occ.path,
                metadata={
                    "part_id": occ.part_id,
                    "did": occ.did,
                    "eid": occ.eid,
                },
                base_mesh=base_mesh,
                base_transform=occ.transform,
            )
        )

    return RobotModel(parts=parts, kinematics=inspection.kinematics), inspection
