"""Flask + Gunicorn backend + Onshape Element Right Panel extension UI with OAuth2 & generalized 2-DOF support."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
import gc
import gzip
import json
import os
import secrets
import threading
import time
import uuid

import numpy as np
import requests
from flask import Flask, Response, jsonify, make_response, redirect, request
from werkzeug.middleware.proxy_fix import ProxyFix

from .collision import CollisionEngine
from .config import (
    AppConfig,
    UnitsConfig,
    default_unit_for_kind,
    joint_to_si,
    length_to_meters,
    si_to_joint,
)
from .onshape import (
    OnshapeAPIError,
    OnshapeClient,
    OnshapeDocumentRef,
    _load_dotenv_if_present,
    inspect_onshape_assembly,
    load_onshape_model,
    parse_onshape_url,
)
from .outputs import (
    _resolve_axis_meta,
    build_json_payload,
    build_visualizer_payload,
    render_html_viewer,
)

_LOGO_SVG_PATH = Path(__file__).parent / "assets" / "logo.svg"

# ---------------------------------------------------------------------------
# In-memory OAuth2 session & background sweep job stores
# ---------------------------------------------------------------------------


class _APIError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class OAuthSession:
    access_token: str
    refresh_token: str | None
    expires_at: float
    base_url: str = "https://cad.onshape.com"


@dataclass
class SweepJob:
    job_id: str
    status: str = "queued"  # queued | loading | sweeping | done | error
    stage: str = "Queued"
    progress: float = 0.0
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    payload: dict[str, Any] | None = None
    # Large finished responses are stored gzip-compressed only (~5-10x less RAM per job).
    viewer_html_gz: bytes | None = None
    done_response_gz: bytes | None = None
    mate_meta: dict[str, Any] | None = None
    # Live (nx, nt) int8 preview while sweeping: -1 pending, 0 safe, 1 collision, 2 margin.
    live_grid: np.ndarray | None = None
    # (nx, nt) bool mask of user-excluded cells (shown as collisions in the preview immediately).
    live_exclude: np.ndarray | None = None
    # Axis values/labels so the panel can draw the preview in the final map's frame.
    live_meta: dict[str, Any] | None = None


def _gzip_response(body_gz: bytes, mimetype: str) -> Response:
    """Serve pre-gzipped bytes directly, or decompress for clients without gzip support."""
    accept = request.headers.get("Accept-Encoding", "")
    if "gzip" in accept.lower():
        resp = Response(body_gz, mimetype=mimetype)
        resp.headers["Content-Encoding"] = "gzip"
    else:
        resp = Response(gzip.decompress(body_gz), mimetype=mimetype)
    resp.headers["Vary"] = "Accept-Encoding"
    return resp


_SESSIONS: dict[str, OAuthSession] = {}
_OAUTH_STATES: dict[str, float] = {}
_JOBS: dict[str, SweepJob] = {}
_JOBS_LOCK = threading.Lock()
_SESSION_LOCK = threading.Lock()
_SESSION_STORE_PATH: Path | None = None
_MAX_JOBS = 4


def _load_persisted_sessions(store_path: Path) -> None:
    if not store_path.is_file():
        return
    try:
        raw = json.loads(store_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return
        now = time.time()
        with _SESSION_LOCK:
            for sid, item in raw.items():
                if not isinstance(sid, str) or not isinstance(item, dict):
                    continue
                tok = item.get("access_token")
                if not isinstance(tok, str) or not tok:
                    continue
                exp = float(item.get("expires_at", 0.0))
                rtok = item.get("refresh_token")
                # Keep if still valid or refreshable
                if exp > now or (isinstance(rtok, str) and rtok):
                    _SESSIONS[sid] = OAuthSession(
                        access_token=tok,
                        refresh_token=rtok if isinstance(rtok, str) else None,
                        expires_at=exp,
                        base_url=str(item.get("base_url") or "https://cad.onshape.com"),
                    )
    except Exception:
        pass


def _save_persisted_sessions() -> None:
    store_path = _SESSION_STORE_PATH
    if store_path is None:
        return
    try:
        store_path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        with _SESSION_LOCK:
            data = {
                sid: {
                    "access_token": s.access_token,
                    "refresh_token": s.refresh_token,
                    "expires_at": s.expires_at,
                    "base_url": s.base_url,
                }
                for sid, s in _SESSIONS.items()
                if s.expires_at > now or s.refresh_token
            }
        tmp = store_path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        os.replace(tmp, store_path)
    except Exception:
        pass


def _oauth_config() -> dict[str, str]:
    _load_dotenv_if_present()
    return {
        "client_id": os.environ.get("ONSHAPE_OAUTH_CLIENT_ID", ""),
        "client_secret": os.environ.get("ONSHAPE_OAUTH_CLIENT_SECRET", ""),
        "redirect_uri": os.environ.get("ONSHAPE_OAUTH_REDIRECT_URI", ""),
        "oauth_host": os.environ.get("ONSHAPE_OAUTH_HOST", "https://oauth.onshape.com").rstrip("/"),
        "base_url": os.environ.get("ONSHAPE_BASE_URL", "https://cad.onshape.com").rstrip("/"),
    }


def _has_api_keys() -> bool:
    _load_dotenv_if_present()
    return bool(os.environ.get("ONSHAPE_ACCESS_KEY") and os.environ.get("ONSHAPE_SECRET_KEY"))


def _resolve_session_token() -> str | None:
    return request.headers.get("X-Session-Token") or request.cookies.get("ic_session")


def _refresh_if_needed(sess: OAuthSession) -> None:
    if time.time() < sess.expires_at - 60 or not sess.refresh_token:
        return
    oc = _oauth_config()
    if not oc["client_id"] or not oc["client_secret"]:
        return
    resp = requests.post(
        f"{oc['oauth_host']}/oauth/token",
        data={
            "grant_type": "refresh_token",
            "refresh_token": sess.refresh_token,
            "client_id": oc["client_id"],
            "client_secret": oc["client_secret"],
        },
        timeout=30,
    )
    if resp.status_code == 200:
        tok = resp.json()
        sess.access_token = tok["access_token"]
        if tok.get("refresh_token"):
            sess.refresh_token = tok["refresh_token"]
        sess.expires_at = time.time() + float(tok.get("expires_in", 3600))
        _save_persisted_sessions()


def _make_onshape_client(base_url: str) -> OnshapeClient:
    token_id = _resolve_session_token()
    if token_id:
        if token_id not in _SESSIONS and _SESSION_STORE_PATH is not None:
            _load_persisted_sessions(_SESSION_STORE_PATH)
        if token_id in _SESSIONS:
            sess = _SESSIONS[token_id]
            _refresh_if_needed(sess)
            return OnshapeClient(access_token=sess.access_token, base_url=base_url)
    if _has_api_keys():
        return OnshapeClient(base_url=base_url)
    raise _APIError(
        401,
        "Not authenticated with Onshape. Sign in via OAuth2 or configure ONSHAPE_ACCESS_KEY/ONSHAPE_SECRET_KEY.",
    )


def _cache_identity() -> str:
    """Per-user identity for server-side caches (never share Onshape data across sessions)."""
    token_id = _resolve_session_token()
    if token_id and token_id in _SESSIONS:
        return f"s:{token_id}"
    return "apikey"


# ---------------------------------------------------------------------------
# Short-lived assembly-definition cache: lets a sweep reuse the definition that /api/inspect
# fetched moments earlier (gzipped, ~10x smaller than the JSON). Workspace refs are only reused
# if the document's current microversion is unchanged (any edit, including moving parts, makes a
# new microversion); version/microversion refs are immutable.
# ---------------------------------------------------------------------------


@dataclass
class _AsmCacheEntry:
    raw_gz: bytes
    microversion: str
    stored_at: float


_ASM_CACHE: dict[tuple[str, ...], _AsmCacheEntry] = {}
_ASM_CACHE_LOCK = threading.Lock()
_ASM_CACHE_MAX = 4
_ASM_CACHE_TTL_S = 15 * 60.0


def _asm_cache_key(identity: str, ref: OnshapeDocumentRef) -> tuple[str, ...]:
    return (identity, ref.base_url, ref.did, ref.wvm, ref.wvmid, ref.eid)


def _fetch_assembly_json(client: Any, ref: OnshapeDocumentRef, identity: str) -> dict[str, Any]:
    """Fetch the assembly definition (1 API call) and remember it for a following sweep."""
    if hasattr(client, "get_assembly_definition_bytes"):
        raw = client.get_assembly_definition_bytes(ref)
        asm = json.loads(raw)
    else:
        asm = client.get_assembly_definition(ref)
        raw = json.dumps(asm, separators=(",", ":")).encode("utf-8")
    mv = str((asm.get("rootAssembly") or {}).get("documentMicroversion") or "")
    if mv:
        entry = _AsmCacheEntry(raw_gz=gzip.compress(raw, compresslevel=3), microversion=mv, stored_at=time.time())
        with _ASM_CACHE_LOCK:
            _ASM_CACHE[_asm_cache_key(identity, ref)] = entry
            while len(_ASM_CACHE) > _ASM_CACHE_MAX:
                oldest = min(_ASM_CACHE, key=lambda k: _ASM_CACHE[k].stored_at)
                _ASM_CACHE.pop(oldest, None)
    return asm


def _get_assembly_json(client: Any, ref: OnshapeDocumentRef, identity: str) -> dict[str, Any]:
    """Reuse a recent cached definition when provably unchanged; otherwise fetch it fresh."""
    key = _asm_cache_key(identity, ref)
    with _ASM_CACHE_LOCK:
        entry = _ASM_CACHE.get(key)
    if entry is not None and time.time() - entry.stored_at <= _ASM_CACHE_TTL_S:
        fresh = ref.wvm != "w"
        if not fresh and hasattr(client, "get_current_microversion"):
            try:
                fresh = client.get_current_microversion(ref) == entry.microversion
            except Exception:
                fresh = False
        if fresh:
            return json.loads(gzip.decompress(entry.raw_gz))
    return _fetch_assembly_json(client, ref, identity)


def _ref_from_params(
    *,
    url: str | None = None,
    document_id: str | None = None,
    wvm: str | None = None,
    wvm_id: str | None = None,
    workspace_id: str | None = None,
    element_id: str | None = None,
    server: str | None = None,
) -> OnshapeDocumentRef:
    valid_server = (
        server.strip()
        if (server and server.strip().startswith(("http://", "https://")))
        else ""
    )
    base = (valid_server or _oauth_config()["base_url"] or "https://cad.onshape.com").rstrip("/")
    if url:
        return parse_onshape_url(url, default_base_url=base)
    if not document_id or not element_id:
        raise _APIError(
            400,
            "Provide either `url` or `documentId`, `elementId`, and `workspaceId`/`wvmId`.",
        )
    resolved_wvm = (wvm or "w").lower()
    if resolved_wvm not in ("w", "v", "m"):
        resolved_wvm = "w"
    resolved_wvmid = wvm_id or workspace_id
    if not resolved_wvmid:
        raise _APIError(400, "Missing `workspaceId` or `wvmId`.")
    return OnshapeDocumentRef(
        base_url=base,
        did=document_id,
        wvm=resolved_wvm,
        wvmid=resolved_wvmid,
        eid=element_id,
    )


def _ref_to_url(ref: OnshapeDocumentRef) -> str:
    return f"{ref.base_url}/documents/{ref.did}/{ref.wvm}/{ref.wvmid}/e/{ref.eid}"


# ---------------------------------------------------------------------------
# Request Parsing & Validation
# ---------------------------------------------------------------------------

_DEFAULT_IGNORE_PARTS = ["*Bearing*", "*Bolt*", "*Screw*", "*Washer*", "*Nut*", "*Rivet*"]


@dataclass
class SweepRequest:
    joint1_mate: str
    joint2_mate: str
    url: str | None = None
    document_id: str | None = None
    wvm: str | None = None
    wvm_id: str | None = None
    workspace_id: str | None = None
    element_id: str | None = None
    server: str | None = None

    joint1_kind: str = "auto"  # auto | prismatic | revolute
    joint2_kind: str = "auto"
    topology: str = "auto"  # auto | serial | parallel

    q1_unit: str = "in"
    q2_unit: str = "deg"
    q1_min: float = 0.0
    q1_max: float = 30.0
    q1_steps: int = 121
    q2_min: float = -180.0
    q2_max: float = 180.0
    q2_steps: int = 241
    invert_q1: bool = False
    invert_q2: bool = False
    wrap_q1: bool = False
    wrap_q2: bool = False
    exclude_q1: list[tuple[float, float]] = field(default_factory=list)
    exclude_q2: list[tuple[float, float]] = field(default_factory=list)

    fast: bool = True
    clearance_margin: float = 0.25
    check_link2_vs_static: bool = True
    check_link2_vs_link1: bool = True
    check_link1_vs_static: bool = False
    ignore_parts: list[str] = field(default_factory=lambda: list(_DEFAULT_IGNORE_PARTS))
    ignore_always_colliding: bool = True


@dataclass
class SetPoseRequest:
    job_id: str
    q1: float
    q2: float
    url: str | None = None
    document_id: str | None = None
    wvm: str | None = None
    wvm_id: str | None = None
    workspace_id: str | None = None
    element_id: str | None = None
    server: str | None = None


def _require_json_dict() -> dict[str, Any]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise _APIError(400, "Expected JSON object body.")
    return data


def _parse_exclude_ranges(raw: Any) -> list[tuple[float, float]]:
    """Parse excluded axis intervals from either `[[a, b], ...]` or `'a..b, c..d'`."""
    out: list[tuple[float, float]] = []
    if raw is None:
        return out
    if isinstance(raw, str):
        for chunk in raw.split(","):
            s = chunk.strip()
            if not s:
                continue
            sep = ".." if ".." in s else (":" if ":" in s else None)
            if sep is None:
                raise _APIError(422, f"Invalid excluded range '{s}'. Use 'a..b' (e.g. '120..180').")
            parts = s.split(sep, 1)
            try:
                out.append((float(parts[0].strip()), float(parts[1].strip())))
            except ValueError as exc:
                raise _APIError(422, f"Invalid numeric bounds in excluded range '{s}'.") from exc
        return out
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                try:
                    out.append((float(item[0]), float(item[1])))
                except (TypeError, ValueError) as exc:
                    raise _APIError(422, f"Invalid excluded range entry {item!r}.") from exc
        return out
    return out


def _axis_excluded_mask(
    vals: np.ndarray,
    ranges: list[tuple[float, float]],
    *,
    wrap: bool,
) -> np.ndarray:
    mask = np.zeros(len(vals), dtype=bool)
    eps = 1e-9
    for a, b in ranges:
        if a <= b:
            mask |= (vals >= a - eps) & (vals <= b + eps)
        elif wrap:
            mask |= (vals >= a - eps) | (vals <= b + eps)
        else:
            mask |= (vals >= b - eps) & (vals <= a + eps)
    return mask


def _parse_sweep_request(data: dict[str, Any]) -> SweepRequest:
    j1 = data.get("joint1_mate")
    j2 = data.get("joint2_mate")
    if not isinstance(j1, str) or not j1 or not isinstance(j2, str) or not j2:
        raise _APIError(422, "Missing required fields `joint1_mate` and `joint2_mate`.")
    try:
        q1_steps = int(data.get("q1_steps", 121))
        q2_steps = int(data.get("q2_steps", 241))
        q1_min = float(data.get("q1_min", 0.0))
        q1_max = float(data.get("q1_max", 30.0))
        q2_min = float(data.get("q2_min", -180.0))
        q2_max = float(data.get("q2_max", 180.0))
        clearance_margin = max(0.0, float(data.get("clearance_margin", 0.25)))
    except (TypeError, ValueError) as exc:
        raise _APIError(422, f"Invalid numeric sweep parameter: {exc}") from exc

    if not (2 <= q1_steps <= 301):
        raise _APIError(422, "`q1_steps` must be between 2 and 301.")
    if not (2 <= q2_steps <= 721):
        raise _APIError(422, "`q2_steps` must be between 2 and 721.")

    raw_ignore = data.get("ignore_parts")
    ignore_parts = (
        [str(x) for x in raw_ignore]
        if isinstance(raw_ignore, list)
        else list(_DEFAULT_IGNORE_PARTS)
    )

    return SweepRequest(
        url=data.get("url"),
        document_id=data.get("document_id") or data.get("documentId"),
        wvm=data.get("wvm"),
        wvm_id=data.get("wvm_id") or data.get("wvmId"),
        workspace_id=data.get("workspace_id") or data.get("workspaceId"),
        element_id=data.get("element_id") or data.get("elementId"),
        server=data.get("server"),
        joint1_mate=j1,
        joint2_mate=j2,
        joint1_kind=str(data.get("joint1_kind", "auto")),
        joint2_kind=str(data.get("joint2_kind", "auto")),
        topology=str(data.get("topology", "auto")),
        q1_unit=str(data.get("q1_unit", "in")),
        q2_unit=str(data.get("q2_unit", "deg")),
        q1_min=q1_min,
        q1_max=q1_max,
        q1_steps=q1_steps,
        q2_min=q2_min,
        q2_max=q2_max,
        q2_steps=q2_steps,
        invert_q1=bool(data.get("invert_q1", False)),
        invert_q2=bool(data.get("invert_q2", False)),
        wrap_q1=bool(data.get("wrap_q1", False)),
        wrap_q2=bool(data.get("wrap_q2", False)),
        exclude_q1=_parse_exclude_ranges(data.get("exclude_q1")),
        exclude_q2=_parse_exclude_ranges(data.get("exclude_q2")),
        fast=bool(data.get("fast", True)),
        clearance_margin=clearance_margin,
        check_link2_vs_static=bool(data.get("check_link2_vs_static", True)),
        check_link2_vs_link1=bool(data.get("check_link2_vs_link1", True)),
        check_link1_vs_static=bool(data.get("check_link1_vs_static", False)),
        ignore_parts=ignore_parts,
        ignore_always_colliding=bool(data.get("ignore_always_colliding", True)),
    )


def _parse_set_pose_request(data: dict[str, Any]) -> SetPoseRequest:
    job_id = data.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        raise _APIError(422, "Missing required field `job_id`.")
    try:
        q1 = float(data["q1"])
        q2 = float(data["q2"])
    except (KeyError, TypeError, ValueError) as exc:
        raise _APIError(422, f"Missing or invalid `q1`/`q2`: {exc}") from exc

    return SetPoseRequest(
        url=data.get("url"),
        document_id=data.get("document_id") or data.get("documentId"),
        wvm=data.get("wvm"),
        wvm_id=data.get("wvm_id") or data.get("wvmId"),
        workspace_id=data.get("workspace_id") or data.get("workspaceId"),
        element_id=data.get("element_id") or data.get("elementId"),
        server=data.get("server"),
        job_id=job_id,
        q1=q1,
        q2=q2,
    )


# ---------------------------------------------------------------------------
# Flask App Factory
# ---------------------------------------------------------------------------


def create_app(*, cache_dir: str | None = None) -> Flask:
    global _SESSION_STORE_PATH
    resolved_cache_dir = cache_dir or os.environ.get("INTERFERENCE_CHECKER_CACHE_DIR", ".onshape_cache")
    _SESSION_STORE_PATH = Path(resolved_cache_dir) / "_sessions.json"
    _load_persisted_sessions(_SESSION_STORE_PATH)
    app = Flask(__name__)
    # Respect X-Forwarded-For, X-Forwarded-Proto, X-Forwarded-Host from Nginx / Cloudflare.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)  # type: ignore[method-assign]

    @app.errorhandler(_APIError)
    def _handle_api_error(exc: _APIError):
        return jsonify({"detail": exc.detail}), exc.status_code

    @app.after_request
    def _frame_headers(response: Response) -> Response:
        # Allow Onshape to embed /panel inside its Element Right Panel iframe.
        response.headers["Content-Security-Policy"] = (
            "frame-ancestors 'self' https://*.onshape.com https://cad.onshape.com"
        )
        return response

    @app.get("/")
    def root_redirect():
        qs = request.query_string.decode("utf-8", errors="replace")
        return redirect(f"/panel?{qs}" if qs else "/panel")

    @app.get("/api/health")
    def health():
        return jsonify({"ok": True})

    @app.get("/api/auth/status")
    def auth_status():
        oc = _oauth_config()
        oauth_enabled = bool(oc["client_id"] and oc["client_secret"] and oc["redirect_uri"])
        tok = _resolve_session_token()
        if tok and tok not in _SESSIONS and _SESSION_STORE_PATH is not None:
            _load_persisted_sessions(_SESSION_STORE_PATH)
        if tok and tok in _SESSIONS:
            return jsonify({"authenticated": True, "mode": "oauth", "oauth_enabled": oauth_enabled})
        if _has_api_keys():
            return jsonify({"authenticated": True, "mode": "api_key", "oauth_enabled": oauth_enabled})
        return jsonify({"authenticated": False, "mode": "none", "oauth_enabled": oauth_enabled})

    @app.get("/oauth/login")
    def oauth_login():
        oc = _oauth_config()
        missing = [
            env_name
            for k, env_name in (
                ("client_id", "ONSHAPE_OAUTH_CLIENT_ID"),
                ("client_secret", "ONSHAPE_OAUTH_CLIENT_SECRET"),
                ("redirect_uri", "ONSHAPE_OAUTH_REDIRECT_URI"),
            )
            if not oc[k]
        ]
        if missing:
            raise _APIError(
                500,
                f"OAuth2 is misconfigured. Missing env var(s): {', '.join(missing)}.",
            )
        state = secrets.token_urlsafe(24)
        _OAUTH_STATES[state] = time.time() + 600
        params = urlencode(
            {
                "response_type": "code",
                "client_id": oc["client_id"],
                "redirect_uri": oc["redirect_uri"],
                "state": state,
            }
        )
        return redirect(f"{oc['oauth_host']}/oauth/authorize?{params}")

    @app.get("/oauth/callback")
    def oauth_callback():
        code = request.args.get("code")
        state = request.args.get("state")
        error = request.args.get("error")
        error_description = request.args.get("error_description")

        if error:
            raise _APIError(
                400,
                f"Onshape OAuth error: {error} ({error_description or ''})",
            )
        if not code:
            raise _APIError(400, "Missing OAuth authorization code.")
        if state is not None:
            exp = _OAUTH_STATES.pop(state, None)
            if exp is None or time.time() > exp:
                raise _APIError(400, "Invalid or expired OAuth2 state.")
        oc = _oauth_config()
        if not (oc["client_id"] and oc["client_secret"] and oc["redirect_uri"]):
            raise _APIError(
                500,
                "Missing ONSHAPE_OAUTH_CLIENT_ID, ONSHAPE_OAUTH_CLIENT_SECRET, or ONSHAPE_OAUTH_REDIRECT_URI.",
            )
        resp = requests.post(
            f"{oc['oauth_host']}/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": oc["client_id"],
                "client_secret": oc["client_secret"],
                "redirect_uri": oc["redirect_uri"],
            },
            timeout=30,
        )
        if resp.status_code != 200:
            raise _APIError(
                502,
                f"Onshape OAuth token exchange failed (HTTP {resp.status_code}): {resp.text[:300]}",
            )
        tok = resp.json()
        sid = secrets.token_urlsafe(32)
        with _SESSION_LOCK:
            _SESSIONS[sid] = OAuthSession(
                access_token=tok["access_token"],
                refresh_token=tok.get("refresh_token"),
                expires_at=time.time() + float(tok.get("expires_in", 3600)),
                base_url=oc["base_url"],
            )
        _save_persisted_sessions()
        # Deliver session token back to iframe opener (works even when 3rd-party cookies are blocked!)
        html = f"""<!DOCTYPE html><html><body style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#ffffff;color:#1f2328;padding:24px;font-size:13px;">
        <p style="margin:0;">Signed in to Onshape. Returning to panel…</p>
        <script>
          const sid = {json.dumps(sid)};
          if (window.opener) {{
            window.opener.postMessage({{ type: "ic_onshape_auth", sessionToken: sid }}, window.location.origin);
            window.close();
          }} else {{
            sessionStorage.setItem("ic_session_token", sid);
            window.location.href = "/panel";
          }}
        </script></body></html>"""
        response = make_response(html)
        response.mimetype = "text/html"
        response.set_cookie(
            "ic_session",
            sid,
            httponly=True,
            secure=True,
            samesite="None",
            max_age=86400 * 7,
        )
        return response

    @app.get("/api/inspect")
    def api_inspect():
        ref = _ref_from_params(
            url=request.args.get("url"),
            document_id=request.args.get("documentId"),
            wvm=request.args.get("wvm"),
            wvm_id=request.args.get("wvmId"),
            workspace_id=request.args.get("workspaceId"),
            element_id=request.args.get("elementId"),
            server=request.args.get("server"),
        )
        client = _make_onshape_client(ref.base_url)

        cfg = AppConfig(source="onshape")
        cfg.onshape.url = _ref_to_url(ref)
        cfg.onshape.elevator_mate = request.args.get("joint1Mate", "")
        cfg.onshape.arm_mate = request.args.get("joint2Mate", "")

        try:
            asm_json = _fetch_assembly_json(client, ref, _cache_identity())
            insp = inspect_onshape_assembly(
                cfg, client=client, fetch_mate_limits=True, assembly_json=asm_json
            )
            del asm_json
        except (OnshapeAPIError, ValueError) as exc:
            raise _APIError(400, str(exc)) from exc

        movable_mates = []
        for m in insp.mates:
            if m.suppressed:
                continue
            mt = m.mate_type.upper()
            if mt not in ("SLIDER", "REVOLUTE", "CYLINDRICAL"):
                continue
            kind = "prismatic" if mt == "SLIDER" else "revolute"
            unit = "in" if kind == "prismatic" else "deg"
            val_display = None
            if kind == "prismatic" and m.translation_z is not None:
                val_display = round(si_to_joint(m.translation_z, unit, "prismatic"), 3)
            elif kind == "revolute" and m.rotation_z is not None:
                val_display = round(si_to_joint(m.rotation_z, unit, "revolute"), 2)

            lim_min = (
                round(si_to_joint(m.limit_min_si, unit, kind), 3)
                if m.limit_min_si is not None
                else None
            )
            lim_max = (
                round(si_to_joint(m.limit_max_si, unit, kind), 3)
                if m.limit_max_si is not None
                else None
            )
            if lim_min is not None and lim_max is not None:
                range_tag = f" · {lim_min:g}..{lim_max:g} {unit}"
            elif lim_min is not None:
                range_tag = f" · ≥{lim_min:g} {unit}"
            elif lim_max is not None:
                range_tag = f" · ≤{lim_max:g} {unit}"
            else:
                range_tag = ""

            movable_mates.append(
                {
                    "id": m.mate_id,
                    "name": m.name,
                    "scope": m.scope_name,
                    "scope_path": list(m.scope_prefix),
                    "label": f"[{m.scope_name}] {m.name} ({mt}{range_tag})",
                    "mate_type": mt,
                    "kind": kind,
                    "value": val_display,
                    "limit_min": lim_min,
                    "limit_max": lim_max,
                    "unit": unit,
                    "z_axis": [round(float(v), 4) for v in m.world_z_axis]
                    if m.world_z_axis is not None
                    else None,
                }
            )

        # Sort root and shallow-scope mates first so robot joints appear at the top of dropdowns
        movable_mates.sort(
            key=lambda item: (0 if item["scope"] == "<ROOT>" else item["scope"].count("/") + 1, item["name"].lower())
        )

        counts = {"static": 0, "elevator": 0, "arm": 0}
        for occ in insp.occurrences:
            counts[occ.group] += 1

        return jsonify(
            {
                "ref": {"did": ref.did, "wvm": ref.wvm, "wvmid": ref.wvmid, "eid": ref.eid},
                "movable_mates": movable_mates,
                "selected_joint1": insp.elevator_mate.mate_id if insp.elevator_mate else None,
                "selected_joint2": insp.arm_mate.mate_id if insp.arm_mate else None,
                "topology": insp.topology,
                "group_counts": counts,
                "warnings": insp.warnings,
            }
        )

    @app.post("/api/sweep")
    def api_start_sweep():
        body = _parse_sweep_request(_require_json_dict())
        ref = _ref_from_params(
            url=body.url,
            document_id=body.document_id,
            wvm=body.wvm,
            wvm_id=body.wvm_id,
            workspace_id=body.workspace_id,
            element_id=body.element_id,
            server=body.server,
        )
        client = _make_onshape_client(ref.base_url)
        identity = _cache_identity()

        job_id = uuid.uuid4().hex[:12]
        job = SweepJob(job_id=job_id, status="loading", stage="Inspecting assembly & fetching meshes...")
        with _JOBS_LOCK:
            _JOBS[job_id] = job
            # Keep memory bounded (last _MAX_JOBS jobs)
            if len(_JOBS) > _MAX_JOBS:
                oldest = sorted(_JOBS.values(), key=lambda j: j.created_at)[:-_MAX_JOBS]
                for oj in oldest:
                    _JOBS.pop(oj.job_id, None)

        def _worker() -> None:
            try:
                cfg = AppConfig(source="onshape")
                cfg.onshape.url = _ref_to_url(ref)
                cfg.onshape.elevator_mate = body.joint1_mate
                cfg.onshape.arm_mate = body.joint2_mate
                cfg.onshape.cache_dir = resolved_cache_dir
                cfg.onshape.batch_partstudio_export = True
                cfg.kinematics.joint1_kind = body.joint1_kind  # type: ignore[assignment]
                cfg.kinematics.joint2_kind = body.joint2_kind  # type: ignore[assignment]
                cfg.kinematics.topology = body.topology  # type: ignore[assignment]
                cfg.kinematics.invert_x = body.invert_q1
                cfg.kinematics.invert_theta = body.invert_q2
                cfg.units = UnitsConfig(
                    x=body.q1_unit,
                    theta=body.q2_unit,
                    clearance="in",
                    mesh="m",
                )
                cfg.collision.ignore_parts = list(body.ignore_parts)
                cfg.collision.check_arm_vs_static = body.check_link2_vs_static
                cfg.collision.check_arm_vs_elevator = body.check_link2_vs_link1
                cfg.collision.check_elevator_vs_static = body.check_link1_vs_static
                cfg.collision.compute_clearance = not body.fast
                cfg.collision.clearance_margin = body.clearance_margin
                cfg.collision.ignore_always_colliding_pairs = body.ignore_always_colliding

                def _dl_prog(done: int, total: int, name: str) -> None:
                    job.status = "loading"
                    job.progress = 0.45 * (done / max(1, total))
                    job.stage = f"Loading meshes ({done}/{total}): {name}"

                asm_json = _get_assembly_json(client, ref, identity)
                model, insp = load_onshape_model(
                    cfg, client=client, progress_callback=_dl_prog, assembly_json=asm_json
                )
                del asm_json
                kin = model.kinematics

                u1 = default_unit_for_kind(kin.joint1.kind, cfg.units.x)
                u2 = default_unit_for_kind(kin.joint2.kind, cfg.units.theta)
                cfg.units.x = u1
                cfg.units.theta = u2

                q1_vals = np.linspace(
                    joint_to_si(body.q1_min, u1, kin.joint1.kind),
                    joint_to_si(body.q1_max, u1, kin.joint1.kind),
                    body.q1_steps,
                )
                q2_vals = np.linspace(
                    joint_to_si(body.q2_min, u2, kin.joint2.kind),
                    joint_to_si(body.q2_max, u2, kin.joint2.kind),
                    body.q2_steps,
                )

                engine = CollisionEngine(
                    model,
                    check_arm_vs_static=cfg.collision.check_arm_vs_static,
                    check_arm_vs_elevator=cfg.collision.check_arm_vs_elevator,
                    check_elevator_vs_static=cfg.collision.check_elevator_vs_static,
                    ignore_parts=cfg.collision.ignore_parts,
                )

                q1_wrap = bool(body.wrap_q1 and kin.joint1.kind == "revolute")
                q2_wrap = bool(body.wrap_q2 and kin.joint2.kind == "revolute")
                ex_mask: np.ndarray | None = None
                ex1 = ex2 = None
                if body.exclude_q1 or body.exclude_q2:
                    q1_user_arr = np.linspace(body.q1_min, body.q1_max, body.q1_steps)
                    q2_user_arr = np.linspace(body.q2_min, body.q2_max, body.q2_steps)
                    ex1 = np.asarray(_axis_excluded_mask(q1_user_arr, body.exclude_q1, wrap=q1_wrap), dtype=bool)
                    ex2 = np.asarray(_axis_excluded_mask(q2_user_arr, body.exclude_q2, wrap=q2_wrap), dtype=bool)
                    ex_mask = ex1[:, None] | ex2[None, :]
                axis_meta = _resolve_axis_meta(cfg.units, kin)
                job.live_meta = {
                    "x_values": [round(si_to_joint(float(v), u1, kin.joint1.kind), 5) for v in q1_vals],
                    "theta_values": [round(si_to_joint(float(v), u2, kin.joint2.kind), 5) for v in q2_vals],
                    "axes": {
                        **axis_meta,
                        "q1_wrap": q1_wrap,
                        "q2_wrap": q2_wrap,
                        "q1_excluded": [[a, b] for a, b in body.exclude_q1],
                        "q2_excluded": [[a, b] for a, b in body.exclude_q2],
                    },
                }
                job.live_exclude = ex_mask
                job.live_grid = np.full((len(q1_vals), len(q2_vals)), -1, dtype=np.int8)
                job.status = "sweeping"
                job.stage = f"Preparing {len(q1_vals)}×{len(q2_vals)} pose sweep..."
                job.progress = 0.45

                # Precompute phases run before any pose finishes; report them so the UI never stalls.
                phase_labels = {
                    "link2_link1": f"Checking {kin.joint2.name} vs. {kin.joint1.name} links at each {u2} step",
                    "link2_static": f"Checking {kin.joint2.name} link vs. robot at each {u2} step",
                    "link1_static": f"Checking {kin.joint1.name} link vs. robot at each {u1} step",
                }

                def _stage_prog(phase: str, done: int, total: int) -> None:
                    job.progress = 0.45 + 0.08 * (done / max(1, total))
                    job.stage = f"{phase_labels.get(phase, 'Precomputing')} ({done}/{total})..."

                def _sw_prog(done: int, total: int) -> None:
                    job.progress = 0.53 + 0.42 * (done / max(1, total))
                    job.stage = f"Sweeping poses ({done}/{total})..."

                margin_m = length_to_meters(cfg.collision.clearance_margin, cfg.units.clearance)
                # Use workers=1 inside the multithreaded Gunicorn server to avoid fork()-in-threads deadlocks.
                result = engine.sweep(
                    q1_vals,
                    q2_vals,
                    compute_clearance=cfg.collision.compute_clearance,
                    clearance_margin_m=margin_m,
                    check_margin_when_fast=margin_m > 0.0,
                    ignore_always_colliding_pairs=cfg.collision.ignore_always_colliding_pairs,
                    workers=1,
                    progress_callback=_sw_prog,
                    stage_callback=_stage_prog,
                    live_grid=job.live_grid,
                )
                job.live_grid = None
                job.live_exclude = None
                job.live_meta = None

                job.stage = "Building 2D map & 3D visualizer..."
                job.progress = 0.96
                if ex_mask is not None and ex1 is not None and ex2 is not None:
                    nx_r, nt_r = result.shape
                    p1 = ("Excluded range", kin.joint1.name)
                    p2 = ("Excluded range", kin.joint2.name)
                    result.collision_grid[ex_mask] = True
                    result.margin_violation_grid[ex_mask] = False
                    if result.clearance_grid_m is not None:
                        result.clearance_grid_m[ex_mask] = 0.0
                    for ix, it in zip(*np.nonzero(ex_mask)):
                        cell = result.colliding_pairs_grid[ix][it]
                        if ex1[ix] and p1 not in cell:
                            cell.append(p1)
                        if ex2[it] and p2 not in cell:
                            cell.append(p2)
                    if np.any(ex1):
                        result.pair_collision_counts[p1] = int(np.count_nonzero(ex1)) * nt_r
                    if np.any(ex2):
                        result.pair_collision_counts[p2] = int(np.count_nonzero(ex2)) * nx_r

                payload = build_json_payload(
                    result,
                    cfg.units,
                    kinematics=kin,
                    q1_wrap=q1_wrap,
                    q2_wrap=q2_wrap,
                    q1_excluded=[[a, b] for a, b in body.exclude_q1],
                    q2_excluded=[[a, b] for a, b in body.exclude_q2],
                )
                viz_payload = build_visualizer_payload(
                    model, cfg.units, ignore_parts=cfg.collision.ignore_parts
                )
                payload_json = json.dumps(payload, separators=(",", ":"))
                viz_json = json.dumps(viz_payload, separators=(",", ":"))
                viewer_html = render_html_viewer(payload_json, viz_json)

                mate_meta = {
                    "joint1": {
                        "feature_id": insp.elevator_mate.mate_id if insp.elevator_mate else None,
                        "name": insp.elevator_mate.name if insp.elevator_mate else kin.joint1.name,
                        "owner_path": list(insp.elevator_mate.scope_prefix) if insp.elevator_mate else [],
                        "kind": kin.joint1.kind,
                        "unit": u1,
                        "invert": kin.joint1.invert,
                    },
                    "joint2": {
                        "feature_id": insp.arm_mate.mate_id if insp.arm_mate else None,
                        "name": insp.arm_mate.name if insp.arm_mate else kin.joint2.name,
                        "owner_path": list(insp.arm_mate.scope_prefix) if insp.arm_mate else [],
                        "kind": kin.joint2.kind,
                        "unit": u2,
                        "invert": kin.joint2.invert,
                    },
                }
                can_drive = bool(
                    mate_meta["joint1"]["feature_id"] and mate_meta["joint2"]["feature_id"]
                )
                envelope = json.dumps(
                    {
                        "job_id": job.job_id,
                        "status": "done",
                        "stage": "Done",
                        "progress": 1.0,
                        "error": None,
                        "viewer_url": f"/viewer/{job.job_id}",
                        "can_drive_mates": can_drive,
                    },
                    separators=(",", ":"),
                )
                # Drop Python dict payload once pre-serialized JSON bytes are stored to save RAM.
                job.payload = None
                job.viewer_html_gz = gzip.compress(viewer_html.encode("utf-8"), compresslevel=6)
                del viewer_html, viz_json
                job.mate_meta = mate_meta
                job.done_response_gz = gzip.compress(
                    (envelope[:-1] + f',"payload":{payload_json}}}').encode("utf-8"),
                    compresslevel=6,
                )
                job.progress = 1.0
                job.stage = "Done"
                job.status = "done"
            except Exception as exc:
                job.live_grid = None
                job.live_exclude = None
                job.live_meta = None
                job.status = "error"
                job.error = str(exc)
                job.stage = "Failed"
            finally:
                gc.collect()

        threading.Thread(target=_worker, daemon=True).start()
        return jsonify({"job_id": job_id, "status": job.status})

    @app.get("/api/jobs/<job_id>")
    def api_job_status(job_id: str):
        job = _JOBS.get(job_id)
        if job is None:
            raise _APIError(404, "Sweep job not found")
        if job.status == "done" and job.done_response_gz is not None:
            return _gzip_response(job.done_response_gz, "application/json")
        resp: dict[str, Any] = {
            "job_id": job.job_id,
            "status": job.status,
            "stage": job.stage,
            "progress": round(job.progress, 3),
            "error": job.error,
        }
        if job.status == "done":
            resp["payload"] = job.payload
            resp["viewer_url"] = f"/viewer/{job.job_id}"
            resp["can_drive_mates"] = bool(
                job.mate_meta
                and job.mate_meta["joint1"]["feature_id"]
                and job.mate_meta["joint2"]["feature_id"]
            )
        live = job.live_grid
        if live is not None and request.args.get("live") == "1":
            # One ASCII char per cell ('0' pending, '1' safe, '2' collision, '3' margin), row-major by q1.
            # Highly repetitive, so it gzips to a few KB even for 301x721 grids.
            ex = job.live_exclude
            shown = np.where(ex, np.int8(1), live) if ex is not None and ex.shape == live.shape else live
            resp["live"] = {
                "shape": [int(live.shape[0]), int(live.shape[1])],
                "cells": (shown + 49).astype(np.uint8).tobytes().decode("ascii"),
            }
            if request.args.get("meta") == "1" and job.live_meta is not None:
                resp["live"]["meta"] = job.live_meta
            body = json.dumps(resp, separators=(",", ":")).encode("utf-8")
            if "gzip" in request.headers.get("Accept-Encoding", "").lower():
                out = Response(gzip.compress(body, compresslevel=1), mimetype="application/json")
                out.headers["Content-Encoding"] = "gzip"
            else:
                out = Response(body, mimetype="application/json")
            out.headers["Vary"] = "Accept-Encoding"
            out.headers["Cache-Control"] = "no-store"
            return out
        return jsonify(resp)

    @app.get("/viewer/<job_id>")
    def full_viewer(job_id: str):
        job = _JOBS.get(job_id)
        if job is None or job.viewer_html_gz is None:
            raise _APIError(404, "Completed sweep viewer not found")
        return _gzip_response(job.viewer_html_gz, "text/html")

    @app.post("/api/set-pose")
    def api_set_pose():
        body = _parse_set_pose_request(_require_json_dict())
        job = _JOBS.get(body.job_id)
        if job is None or not job.mate_meta:
            raise _APIError(404, "Sweep job metadata not found")
        ref = _ref_from_params(
            url=body.url,
            document_id=body.document_id,
            wvm=body.wvm,
            wvm_id=body.wvm_id,
            workspace_id=body.workspace_id,
            element_id=body.element_id,
            server=body.server,
        )
        client = _make_onshape_client(ref.base_url)

        # Fetch current matevalues so we preserve exact jsonType and fields expected by Onshape POST /matevalues
        current_mvs = client.get_mate_values(ref)
        mv_map = {
            (tuple(mv.get("ownerOccurrencePath", [])), str(mv.get("featureId") or mv.get("mateId") or "")): dict(mv)
            for mv in current_mvs
        }

        updates: list[dict[str, Any]] = []
        for meta, q_user in ((job.mate_meta["joint1"], body.q1), (job.mate_meta["joint2"], body.q2)):
            fid = meta["feature_id"]
            opath = tuple(meta["owner_path"])
            if not fid:
                continue
            q_si = joint_to_si(q_user, meta["unit"], meta["kind"])
            if meta["invert"]:
                q_si = -q_si
            entry = mv_map.get((opath, fid))
            if entry is None:
                entry = {
                    "jsonType": "Slider" if meta["kind"] == "prismatic" else "Revolute",
                    "featureId": fid,
                    "mateName": meta["name"],
                    "ownerOccurrencePath": list(opath),
                }
            if meta["kind"] == "prismatic":
                entry["translationZ"] = float(q_si)
            else:
                entry["rotationZ"] = float(q_si)
            updates.append(entry)

        if not updates:
            raise _APIError(400, "No mate IDs available to update.")

        try:
            client.set_mate_values(ref, updates)
        except OnshapeAPIError as exc:
            raise _APIError(400, str(exc)) from exc
        return jsonify({"ok": True, "updated": len(updates)})

    @app.get("/logo.svg")
    def logo_svg():
        if not _LOGO_SVG_PATH.is_file():
            raise _APIError(404, "Logo asset not found")
        resp = Response(_LOGO_SVG_PATH.read_bytes(), mimetype="image/svg+xml")
        resp.headers["Cache-Control"] = "public, max-age=86400"
        return resp

    @app.get("/panel")
    def panel_page():
        return Response(_PANEL_HTML, mimetype="text/html")

    return app


# ---------------------------------------------------------------------------
# Compact Element Right Panel UI (works inside Onshape iframe AND standalone)
# ---------------------------------------------------------------------------

_PANEL_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>2-DOF Interference Checker — Onshape</title>
<link rel="icon" type="image/svg+xml" href="/logo.svg" />
<style>
  :root {
    --os-bg: #ffffff;
    --os-surface: #f7f8fa;
    --os-hover: #f0f2f5;
    --os-border: #d9dee3;
    --os-border-strong: #c4cbd2;
    --os-divider: #e6e9ed;
    --os-text: #1f2328;
    --os-text-secondary: #57606a;
    --os-text-muted: #6e7781;
    --os-blue: #1659b5;
    --os-blue-hover: #114894;
    --os-blue-tint: #ebf3fc;
    --os-blue-border: #99bde8;
    --os-ok: #1a7f37;
    --os-ok-bg: #edf7f0;
    --os-warn: #9a6700;
    --os-warn-bg: #fdf6e3;
    --os-danger: #c62828;
    --os-danger-bg: #fdf2f2;
    --os-danger-border: #f1c4c4;
    --radius: 3px;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: #eef0f3;
    color: var(--os-text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 12px;
    line-height: 1.4;
    -webkit-font-smoothing: antialiased;
  }
  .shell {
    max-width: 460px;
    margin: 0 auto;
    min-height: 100vh;
    background: var(--os-bg);
  }
  @media (min-width: 462px) {
    .shell {
      border-left: 1px solid var(--os-border);
      border-right: 1px solid var(--os-border);
    }
  }

  /* Top header bar matching Onshape right-panel chrome */
  .panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    height: 38px;
    padding: 0 12px;
    background: var(--os-surface);
    border-bottom: 1px solid var(--os-border);
  }
  .panel-title {
    display: flex;
    align-items: center;
    gap: 7px;
    margin: 0;
    font-size: 13px;
    font-weight: 600;
    color: var(--os-text);
    letter-spacing: -0.01em;
  }
  .panel-title svg { color: var(--os-blue); flex-shrink: 0; }
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    font-weight: 500;
    color: var(--os-text-secondary);
    padding: 2px 7px;
    border-radius: 3px;
    border: 1px solid var(--os-border);
    background: var(--os-bg);
  }
  .status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--os-text-muted);
    flex-shrink: 0;
  }
  .status-pill.ok .status-dot { background: var(--os-ok); }
  .status-pill.warn .status-dot { background: var(--os-warn); }
  .status-pill.info .status-dot { background: var(--os-blue); }

  /* Inline banners */
  .banner {
    margin: 10px 12px 0;
    padding: 8px 10px;
    border-radius: var(--radius);
    font-size: 11.5px;
    line-height: 1.4;
  }
  .banner-err {
    background: var(--os-danger-bg);
    border: 1px solid var(--os-danger-border);
    color: var(--os-danger);
  }
  .banner-pick {
    background: var(--os-blue-tint);
    border: 1px solid var(--os-blue-border);
    color: #0f3d7a;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  /* Flat CAD sections separated by hairlines */
  .section {
    padding: 12px;
    border-bottom: 1px solid var(--os-divider);
  }
  .section-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
    gap: 8px;
  }
  .section-title {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--os-text-secondary);
    margin: 0;
  }
  .meta-tag {
    font-size: 10.5px;
    font-weight: 500;
    color: var(--os-text-secondary);
    background: var(--os-surface);
    border: 1px solid var(--os-border);
    border-radius: 2px;
    padding: 1px 6px;
  }
  /* Live sweep: map is drawn in place; controls below it stay inert until the result lands. */
  #mapCard.map-live #mapCanvas { cursor: progress; }
  #mapCard.map-live .row,
  #mapCard.map-live #driveBtn,
  #mapCard.map-live .export-row,
  #mapCard.map-live #pathPanel { opacity: 0.45; pointer-events: none; }
  .meta-tag.ok {
    color: var(--os-ok);
    background: var(--os-ok-bg);
    border-color: #b7dfc2;
  }

  /* Joint blocks */
  .joint-block {
    padding-bottom: 10px;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--os-divider);
  }
  .joint-block:last-of-type {
    padding-bottom: 0;
    margin-bottom: 0;
    border-bottom: none;
  }
  .joint-hdr {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 5px;
  }
  .joint-name {
    font-size: 12px;
    font-weight: 600;
    color: var(--os-text);
  }
  .joint-axis {
    font-weight: 400;
    color: var(--os-text-muted);
    font-size: 11px;
    margin-left: 4px;
  }
  .joint-hint {
    font-size: 11px;
    color: var(--os-text-muted);
    font-variant-numeric: tabular-nums;
    text-align: right;
  }

  /* Form controls in Onshape CAD dialog style */
  label.fld {
    display: block;
    font-size: 11px;
    font-weight: 500;
    color: var(--os-text-secondary);
    margin: 0;
  }
  input[type="text"],
  input[type="number"],
  input:not([type]),
  select {
    width: 100%;
    height: 28px;
    padding: 0 7px;
    margin-top: 3px;
    background: var(--os-bg);
    color: var(--os-text);
    border: 1px solid var(--os-border-strong);
    border-radius: var(--radius);
    font-family: inherit;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    outline: none;
    transition: border-color 0.12s, box-shadow 0.12s;
  }
  input:focus, select:focus {
    border-color: var(--os-blue);
    box-shadow: 0 0 0 2px rgba(22, 89, 181, 0.16);
  }
  select {
    padding-right: 22px;
    cursor: pointer;
  }
  .sel-row {
    display: flex;
    gap: 5px;
    align-items: center;
    margin-bottom: 7px;
  }
  .sel-row select { margin-top: 0; flex: 1; min-width: 0; }

  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
  .row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }

  .check-inline {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11.5px;
    color: var(--os-text-secondary);
    cursor: pointer;
    user-select: none;
  }
  .check-inline input[type="checkbox"] {
    width: 13px;
    height: 13px;
    margin: 0;
    accent-color: var(--os-blue);
    cursor: pointer;
  }

  /* Buttons */
  button {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    height: 28px;
    padding: 0 10px;
    background: var(--os-bg);
    color: var(--os-text);
    border: 1px solid var(--os-border-strong);
    border-radius: var(--radius);
    font-family: inherit;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: background-color 0.1s, border-color 0.1s;
    white-space: nowrap;
  }
  button:hover:not(:disabled) {
    background: var(--os-hover);
    border-color: #aeb7c2;
  }
  button.primary {
    background: var(--os-blue);
    border-color: var(--os-blue);
    color: #ffffff;
  }
  button.primary:hover:not(:disabled) {
    background: var(--os-blue-hover);
    border-color: var(--os-blue-hover);
  }
  button.active {
    background: var(--os-blue-tint);
    border-color: var(--os-blue);
    color: var(--os-blue);
  }
  button.pick-btn {
    padding: 0 8px;
    font-size: 11.5px;
    flex-shrink: 0;
  }
  button.btn-sm {
    height: 24px;
    padding: 0 8px;
    font-size: 11px;
  }
  button:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }

  /* Collapsible options */
  details.options-box {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid var(--os-divider);
  }
  details.options-box summary {
    list-style: none;
    display: flex;
    align-items: center;
    gap: 5px;
    cursor: pointer;
    font-size: 11.5px;
    font-weight: 500;
    color: var(--os-text-secondary);
    user-select: none;
  }
  details.options-box summary::-webkit-details-marker { display: none; }
  details.options-box summary .chev {
    transition: transform 0.12s ease;
    color: var(--os-text-muted);
  }
  details.options-box[open] summary .chev {
    transform: rotate(90deg);
  }
  .options-body {
    margin-top: 8px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  /* Progress bar */
  .prog-track {
    position: relative;
    width: 100%;
    height: 3px;
    background: var(--os-divider);
    border-radius: 2px;
    overflow: hidden;
    margin: 10px 0 5px;
  }
  .prog-bar {
    height: 100%;
    width: 0%;
    background: var(--os-blue);
    transition: width 0.2s ease;
  }
  .prog-bar.indet {
    position: absolute;
    left: 0;
    width: 38%;
    animation: os-indet 1.15s ease-in-out infinite;
  }
  @keyframes os-indet {
    0% { transform: translateX(-110%); }
    100% { transform: translateX(300%); }
  }
  .margin-block {
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid var(--os-divider);
  }
  .inline-field input[type="number"]:disabled {
    background: var(--os-surface);
    color: var(--os-text-muted);
    cursor: not-allowed;
  }
  .export-row {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid var(--os-divider);
  }
  .export-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }
  .format-info {
    background: var(--os-surface);
    border: 1px solid var(--os-divider);
    border-radius: var(--radius);
    padding: 7px 9px;
    font-size: 11px;
    color: var(--os-text-secondary);
    line-height: 1.45;
  }
  .format-info dl { margin: 0; }
  .format-info dt { font-weight: 600; color: var(--os-text); margin-top: 4px; }
  .format-info dt:first-child { margin-top: 0; }
  .format-info dd { margin: 1px 0 0; }
  .format-info code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10.5px;
    background: var(--os-bg);
    border: 1px solid var(--os-divider);
    border-radius: 2px;
    padding: 0 3px;
  }
  .ex-row {
    margin-top: 6px;
  }
  .ex-row input {
    height: 25px;
    font-size: 11.5px;
  }
  .hint {
    font-size: 11px;
    color: var(--os-text-muted);
    line-height: 1.4;
  }

  /* 2D map & readout */
  .legend {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 6px;
    font-size: 11px;
    color: var(--os-text-secondary);
  }
  .leg-item { display: inline-flex; align-items: center; gap: 4px; }
  .leg-swatch { width: 8px; height: 8px; border-radius: 1px; display: inline-block; }
  .inline-field {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid var(--os-divider);
  }
  .inline-field label {
    font-size: 12px;
    font-weight: 500;
    color: var(--os-text);
  }
  .inline-field .unit-wrap {
    display: flex;
    align-items: center;
    gap: 5px;
  }
  .inline-field input[type="number"] {
    width: 82px;
    margin-top: 0;
    text-align: right;
  }
  .pose-state.warn { background: var(--os-warn-bg); color: var(--os-warn); border: 1px solid #ead18d; }
  .pose-pairs.warn { color: var(--os-warn); }
  #mapCanvas {
    width: 100%;
    height: 256px;
    display: block;
    border: 1px solid var(--os-border);
    border-radius: var(--radius);
    cursor: crosshair;
    background: #ffffff;
    image-rendering: pixelated;
  }
  .pose-box {
    margin-top: 8px;
    padding: 7px 9px;
    background: var(--os-surface);
    border: 1px solid var(--os-divider);
    border-radius: var(--radius);
    font-size: 11.5px;
    font-variant-numeric: tabular-nums;
    color: var(--os-text);
  }
  .pose-state {
    display: inline-block;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.03em;
    padding: 1px 5px;
    border-radius: 2px;
    margin-right: 5px;
    vertical-align: middle;
  }
  .pose-state.ok { background: var(--os-ok-bg); color: var(--os-ok); border: 1px solid #b7dfc2; }
  .pose-state.col { background: var(--os-danger-bg); color: var(--os-danger); border: 1px solid var(--os-danger-border); }
  .pose-pairs {
    margin-top: 3px;
    font-size: 11px;
    color: var(--os-danger);
    word-break: break-word;
  }
  .wp-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 5px 8px;
    margin-bottom: 4px;
    background: var(--os-bg);
    border: 1px solid var(--os-border);
    border-radius: var(--radius);
    font-size: 11.5px;
    font-variant-numeric: tabular-nums;
    cursor: pointer;
  }
  .wp-item:hover {
    border-color: var(--os-blue);
    background: var(--os-blue-tint);
  }
  .hidden { display: none !important; }
</style>
</head>
<body>
<div class="shell">
  <header class="panel-header">
    <h1 class="panel-title">
      <img src="/logo.svg" alt="" width="20" height="20" style="display:block;flex-shrink:0;" />
      <span>Interference Checker</span>
    </h1>
  </header>

  <div id="errBox" class="banner banner-err hidden"></div>
  <div id="selBanner" class="banner banner-pick hidden"></div>

  <!-- Auth Section (shown only when OAuth login is required) -->
  <section id="authCard" class="section hidden">
    <div class="section-hdr">
      <h2 class="section-title">Onshape Authorization</h2>
    </div>
    <p class="hint" style="margin:0 0 10px;">Sign in with your Onshape account to inspect assembly mates and compute a 2-DOF collision map.</p>
    <button id="oauthLoginBtn" class="primary" style="width:100%;">Sign in with Onshape</button>
  </section>

  <!-- Assembly Setup Section -->
  <section id="setupCard" class="section">
    <div class="section-hdr">
      <h2 class="section-title">Joints &amp; Range</h2>
    </div>

    <div id="inspectProgWrap" class="hidden" style="margin-bottom:10px;">
      <div class="prog-track" style="margin:0 0 4px;"><div class="prog-bar indet"></div></div>
      <div id="inspectProgText" class="hint">Loading assembly mates…</div>
    </div>

    <div id="urlInputWrap" class="hidden" style="margin-bottom:10px;padding-bottom:10px;border-bottom:1px solid var(--os-divider);">
      <label class="fld">Assembly URL
        <input id="asmUrlInput" placeholder="https://cad.onshape.com/documents/.../w/.../e/..." />
      </label>
      <button id="loadUrlBtn" style="width:100%;margin-top:6px;">Inspect assembly</button>
    </div>

    <div class="joint-block">
      <div class="joint-hdr">
        <span class="joint-name">Joint 1<span class="joint-axis">Y-axis</span></span>
        <span class="joint-hint" id="j1UnitHint">in</span>
      </div>
      <div class="sel-row">
        <select id="j1Select" aria-label="Joint 1 mate"><option value="">Loading mates…</option></select>
        <button type="button" id="pickJ1Btn" class="pick-btn" title="Select mate from Onshape feature tree">
          <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <circle cx="8" cy="8" r="4.5" stroke="currentColor" stroke-width="1.3"/>
            <path d="M8 1.5v2.2M8 12.3v2.2M1.5 8h2.2M12.3 8h2.2" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
          </svg>
          <span>Pick</span>
        </button>
      </div>
      <div class="grid3">
        <label class="fld">Min <input id="q1Min" type="number" step="any" value="0" /></label>
        <label class="fld">Max <input id="q1Max" type="number" step="any" value="30" /></label>
        <label class="fld">Steps <input id="q1Steps" type="number" min="5" max="301" value="121" /></label>
      </div>
      <div class="row" style="margin-top:6px;gap:12px;">
        <label class="check-inline"><input type="checkbox" id="inv1" /> Invert direction</label>
        <label class="check-inline hidden" id="wrap1Wrap"><input type="checkbox" id="wrap1" /> Wraparound</label>
      </div>
      <div class="ex-row">
        <label class="fld">Exclude ranges (optional)
          <input id="ex1Input" type="text" placeholder="e.g. 0..2, 22..25" />
        </label>
      </div>
    </div>

    <div class="joint-block">
      <div class="joint-hdr">
        <span class="joint-name">Joint 2<span class="joint-axis">X-axis</span></span>
        <span class="joint-hint" id="j2UnitHint">deg</span>
      </div>
      <div class="sel-row">
        <select id="j2Select" aria-label="Joint 2 mate"><option value="">Loading mates…</option></select>
        <button type="button" id="pickJ2Btn" class="pick-btn" title="Select mate from Onshape feature tree">
          <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <circle cx="8" cy="8" r="4.5" stroke="currentColor" stroke-width="1.3"/>
            <path d="M8 1.5v2.2M8 12.3v2.2M1.5 8h2.2M12.3 8h2.2" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
          </svg>
          <span>Pick</span>
        </button>
      </div>
      <div class="grid3">
        <label class="fld">Min <input id="q2Min" type="number" step="any" value="-180" /></label>
        <label class="fld">Max <input id="q2Max" type="number" step="any" value="180" /></label>
        <label class="fld">Steps <input id="q2Steps" type="number" min="5" max="721" value="241" /></label>
      </div>
      <div class="row" style="margin-top:6px;gap:12px;">
        <label class="check-inline"><input type="checkbox" id="inv2" /> Invert direction</label>
        <label class="check-inline hidden" id="wrap2Wrap"><input type="checkbox" id="wrap2" /> Wraparound</label>
      </div>
      <div class="ex-row">
        <label class="fld">Exclude ranges (optional)
          <input id="ex2Input" type="text" placeholder="e.g. 120..180, -180..-150" />
        </label>
      </div>
    </div>

    <div class="margin-block">
      <div class="inline-field" style="margin-top:0;padding-top:0;border-top:none;">
        <label class="check-inline" style="color:var(--os-text);font-weight:500;font-size:12px;">
          <input type="checkbox" id="marginToggle" />
          <span>Clearance offset</span>
        </label>
        <div class="unit-wrap">
          <input id="marginInput" type="number" min="0" step="0.05" value="0.25" disabled />
          <span class="hint">in</span>
        </div>
      </div>
      <div id="marginModeHint" class="hint" style="margin-top:3px;">Off (0 in) — fastest binary collision scan</div>
    </div>

    <details class="options-box">
      <summary>
        <svg class="chev" width="10" height="10" viewBox="0 0 10 10" fill="none" aria-hidden="true">
          <path d="M3 2l4 3-4 3" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <span>Options</span>
      </summary>
      <div class="options-body">
        <div class="grid2">
          <label class="fld">Topology
            <select id="topoSelect">
              <option value="auto" selected>Auto-detect</option>
              <option value="serial">Serial (Base → L1 → L2)</option>
              <option value="parallel">Parallel (Independent)</option>
            </select>
          </label>
          <label class="fld">Evaluation
            <select id="fastSelect">
              <option value="true" selected>Fast binary collision</option>
              <option value="false">Exact clearance</option>
            </select>
          </label>
        </div>
        <label class="fld">Ignore parts (comma-separated patterns)
          <input id="ignoreInput" value="*Bearing*,*Bolt*,*Screw*,*Washer*,*Nut*,*Rivet*" />
        </label>
        <div class="row" style="gap:10px;">
          <label class="check-inline"><input type="checkbox" id="chkL2S" checked /> Link 2 vs Base</label>
          <label class="check-inline"><input type="checkbox" id="chkL2L1" checked /> Link 2 vs Link 1</label>
          <label class="check-inline"><input type="checkbox" id="chkL1S" /> Link 1 vs Base</label>
        </div>
      </div>
    </details>

    <div class="row" style="margin-top:12px;">
      <button id="runBtn" class="primary" style="flex:1;" disabled>Run sweep</button>
      <button id="popoutBtn" disabled>
        <span>Open 3D</span>
        <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <path d="M9.5 2.5H13.5V6.5M13.5 2.5L7.5 8.5M12 9.5V13a.5.5 0 0 1-.5.5H3a.5.5 0 0 1-.5-.5V4.5A.5.5 0 0 1 3 4h3.5" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
      </button>
    </div>

    <div id="progWrap" class="hidden">
      <div class="prog-track"><div id="progBar" class="prog-bar"></div></div>
      <div id="progText" class="hint">Starting…</div>
    </div>
  </section>

  <!-- Interactive 2D Collision Map + Minimal Straight-Line Path Planner -->
  <section id="mapCard" class="section hidden" style="border-bottom:none;">
    <div class="section-hdr" style="margin-bottom:6px;">
      <h2 class="section-title">Configuration Space</h2>
      <span id="mapStats" class="meta-tag ok"></span>
    </div>
    <div class="legend">
      <span class="leg-item"><span class="leg-swatch" style="background:#2da44e;"></span>Safe</span>
      <span class="leg-item"><span class="leg-swatch" style="background:#d4a72c;"></span>Margin</span>
      <span class="leg-item"><span class="leg-swatch" style="background:#cf222e;"></span>Collision</span>
    </div>
    <div id="axisIntervalLine" class="hint" style="margin-bottom:5px;font-variant-numeric:tabular-nums;"></div>
    <canvas id="mapCanvas" width="340" height="248"></canvas>

    <div id="poseLine" class="pose-box">Hover or click a cell on the map to inspect a pose.</div>

    <div class="row" style="margin-top:8px;">
      <button id="pathBtn" style="flex:1;">Path planner: Off</button>
      <button id="clearPathBtn">Clear</button>
      <button id="copyWpBtn" class="hidden">Copy JSON</button>
    </div>

    <button id="driveBtn" style="width:100%;margin-top:6px;" class="hidden">Drive assembly to pose</button>
    <div class="export-row">
      <div class="export-bar">
        <span class="hint">Download sweep</span>
        <div class="row" style="gap:4px;">
          <button type="button" id="dlPngBtn" class="btn-sm">PNG</button>
          <button type="button" id="dlCsvBtn" class="btn-sm">CSV</button>
          <button type="button" id="dlJsonBtn" class="btn-sm">JSON</button>
        </div>
      </div>
      <div class="export-bar">
        <span class="hint">Export code (2D bool)</span>
        <div class="row" style="gap:4px;">
          <button type="button" id="dlJavaBtn" class="btn-sm">Java</button>
          <button type="button" id="dlCppBtn" class="btn-sm">C++</button>
          <button type="button" id="dlPyBtn" class="btn-sm">Python</button>
        </div>
      </div>
      <details class="options-box" style="margin-top:2px;padding-top:6px;">
        <summary>
          <svg class="chev" width="10" height="10" viewBox="0 0 10 10" fill="none" aria-hidden="true">
            <path d="M3 2l4 3-4 3" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
          <span>Download format info</span>
        </summary>
        <div class="format-info" style="margin-top:6px;">
          <dl>
            <dt>PNG</dt>
            <dd>High-res pixel-sharp 2D map with axis intervals (<code>Δ</code>), legend, stats, and any active path.</dd>
            <dt>CSV</dt>
            <dd>One row per grid pose: <code>q1, q2, colliding (0/1), margin_violation (0/1), clearance, colliding_pairs</code>.</dd>
            <dt>JSON</dt>
            <dd>Full payload with <code>axes</code> (units, step <code>Δ</code>, wraparound, excluded ranges), 2D grids, and <code>safe_theta_intervals_by_x</code>.</dd>
            <dt>Java / C++ / Python</dt>
            <dd>Drop-in file (<code>InterferenceMap.java</code>, <code>interference_map.hpp</code>, <code>interference_map.py</code>) with axis bounds, step size, wrap flags, and 2D boolean array <code>[q1_idx][q2_idx]</code> where <code>true</code> = collision <strong>or</strong> within clearance margin.</dd>
          </dl>
        </div>
      </details>
    </div>
    <div id="pathSummary" class="hint" style="margin-top:8px;"></div>
    <div id="wpList" style="margin-top:4px;"></div>
  </section>
</div>

<script>
const QP = new URLSearchParams(window.location.search);
let sessionToken = sessionStorage.getItem("ic_session_token") || "";
let matesList = [];
let matesById = new Map();
let pickingSlot = null; // null | 1 | 2
let currentJobId = null;
let currentViewerUrl = null;
let DATA = null;
let heatmapOffscreen = null;
let lockedCell = null;
let hoverCell = null;
let pathMode = false;
let pathStart = null;
let pathGoal = null;
let minimalWps = null;

const PICK_ICON_SVG = `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="8" cy="8" r="4.5" stroke="currentColor" stroke-width="1.3"/><path d="M8 1.5v2.2M8 12.3v2.2M1.5 8h2.2M12.3 8h2.2" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/></svg>`;

function handleUnauthorized(msg) {
  const hadToken = !!sessionToken;
  sessionToken = "";
  sessionStorage.removeItem("ic_session_token");
  document.getElementById("authCard").classList.remove("hidden");
  document.getElementById("setupCard").classList.add("hidden");
  // First-time visitors (no token yet) just see the Sign In card, not an error.
  showError(hadToken ? (msg || "Session expired. Please sign in with Onshape again.") : null);
}

function getOnshapeOrigin() {
  const s = (QP.get("server") || "").trim();
  if (s.startsWith("https://") && s.includes("onshape.com")) {
    try { return new URL(s).origin; } catch {}
  }
  if (document.referrer) {
    try {
      const refOrigin = new URL(document.referrer).origin;
      if (refOrigin.includes("onshape.com")) return refOrigin;
    } catch {}
  }
  return "https://cad.onshape.com";
}

function initOnshapeClientMessaging() {
  if (window.parent === window) return;
  const docId = QP.get("documentId");
  const wsId = QP.get("workspaceId") || QP.get("wvmId");
  const elId = QP.get("elementId");
  if (!docId || !elId) return;
  const targetOrigin = getOnshapeOrigin();
  const msg = {
    documentId: docId,
    workspaceId: wsId || "",
    elementId: elId,
    messageName: "applicationInit",
  };
  try { window.parent.postMessage(msg, targetOrigin); } catch {}
}

function setPickMode(slot) {
  pickingSlot = (pickingSlot === slot) ? null : slot;
  const b1 = document.getElementById("pickJ1Btn");
  const b2 = document.getElementById("pickJ2Btn");
  b1.classList.toggle("active", pickingSlot === 1);
  b2.classList.toggle("active", pickingSlot === 2);
  b1.innerHTML = pickingSlot === 1 ? "<span>Picking…</span>" : `${PICK_ICON_SVG}<span>Pick</span>`;
  b2.innerHTML = pickingSlot === 2 ? "<span>Picking…</span>" : `${PICK_ICON_SVG}<span>Pick</span>`;

  const banner = document.getElementById("selBanner");
  if (pickingSlot) {
    banner.innerHTML = `<span>Select a <strong>Slider</strong> or <strong>Revolute</strong> mate in the Onshape feature tree for <strong>Joint ${pickingSlot}</strong>.</span>` +
      `<button type="button" class="btn-sm" id="cancelPickBtn">Cancel</button>`;
    banner.classList.remove("hidden");
    document.getElementById("cancelPickBtn").addEventListener("click", () => setPickMode(null));
  } else {
    banner.classList.add("hidden");
  }
}

function collectCandidateTokens(obj, idsOut, namesOut, pathsOut, depth = 0) {
  if (!obj || depth > 6) return;
  if (Array.isArray(obj)) {
    if (obj.length > 0 && obj.every(x => typeof x === "string")) {
      pathsOut.push(obj);
    }
    for (const item of obj) collectCandidateTokens(item, idsOut, namesOut, pathsOut, depth + 1);
    return;
  }
  if (typeof obj !== "object") return;
  for (const [k, v] of Object.entries(obj)) {
    const kl = k.toLowerCase();
    if (typeof v === "string" && v.length > 0) {
      if (kl.includes("featureid") || kl.includes("nodeid") || kl.includes("mateid") || kl === "id" || kl === "entityid" || kl === "selectionid") {
        idsOut.push(v);
      } else if (kl.includes("name") || kl === "label" || kl === "displayname") {
        namesOut.push(v);
      }
    } else if (v && typeof v === "object") {
      if (kl.includes("path") && Array.isArray(v) && v.every(x => typeof x === "string")) {
        pathsOut.push(v);
      }
      collectCandidateTokens(v, idsOut, namesOut, pathsOut, depth + 1);
    }
  }
}

function matchSelectionToMate(payload) {
  if (!matesList.length) return null;
  const ids = [], names = [], paths = [];
  collectCandidateTokens(payload, ids, names, paths);

  for (const cid of ids) {
    const idMatches = matesList.filter(m => m.id === cid);
    if (idMatches.length === 1) return idMatches[0];
    if (idMatches.length > 1 && paths.length > 0) {
      for (const p of paths) {
        const pKey = p.join("/");
        const scoped = idMatches.find(m => m.scope_path.join("/") === pKey || pKey.startsWith(m.scope_path.join("/")));
        if (scoped) return scoped;
      }
      return idMatches[0];
    }
  }

  for (const nm of names) {
    const low = nm.trim().toLowerCase();
    const m = matesList.find(item => item.name.toLowerCase() === low);
    if (m) return m;
  }
  return null;
}

function applyPickedMate(slot, mate) {
  const sel = document.getElementById(slot === 1 ? "j1Select" : "j2Select");
  sel.value = mate.id;
  updateJointDefaults(slot, true);
  setPickMode(null);
  const banner = document.getElementById("selBanner");
  banner.innerHTML = `<span>Assigned <strong>${mate.name}</strong> to Joint ${slot}.</span>`;
  banner.classList.remove("hidden");
  setTimeout(() => { if (!pickingSlot) banner.classList.add("hidden"); }, 2200);
}

function handleOnshapeSelection(data) {
  const matched = matchSelectionToMate(data);
  const banner = document.getElementById("selBanner");
  if (matched) {
    if (pickingSlot === 1 || pickingSlot === 2) {
      applyPickedMate(pickingSlot, matched);
    } else {
      banner.innerHTML = `<span>Selected: <strong>${matched.name}</strong></span>` +
        `<span style="display:flex;gap:4px;"><button type="button" class="btn-sm" id="setSelJ1">Joint 1</button><button type="button" class="btn-sm" id="setSelJ2">Joint 2</button></span>`;
      banner.classList.remove("hidden");
      document.getElementById("setSelJ1").addEventListener("click", () => applyPickedMate(1, matched));
      document.getElementById("setSelJ2").addEventListener("click", () => applyPickedMate(2, matched));
    }
  } else if (pickingSlot) {
    banner.innerHTML = `<span>Selection is not a Slider or Revolute mate.</span>` +
      `<button type="button" class="btn-sm" id="cancelPickBtn">Cancel</button>`;
    banner.classList.remove("hidden");
    document.getElementById("cancelPickBtn").addEventListener("click", () => setPickMode(null));
  }
}

function authHeaders() {
  const h = { "Content-Type": "application/json" };
  if (sessionToken) h["X-Session-Token"] = sessionToken;
  return h;
}

function showError(msg) {
  const el = document.getElementById("errBox");
  if (!msg) { el.classList.add("hidden"); return; }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function contextQuery() {
  const p = new URLSearchParams();
  const urlVal = document.getElementById("asmUrlInput").value.trim() || QP.get("url");
  if (urlVal) { p.set("url", urlVal); return p; }
  for (const k of ["documentId", "wvm", "wvmId", "workspaceId", "elementId", "server"]) {
    if (QP.get(k)) p.set(k, QP.get(k));
  }
  return p;
}

function contextBody() {
  const urlVal = document.getElementById("asmUrlInput").value.trim() || QP.get("url");
  if (urlVal) return { url: urlVal };
  return {
    documentId: QP.get("documentId"),
    wvm: QP.get("wvm") || "w",
    wvmId: QP.get("wvmId") || QP.get("workspaceId"),
    workspaceId: QP.get("workspaceId"),
    elementId: QP.get("elementId"),
    server: QP.get("server"),
  };
}

function fmtStep(val) {
  if (!Number.isFinite(val) || val <= 0) return "0";
  return String(Number(val.toFixed(4)));
}

function updateJointHint(slot) {
  const sel = document.getElementById(slot === 1 ? "j1Select" : "j2Select");
  const m = matesById.get(sel.value);
  if (!m) return;
  const unit = m.kind === "prismatic" ? "in" : "deg";
  const minV = parseFloat(document.getElementById(slot === 1 ? "q1Min" : "q2Min").value);
  const maxV = parseFloat(document.getElementById(slot === 1 ? "q1Max" : "q2Max").value);
  const steps = parseInt(document.getElementById(slot === 1 ? "q1Steps" : "q2Steps").value, 10);
  const stepSz = (Number.isFinite(minV) && Number.isFinite(maxV) && steps > 1)
    ? Math.abs(maxV - minV) / (steps - 1)
    : 0;
  const inv = document.getElementById(slot === 1 ? "inv1" : "inv2").checked;
  const curVal = m.value !== null ? (inv ? -m.value : m.value) : null;
  const stepTxt = stepSz > 0 ? `Δ=${fmtStep(stepSz)} ${unit}` : unit;
  const posTxt = curVal !== null ? ` · now ${Number(curVal.toFixed(2))} ${unit}` : "";
  document.getElementById(slot === 1 ? "j1UnitHint" : "j2UnitHint").textContent = `${stepTxt}${posTxt}`;
}

function updateJointDefaults(slot, autoInvert = true) {
  const sel = document.getElementById(slot === 1 ? "j1Select" : "j2Select");
  const m = matesById.get(sel.value);
  if (!m) return;
  const isPris = m.kind === "prismatic";
  const invEl = document.getElementById(slot === 1 ? "inv1" : "inv2");
  const wrapWrap = document.getElementById(slot === 1 ? "wrap1Wrap" : "wrap2Wrap");
  const wrapEl = document.getElementById(slot === 1 ? "wrap1" : "wrap2");
  wrapWrap.classList.toggle("hidden", isPris);
  if (isPris) wrapEl.checked = false;

  // Auto-invert downward-pointing (-Z) sliders with negative CAD limits (e.g. -25..0 in -> 0..25 in)
  if (autoInvert) {
    const looksDownwardNeg =
      isPris &&
      m.z_axis &&
      m.z_axis[2] < -0.5 &&
      ((m.limit_min !== null && m.limit_min < 0 && (m.limit_max === null || m.limit_max <= 0.01)) ||
        (m.limit_min === null && m.value !== null && m.value < -0.01));
    invEl.checked = Boolean(looksDownwardNeg);
  }
  const inv = invEl.checked;

  let qMin, qMax;
  if (m.limit_min !== null && m.limit_max !== null) {
    qMin = inv ? -m.limit_max : m.limit_min;
    qMax = inv ? -m.limit_min : m.limit_max;
  } else if (m.limit_min !== null) {
    const base = inv ? -m.limit_min : m.limit_min;
    qMin = inv ? base - (isPris ? 30 : 180) : base;
    qMax = inv ? base : base + (isPris ? 30 : 180);
  } else if (m.limit_max !== null) {
    const base = inv ? -m.limit_max : m.limit_max;
    qMin = inv ? base : base - (isPris ? 30 : 180);
    qMax = inv ? base + (isPris ? 30 : 180) : base;
  } else {
    qMin = isPris ? 0 : -180;
    qMax = isPris ? 30 : 180;
  }
  if (qMin > qMax) { const tmp = qMin; qMin = qMax; qMax = tmp; }

  const span = Math.max(1e-3, qMax - qMin);
  const steps = isPris
    ? Math.max(41, Math.min(301, Math.round(span / 0.25) + 1))
    : Math.max(73, Math.min(361, Math.round(span / 1.5) + 1));

  document.getElementById(slot === 1 ? "q1Min" : "q2Min").value = Number(qMin.toFixed(3));
  document.getElementById(slot === 1 ? "q1Max" : "q2Max").value = Number(qMax.toFixed(3));
  document.getElementById(slot === 1 ? "q1Steps" : "q2Steps").value = String(steps);
  updateJointHint(slot);
}

function flipSlotBoundsOnInvert(slot) {
  const minEl = document.getElementById(slot === 1 ? "q1Min" : "q2Min");
  const maxEl = document.getElementById(slot === 1 ? "q1Max" : "q2Max");
  const a = parseFloat(minEl.value), b = parseFloat(maxEl.value);
  if (!Number.isNaN(a) && !Number.isNaN(b)) {
    minEl.value = Number((-b).toFixed(3));
    maxEl.value = Number((-a).toFixed(3));
  }
  updateJointHint(slot);
}

async function inspectAssembly() {
  showError(null);
  const qs = contextQuery();
  if (!qs.get("url") && !qs.get("documentId")) {
    document.getElementById("urlInputWrap").classList.remove("hidden");
    return;
  }
  const j1Sel = document.getElementById("j1Select");
  const j2Sel = document.getElementById("j2Select");
  const p1Btn = document.getElementById("pickJ1Btn");
  const p2Btn = document.getElementById("pickJ2Btn");
  const runBtn = document.getElementById("runBtn");
  const inspWrap = document.getElementById("inspectProgWrap");
  const inspText = document.getElementById("inspectProgText");

  j1Sel.innerHTML = "<option>Loading mates…</option>";
  j2Sel.innerHTML = "<option>Loading mates…</option>";
  j1Sel.disabled = true;
  j2Sel.disabled = true;
  p1Btn.disabled = true;
  p2Btn.disabled = true;
  runBtn.disabled = true;
  inspText.textContent = "Reading assembly mates…";
  inspWrap.classList.remove("hidden");
  const slowTimer = setTimeout(() => {
    inspText.textContent = "Still reading assembly definition (large robots take a few seconds)…";
  }, 1800);

  try {
    const r = await fetch(`/api/inspect?${qs.toString()}`, { headers: authHeaders() });
    const data = await r.json();
    if (r.status === 401) { handleUnauthorized(data.detail); return; }
    if (!r.ok) throw new Error(data.detail || "Inspect failed");

    matesList = data.movable_mates || [];
    matesById.clear();
    j1Sel.innerHTML = "";
    j2Sel.innerHTML = "";

    for (const m of matesList) {
      matesById.set(m.id, m);
      const opt1 = new Option(m.label, m.id);
      const opt2 = new Option(m.label, m.id);
      j1Sel.add(opt1);
      j2Sel.add(opt2);
    }

    if (data.selected_joint1) j1Sel.value = data.selected_joint1;
    if (data.selected_joint2) j2Sel.value = data.selected_joint2;
    else if (data.movable_mates.length >= 2) {
      const slider = data.movable_mates.find(m => m.kind === "prismatic");
      const rev = data.movable_mates.find(m => m.kind === "revolute" && (!slider || m.id !== slider.id));
      if (slider) j1Sel.value = slider.id;
      if (rev) j2Sel.value = rev.id;
      else j2Sel.selectedIndex = Math.min(1, j2Sel.options.length - 1);
    }
    updateJointDefaults(1);
    updateJointDefaults(2);
    runBtn.disabled = data.movable_mates.length < 2;
  } catch (e) {
    showError(e.message);
  } finally {
    clearTimeout(slowTimer);
    inspWrap.classList.add("hidden");
    j1Sel.disabled = false;
    j2Sel.disabled = false;
    p1Btn.disabled = false;
    p2Btn.disabled = false;
  }
}

async function initAuth() {
  // With a document context, go straight to /api/inspect (1 round trip instead of 2):
  // a 401 there reveals the Sign In card via handleUnauthorized().
  if (QP.get("documentId") || QP.get("url")) {
    document.getElementById("authCard").classList.add("hidden");
    document.getElementById("setupCard").classList.remove("hidden");
    await inspectAssembly();
    return;
  }
  try {
    const r = await fetch("/api/auth/status", { headers: authHeaders() });
    const st = await r.json();
    if (st.authenticated) {
      document.getElementById("authCard").classList.add("hidden");
      document.getElementById("setupCard").classList.remove("hidden");
      if (!QP.get("documentId") && !QP.get("url")) {
        document.getElementById("urlInputWrap").classList.remove("hidden");
      } else {
        await inspectAssembly();
      }
    } else {
      document.getElementById("authCard").classList.remove("hidden");
      document.getElementById("setupCard").classList.add("hidden");
    }
  } catch (e) {
    showError(e.message);
  }
}

window.addEventListener("message", (ev) => {
  // 1) Popup OAuth completion from our own server origin
  if (ev.origin === window.location.origin) {
    if (ev.data && ev.data.type === "ic_onshape_auth" && ev.data.sessionToken) {
      sessionToken = ev.data.sessionToken;
      sessionStorage.setItem("ic_session_token", sessionToken);
      showError(null);
      document.getElementById("setupCard").classList.remove("hidden");
      initAuth();
    }
    return;
  }
  // 2) Onshape Client Messaging selection events from parent *.onshape.com window
  if (ev.origin && ev.origin.includes("onshape.com") && ev.data) {
    const mn = String(ev.data.messageName || ev.data.type || "").toUpperCase();
    if (mn.includes("SELECT")) {
      handleOnshapeSelection(ev.data);
    }
  }
});

document.getElementById("oauthLoginBtn").addEventListener("click", () => {
  window.open("/oauth/login", "onshape_oauth", "width=640,height=720");
});
document.getElementById("loadUrlBtn").addEventListener("click", inspectAssembly);
document.getElementById("j1Select").addEventListener("change", () => updateJointDefaults(1, true));
document.getElementById("j2Select").addEventListener("change", () => updateJointDefaults(2, true));
document.getElementById("inv1").addEventListener("change", () => flipSlotBoundsOnInvert(1));
document.getElementById("inv2").addEventListener("change", () => flipSlotBoundsOnInvert(2));
for (const id of ["q1Min", "q1Max", "q1Steps"]) document.getElementById(id).addEventListener("input", () => updateJointHint(1));
for (const id of ["q2Min", "q2Max", "q2Steps"]) document.getElementById(id).addEventListener("input", () => updateJointHint(2));
document.getElementById("pickJ1Btn").addEventListener("click", () => setPickMode(1));
document.getElementById("pickJ2Btn").addEventListener("click", () => setPickMode(2));

function syncMarginToggleUI() {
  const on = document.getElementById("marginToggle").checked;
  const inp = document.getElementById("marginInput");
  const hint = document.getElementById("marginModeHint");
  inp.disabled = !on;
  if (on && !(parseFloat(inp.value) > 0)) {
    inp.value = "0.25";
  }
  hint.textContent = on
    ? "On — checks exact 3D clearance margin (slower)"
    : "Off (0 in) — fastest binary collision scan";
}
document.getElementById("marginToggle").addEventListener("change", syncMarginToggleUI);
syncMarginToggleUI();

// ---------------- Sweep Execution & Polling ----------------
document.getElementById("runBtn").addEventListener("click", async () => {
  showError(null);
  const j1 = matesById.get(document.getElementById("j1Select").value);
  const j2 = matesById.get(document.getElementById("j2Select").value);
  if (!j1 || !j2) { showError("Select both Joint 1 and Joint 2 mates."); return; }

  const marginEnabled = document.getElementById("marginToggle").checked;
  const marginVal = marginEnabled ? Math.max(0, parseFloat(document.getElementById("marginInput").value) || 0) : 0.0;

  const body = {
    ...contextBody(),
    joint1_mate: j1.id,
    joint2_mate: j2.id,
    joint1_kind: j1.kind,
    joint2_kind: j2.kind,
    topology: document.getElementById("topoSelect").value,
    q1_unit: j1.kind === "prismatic" ? "in" : "deg",
    q2_unit: j2.kind === "prismatic" ? "in" : "deg",
    q1_min: parseFloat(document.getElementById("q1Min").value),
    q1_max: parseFloat(document.getElementById("q1Max").value),
    q1_steps: parseInt(document.getElementById("q1Steps").value, 10),
    q2_min: parseFloat(document.getElementById("q2Min").value),
    q2_max: parseFloat(document.getElementById("q2Max").value),
    q2_steps: parseInt(document.getElementById("q2Steps").value, 10),
    invert_q1: document.getElementById("inv1").checked,
    invert_q2: document.getElementById("inv2").checked,
    wrap_q1: j1.kind === "revolute" && document.getElementById("wrap1").checked,
    wrap_q2: j2.kind === "revolute" && document.getElementById("wrap2").checked,
    exclude_q1: document.getElementById("ex1Input").value.trim(),
    exclude_q2: document.getElementById("ex2Input").value.trim(),
    fast: document.getElementById("fastSelect").value === "true",
    clearance_margin: marginVal,
    check_link2_vs_static: document.getElementById("chkL2S").checked,
    check_link2_vs_link1: document.getElementById("chkL2L1").checked,
    check_link1_vs_static: document.getElementById("chkL1S").checked,
    ignore_parts: document.getElementById("ignoreInput").value.split(",").map(s => s.trim()).filter(Boolean),
    ignore_always_colliding: true,
  };

  document.getElementById("runBtn").disabled = true;
  document.getElementById("progWrap").classList.remove("hidden");
  document.getElementById("progBar").style.width = "4%";
  document.getElementById("progText").textContent = "Submitting sweep…";

  try {
    const r = await fetch("/api/sweep", { method: "POST", headers: authHeaders(), body: JSON.stringify(body) });
    const data = await r.json();
    if (r.status === 401) {
      document.getElementById("runBtn").disabled = false;
      document.getElementById("progWrap").classList.add("hidden");
      handleUnauthorized(data.detail);
      return;
    }
    if (!r.ok) throw new Error(data.detail || "Failed to start sweep");
    currentJobId = data.job_id;
    pollJob(currentJobId);
  } catch (e) {
    showError(e.message);
    document.getElementById("runBtn").disabled = false;
  }
});

let LIVE = null;          // { x_values, theta_values, axes, units } while a sweep is running
let liveImg = null;

function packRGB(r, g, b) {
  const isLE = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
  return isLE ? ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0 : ((r << 24) | (g << 16) | (b << 8) | 255) >>> 0;
}

function setMapLive(on) {
  document.getElementById("mapCard").classList.toggle("map-live", on);
}

// Paint the in-progress sweep straight into the final map canvas (same frame, axes & palette).
function drawLiveMap(live, progress) {
  if (!live || !live.cells) return;
  if (live.meta) {
    LIVE = { ...live.meta, units: { x: live.meta.axes.q1_unit, theta: live.meta.axes.q2_unit } };
  }
  if (!LIVE) return;
  const nx = live.shape[0], nt = live.shape[1], cells = live.cells;
  if (cells.length !== nx * nt || LIVE.x_values.length !== nx || LIVE.theta_values.length !== nt) return;

  if (DATA || document.getElementById("mapCard").classList.contains("hidden")) {
    // Switching from a previous result (or nothing) to the live view of this sweep.
    DATA = null;
    hoverCell = null;
    pathStart = null; pathGoal = null; minimalWps = null;
    if (typeof renderPathPanel === "function") renderPathPanel();
    document.getElementById("mapCard").classList.remove("hidden");
    const ax = LIVE.axes;
    const q1Step = nx > 1 ? Math.abs(LIVE.x_values[1] - LIVE.x_values[0]) : 0;
    const q2Step = nt > 1 ? Math.abs(LIVE.theta_values[1] - LIVE.theta_values[0]) : 0;
    document.getElementById("axisIntervalLine").textContent =
      `Y: ${ax.q1_label} (Δ=${fmtStep(q1Step)} ${ax.q1_unit}${ax.q1_wrap ? ", wrap" : ""}) · ` +
      `X: ${ax.q2_label} (Δ=${fmtStep(q2Step)} ${ax.q2_unit}${ax.q2_wrap ? ", wrap" : ""})`;
    document.getElementById("poseLine").textContent = "Sweep in progress — the map fills in as poses finish.";
    setMapLive(true);
  }
  if (!heatmapOffscreen || heatmapOffscreen.width !== nt || heatmapOffscreen.height !== nx || !liveImg) {
    heatmapOffscreen = document.createElement("canvas");
    heatmapOffscreen.width = nt; heatmapOffscreen.height = nx;
    liveImg = heatmapOffscreen.getContext("2d").createImageData(nt, nx);
  }
  const pix = new Uint32Array(liveImg.data.buffer);
  // '0' pending, '1' safe, '2' collision (incl. excluded ranges), '3' margin
  const pal = [packRGB(238, 240, 243), packRGB(45, 164, 78), packRGB(207, 34, 46), packRGB(212, 167, 44)];
  let doneCells = 0;
  for (let ix = 0; ix < nx; ix++) {
    const src = ix * nt, dst = (nx - 1 - ix) * nt;
    for (let it = 0; it < nt; it++) {
      const v = (cells.charCodeAt(src + it) - 48) & 3;
      if (v) doneCells++;
      pix[dst + it] = pal[v];
    }
  }
  heatmapOffscreen.getContext("2d").putImageData(liveImg, 0, 0);
  const stats = document.getElementById("mapStats");
  stats.textContent = `Sweeping… ${Math.round(100 * (progress != null ? progress : doneCells / (nx * nt)))}%`;
  stats.classList.remove("ok");
  renderPanelMap();
}

function endLiveMap() {
  liveImg = null;
  if (LIVE) {
    LIVE = null;
    setMapLive(false);
    document.getElementById("mapStats").classList.add("ok");
    if (!DATA) document.getElementById("mapCard").classList.add("hidden");
  }
}

async function pollJob(jobId) {
  try {
    const r = await fetch(`/api/jobs/${jobId}?live=1${LIVE ? "" : "&meta=1"}`, { headers: authHeaders() });
    const st = await r.json();
    if (r.status === 401) {
      document.getElementById("runBtn").disabled = false;
      handleUnauthorized(st.detail);
      return;
    }
    if (!r.ok) throw new Error(st.detail || "Polling failed");
    document.getElementById("progBar").style.width = `${Math.round(st.progress * 100)}%`;
    document.getElementById("progText").textContent = st.stage;
    // Job progress 0.45..0.95 spans precompute + pose sweep; excluded cells must not inflate it.
    if (st.live) drawLiveMap(st.live, Math.min(1, Math.max(0, (st.progress - 0.45) / 0.50)));

    if (st.status === "done") {
      LIVE = null; liveImg = null; setMapLive(false);
      document.getElementById("mapStats").classList.add("ok");
      document.getElementById("runBtn").disabled = false;
      currentViewerUrl = st.viewer_url;
      document.getElementById("popoutBtn").disabled = false;
      loadSweepResult(st.payload, st.can_drive_mates);
      return;
    }
    if (st.status === "error") {
      document.getElementById("runBtn").disabled = false;
      endLiveMap();
      showError(st.error || "Sweep failed");
      return;
    }
    setTimeout(() => pollJob(jobId), st.status === "sweeping" ? 250 : 400);
  } catch (e) {
    document.getElementById("runBtn").disabled = false;
    showError(e.message);
  }
}

document.getElementById("popoutBtn").addEventListener("click", () => {
  if (currentViewerUrl) window.open(currentViewerUrl, "_blank");
});

// ---------------- Compact 2D Map + Minimal Straight-Line Planner ----------------
const mapCanvas = document.getElementById("mapCanvas");
const mctx = mapCanvas.getContext("2d");
const PAD = { left: 38, right: 10, top: 10, bottom: 26 };
let mapCssW = 340, mapCssH = 256, mapDpr = 1;

function syncMapCanvasResolution() {
  const cw = Math.max(240, Math.round(mapCanvas.clientWidth || 340));
  const ch = Math.max(180, Math.round(mapCanvas.clientHeight || 256));
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const bw = Math.round(cw * dpr);
  const bh = Math.round(ch * dpr);
  if (mapCanvas.width !== bw || mapCanvas.height !== bh) {
    mapCanvas.width = bw;
    mapCanvas.height = bh;
  }
  mapCssW = cw;
  mapCssH = ch;
  mapDpr = dpr;
}

function mapPlotRect() {
  return {
    x: PAD.left,
    y: PAD.top,
    w: Math.max(10, mapCssW - PAD.left - PAD.right),
    h: Math.max(10, mapCssH - PAD.top - PAD.bottom),
  };
}

function isUnsafe(ix, it) {
  return DATA.collision_grid[ix][it] === 1 || DATA.margin_violation_grid[ix][it] === 1;
}

function wrapFlags() {
  return {
    wx: Boolean(DATA && DATA.axes && DATA.axes.q1_wrap),
    wt: Boolean(DATA && DATA.axes && DATA.axes.q2_wrap),
  };
}

function wrappedDelta(a, b, n, wrap) {
  let d = b - a;
  if (wrap && n > 1) {
    if (d > n / 2) d -= n;
    else if (d < -n / 2) d += n;
  }
  return d;
}

function wrapIdx(v, n) {
  return ((v % n) + n) % n;
}

function lineOfSight(ix0, it0, ix1, it1) {
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  const { wx, wt } = wrapFlags();
  const dx = wrappedDelta(ix0, ix1, nx, wx);
  const dt = wrappedDelta(it0, it1, nt, wt);
  const steps = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dt)) * 1.5));
  let pIx = ix0, pIt = it0;
  for (let s = 0; s <= steps; s++) {
    const f = s / steps;
    let rix = Math.round(ix0 + f * dx), rit = Math.round(it0 + f * dt);
    if (wx) rix = wrapIdx(rix, nx);
    if (wt) rit = wrapIdx(rit, nt);
    if (rix < 0 || rix >= nx || rit < 0 || rit >= nt || isUnsafe(rix, rit)) return false;
    if (rix !== pIx && rit !== pIt && (isUnsafe(pIx, rit) || isUnsafe(rix, pIt))) return false;
    pIx = rix; pIt = rit;
  }
  return true;
}

function collapsePanelCorners(wps) {
  if (!wps || wps.length <= 2) return wps;
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  const { wx, wt } = wrapFlags();
  let cur = wps.slice();
  let improved = true;
  while (improved && cur.length >= 3) {
    improved = false;
    for (let i = 0; i + 2 < cur.length; i++) {
      if (lineOfSight(cur[i].ix, cur[i].it, cur[i + 2].ix, cur[i + 2].it)) {
        cur.splice(i + 1, 1);
        improved = true;
        break;
      }
    }
    if (improved) continue;

    const idxs = [];
    for (let i = 0; i + 3 < cur.length; i++) {
      const b = cur[i + 1], c = cur[i + 2];
      idxs.push([Math.hypot(wrappedDelta(b.ix, c.ix, nx, wx), wrappedDelta(b.it, c.it, nt, wt)), i]);
    }
    idxs.sort((u, v) => u[0] - v[0]);

    for (const [, i] of idxs) {
      const A = cur[i], B = cur[i + 1], C = cur[i + 2], D = cur[i + 3];
      let bestM = null, bestLen = Infinity;
      const tryM = (ixRaw, itRaw) => {
        const ix = wx ? wrapIdx(Math.round(ixRaw), nx) : Math.round(ixRaw);
        const it = wt ? wrapIdx(Math.round(itRaw), nt) : Math.round(itRaw);
        if (ix < 0 || ix >= nx || it < 0 || it >= nt || isUnsafe(ix, it)) return;
        const len =
          Math.hypot(wrappedDelta(A.ix, ix, nx, wx), wrappedDelta(A.it, it, nt, wt)) +
          Math.hypot(wrappedDelta(ix, D.ix, nx, wx), wrappedDelta(it, D.it, nt, wt));
        if (len >= bestLen - 1e-6) return;
        if (lineOfSight(A.ix, A.it, ix, it) && lineOfSight(ix, it, D.ix, D.it)) {
          bestLen = len; bestM = { ix, it };
        }
      };

      const dBCx = wrappedDelta(B.ix, C.ix, nx, wx), dBCt = wrappedDelta(B.it, C.it, nt, wt);
      const midX = B.ix + 0.5 * dBCx, midT = B.it + 0.5 * dBCt;
      tryM(midX, midT); tryM(B.ix, C.it); tryM(C.ix, B.it); tryM(A.ix, D.it); tryM(D.ix, A.it);

      const a1 = wrappedDelta(A.ix, B.ix, nx, wx), b1 = wrappedDelta(A.it, B.it, nt, wt);
      const cRelX = a1 + dBCx, cRelT = b1 + dBCt;
      const a2 = wrappedDelta(C.ix, D.ix, nx, wx), b2 = wrappedDelta(C.it, D.it, nt, wt);
      const det = a1 * b2 - b1 * a2;
      const anchors = [[midX, midT]];
      if (Math.abs(det) > 1e-6) {
        const t = (cRelX * b2 - cRelT * a2) / det;
        if (Math.abs(t) < 20) {
          const intX = A.ix + t * a1, intT = A.it + t * b1;
          tryM(intX, intT);
          anchors.push([intX, intT]);
        }
      }
      const bcLen = Math.hypot(dBCx, dBCt);
      if (bcLen > 1e-6) {
        const nx_ = -dBCt / bcLen, nt_ = dBCx / bcLen;
        for (const r of [1, 2, 3, 4, 6, 8, 12, 16, 22]) {
          tryM(midX + r * nx_, midT + r * nt_);
          tryM(midX - r * nx_, midT - r * nt_);
        }
      }
      for (const [ax0, at0] of anchors) {
        for (const r of [1, 2, 3, 5, 8, 12, 18]) {
          for (const [dx, dt] of [[-r,0],[r,0],[0,-r],[0,r],[-r,-r],[-r,r],[r,-r],[r,r]]) {
            tryM(ax0 + dx, at0 + dt);
          }
        }
      }
      if (!bestM) {
        const ptsX = [A.ix, B.ix, C.ix, D.ix], ptsT = [A.it, B.it, C.it, D.it];
        const xLo = Math.max(0, Math.min(...ptsX) - 14), xHi = Math.min(nx - 1, Math.max(...ptsX) + 14);
        const tLo = Math.max(0, Math.min(...ptsT) - 14), tHi = Math.min(nt - 1, Math.max(...ptsT) + 14);
        for (let a = 0; a < 10; a++) {
          const ix = xLo + (a / 9) * (xHi - xLo);
          for (let b = 0; b < 10; b++) tryM(ix, tLo + (b / 9) * (tHi - tLo));
        }
      }
      if (bestM) {
        for (const step of [4, 2, 1]) {
          let moved = true;
          while (moved) {
            moved = false;
            const c = bestM;
            for (const [dx, dt] of [[-step,0],[step,0],[0,-step],[0,step],[-step,-step],[-step,step],[step,-step],[step,step]]) {
              const prev = bestLen;
              tryM(c.ix + dx, c.it + dt);
              if (bestLen < prev - 1e-6) moved = true;
            }
          }
        }
        cur.splice(i + 1, 2, bestM);
        improved = true;
        break;
      }
    }
  }
  return cur;
}

function findMinimalPath(start, goal) {
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  const { wx, wt } = wrapFlags();
  if (isUnsafe(start.ix, start.it) || isUnsafe(goal.ix, goal.it)) return null;
  if (lineOfSight(start.ix, start.it, goal.ix, goal.it)) return [start, goal];

  // Global 2-segment corner search + refinement (wraparound-aware)
  let bestM = null, bestLen = Infinity;
  const tryM = (ixRaw, itRaw) => {
    const ix = wx ? wrapIdx(ixRaw, nx) : ixRaw;
    const it = wt ? wrapIdx(itRaw, nt) : itRaw;
    if (ix < 0 || ix >= nx || it < 0 || it >= nt || isUnsafe(ix, it)) return;
    const len =
      Math.hypot(wrappedDelta(start.ix, ix, nx, wx), wrappedDelta(start.it, it, nt, wt)) +
      Math.hypot(wrappedDelta(ix, goal.ix, nx, wx), wrappedDelta(it, goal.it, nt, wt));
    if (len >= bestLen - 1e-6) return;
    if (lineOfSight(start.ix, start.it, ix, it) && lineOfSight(ix, it, goal.ix, goal.it)) {
      bestLen = len; bestM = { ix, it };
    }
  };
  tryM(start.ix, goal.it); tryM(goal.ix, start.it);
  const gx = Math.min(20, nx), gt = Math.min(20, nt);
  for (let a = 0; a < gx; a++) {
    const ix = Math.round(a * (nx - 1) / Math.max(1, gx - 1));
    for (let b = 0; b < gt; b++) tryM(ix, Math.round(b * (nt - 1) / Math.max(1, gt - 1)));
  }
  if (bestM) {
    for (const step of [6, 3, 1]) {
      let moved = true;
      while (moved) {
        moved = false;
        const c = bestM;
        for (const [dx, dt] of [[-step,0],[step,0],[0,-step],[0,step],[-step,-step],[-step,step],[step,-step],[step,step]]) {
          const prev = bestLen;
          tryM(c.ix + dx, c.it + dt);
          if (bestLen < prev - 1e-6) moved = true;
        }
      }
    }
    return [start, bestM, goal];
  }

  // Fallback A* (binary heap, lazy deletion) + greedy LOS simplification for >=3 segment mazes (wraparound-aware)
  const N = nx * nt, gScore = new Float64Array(N).fill(Infinity), prev = new Int32Array(N).fill(-1), closed = new Uint8Array(N);
  const hK = [], hF = [];
  const hPush = (k, f) => {
    let i = hK.length; hK.push(k); hF.push(f);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (hF[p] <= f) break;
      hK[i] = hK[p]; hF[i] = hF[p]; i = p;
    }
    hK[i] = k; hF[i] = f;
  };
  const hPop = () => {
    const top = hK[0], lastK = hK.pop(), lastF = hF.pop(), n = hK.length;
    if (n > 0) {
      let i = 0;
      while (true) {
        let c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && hF[c + 1] < hF[c]) c++;
        if (hF[c] >= lastF) break;
        hK[i] = hK[c]; hF[i] = hF[c]; i = c;
      }
      hK[i] = lastK; hF[i] = lastF;
    }
    return top;
  };
  const sK = start.ix * nt + start.it, gK = goal.ix * nt + goal.it;
  gScore[sK] = 0;
  hPush(sK, Math.hypot(wrappedDelta(start.ix, goal.ix, nx, wx), wrappedDelta(start.it, goal.it, nt, wt)));
  const dirs = [[-1,0,1],[1,0,1],[0,-1,1],[0,1,1],[-1,-1,1.414],[-1,1,1.414],[1,-1,1.414],[1,1,1.414]];
  while (hK.length > 0) {
    const cur = hPop();
    if (closed[cur]) continue;
    if (cur === gK) {
      const raw = [];
      for (let p = gK; p !== -1; p = prev[p]) raw.push({ ix: Math.floor(p / nt), it: p % nt });
      raw.reverse();
      const out = [raw[0]];
      let i = 0;
      while (i < raw.length - 1) {
        let j = raw.length - 1;
        while (j > i + 1 && !lineOfSight(raw[i].ix, raw[i].it, raw[j].ix, raw[j].it)) j--;
        out.push(raw[j]); i = j;
      }
      return collapsePanelCorners(out);
    }
    closed[cur] = 1;
    const cix = Math.floor(cur / nt), cit = cur % nt;
    for (let d = 0; d < 8; d++) {
      let nix = cix + dirs[d][0], nit = cit + dirs[d][1];
      if (wx) nix = wrapIdx(nix, nx);
      if (wt) nit = wrapIdx(nit, nt);
      if (nix < 0 || nix >= nx || nit < 0 || nit >= nt || isUnsafe(nix, nit)) continue;
      if (d >= 4 && (isUnsafe(cix, nit) || isUnsafe(nix, cit))) continue;
      const nk = nix * nt + nit;
      if (closed[nk]) continue;
      const ng = gScore[cur] + dirs[d][2];
      if (ng < gScore[nk]) {
        gScore[nk] = ng; prev[nk] = cur;
        hPush(nk, ng + Math.hypot(wrappedDelta(nix, goal.ix, nx, wx), wrappedDelta(nit, goal.it, nt, wt)));
      }
    }
  }
  return null;
}

function traceWrappedPolyline(g, wps, ptFn, nx, nt, wx, wt) {
  g.beginPath();
  for (let i = 0; i < wps.length - 1; i++) {
    const a = wps[i], b = wps[i + 1];
    const dx = wrappedDelta(a.ix, b.ix, nx, wx);
    const dt = wrappedDelta(a.it, b.it, nt, wt);
    const wraps = (dx !== b.ix - a.ix) || (dt !== b.it - a.it);
    if (!wraps) {
      const p0 = ptFn(a.ix, a.it), p1 = ptFn(b.ix, b.it);
      g.moveTo(p0.cx, p0.cy);
      g.lineTo(p1.cx, p1.cy);
    } else {
      const steps = Math.max(4, Math.ceil(Math.hypot(dx, dt) * 2));
      let pFx = a.ix, pFt = a.it;
      const p0 = ptFn(pFx, pFt);
      g.moveTo(p0.cx, p0.cy);
      for (let s = 1; s <= steps; s++) {
        const f = s / steps;
        let fx = a.ix + f * dx, ft = a.it + f * dt;
        if (wx) fx = ((fx % nx) + nx) % nx;
        if (wt) ft = ((ft % nt) + nt) % nt;
        const pt = ptFn(fx, ft);
        if (Math.abs(fx - pFx) > nx * 0.5 || Math.abs(ft - pFt) > nt * 0.5) {
          g.moveTo(pt.cx, pt.cy);
        } else {
          g.lineTo(pt.cx, pt.cy);
        }
        pFx = fx; pFt = ft;
      }
    }
  }
}

function loadSweepResult(payload, canDrive) {
  DATA = payload;
  pathStart = null; pathGoal = null; minimalWps = null;
  lockedCell = { ix: Math.floor(DATA.x_values.length / 2), it: Math.floor(DATA.theta_values.length / 2) };
  document.getElementById("mapCard").classList.remove("hidden");
  document.getElementById("driveBtn").classList.toggle("hidden", !canDrive);

  const pct = (100 * DATA.summary.safe_poses / Math.max(1, DATA.summary.total_poses)).toFixed(1);
  document.getElementById("mapStats").textContent = `${pct}% safe`;

  const ax = DATA.axes || { q1_label: "q1", q2_label: "q2", q1_unit: DATA.units.x, q2_unit: DATA.units.theta };
  const q1Step = DATA.x_values.length > 1 ? Math.abs(DATA.x_values[1] - DATA.x_values[0]) : 0;
  const q2Step = DATA.theta_values.length > 1 ? Math.abs(DATA.theta_values[1] - DATA.theta_values[0]) : 0;
  document.getElementById("axisIntervalLine").textContent =
    `Y: ${ax.q1_label} (Δ=${fmtStep(q1Step)} ${ax.q1_unit}${ax.q1_wrap ? ", wrap" : ""}) · ` +
    `X: ${ax.q2_label} (Δ=${fmtStep(q2Step)} ${ax.q2_unit}${ax.q2_wrap ? ", wrap" : ""})`;

  // Pre-render heatmap offscreen (1px-per-cell ImageData) in clean Onshape-compatible palette
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  heatmapOffscreen = document.createElement("canvas");
  heatmapOffscreen.width = Math.max(1, nt); heatmapOffscreen.height = Math.max(1, nx);
  const octx = heatmapOffscreen.getContext("2d");
  const imgData = octx.createImageData(heatmapOffscreen.width, heatmapOffscreen.height);
  const pix = new Uint32Array(imgData.data.buffer);
  const isLE = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
  const pack = (r, g, b) => isLE
    ? ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0
    : ((r << 24) | (g << 16) | (b << 8) | 255) >>> 0;
  const cCol = pack(207, 34, 46), cMarg = pack(212, 167, 44), cSafe = pack(45, 164, 78);
  for (let ix = 0; ix < nx; ix++) {
    const rowOff = (nx - 1 - ix) * nt;
    const colRow = DATA.collision_grid[ix];
    const margRow = DATA.margin_violation_grid[ix];
    for (let it = 0; it < nt; it++) {
      pix[rowOff + it] = colRow[it] ? cCol : (margRow[it] ? cMarg : cSafe);
    }
  }
  octx.putImageData(imgData, 0, 0);
  syncMapCanvasResolution();
  renderPanelMap();
  updatePoseReadout(lockedCell);
}

function cellCenter(ix, it) {
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  const pr = mapPlotRect();
  return {
    cx: pr.x + (it + 0.5) * (pr.w / nt),
    cy: pr.y + (nx - 1 - ix + 0.5) * (pr.h / nx),
  };
}

function renderPanelMap() {
  const V = DATA || LIVE;
  if (!V || !heatmapOffscreen) return;
  syncMapCanvasResolution();
  const nx = V.x_values.length, nt = V.theta_values.length;
  const pr = mapPlotRect();

  // Draw crisp pixel-exact heatmap in device pixels (zero bilinear blur!)
  mctx.setTransform(1, 0, 0, 1, 0, 0);
  mctx.fillStyle = "#ffffff";
  mctx.fillRect(0, 0, mapCanvas.width, mapCanvas.height);
  mctx.imageSmoothingEnabled = false;
  mctx.drawImage(
    heatmapOffscreen,
    Math.round(pr.x * mapDpr),
    Math.round(pr.y * mapDpr),
    Math.round(pr.w * mapDpr),
    Math.round(pr.h * mapDpr)
  );

  // Switch to logical CSS coordinates scaled by DPR for crisp text & hairlines
  mctx.setTransform(mapDpr, 0, 0, mapDpr, 0, 0);
  mctx.strokeStyle = "#c4cbd2";
  mctx.lineWidth = 1;
  mctx.strokeRect(pr.x + 0.5, pr.y + 0.5, pr.w - 1, pr.h - 1);

  // Clean CAD axis labels with step interval
  mctx.fillStyle = "#57606a";
  mctx.font = "10px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  mctx.textAlign = "center";
  const ax = V.axes || { q1_label: "q1", q2_label: "q2", q1_unit: V.units.x, q2_unit: V.units.theta };
  const q2Step = nt > 1 ? Math.abs(V.theta_values[1] - V.theta_values[0]) : 0;
  mctx.fillText(`${ax.q2_label} (${ax.q2_unit}, Δ=${fmtStep(q2Step)})`, pr.x + pr.w / 2, mapCssH - 6);
  mctx.textAlign = "left";
  mctx.fillText(V.theta_values[0].toFixed(0), pr.x, mapCssH - 6);
  mctx.textAlign = "right";
  mctx.fillText(V.theta_values[nt - 1].toFixed(0), pr.x + pr.w, mapCssH - 6);
  mctx.fillText(V.x_values[nx - 1].toFixed(0), pr.x - 5, pr.y + 9);
  mctx.fillText(V.x_values[0].toFixed(0), pr.x - 5, pr.y + pr.h);
  if (!DATA) return;  // live preview: no path / cursor overlays yet

  const { wx, wt } = wrapFlags();
  if (minimalWps && minimalWps.length > 1) {
    mctx.strokeStyle = "#ffffff"; mctx.lineWidth = 4; mctx.lineJoin = "round";
    traceWrappedPolyline(mctx, minimalWps, cellCenter, nx, nt, wx, wt);
    mctx.stroke();
    mctx.strokeStyle = "#1659b5"; mctx.lineWidth = 2;
    mctx.stroke();
    minimalWps.forEach((w, i) => {
      const c = cellCenter(w.ix, w.it);
      mctx.fillStyle = i === 0 ? "#1659b5" : (i === minimalWps.length - 1 ? "#1f2328" : "#ffffff");
      mctx.strokeStyle = "#1659b5";
      mctx.lineWidth = 1.5;
      mctx.beginPath(); mctx.arc(c.cx, c.cy, 4, 0, Math.PI * 2); mctx.fill(); mctx.stroke();
    });
  } else if (pathStart) {
    const c = cellCenter(pathStart.ix, pathStart.it);
    mctx.fillStyle = "#1659b5"; mctx.strokeStyle = "#ffffff"; mctx.lineWidth = 1.5;
    mctx.beginPath(); mctx.arc(c.cx, c.cy, 4.5, 0, Math.PI * 2); mctx.fill(); mctx.stroke();
  }

  const active = hoverCell || lockedCell;
  if (active) {
    const c = cellCenter(active.ix, active.it);
    mctx.strokeStyle = "#ffffff"; mctx.lineWidth = 2.5;
    mctx.strokeRect(c.cx - 3.5, c.cy - 3.5, 7, 7);
    mctx.strokeStyle = "#1f2328"; mctx.lineWidth = 1;
    mctx.strokeRect(c.cx - 3.5, c.cy - 3.5, 7, 7);
  }
}

function updatePoseReadout(cell) {
  if (!DATA || !cell) return;
  const ax = DATA.axes || { q1_label: "q1", q2_label: "q2", q1_unit: DATA.units.x, q2_unit: DATA.units.theta };
  const col = DATA.collision_grid[cell.ix][cell.it] === 1;
  const marg = !col && DATA.margin_violation_grid[cell.ix][cell.it] === 1;
  const q1 = DATA.x_values[cell.ix], q2 = DATA.theta_values[cell.it];
  const pairs = DATA.colliding_pair_ids[cell.ix][cell.it].map(id => DATA.pair_labels[id]);
  const clrVal = DATA.clearance_grid ? DATA.clearance_grid[cell.ix][cell.it] : null;
  const closestId = DATA.closest_pair_ids ? DATA.closest_pair_ids[cell.ix][cell.it] : null;
  const closestLbl = (closestId !== null && closestId !== undefined) ? DATA.pair_labels[closestId] : null;
  const stCls = col ? "col" : (marg ? "warn" : "ok");
  const stTxt = col ? "COLLISION" : (marg ? "MARGIN" : "SAFE");
  const clrTxt = (clrVal !== null && clrVal !== undefined && !col) ? ` · clr ${Number(clrVal).toFixed(2)} ${DATA.units.clearance}` : "";
  let detailHtml = "";
  if (pairs.length) {
    detailHtml = `<div class="pose-pairs">${pairs[0]}${pairs.length > 1 ? ` (+${pairs.length - 1} more)` : ""}</div>`;
  } else if (marg && closestLbl) {
    detailHtml = `<div class="pose-pairs warn">Within ${DATA.summary.clearance_margin} ${DATA.units.clearance}: ${closestLbl}</div>`;
  }
  document.getElementById("poseLine").innerHTML =
    `<span class="pose-state ${stCls}">${stTxt}</span>` +
    `<strong>${ax.q1_label}</strong> ${q1.toFixed(2)} ${ax.q1_unit} · <strong>${ax.q2_label}</strong> ${q2.toFixed(1)} ${ax.q2_unit}${clrTxt}` +
    detailHtml;
}

function evToCell(e) {
  if (!DATA) return null;
  const rect = mapCanvas.getBoundingClientRect();
  const pr = mapPlotRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  if (sx < pr.x || sx > pr.x + pr.w || sy < pr.y || sy > pr.y + pr.h) return null;
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  return {
    it: Math.min(nt - 1, Math.max(0, Math.floor(((sx - pr.x) / pr.w) * nt))),
    ix: Math.min(nx - 1, Math.max(0, nx - 1 - Math.floor(((sy - pr.y) / pr.h) * nx))),
  };
}

if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(() => { if (DATA || LIVE) renderPanelMap(); }).observe(mapCanvas);
}
window.addEventListener("resize", () => { if (DATA || LIVE) renderPanelMap(); });

mapCanvas.addEventListener("mousemove", (e) => {
  hoverCell = evToCell(e);
  if (hoverCell) updatePoseReadout(hoverCell);
  renderPanelMap();
});
mapCanvas.addEventListener("mouseleave", () => {
  hoverCell = null;
  updatePoseReadout(lockedCell);
  renderPanelMap();
});
mapCanvas.addEventListener("click", (e) => {
  const cell = evToCell(e);
  if (!cell) return;
  lockedCell = cell;
  updatePoseReadout(cell);
  if (pathMode) {
    if (!pathStart || pathGoal) { pathStart = cell; pathGoal = null; minimalWps = null; }
    else { pathGoal = cell; minimalWps = findMinimalPath(pathStart, pathGoal); }
    renderPathPanel();
  }
  renderPanelMap();
});

function renderPathPanel() {
  const sum = document.getElementById("pathSummary");
  const list = document.getElementById("wpList");
  const copyBtn = document.getElementById("copyWpBtn");
  list.innerHTML = "";
  copyBtn.classList.add("hidden");
  if (!pathStart) { sum.textContent = "Click Start and Goal points on the map."; return; }
  if (!pathGoal) { sum.textContent = "Click a Goal point on the map."; return; }
  if (!minimalWps) { sum.innerHTML = `<span class="pose-state col">No collision-free path</span>`; return; }

  const segs = minimalWps.length - 1;
  const ax = DATA.axes || { q1_unit: DATA.units.x, q2_unit: DATA.units.theta };
  sum.innerHTML = `Minimal path: <span class="pose-state ok">${segs} segment${segs === 1 ? "" : "s"}</span>`;
  minimalWps.forEach((w, i) => {
    const d = document.createElement("div");
    d.className = "wp-item";
    d.innerHTML = `<strong>${i === 0 ? "Start" : (i === segs ? "Goal" : `Turn ${i}`)}</strong>` +
      `<span>${DATA.x_values[w.ix].toFixed(2)} ${ax.q1_unit}, ${DATA.theta_values[w.it].toFixed(1)} ${ax.q2_unit}</span>`;
    d.addEventListener("click", () => { lockedCell = w; updatePoseReadout(w); renderPanelMap(); });
    list.appendChild(d);
  });
  copyBtn.classList.remove("hidden");
}

document.getElementById("pathBtn").addEventListener("click", (e) => {
  pathMode = !pathMode;
  e.target.textContent = pathMode ? "Path planner: On" : "Path planner: Off";
  e.target.classList.toggle("active", pathMode);
  if (pathMode) renderPathPanel();
});
document.getElementById("clearPathBtn").addEventListener("click", () => {
  pathStart = null; pathGoal = null; minimalWps = null;
  document.getElementById("pathSummary").textContent = "";
  document.getElementById("wpList").innerHTML = "";
  document.getElementById("copyWpBtn").classList.add("hidden");
  renderPanelMap();
});
document.getElementById("copyWpBtn").addEventListener("click", () => {
  if (!minimalWps) return;
  const ax = DATA.axes || { q1_label: "q1", q2_label: "q2", q1_unit: DATA.units.x, q2_unit: DATA.units.theta };
  const txt = JSON.stringify({
    axes: { q1: ax.q1_label, q2: ax.q2_label, q1_unit: ax.q1_unit, q2_unit: ax.q2_unit },
    waypoints: minimalWps.map(w => ({ q1: Number(DATA.x_values[w.ix].toFixed(4)), q2: Number(DATA.theta_values[w.it].toFixed(3)) })),
  }, null, 2);
  navigator.clipboard.writeText(txt);
});

document.getElementById("driveBtn").addEventListener("click", async () => {
  if (!currentJobId || !lockedCell || !DATA) return;
  showError(null);
  const btn = document.getElementById("driveBtn");
  btn.disabled = true; btn.textContent = "Updating assembly…";
  try {
    const r = await fetch("/api/set-pose", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        ...contextBody(),
        job_id: currentJobId,
        q1: DATA.x_values[lockedCell.ix],
        q2: DATA.theta_values[lockedCell.it],
      }),
    });
    const d = await r.json();
    if (r.status === 401) {
      btn.textContent = "Drive assembly to pose";
      btn.disabled = false;
      handleUnauthorized(d.detail);
      return;
    }
    if (!r.ok) throw new Error(d.detail || "Failed to update Onshape mates");
    btn.textContent = "Assembly updated";
    setTimeout(() => { btn.textContent = "Drive assembly to pose"; btn.disabled = false; }, 1200);
  } catch (e) {
    showError(e.message);
    btn.textContent = "Drive assembly to pose";
    btn.disabled = false;
  }
});

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportSweepPng() {
  if (!DATA || !heatmapOffscreen) return;
  const W = 1200, H = 760;
  const pad = { left: 84, right: 32, top: 58, bottom: 76 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d");

  g.fillStyle = "#ffffff";
  g.fillRect(0, 0, W, H);
  g.imageSmoothingEnabled = false;
  g.drawImage(heatmapOffscreen, pad.left, pad.top, pw, ph);
  g.strokeStyle = "#c4cbd2";
  g.lineWidth = 1.5;
  g.strokeRect(pad.left + 0.5, pad.top + 0.5, pw - 1, ph - 1);

  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  const ax = DATA.axes || { q1_label: "q1", q2_label: "q2", q1_unit: DATA.units.x, q2_unit: DATA.units.theta };
  const tot = Math.max(1, DATA.summary.total_poses);
  const pctSafe = (100 * DATA.summary.safe_poses / tot).toFixed(1);
  const pctCol = (100 * DATA.summary.colliding_poses / tot).toFixed(1);
  const margTxt = DATA.summary.margin_violating_poses > 0
    ? `  ·  Margin (<${DATA.summary.clearance_margin} ${DATA.units.clearance}): ${(100 * DATA.summary.margin_violating_poses / tot).toFixed(1)}%`
    : "";

  g.fillStyle = "#1f2328";
  g.font = "600 18px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.textAlign = "left";
  g.fillText(`2-DOF Configuration Space (${nx}×${nt})`, pad.left, 28);
  g.fillStyle = "#57606a";
  g.font = "13px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.fillText(`Safe: ${pctSafe}%${margTxt}  ·  Colliding: ${pctCol}%`, pad.left, 47);

  // Legend top-right
  const legItems = [
    ["#2da44e", "Safe"],
    ["#d4a72c", "Margin"],
    ["#cf222e", "Collision"],
  ];
  let lx = W - pad.right;
  g.font = "12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  for (let i = legItems.length - 1; i >= 0; i--) {
    const [col, lbl] = legItems[i];
    const tw = g.measureText(lbl).width;
    lx -= tw;
    g.fillStyle = "#57606a";
    g.textAlign = "left";
    g.fillText(lbl, lx, 44);
    lx -= 16;
    g.fillStyle = col;
    g.fillRect(lx, 34, 11, 11);
    lx -= 14;
  }

  // Axis ticks & labels
  g.fillStyle = "#57606a";
  g.strokeStyle = "#c4cbd2";
  g.lineWidth = 1;
  g.font = "12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.textAlign = "center";
  const xTicks = Math.min(9, nt);
  for (let i = 0; i < xTicks; i++) {
    const it = Math.round(i * (nt - 1) / Math.max(1, xTicks - 1));
    const px = pad.left + (it + 0.5) * (pw / nt);
    g.beginPath(); g.moveTo(px, pad.top + ph); g.lineTo(px, pad.top + ph + 6); g.stroke();
    g.fillText(DATA.theta_values[it].toFixed(0), px, pad.top + ph + 22);
  }
  const q1Step = nx > 1 ? Math.abs(DATA.x_values[1] - DATA.x_values[0]) : 0;
  const q2Step = nt > 1 ? Math.abs(DATA.theta_values[1] - DATA.theta_values[0]) : 0;
  g.fillStyle = "#1f2328";
  g.font = "600 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.fillText(`${ax.q2_label} (${ax.q2_unit}, Δ=${fmtStep(q2Step)})`, pad.left + pw / 2, H - 18);

  g.fillStyle = "#57606a";
  g.font = "12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.textAlign = "right";
  const yTicks = Math.min(7, nx);
  for (let i = 0; i < yTicks; i++) {
    const ix = Math.round(i * (nx - 1) / Math.max(1, yTicks - 1));
    const py = pad.top + (nx - 1 - ix + 0.5) * (ph / nx);
    g.beginPath(); g.moveTo(pad.left - 6, py); g.lineTo(pad.left, py); g.stroke();
    g.fillText(DATA.x_values[ix].toFixed(1), pad.left - 10, py + 4);
  }
  g.save();
  g.translate(22, pad.top + ph / 2);
  g.rotate(-Math.PI / 2);
  g.fillStyle = "#1f2328";
  g.font = "600 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
  g.textAlign = "center";
  g.fillText(`${ax.q1_label} (${ax.q1_unit}, Δ=${fmtStep(q1Step)})`, 0, 0);
  g.restore();

  // Overlay planned straight-line path if present (wraparound-aware)
  if (minimalWps && minimalWps.length > 1) {
    const { wx, wt } = wrapFlags();
    const ptXY = (ix, it) => ({
      cx: pad.left + (it + 0.5) * (pw / nt),
      cy: pad.top + (nx - 1 - ix + 0.5) * (ph / nx),
    });
    g.strokeStyle = "#ffffff"; g.lineWidth = 6; g.lineJoin = "round";
    traceWrappedPolyline(g, minimalWps, ptXY, nx, nt, wx, wt);
    g.stroke();
    g.strokeStyle = "#1659b5"; g.lineWidth = 3;
    g.stroke();
    minimalWps.forEach((w, i) => {
      const p = ptXY(w.ix, w.it);
      const isEnd = i === 0 || i === minimalWps.length - 1;
      g.fillStyle = i === 0 ? "#1659b5" : (i === minimalWps.length - 1 ? "#1f2328" : "#ffffff");
      g.strokeStyle = "#1659b5"; g.lineWidth = 2;
      g.beginPath(); g.arc(p.cx, p.cy, isEnd ? 8 : 6.5, 0, Math.PI * 2); g.fill(); g.stroke();
    });
  }

  c.toBlob((blob) => { if (blob) downloadBlob(blob, "interference_map.png"); }, "image/png");
}

function exportSweepCsv() {
  if (!DATA) return;
  const ax = DATA.axes || { q1_unit: DATA.units.x, q2_unit: DATA.units.theta };
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  const rows = [`q1_${ax.q1_unit},q2_${ax.q2_unit},colliding,margin_violation,clearance_${DATA.units.clearance},colliding_pairs`];
  for (let ix = 0; ix < nx; ix++) {
    const q1 = DATA.x_values[ix];
    const colRow = DATA.collision_grid[ix];
    const margRow = DATA.margin_violation_grid[ix];
    const clrRow = DATA.clearance_grid ? DATA.clearance_grid[ix] : null;
    const pairRow = DATA.colliding_pair_ids[ix];
    for (let it = 0; it < nt; it++) {
      const clr = (clrRow && clrRow[it] !== null && clrRow[it] !== undefined) ? clrRow[it] : "";
      const pairs = pairRow[it].map(id => DATA.pair_labels[id]).join("; ").replace(/"/g, '""');
      rows.push(`${q1},${DATA.theta_values[it]},${colRow[it]},${margRow[it]},${clr},"${pairs}"`);
    }
  }
  downloadBlob(new Blob([rows.join("\n") + "\n"], { type: "text/csv;charset=utf-8" }), "interference_map.csv");
}

function exportSweepJson() {
  if (!DATA) return;
  downloadBlob(
    new Blob([JSON.stringify(DATA, null, 2)], { type: "application/json;charset=utf-8" }),
    "interference_map.json"
  );
}

function exportSweepCode(lang) {
  if (!DATA) return;
  const ax = DATA.axes || { q1_label: "Joint 1", q2_label: "Joint 2", q1_unit: DATA.units.x, q2_unit: DATA.units.theta };
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  const q1Min = DATA.x_values[0], q1Max = DATA.x_values[nx - 1];
  const q2Min = DATA.theta_values[0], q2Max = DATA.theta_values[nt - 1];
  const q1Step = nx > 1 ? Number((Math.abs(q1Max - q1Min) / (nx - 1)).toFixed(6)) : 0;
  const q2Step = nt > 1 ? Number((Math.abs(q2Max - q2Min) / (nt - 1)).toFixed(6)) : 0;
  const q1Wrap = Boolean(ax.q1_wrap), q2Wrap = Boolean(ax.q2_wrap);

  const boolRows = [];
  for (let ix = 0; ix < nx; ix++) {
    const row = [];
    for (let it = 0; it < nt; it++) row.push(isUnsafe(ix, it));
    boolRows.push(row);
  }

  if (lang === "java") {
    const rowsTxt = boolRows.map(r => `        {${r.map(b => b ? "true" : "false").join(", ")}}`).join(",\n");
    const src =
`// Generated by Interference Checker
// Axis 0 (rows): ${ax.q1_label} [${q1Min} .. ${q1Max}] ${ax.q1_unit} (step = ${q1Step}, N = ${nx}, wrap = ${q1Wrap})
// Axis 1 (cols): ${ax.q2_label} [${q2Min} .. ${q2Max}] ${ax.q2_unit} (step = ${q2Step}, N = ${nt}, wrap = ${q2Wrap})
// true = collision or within clearance margin, false = safe
public final class InterferenceMap {
    public static final double Q1_MIN = ${q1Min};
    public static final double Q1_MAX = ${q1Max};
    public static final double Q1_STEP = ${q1Step};
    public static final boolean Q1_WRAP = ${q1Wrap};
    public static final double Q2_MIN = ${q2Min};
    public static final double Q2_MAX = ${q2Max};
    public static final double Q2_STEP = ${q2Step};
    public static final boolean Q2_WRAP = ${q2Wrap};

    public static final boolean[][] COLLISION_MAP = {
${rowsTxt}
    };
}
`;
    downloadBlob(new Blob([src], { type: "text/x-java-source;charset=utf-8" }), "InterferenceMap.java");
  } else if (lang === "cpp") {
    const rowsTxt = boolRows.map(r => `    {{${r.map(b => b ? "true" : "false").join(", ")}}}`).join(",\n");
    const src =
`#pragma once
// Generated by Interference Checker
// Axis 0 (rows): ${ax.q1_label} [${q1Min} .. ${q1Max}] ${ax.q1_unit} (step = ${q1Step}, N = ${nx}, wrap = ${q1Wrap})
// Axis 1 (cols): ${ax.q2_label} [${q2Min} .. ${q2Max}] ${ax.q2_unit} (step = ${q2Step}, N = ${nt}, wrap = ${q2Wrap})
// true = collision or within clearance margin, false = safe
#include <array>

namespace interference_map {
inline constexpr double kQ1Min = ${q1Min};
inline constexpr double kQ1Max = ${q1Max};
inline constexpr double kQ1Step = ${q1Step};
inline constexpr bool kQ1Wrap = ${q1Wrap};
inline constexpr double kQ2Min = ${q2Min};
inline constexpr double kQ2Max = ${q2Max};
inline constexpr double kQ2Step = ${q2Step};
inline constexpr bool kQ2Wrap = ${q2Wrap};

inline constexpr std::array<std::array<bool, ${nt}>, ${nx}> kCollisionMap = {{
${rowsTxt}
}};
}  // namespace interference_map
`;
    downloadBlob(new Blob([src], { type: "text/x-c++hdr;charset=utf-8" }), "interference_map.hpp");
  } else {
    const rowsTxt = boolRows.map(r => `    [${r.map(b => b ? "True" : "False").join(", ")}]`).join(",\n");
    const src =
`# Generated by Interference Checker
# Axis 0 (rows): ${ax.q1_label} [${q1Min} .. ${q1Max}] ${ax.q1_unit} (step = ${q1Step}, N = ${nx}, wrap = ${q1Wrap})
# Axis 1 (cols): ${ax.q2_label} [${q2Min} .. ${q2Max}] ${ax.q2_unit} (step = ${q2Step}, N = ${nt}, wrap = ${q2Wrap})
# True = collision or within clearance margin, False = safe

Q1_MIN = ${q1Min}
Q1_MAX = ${q1Max}
Q1_STEP = ${q1Step}
Q1_WRAP = ${q1Wrap ? "True" : "False"}
Q2_MIN = ${q2Min}
Q2_MAX = ${q2Max}
Q2_STEP = ${q2Step}
Q2_WRAP = ${q2Wrap ? "True" : "False"}

COLLISION_MAP: list[list[bool]] = [
${rowsTxt}
]
`;
    downloadBlob(new Blob([src], { type: "text/x-python;charset=utf-8" }), "interference_map.py");
  }
}

document.getElementById("dlPngBtn").addEventListener("click", exportSweepPng);
document.getElementById("dlCsvBtn").addEventListener("click", exportSweepCsv);
document.getElementById("dlJsonBtn").addEventListener("click", exportSweepJson);
document.getElementById("dlJavaBtn").addEventListener("click", () => exportSweepCode("java"));
document.getElementById("dlCppBtn").addEventListener("click", () => exportSweepCode("cpp"));
document.getElementById("dlPyBtn").addEventListener("click", () => exportSweepCode("python"));

initOnshapeClientMessaging();
initAuth();
</script>
</body>
</html>
"""
