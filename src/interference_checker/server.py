"""Flask + Gunicorn backend + Onshape Element Right Panel extension UI with OAuth2 & generalized 2-DOF support."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode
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
    _HTML_TEMPLATE,
    build_json_payload,
    build_visualizer_payload,
)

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
    viewer_html: str | None = None
    done_response_bytes: bytes | None = None
    mate_meta: dict[str, Any] | None = None


_SESSIONS: dict[str, OAuthSession] = {}
_OAUTH_STATES: dict[str, float] = {}
_JOBS: dict[str, SweepJob] = {}
_JOBS_LOCK = threading.Lock()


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


def _make_onshape_client(base_url: str) -> OnshapeClient:
    token_id = _resolve_session_token()
    if token_id and token_id in _SESSIONS:
        sess = _SESSIONS[token_id]
        _refresh_if_needed(sess)
        return OnshapeClient(access_token=sess.access_token, base_url=base_url)
    if _has_api_keys():
        return OnshapeClient(base_url=base_url)
    raise _APIError(
        401,
        "Not authenticated with Onshape. Sign in via OAuth2 or configure ONSHAPE_ACCESS_KEY/ONSHAPE_SECRET_KEY.",
    )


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
    q1_steps: int = 61
    q2_min: float = -180.0
    q2_max: float = 180.0
    q2_steps: int = 121
    invert_q1: bool = False
    invert_q2: bool = False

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


def _parse_sweep_request(data: dict[str, Any]) -> SweepRequest:
    j1 = data.get("joint1_mate")
    j2 = data.get("joint2_mate")
    if not isinstance(j1, str) or not j1 or not isinstance(j2, str) or not j2:
        raise _APIError(422, "Missing required fields `joint1_mate` and `joint2_mate`.")
    try:
        q1_steps = int(data.get("q1_steps", 61))
        q2_steps = int(data.get("q2_steps", 121))
        q1_min = float(data.get("q1_min", 0.0))
        q1_max = float(data.get("q1_max", 30.0))
        q2_min = float(data.get("q2_min", -180.0))
        q2_max = float(data.get("q2_max", 180.0))
        clearance_margin = float(data.get("clearance_margin", 0.25))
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
    resolved_cache_dir = cache_dir or os.environ.get("INTERFERENCE_CHECKER_CACHE_DIR", ".onshape_cache")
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
        _SESSIONS[sid] = OAuthSession(
            access_token=tok["access_token"],
            refresh_token=tok.get("refresh_token"),
            expires_at=time.time() + float(tok.get("expires_in", 3600)),
            base_url=oc["base_url"],
        )
        # Deliver session token back to iframe opener (works even when 3rd-party cookies are blocked!)
        html = f"""<!DOCTYPE html><html><body style="font-family:sans-serif;background:#0f172a;color:#f8fafc;padding:24px;">
        <p>Signed in to Onshape! Returning to panel…</p>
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
            insp = inspect_onshape_assembly(cfg, client=client, fetch_mate_limits=True)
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

        job_id = uuid.uuid4().hex[:12]
        job = SweepJob(job_id=job_id, status="loading", stage="Inspecting assembly & fetching meshes...")
        with _JOBS_LOCK:
            _JOBS[job_id] = job
            # Keep memory bounded (last 12 jobs)
            if len(_JOBS) > 12:
                oldest = sorted(_JOBS.values(), key=lambda j: j.created_at)[:-12]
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

                model, insp = load_onshape_model(cfg, client=client, progress_callback=_dl_prog)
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

                job.status = "sweeping"
                job.stage = f"Sweeping {len(q1_vals)}×{len(q2_vals)} poses..."

                def _sw_prog(done: int, total: int) -> None:
                    job.progress = 0.45 + 0.50 * (done / max(1, total))
                    job.stage = f"Sweeping poses ({done}/{total})..."

                margin_m = length_to_meters(cfg.collision.clearance_margin, cfg.units.clearance)
                # Use workers=1 inside the multithreaded Gunicorn server to avoid fork()-in-threads deadlocks.
                result = engine.sweep(
                    q1_vals,
                    q2_vals,
                    compute_clearance=cfg.collision.compute_clearance,
                    clearance_margin_m=margin_m,
                    ignore_always_colliding_pairs=cfg.collision.ignore_always_colliding_pairs,
                    workers=1,
                    progress_callback=_sw_prog,
                )

                job.stage = "Building 2D map & 3D visualizer..."
                job.progress = 0.96
                payload = build_json_payload(result, cfg.units, kinematics=kin)
                viz_payload = build_visualizer_payload(
                    model, cfg.units, ignore_parts=cfg.collision.ignore_parts
                )
                payload_json = json.dumps(payload, separators=(",", ":"))
                viz_json = json.dumps(viz_payload, separators=(",", ":"))
                viewer_html = _HTML_TEMPLATE.replace(
                    "__PAYLOAD_JSON__", payload_json
                ).replace(
                    "__VIZ_JSON__", viz_json
                )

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
                job.payload = payload
                job.viewer_html = viewer_html
                job.mate_meta = mate_meta
                job.done_response_bytes = (
                    envelope[:-1] + f',"payload":{payload_json}}}'
                ).encode("utf-8")
                job.progress = 1.0
                job.stage = "Done"
                job.status = "done"
            except Exception as exc:
                job.status = "error"
                job.error = str(exc)
                job.stage = "Failed"

        threading.Thread(target=_worker, daemon=True).start()
        return jsonify({"job_id": job_id, "status": job.status})

    @app.get("/api/jobs/<job_id>")
    def api_job_status(job_id: str):
        job = _JOBS.get(job_id)
        if job is None:
            raise _APIError(404, "Sweep job not found")
        if job.status == "done" and job.done_response_bytes is not None:
            return Response(job.done_response_bytes, mimetype="application/json")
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
        return jsonify(resp)

    @app.get("/viewer/<job_id>")
    def full_viewer(job_id: str):
        job = _JOBS.get(job_id)
        if job is None or job.viewer_html is None:
            raise _APIError(404, "Completed sweep viewer not found")
        return Response(job.viewer_html, mimetype="text/html")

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
<title>2-DOF Interference Checker — Onshape Panel</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #10b981;
    --warn: #f59e0b;
    --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0 auto;
    max-width: 440px;
    padding: 10px 12px 18px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-size: 12px;
  }
  .hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
    gap: 8px;
  }
  .hdr h1 { margin: 0; font-size: 14px; font-weight: 700; color: var(--accent); }
  .badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
  }
  .badge.ok { background: rgba(16,185,129,0.2); color: #34d399; }
  .badge.warn { background: rgba(245,158,11,0.2); color: #fbbf24; }
  .badge.col { background: rgba(239,68,68,0.2); color: #f87171; }
  .badge.info { background: rgba(56,189,248,0.2); color: #38bdf8; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    margin-bottom: 10px;
  }
  .section-title {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--accent);
    margin: 0 0 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  label.fld { display: block; color: var(--muted); font-size: 11px; margin-bottom: 6px; }
  input, select {
    width: 100%;
    background: #0f172a;
    color: var(--text);
    border: 1px solid #475569;
    border-radius: 5px;
    padding: 5px 7px;
    font-size: 12px;
    margin-top: 3px;
  }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
  .row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  button {
    background: #334155;
    color: var(--text);
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  button:hover { background: #475569; }
  button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.active { background: #0284c7; border-color: #38bdf8; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .check-inline {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    color: var(--muted);
    font-size: 11px;
    cursor: pointer;
  }
  .check-inline input { width: auto; margin: 0; }
  .prog-wrap {
    width: 100%;
    height: 7px;
    background: #0f172a;
    border-radius: 99px;
    overflow: hidden;
    margin: 6px 0 4px;
    border: 1px solid var(--border);
  }
  .prog-bar { height: 100%; width: 0%; background: var(--accent); transition: width 0.2s; }
  #mapCanvas {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 6px;
    cursor: crosshair;
    background: #0f172a;
  }
  .wp-item {
    background: #0f172a;
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 5px 7px;
    font-size: 11px;
    margin-bottom: 4px;
    display: flex;
    justify-content: space-between;
    cursor: pointer;
  }
  .wp-item:hover { border-color: var(--accent); }
  .hint { color: var(--muted); font-size: 11px; line-height: 1.4; }
  .err { color: #fca5a5; background: rgba(239,68,68,0.15); border: 1px solid #ef4444; padding: 7px; border-radius: 6px; font-size: 11px; margin-bottom: 8px; }
  .sel-row { display: flex; gap: 5px; align-items: center; margin-top: 3px; }
  .sel-row select { margin-top: 0; flex: 1; min-width: 0; }
  .pick-btn { padding: 5px 8px; font-size: 11px; white-space: nowrap; flex-shrink: 0; }
  .pick-banner {
    background: rgba(56,189,248,0.14);
    border: 1px solid #38bdf8;
    border-radius: 6px;
    padding: 6px 8px;
    margin-bottom: 8px;
    font-size: 11px;
    color: #bae6fd;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }
  .pick-banner button { padding: 3px 7px; font-size: 11px; }
  .hidden { display: none !important; }
  details summary { cursor: pointer; color: var(--muted); font-size: 11px; margin-top: 4px; }
</style>
</head>
<body>
  <div class="hdr">
    <h1>2-DOF Interference Checker</h1>
    <span id="authBadge" class="badge info">Checking…</span>
  </div>

  <div id="errBox" class="err hidden"></div>
  <div id="selBanner" class="pick-banner hidden"></div>

  <!-- Auth Card (shown only when OAuth login is required) -->
  <div id="authCard" class="card hidden">
    <div class="section-title">Sign In Required</div>
    <p class="hint">Sign in with your Onshape account to inspect this assembly and generate a 2D (q₁, q₂) collision map.</p>
    <button id="oauthLoginBtn" class="primary" style="width:100%;">Sign in with Onshape (OAuth2)</button>
  </div>

  <!-- Assembly Setup Card -->
  <div id="setupCard" class="card">
    <div class="section-title">
      <span>Joints &amp; Range</span>
      <span id="topoBadge" class="badge info">2-DOF</span>
    </div>

    <div id="urlInputWrap" class="hidden">
      <label class="fld">Onshape Assembly URL (local dev mode)
        <input id="asmUrlInput" placeholder="https://cad.onshape.com/documents/.../w/.../e/..." />
      </label>
      <button id="loadUrlBtn" style="width:100%;margin-bottom:8px;">Inspect Assembly Mates</button>
    </div>

    <label class="fld">Joint 1 (Y-axis: Elevator / Shoulder / Stage 1)
      <div class="sel-row">
        <select id="j1Select"><option value="">Loading mates…</option></select>
        <button type="button" id="pickJ1Btn" class="pick-btn" title="Click a mate in Onshape's left tree">🎯 Pick</button>
      </div>
    </label>
    <div class="grid3">
      <label class="fld">Min <input id="q1Min" type="number" step="any" value="0" /></label>
      <label class="fld">Max <input id="q1Max" type="number" step="any" value="30" /></label>
      <label class="fld">Steps <input id="q1Steps" type="number" min="5" max="301" value="61" /></label>
    </div>
    <div class="row" style="margin-bottom:8px;">
      <label class="check-inline"><input type="checkbox" id="inv1" /> Invert</label>
      <span class="hint" id="j1UnitHint" style="margin-left:auto;">Unit: in</span>
    </div>

    <label class="fld">Joint 2 (X-axis: Arm / Elbow / Stage 2)
      <div class="sel-row">
        <select id="j2Select"><option value="">Loading mates…</option></select>
        <button type="button" id="pickJ2Btn" class="pick-btn" title="Click a mate in Onshape's left tree">🎯 Pick</button>
      </div>
    </label>
    <div class="grid3">
      <label class="fld">Min <input id="q2Min" type="number" step="any" value="-180" /></label>
      <label class="fld">Max <input id="q2Max" type="number" step="any" value="180" /></label>
      <label class="fld">Steps <input id="q2Steps" type="number" min="5" max="721" value="121" /></label>
    </div>
    <div class="row" style="margin-bottom:6px;">
      <label class="check-inline"><input type="checkbox" id="inv2" /> Invert</label>
      <span class="hint" id="j2UnitHint" style="margin-left:auto;">Unit: deg</span>
    </div>

    <details>
      <summary>Advanced (topology, clearance, ignore parts)</summary>
      <div style="margin-top:8px;">
        <div class="grid2">
          <label class="fld">Topology
            <select id="topoSelect">
              <option value="auto" selected>Auto-detect</option>
              <option value="serial">Serial (base→L1→L2)</option>
              <option value="parallel">Parallel (independent)</option>
            </select>
          </label>
          <label class="fld">Mode
            <select id="fastSelect">
              <option value="true" selected>Fast exact binary</option>
              <option value="false">Exact clearance</option>
            </select>
          </label>
        </div>
        <label class="fld">Ignore Parts (comma-separated globs)
          <input id="ignoreInput" value="*Bearing*,*Bolt*,*Screw*,*Washer*,*Nut*,*Rivet*" />
        </label>
        <div class="row">
          <label class="check-inline"><input type="checkbox" id="chkL2S" checked /> Link2 vs Base</label>
          <label class="check-inline"><input type="checkbox" id="chkL2L1" checked /> Link2 vs Link1</label>
          <label class="check-inline"><input type="checkbox" id="chkL1S" /> Link1 vs Base</label>
        </div>
      </div>
    </details>

    <div class="row" style="margin-top:10px;">
      <button id="runBtn" class="primary" style="flex:1;" disabled>Run Sweep</button>
      <button id="popoutBtn" disabled>Full 3D ↗</button>
    </div>

    <div id="progWrap" class="hidden" style="margin-top:6px;">
      <div class="prog-wrap"><div id="progBar" class="prog-bar"></div></div>
      <div id="progText" class="hint">Starting…</div>
    </div>
  </div>

  <!-- Interactive 2D Collision Map + Minimal Straight-Line Path Planner -->
  <div id="mapCard" class="card hidden">
    <div class="section-title">
      <span>2D Collision Map</span>
      <span id="mapStats" class="badge ok"></span>
    </div>
    <canvas id="mapCanvas" width="340" height="250"></canvas>
    <div class="row" style="margin-top:8px;">
      <button id="pathBtn" style="flex:1;">Path Planner: Off</button>
      <button id="clearPathBtn">Clear</button>
      <button id="copyWpBtn" class="hidden">Copy JSON</button>
    </div>
    <div id="poseLine" class="hint" style="margin-top:8px;">Click or hover a point on the map.</div>
    <button id="driveBtn" style="width:100%;margin-top:6px;" class="hidden">Move Onshape Assembly to Selected Pose</button>
    <div id="pathSummary" class="hint" style="margin-top:8px;"></div>
    <div id="wpList" style="margin-top:4px;"></div>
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
  b1.textContent = pickingSlot === 1 ? "Picking…" : "🎯 Pick";
  b2.textContent = pickingSlot === 2 ? "Picking…" : "🎯 Pick";

  const banner = document.getElementById("selBanner");
  if (pickingSlot) {
    banner.innerHTML = `<span>Click a <strong>Slider</strong> or <strong>Revolute</strong> mate in Onshape's left tree for <strong>Joint ${pickingSlot}</strong>…</span>` +
      `<button type="button" id="cancelPickBtn">Cancel</button>`;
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
  banner.innerHTML = `<span>Selected <strong>${mate.name}</strong> for Joint ${slot} ✓</span>`;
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
      banner.innerHTML = `<span>Tree selection: <strong>${matched.name}</strong></span>` +
        `<span style="display:flex;gap:4px;"><button type="button" id="setSelJ1">Set J1</button><button type="button" id="setSelJ2">Set J2</button></span>`;
      banner.classList.remove("hidden");
      document.getElementById("setSelJ1").addEventListener("click", () => applyPickedMate(1, matched));
      document.getElementById("setSelJ2").addEventListener("click", () => applyPickedMate(2, matched));
    }
  } else if (pickingSlot) {
    banner.innerHTML = `<span>Clicked item isn't a Slider/Revolute mate — click a Slider or Revolute mate in Onshape's left tree.</span>` +
      `<button type="button" id="cancelPickBtn">Cancel</button>`;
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

function updateJointDefaults(slot, autoInvert = true) {
  const sel = document.getElementById(slot === 1 ? "j1Select" : "j2Select");
  const m = matesById.get(sel.value);
  if (!m) return;
  const isPris = m.kind === "prismatic";
  const unit = isPris ? "in" : "deg";
  const invEl = document.getElementById(slot === 1 ? "inv1" : "inv2");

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

  let qMin, qMax, fromLimits = false;
  if (m.limit_min !== null && m.limit_max !== null) {
    qMin = inv ? -m.limit_max : m.limit_min;
    qMax = inv ? -m.limit_min : m.limit_max;
    fromLimits = true;
  } else if (m.limit_min !== null) {
    const base = inv ? -m.limit_min : m.limit_min;
    qMin = inv ? base - (isPris ? 30 : 180) : base;
    qMax = inv ? base : base + (isPris ? 30 : 180);
    fromLimits = true;
  } else if (m.limit_max !== null) {
    const base = inv ? -m.limit_max : m.limit_max;
    qMin = inv ? base : base - (isPris ? 30 : 180);
    qMax = inv ? base + (isPris ? 30 : 180) : base;
    fromLimits = true;
  } else {
    qMin = isPris ? 0 : -180;
    qMax = isPris ? 30 : 180;
  }
  if (qMin > qMax) { const tmp = qMin; qMin = qMax; qMax = tmp; }

  const span = Math.max(1e-3, qMax - qMin);
  const steps = isPris
    ? Math.max(21, Math.min(151, Math.round(span / 0.5) + 1))
    : Math.max(37, Math.min(181, Math.round(span / 3.0) + 1));

  document.getElementById(slot === 1 ? "q1Min" : "q2Min").value = Number(qMin.toFixed(3));
  document.getElementById(slot === 1 ? "q1Max" : "q2Max").value = Number(qMax.toFixed(3));
  document.getElementById(slot === 1 ? "q1Steps" : "q2Steps").value = String(steps);

  const curVal = m.value !== null ? (inv ? -m.value : m.value) : null;
  const limTxt = fromLimits ? `CAD limits: ${Number(qMin.toFixed(2))}..${Number(qMax.toFixed(2))} ${unit}` : `Default range (${unit})`;
  const posTxt = curVal !== null ? ` · now ${Number(curVal.toFixed(2))} ${unit}` : "";
  document.getElementById(slot === 1 ? "j1UnitHint" : "j2UnitHint").textContent = `${limTxt}${posTxt}`;
}

function flipSlotBoundsOnInvert(slot) {
  const minEl = document.getElementById(slot === 1 ? "q1Min" : "q2Min");
  const maxEl = document.getElementById(slot === 1 ? "q1Max" : "q2Max");
  const a = parseFloat(minEl.value), b = parseFloat(maxEl.value);
  if (!Number.isNaN(a) && !Number.isNaN(b)) {
    minEl.value = Number((-b).toFixed(3));
    maxEl.value = Number((-a).toFixed(3));
  }
  const sel = document.getElementById(slot === 1 ? "j1Select" : "j2Select");
  const m = matesById.get(sel.value);
  if (m) {
    const unit = m.kind === "prismatic" ? "in" : "deg";
    const inv = document.getElementById(slot === 1 ? "inv1" : "inv2").checked;
    const curVal = m.value !== null ? (inv ? -m.value : m.value) : null;
    const posTxt = curVal !== null ? ` · now ${Number(curVal.toFixed(2))} ${unit}` : "";
    document.getElementById(slot === 1 ? "j1UnitHint" : "j2UnitHint").textContent = `Range: ${minEl.value}..${maxEl.value} ${unit}${posTxt}`;
  }
}

async function inspectAssembly() {
  showError(null);
  const qs = contextQuery();
  if (!qs.get("url") && !qs.get("documentId")) {
    document.getElementById("urlInputWrap").classList.remove("hidden");
    return;
  }
  document.getElementById("j1Select").innerHTML = "<option>Loading mates…</option>";
  document.getElementById("j2Select").innerHTML = "<option>Loading mates…</option>";
  try {
    const r = await fetch(`/api/inspect?${qs.toString()}`, { headers: authHeaders() });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Inspect failed");

    matesList = data.movable_mates || [];
    matesById.clear();
    const j1Sel = document.getElementById("j1Select");
    const j2Sel = document.getElementById("j2Select");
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
    document.getElementById("topoBadge").textContent = data.topology.toUpperCase();
    document.getElementById("runBtn").disabled = data.movable_mates.length < 2;
  } catch (e) {
    showError(e.message);
  }
}

async function initAuth() {
  try {
    const r = await fetch("/api/auth/status", { headers: authHeaders() });
    const st = await r.json();
    const badge = document.getElementById("authBadge");
    if (st.authenticated) {
      badge.textContent = st.mode === "oauth" ? "OAuth2" : "Local API Key";
      badge.className = "badge ok";
      document.getElementById("authCard").classList.add("hidden");
      if (!QP.get("documentId") && !QP.get("url")) {
        document.getElementById("urlInputWrap").classList.remove("hidden");
      } else {
        await inspectAssembly();
      }
    } else {
      badge.textContent = "Signed Out";
      badge.className = "badge warn";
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
document.getElementById("pickJ1Btn").addEventListener("click", () => setPickMode(1));
document.getElementById("pickJ2Btn").addEventListener("click", () => setPickMode(2));

// ---------------- Sweep Execution & Polling ----------------
document.getElementById("runBtn").addEventListener("click", async () => {
  showError(null);
  const j1 = matesById.get(document.getElementById("j1Select").value);
  const j2 = matesById.get(document.getElementById("j2Select").value);
  if (!j1 || !j2) { showError("Select both Joint 1 and Joint 2 mates."); return; }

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
    fast: document.getElementById("fastSelect").value === "true",
    check_link2_vs_static: document.getElementById("chkL2S").checked,
    check_link2_vs_link1: document.getElementById("chkL2L1").checked,
    check_link1_vs_static: document.getElementById("chkL1S").checked,
    ignore_parts: document.getElementById("ignoreInput").value.split(",").map(s => s.trim()).filter(Boolean),
    ignore_always_colliding: true,
  };

  document.getElementById("runBtn").disabled = true;
  document.getElementById("progWrap").classList.remove("hidden");
  document.getElementById("progBar").style.width = "5%";
  document.getElementById("progText").textContent = "Submitting sweep…";

  try {
    const r = await fetch("/api/sweep", { method: "POST", headers: authHeaders(), body: JSON.stringify(body) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Failed to start sweep");
    currentJobId = data.job_id;
    pollJob(currentJobId);
  } catch (e) {
    showError(e.message);
    document.getElementById("runBtn").disabled = false;
  }
});

async function pollJob(jobId) {
  try {
    const r = await fetch(`/api/jobs/${jobId}`, { headers: authHeaders() });
    const st = await r.json();
    if (!r.ok) throw new Error(st.detail || "Polling failed");
    document.getElementById("progBar").style.width = `${Math.round(st.progress * 100)}%`;
    document.getElementById("progText").textContent = st.stage;

    if (st.status === "done") {
      document.getElementById("runBtn").disabled = false;
      currentViewerUrl = st.viewer_url;
      document.getElementById("popoutBtn").disabled = false;
      loadSweepResult(st.payload, st.can_drive_mates);
      return;
    }
    if (st.status === "error") {
      document.getElementById("runBtn").disabled = false;
      showError(st.error || "Sweep failed");
      return;
    }
    setTimeout(() => pollJob(jobId), 400);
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
const PAD = { left: 40, right: 10, top: 10, bottom: 28 };
const PW = mapCanvas.width - PAD.left - PAD.right;
const PH = mapCanvas.height - PAD.top - PAD.bottom;

function isUnsafe(ix, it) {
  return DATA.collision_grid[ix][it] === 1 || DATA.margin_violation_grid[ix][it] === 1;
}

function lineOfSight(ix0, it0, ix1, it1) {
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  const dx = ix1 - ix0, dt = it1 - it0;
  const steps = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dt)) * 1.5));
  let pIx = ix0, pIt = it0;
  for (let s = 0; s <= steps; s++) {
    const f = s / steps;
    const rix = Math.round(ix0 + f * dx), rit = Math.round(it0 + f * dt);
    if (rix < 0 || rix >= nx || rit < 0 || rit >= nt || isUnsafe(rix, rit)) return false;
    if (rix !== pIx && rit !== pIt && (isUnsafe(pIx, rit) || isUnsafe(rix, pIt))) return false;
    pIx = rix; pIt = rit;
  }
  return true;
}

function findMinimalPath(start, goal) {
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  if (isUnsafe(start.ix, start.it) || isUnsafe(goal.ix, goal.it)) return null;
  if (lineOfSight(start.ix, start.it, goal.ix, goal.it)) return [start, goal];

  // Global 2-segment corner search + refinement
  let bestM = null, bestLen = Infinity;
  const tryM = (ix, it) => {
    if (ix < 0 || ix >= nx || it < 0 || it >= nt || isUnsafe(ix, it)) return;
    const len = Math.hypot(ix - start.ix, it - start.it) + Math.hypot(goal.ix - ix, goal.it - it);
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

  // Fallback A* + greedy LOS simplification for >=3 segment mazes
  const N = nx * nt, gScore = new Float64Array(N).fill(Infinity), prev = new Int32Array(N).fill(-1), closed = new Uint8Array(N);
  const open = new Map();
  const sK = start.ix * nt + start.it, gK = goal.ix * nt + goal.it;
  gScore[sK] = 0; open.set(sK, Math.hypot(goal.ix - start.ix, goal.it - start.it));
  const dirs = [[-1,0,1],[1,0,1],[0,-1,1],[0,1,1],[-1,-1,1.414],[-1,1,1.414],[1,-1,1.414],[1,1,1.414]];
  while (open.size > 0) {
    let cur = -1, bf = Infinity;
    for (const [k, f] of open) if (f < bf) { bf = f; cur = k; }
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
      return out;
    }
    open.delete(cur); closed[cur] = 1;
    const cix = Math.floor(cur / nt), cit = cur % nt;
    for (let d = 0; d < 8; d++) {
      const nix = cix + dirs[d][0], nit = cit + dirs[d][1];
      if (nix < 0 || nix >= nx || nit < 0 || nit >= nt || isUnsafe(nix, nit)) continue;
      if (d >= 4 && (isUnsafe(cix, nit) || isUnsafe(nix, cit))) continue;
      const nk = nix * nt + nit;
      if (closed[nk]) continue;
      const ng = gScore[cur] + dirs[d][2];
      if (ng < gScore[nk]) {
        gScore[nk] = ng; prev[nk] = cur;
        open.set(nk, ng + Math.hypot(goal.ix - nix, goal.it - nit));
      }
    }
  }
  return null;
}

function loadSweepResult(payload, canDrive) {
  DATA = payload;
  pathStart = null; pathGoal = null; minimalWps = null;
  lockedCell = { ix: Math.floor(DATA.x_values.length / 2), it: Math.floor(DATA.theta_values.length / 2) };
  document.getElementById("mapCard").classList.remove("hidden");
  document.getElementById("driveBtn").classList.toggle("hidden", !canDrive);
  document.getElementById("topoBadge").textContent = (DATA.axes?.topology || "serial").toUpperCase();

  const pct = (100 * DATA.summary.safe_poses / Math.max(1, DATA.summary.total_poses)).toFixed(1);
  document.getElementById("mapStats").textContent = `Safe ${pct}%`;

  // Pre-render heatmap offscreen (1px-per-cell ImageData)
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
  const cCol = pack(220, 38, 38), cMarg = pack(245, 158, 11), cSafe = pack(16, 185, 129);
  for (let ix = 0; ix < nx; ix++) {
    const rowOff = (nx - 1 - ix) * nt;
    const colRow = DATA.collision_grid[ix];
    const margRow = DATA.margin_violation_grid[ix];
    for (let it = 0; it < nt; it++) {
      pix[rowOff + it] = colRow[it] ? cCol : (margRow[it] ? cMarg : cSafe);
    }
  }
  octx.putImageData(imgData, 0, 0);
  renderPanelMap();
  updatePoseReadout(lockedCell);
}

function cellCenter(ix, it) {
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  return {
    cx: PAD.left + (it + 0.5) * (PW / nt),
    cy: PAD.top + (nx - 1 - ix + 0.5) * (PH / nx),
  };
}

function renderPanelMap() {
  if (!DATA || !heatmapOffscreen) return;
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  mctx.fillStyle = "#0f172a";
  mctx.fillRect(0, 0, mapCanvas.width, mapCanvas.height);
  const prevSmooth = mctx.imageSmoothingEnabled;
  mctx.imageSmoothingEnabled = false;
  mctx.drawImage(heatmapOffscreen, PAD.left, PAD.top, PW, PH);
  mctx.imageSmoothingEnabled = prevSmooth;
  mctx.strokeStyle = "#475569";
  mctx.strokeRect(PAD.left, PAD.top, PW, PH);

  // Minimal axis labels
  mctx.fillStyle = "#cbd5e1";
  mctx.font = "10px ui-sans-serif, sans-serif";
  mctx.textAlign = "center";
  const ax = DATA.axes || { q1_label: "q1", q2_label: "q2", q1_unit: DATA.units.x, q2_unit: DATA.units.theta };
  mctx.fillText(`${ax.q2_label} (${ax.q2_unit})`, PAD.left + PW / 2, mapCanvas.height - 6);
  mctx.textAlign = "right";
  mctx.fillText(DATA.x_values[nx - 1].toFixed(0), PAD.left - 4, PAD.top + 8);
  mctx.fillText(DATA.x_values[0].toFixed(0), PAD.left - 4, PAD.top + PH);

  if (minimalWps && minimalWps.length > 1) {
    mctx.strokeStyle = "#0f172a"; mctx.lineWidth = 4;
    mctx.beginPath();
    minimalWps.forEach((w, i) => { const c = cellCenter(w.ix, w.it); i ? mctx.lineTo(c.cx, c.cy) : mctx.moveTo(c.cx, c.cy); });
    mctx.stroke();
    mctx.strokeStyle = "#38bdf8"; mctx.lineWidth = 2;
    mctx.stroke();
    minimalWps.forEach((w, i) => {
      const c = cellCenter(w.ix, w.it);
      mctx.fillStyle = i === 0 ? "#22d3ee" : (i === minimalWps.length - 1 ? "#a855f7" : "#fff");
      mctx.beginPath(); mctx.arc(c.cx, c.cy, 4.5, 0, Math.PI * 2); mctx.fill();
    });
  } else if (pathStart) {
    const c = cellCenter(pathStart.ix, pathStart.it);
    mctx.fillStyle = "#22d3ee"; mctx.beginPath(); mctx.arc(c.cx, c.cy, 4.5, 0, Math.PI * 2); mctx.fill();
  }

  const active = hoverCell || lockedCell;
  if (active) {
    const c = cellCenter(active.ix, active.it);
    mctx.strokeStyle = "#ffffff"; mctx.lineWidth = 1.5;
    mctx.strokeRect(c.cx - 3, c.cy - 3, 6, 6);
  }
}

function updatePoseReadout(cell) {
  if (!DATA || !cell) return;
  const ax = DATA.axes || { q1_label: "q1", q2_label: "q2", q1_unit: DATA.units.x, q2_unit: DATA.units.theta };
  const col = DATA.collision_grid[cell.ix][cell.it] === 1;
  const q1 = DATA.x_values[cell.ix], q2 = DATA.theta_values[cell.it];
  const pairs = DATA.colliding_pair_ids[cell.ix][cell.it].map(id => DATA.pair_labels[id]);
  document.getElementById("poseLine").innerHTML =
    `<span class="badge ${col ? "col" : "ok"}">${col ? "COLLISION" : "SAFE"}</span> ` +
    `<strong>${ax.q1_label}=${q1.toFixed(2)} ${ax.q1_unit}</strong>, <strong>${ax.q2_label}=${q2.toFixed(1)} ${ax.q2_unit}</strong>` +
    (pairs.length ? `<div style="color:#fca5a5;margin-top:3px;">${pairs[0]}${pairs.length > 1 ? ` (+${pairs.length - 1} more)` : ""}</div>` : "");
}

function evToCell(e) {
  if (!DATA) return null;
  const rect = mapCanvas.getBoundingClientRect();
  const sx = (e.clientX - rect.left) * (mapCanvas.width / rect.width);
  const sy = (e.clientY - rect.top) * (mapCanvas.height / rect.height);
  if (sx < PAD.left || sx > PAD.left + PW || sy < PAD.top || sy > PAD.top + PH) return null;
  const nx = DATA.x_values.length, nt = DATA.theta_values.length;
  return {
    it: Math.min(nt - 1, Math.max(0, Math.floor(((sx - PAD.left) / PW) * nt))),
    ix: Math.min(nx - 1, Math.max(0, nx - 1 - Math.floor(((sy - PAD.top) / PH) * nx))),
  };
}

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
  if (!pathGoal) { sum.textContent = "Now click a Goal point on the map."; return; }
  if (!minimalWps) { sum.innerHTML = `<span class="badge col">No collision-free path</span>`; return; }

  const segs = minimalWps.length - 1;
  const ax = DATA.axes || { q1_unit: DATA.units.x, q2_unit: DATA.units.theta };
  sum.innerHTML = `Minimal path: <span class="badge ok">${segs} straight segment${segs === 1 ? "" : "s"}</span>`;
  minimalWps.forEach((w, i) => {
    const d = document.createElement("div");
    d.className = "wp-item";
    d.innerHTML = `<strong>#${i} ${i === 0 ? "Start" : (i === segs ? "Goal" : "Turn")}</strong>` +
      `<span>${DATA.x_values[w.ix].toFixed(2)} ${ax.q1_unit}, ${DATA.theta_values[w.it].toFixed(1)} ${ax.q2_unit}</span>`;
    d.addEventListener("click", () => { lockedCell = w; updatePoseReadout(w); renderPanelMap(); });
    list.appendChild(d);
  });
  copyBtn.classList.remove("hidden");
}

document.getElementById("pathBtn").addEventListener("click", (e) => {
  pathMode = !pathMode;
  e.target.textContent = pathMode ? "Path Planner: On" : "Path Planner: Off";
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
  btn.disabled = true; btn.textContent = "Moving Onshape Assembly…";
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
    if (!r.ok) throw new Error(d.detail || "Failed to update Onshape mates");
    btn.textContent = "Moved Assembly ✓";
    setTimeout(() => { btn.textContent = "Move Onshape Assembly to Selected Pose"; btn.disabled = false; }, 1200);
  } catch (e) {
    showError(e.message);
    btn.textContent = "Move Onshape Assembly to Selected Pose";
    btn.disabled = false;
  }
});

initOnshapeClientMessaging();
initAuth();
</script>
</body>
</html>
"""
