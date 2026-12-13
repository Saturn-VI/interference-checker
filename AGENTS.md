# Agent Handoff Notes — `interference-checker`

This project generates 2D `(q1, q2)` configuration-space collision & clearance maps (plus an Onshape Element Right Panel web extension, interactive 2D + 3D WebGL visualizer, minimal straight-line path planner, and Java/C++/Python boolean-table exports) for any **2-DOF mechanism** (elevator+arm, double arm, double elevator, or parallel independent mechanisms) modeled in **Onshape CAD** (or local STL/OBJ/GLB exports).

---

## 1. Environment & Quick Commands

- **Python / Package Manager:** `uv` pinned to **Python 3.13** (`.python-version` = `3.13`) because `python-fcl==0.7.0.11` has prebuilt Linux wheels for 3.13. Always use `uv run ...`.
- **Credentials:** `.env` in repo root holds OAuth2 credentials (`ONSHAPE_OAUTH_CLIENT_ID`, `ONSHAPE_OAUTH_CLIENT_SECRET`, `ONSHAPE_OAUTH_REDIRECT_URI`) and/or CLI API keys (`ONSHAPE_ACCESS_KEY`, `ONSHAPE_SECRET_KEY`). **Gitignored — never print or commit `.env` or private keys.**
- **Common commands:**
  ```bash
  # Run full test suite (24 tests, ~1.0s)
  uv run pytest -v

  # Run offline synthetic robot demo
  uv run interference-checker demo

  # Launch Flask + Gunicorn Element Right Panel server locally on :8002
  uv run interference-checker serve --port 8002

  # Inspect the user's real Onshape assembly without downloading meshes
  uv run interference-checker inspect-onshape --config config.robot.yaml

  # Run dense (151x361 = 54,511 poses) fast exact collision sweep (~0.5–1.6s with cached STLs)
  uv run interference-checker run config.robot.yaml --fast

  # Run with exact Euclidean clearance distances
  uv run interference-checker run config.robot.yaml

  # Export a single color-coded 3D GLB pose (red = colliding parts)
  uv run interference-checker preview-pose config.robot.yaml --x 6 --theta 80 --out output/onshape_test/pose.glb
  ```
- **JS validation tip:** `node` is installed — after editing `_PANEL_HTML` (`server.py`) or `_HTML_TEMPLATE` (`outputs.py`), extract the `<script>` blocks and run `node --check` (and VM tests for wraparound / path collapsing).

---

## 2. Production Deployment (`skeetground`)

- **Live URL:** `https://interference-checker.bluecanary.dev` (Cloudflare → Nginx TLS termination → Gunicorn on `127.0.0.1:8002`).
- **Host:** `ssh skeetground` (Ubuntu Linux, user `max`, 3 vCPUs, **3.7 GB RAM, 0 swap** — keep memory lean!).
- **Paths on `skeetground`:**
  - Repo: `~/interference-checker` (`uv` binary at `/home/max/.local/bin/uv`)
  - `.env`: `~/interference-checker/.env` (`chmod 600`, OAuth2 vars only — **never put personal API keys on the public server**)
  - Persistent mesh & session cache: `~/interference-checker/.onshape_cache/` (includes `_sessions.json`, `0600`)
  - Systemd unit: `/etc/systemd/system/interference-checker.service` (source template: `deploy/interference-checker.service`)
  - Nginx site: `/etc/nginx/sites-available/interference-checker` (source template: `deploy/interference-checker.nginx`)
  - SSL certs (Cloudflare Origin CA for `interference-checker.bluecanary.dev`): `/etc/feed/keys/usable/interference_checker_bluecanary_dev/{chain.crt,privkey.key}`
- **Gunicorn worker model (CRITICAL):** Must run **`--workers 1 --threads 8 --worker-class gthread --timeout 180`** so in-memory `_JOBS`, `_SESSIONS`, mesh LRU cache, and weak BVH cache are shared across requests. `server.py` runs `engine.sweep(..., workers=1)` to avoid `fork()`-in-multithreaded-process deadlocks under `gthread`.
- **Zero-downtime deploy to `skeetground`** (no `sudo` needed because `max` owns the Gunicorn process):
  ```bash
  git push origin main && ssh skeetground '
    cd ~/interference-checker && git pull --ff-only && /home/max/.local/bin/uv run pytest -q
    GUNICORN_MASTER=$(pgrep -u max -f "interference_checker.server:create_app" | sort -n | head -n 1)
    kill -HUP "$GUNICORN_MASTER"
  '
  ```

---

## 3. Architecture & Key Files

| File | Responsibility |
| --- | --- |
| `src/interference_checker/config.py` | Dataclass config schema (`AppConfig`), YAML I/O, unit conversion (`m/cm/mm/in/ft`, `deg/rad`). Internal math is always SI (meters, radians). |
| `src/interference_checker/kinematics.py` | Generalized `TwoDofKinematics` & `JointSpec` (`prismatic`/`revolute`, `serial`/`parallel` topologies — covers arm+elevator, double arm, double elevator, and parallel independent mechanisms) + `ElevatorArmKinematics` compatibility wrapper. |
| `src/interference_checker/collision.py` | Optimized FCL engine: shared base-mesh BVH/Convex weak cache (`_BASE_GEOM_CACHE`), lazy BVH builds, exact vectorized AABB branch-and-bound pruning, fast exact clearance-offset margin band (`check_margin_when_fast=True` with `stop_on_below_ub`), separate collision vs. distance masks (`_dist_allowed_masks`) with automatic 1D/2D permanent joint-proximity filtering (`_find_always_within_margin_1d/2d`), 1D invariance caches, and POSIX `fork` parallelism (CLI). |
| `src/interference_checker/onshape.py` | Onshape REST API v6 client (Basic Auth + OAuth2 Bearer, thread-local keep-alive sessions, `POST /matevalues`, `/features` CAD mate-limit extractor), URL parser, generalized serial/parallel 2-DOF mate-graph partitioning, batched Part-Studio `/tessellatedfaces` downloader with **12 MB streaming cap + fast binary STL fallback** (`_request_json_bounded`), disk STL cache, and bounded 160 MB in-memory LRU mesh cache. |
| `src/interference_checker/server.py` | Flask + Gunicorn Element Right Panel server (`/panel`, `/logo.svg`, `/oauth/login`, `/oauth/callback`, `/api/inspect`, `/api/sweep`, `/api/jobs/<id>`, `/viewer/<id>`, `/api/set-pose`) with Onshape iframe CSP headers, `ProxyFix`, disk-persisted OAuth2 sessions (`_sessions.json`), Onshape-native light CAD UI, left-tree `postMessage` mate picker, auto mate-limit ranges, clearance toggle, wraparound & axis range exclusions, and PNG/CSV/JSON/Java/C++/Python exports. |
| `src/interference_checker/outputs.py` | Exports PNG (Matplotlib), CSV, JSON (with `axes` step/wrap/excluded metadata & `safe_theta_intervals_by_x`), and self-contained Onshape-styled interactive HTML (`render_html_viewer` / `_HTML_TEMPLATE`) with HiDPI pixel-sharp 2D map, wraparound-aware minimal straight-line path planner, embedded pure-WebGL1 3D visualizer (pure-NumPy grid vertex clustering decimation), and PNG/CSV/JSON/Java/C++/Python exports. |
| `src/interference_checker/assets/logo.svg` | Custom interference-checker logo SVG (served at `/logo.svg` and base64-embedded in `/viewer/` & offline HTML). |
| `src/interference_checker/local_loader.py` | Local STL/OBJ/GLB/PLY/3MF loader with `units.mesh` scaling. |
| `src/interference_checker/demo.py` | Built-in synthetic FRC-style robot (chassis, bumper, mast, crossbar, carriage, pivoting arm) for offline testing. |
| `src/interference_checker/cli.py` | Click CLI (`init-config`, `inspect-onshape`, `run`, `preview-pose`, `demo`, `serve`). |
| `deploy/` | Production `interference-checker.service` (systemd) and `interference-checker.nginx` configs for `skeetground`. |
| `tests/` | 24 unit & integration tests (`test_kinematics.py`, `test_collision.py`, `test_onshape.py`, `test_local_and_outputs.py`, `test_two_dof_and_server.py`). |

---

## 4. Hard-Won Gotchas (Already Handled — Don't Regress!)

1. **OOM Prevention on Small Servers (`skeetground` 3.7 GB RAM, 0 swap):**
   - Complex REV/WCP Part Studios return 80–150 MB `/tessellatedfaces` JSON that balloons to 1–1.5 GB of Python dicts during `resp.json()`. `_request_json_bounded` enforces a **12 MB streaming cap** (`timeout=25s`, `max_retries=1`, max `3` studio threads) and aborts immediately to compact **binary STL** fallback (~50× less RAM).
   - Keep `_MESH_MEM_CACHE_MAX_BYTES` bounded (160 MB default, env `INTERFERENCE_CHECKER_MESH_CACHE_MB`), share `base_mesh.faces` without copying per occurrence, cap `_JOBS` at 4, drop `job.payload` once `done_response_bytes` is serialized, and call `gc.collect()` after sweeps.
2. **Always-Within-Margin Joint Gaps (`_dist_allowed_masks`):**
   - Adjacent joint parts (arm hub/plates vs. elevator carriage separated by 0.02–0.125 in washers/bearings) stay `< clearance_margin` at **100% of angles**, which would otherwise paint 100% of non-colliding poses as `MARGIN`.
   - When `ignore_always_colliding_pairs=True` and `clearance_margin_m > 0`, `sweep()` runs `_find_always_within_margin_1d/2d` (5-point AABB intersection + exact all-pose FCL check on the few survivors) and masks them out of `_dist_allowed_masks` ONLY — preserving 100% of real collisions while showing clean obstacle margin halos.
3. **307 Redirect Auth Stripping & Linked Documents:**
   - `OnshapeClient._request` disables auto-redirects and re-attaches Auth only on `base_host` or `*.onshape.com`.
   - External library parts require `?linkDocumentId=<root_did>` whenever `occ.did != ref.did`.
4. **`/matevalues` Keying & Mate-Graph Rigid Partitioning (`_assign_groups`):**
   - Key mates by `(tuple(ownerOccurrencePath), featureId)` — never bare `mateName`/`mateId`.
   - Only `FASTENED` mates and `mateGroup` features form rigid edges; subassemblies at any depth without a cut mate are rigid cliques; build the graph over **all occurrence paths + all mate-referenced paths** before filtering hidden/standard-content parts.
5. **Sign Inversion (`invert_x` / `invert_theta`) & Unsubstituted `{$server}`:**
   - `_resolve_kinematics` negates auto-read `translationZ`/`rotationZ` when `invert_*` is true so coordinates stay invariant as users drag the live Onshape assembly.
   - `_ref_from_params` ignores invalid `server` query strings (like literal `{$server}`) and falls back to `https://cad.onshape.com`.
6. **OAuth2 Sessions & 401 Recovery:**
   - Sessions persist atomically to `<cache_dir>/_sessions.json` (`0600`) so reloads/restarts don't log users out, and any HTTP `401` in `_PANEL_HTML` clears stale `sessionStorage` tokens and reveals the Sign In prompt.
7. **`python-fcl` `fcl.Convex` Distance Bug & `trimesh` Optional Deps:**
   - `fcl.Convex` has an off-origin GJK distance asymmetry bug, so `collision.py` uses `Convex` only for solid-containment collision and `BVHModel` for exact Euclidean distance.
   - `networkx` is not installed (`mesh.convex_hull` raises `ModuleNotFoundError`), so 3D visualization decimation uses pure-NumPy grid vertex clustering (`_cluster_decimate`).

---

## 5. Interactive UI & Path Planner Internals (`server.py` & `outputs.py`)

- **Onshape-Native Light CAD UI:** Both `/panel` and `/viewer/` use Onshape's light palette (`#ffffff` / `#f7f8fa` / `#eef0f3` backdrop, `#1659b5` Onshape blue, `#d9dee3` hairlines, zero emojis, custom `logo.svg` header + favicon).
- **HiDPI Pixel-Sharp 2D Maps:** Both `/panel` and `/viewer/` size `<canvas>` backing stores via `ResizeObserver` (`clientWidth × devicePixelRatio`) and blit the 1px-per-cell offscreen `ImageData` in physical device pixels with `imageSmoothingEnabled = false` (`image-rendering: pixelated`), displaying axis step intervals (`Δ`).
- **Wraparound-Aware Minimal Straight-Line Path Planner:**
  1. Direct 1-segment check via conservative corner-safe wrapped `lineOfSight`.
  2. Global 2-segment corner search (L-corners + coarse free-space grid + local coordinate refinement).
  3. Fallback for ≥3-segment mazes: binary-heap 8-connected wrapped A\* → exact DP minimum-segment simplification (`minimizeStraightSegments`) → upgraded 3→2 corner collapser (`tryCollapseThreeToTwo` / `collapsePanelCorners`: sorts shortest middle segments first, tests ray intersection + outward normal rays + local rings + padded coarse sweep + coordinate refinement to eliminate tiny obstacle-peak bevels).
  4. Seam-split polyline drawing (`traceWrappedPolyline`) and smooth wrapped 3D playback (`samplePathAt`) with live slider sync.
- **Client-Side Exports (0 extra server RAM):** High-res pixel-sharp **PNG** (with title, `Δ` intervals, legend, stats, and active path), **CSV**, **JSON**, and drop-in **Java** (`InterferenceMap.java`), **C++** (`interference_map.hpp`), and **Python** (`interference_map.py`) 2D boolean arrays (`true` = collision or within margin).

---

## 6. Natural Next Extensions (If Requested)

- **Multi-stage / continuous / cascade elevators:** Extend `TwoDofKinematics` and `RobotModel` from a single `link1` group to a list of `(stage_name, travel_ratio)` stages (e.g., `0.5×` stage 1 + `1.0×` carriage).
- **3-DOF / sliced sweeps:** Allow locking a 3rd mate at discrete presets (e.g., wrist stowed vs. deployed) and comparing 2D slices side-by-side.
- **Piecewise-linear / safe-envelope robot code export:** In addition to the 2D boolean lookup table, export per-row safe `θ(x)` intervals or planned straight-line waypoints directly as WPILib Java/C++ helper methods.
