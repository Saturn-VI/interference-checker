# Agent Handoff Notes — `interference-checker`

This project generates 2D `(q1, q2)` configuration-space collision & clearance maps (plus an Onshape Element Right Panel web extension, interactive 2D + 3D WebGL visualizer, minimal straight-line path planner, and Java/C++/Python boolean-table exports) for any **2-DOF mechanism** (elevator+arm, double arm, double elevator, or parallel independent mechanisms) modeled in **Onshape CAD** (or local STL/OBJ/GLB exports).

---

## 1. Environment & Quick Commands

- **Python / Package Manager:** `uv` pinned to **Python 3.13** (`.python-version` = `3.13`) because `python-fcl==0.7.0.11` has prebuilt Linux wheels for 3.13. Always use `uv run ...`.
- **Credentials:** `.env` in repo root holds OAuth2 credentials (`ONSHAPE_OAUTH_CLIENT_ID`, `ONSHAPE_OAUTH_CLIENT_SECRET`, `ONSHAPE_OAUTH_REDIRECT_URI`) and/or CLI API keys (`ONSHAPE_ACCESS_KEY`, `ONSHAPE_SECRET_KEY`). **Gitignored — never print or commit `.env` or private keys.**
- **Common commands:**
  ```bash
  # Run full test suite (59 tests, ~2.7s)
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
| `src/interference_checker/kinematics.py` | Generalized `TwoDofKinematics` & `JointSpec` (`prismatic`/`revolute`, `serial`/`parallel` topologies — covers arm+elevator, double arm, double elevator, and parallel independent mechanisms) + vectorized `transforms_batch` / `link1_transforms_batch` / `link2_local_transforms_batch` (Rodrigues) + `ElevatorArmKinematics` compatibility wrapper. |
| `src/interference_checker/collision.py` | Optimized FCL engine: lazy `PartMesh` (`mesh=None` + `base_mesh`/`base_transform`; materialized only on `.mesh` access), shared base-mesh BVH/Convex weak cache (`_BASE_GEOM_CACHE`) with PCA-tight OBBs + padded outer 26-DOP proxy BVHs (`_build_dop26_proxy`, used for parts ≥ `_PROXY_HEAVY_FACE_THRESHOLD`=800 faces), lazy BVH builds, exact lower-bound cascade (world AABB → dual-frame OBB `_obb_lower_bounds_d2` → 26-DOP proxy distance `_distance_pair_with_ub` → exact FCL), previous-cell closest-pair warm start (`hint_box`), in-place group transforms with rotation/translation sequence caching, angle-major prismatic path (`_eval_col_prismatic`: one arm rotation per angle, translation-only elevator steps, swept AABB + `_column_swept_d2_tight` candidate tensors), fast exact clearance-offset margin band (`check_margin_when_fast=True` with `stop_on_below_ub`), separate collision vs. distance masks (`_dist_allowed_masks`) with automatic 1D/2D permanent joint-proximity filtering (`_find_always_within_margin_1d/2d`), 1D invariance caches, and POSIX `fork` parallelism (CLI). |
| `src/interference_checker/onshape.py` | Direct NumPy binary STL parser `_load_stl_bytes` (bit-exact hashed vertex dedup, `-0.0` normalization, `np.unique` fallback on hash collision, trimesh ASCII fallback; ~3× faster than `trimesh.load`), Onshape REST API v6 client (Basic Auth + OAuth2 Bearer, thread-local keep-alive sessions, `POST /matevalues`, `/currentmicroversion` probe, legacy `/features` mate-limit fallback), **1-API-call inspect** (mate values derived locally from `matedCS` via `_derive_mate_values`, limits from `featureData.mateLimits`), URL parser, generalized serial/parallel 2-DOF mate-graph partitioning, batched Part-Studio `/tessellatedfaces` downloader with **12 MB streaming cap + fast binary STL fallback** (`_request_json_bounded`), disk STL cache, and bounded 160 MB in-memory LRU mesh cache. Builds `PartMesh(mesh=None, base_mesh=..., base_transform=...)` — never per-occurrence transformed copies. |
| `src/interference_checker/server.py` | Flask + Gunicorn Element Right Panel server (`/panel`, `/logo.svg`, `/oauth/login`, `/oauth/callback`, `/api/inspect`, `/api/sweep`, `/api/jobs/<id>`, `/viewer/<id>`, `/api/set-pose`) with Onshape iframe CSP headers, `ProxyFix`, disk-persisted OAuth2 sessions (`_sessions.json`), Onshape-native light CAD UI, left-tree `postMessage` mate picker, auto mate-limit ranges, clearance toggle, wraparound & axis range exclusions, binary-heap A* fallback, and PNG/CSV/JSON/Java/C++/Python exports. Finished jobs store only gzip bytes (`done_response_gz` / `viewer_html_gz`) served via `_gzip_response` (`Content-Encoding: gzip`, decompressed for non-gzip clients). Live progress: `sweep(stage_callback=..., live_grid=...)` reports the silent 1D precompute phases (e.g. ~2.6 s of exact arm-vs-carriage distances at the pivot) and fills a per-job int8 preview grid that `/api/jobs/<id>?live=1` streams (gzipped ASCII cells) (with user-excluded cells pre-marked as collisions, plus axis `meta` on `&meta=1`) and the panel paints it directly into the final `#mapCanvas` (`drawLiveMap`, `.map-live` dims controls). Per-user gzipped assembly-definition cache (`_ASM_CACHE`, `_fetch_assembly_json` / `_get_assembly_json`) lets `/api/sweep` reuse `/api/inspect`'s definition when `/currentmicroversion` is unchanged. |
| `src/interference_checker/outputs.py` | Exports PNG (Matplotlib), CSV, JSON (with `axes` step/wrap/excluded metadata & `safe_theta_intervals_by_x`), and self-contained Onshape-styled interactive HTML (`render_html_viewer` / `_HTML_TEMPLATE`) with HiDPI pixel-sharp 2D map, wraparound-aware minimal straight-line path planner, embedded pure-WebGL1 3D visualizer (pure-NumPy grid vertex clustering decimation, cached once per unique `base_mesh` in `_BASE_DECIMATE_CACHE` and then transformed per occurrence), and PNG/CSV/JSON/Java/C++/Python exports. |
| `src/interference_checker/assets/logo.svg` | Custom interference-checker logo SVG (served at `/logo.svg` and base64-embedded in `/viewer/` & offline HTML). |
| `src/interference_checker/local_loader.py` | Local STL/OBJ/GLB/PLY/3MF loader with `units.mesh` scaling (`.stl` goes through the fast `_load_stl_file`). |
| `src/interference_checker/demo.py` | Built-in synthetic FRC-style robot (chassis, bumper, mast, crossbar, carriage, pivoting arm) for offline testing. |
| `src/interference_checker/cli.py` | Click CLI (`init-config`, `inspect-onshape`, `run`, `preview-pose`, `demo`, `serve`). |
| `deploy/` | Production `interference-checker.service` (systemd) and `interference-checker.nginx` configs for `skeetground`. |
| `tests/` | 59 unit & integration tests (`test_kinematics.py`, `test_collision.py`, `test_onshape.py`, `test_local_and_outputs.py`, `test_two_dof_and_server.py`, `test_performance_paths.py` — the last compares every sweep mode against an unpruned raw-FCL brute force on heavy non-convex/enclosed geometry). |

---

## 4. Hard-Won Gotchas (Already Handled — Don't Regress!)

1. **OOM Prevention on Small Servers (`skeetground` 3.7 GB RAM, 0 swap):**
   - Complex REV/WCP Part Studios return 80–150 MB `/tessellatedfaces` JSON that balloons to 1–1.5 GB of Python dicts during `resp.json()`. `_request_json_bounded` enforces a **12 MB streaming cap** (`timeout=25s`, `max_retries=1`, max `3` studio threads) and aborts immediately to compact **binary STL** fallback (~50× less RAM).
   - Keep `_MESH_MEM_CACHE_MAX_BYTES` bounded (160 MB default, env `INTERFERENCE_CHECKER_MESH_CACHE_MB`), share `base_mesh.faces` without copying per occurrence, cap `_JOBS` at 4, store finished responses only gzip-compressed (`done_response_gz` / `viewer_html_gz`), drop `job.payload` once serialized, and call `gc.collect()` after sweeps.
   - Never build per-occurrence transformed `Trimesh` copies: use lazy `PartMesh(mesh=None, base_mesh=..., base_transform=...)` (654-part robot: −300 MB RSS).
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
8. **Exact Pruning Invariants (100% parity — every shortcut is a true lower bound or a real measured distance):**
   - **Enclosed-proxy guard (`_proxies_enclosed`):** FCL BVH-vs-BVH distance is *surface-to-surface*, so when one 26-DOP proxy lies inside another it returns a positive distance that is **not** a lower bound (e.g. a part inside a tube / torus hole). The proxy test is skipped whenever either proxy centre lies inside the other proxy. `test_enclosed_proxy_guard_keeps_lower_bounds_exact` fails without it.
   - `_obb_lower_bounds_d2` assumes the static group transform is identity (static is never moved). OBBs and 26-DOP halfspaces are padded so the mesh is always contained.
   - Don't add approximate early-outs (bisection along `x`, Lipschitz-only bounds, etc.) unless they are provably exact; verify any engine change against `tests/test_performance_paths.py` (raw-FCL brute force) and the real-robot parity harness.
9. **Mate Fetching = 1 API Call (quota-limited Onshape plan — be sparing with live calls!):**
   - `/matevalues` takes ~7 s server-side on the real robot, and per-scope `/features` calls took another ~9 s. `inspect_onshape_assembly` now only fetches the assembly definition (`includeMateFeatures=true`; `includeMateConnectors` is unused and dropped). Real robot: 18.0 s / 7 calls → 0.55–2.3 s / 1 call.
   - **Mate values** = pose of mated CS 0 in mated CS 1 (`F1⁻¹·F0`): `translationZ` = Z translation, `rotationZ` = `atan2(R[1,0], R[0,0])`. Verified against real `/matevalues` to 1e-14. Like `/matevalues`, values exist **only when every ancestor subassembly is flexible** (`isRigid: false`); mates under rigid subassemblies stay `None`. Only SLIDER/REVOLUTE/CYLINDRICAL are derived.
   - **Mate limits** come from `featureData.mateLimits` (SI, only enabled limits present; CYLINDRICAL uses axial limits because the panel treats it as rotational). `_populate_mate_limits` (`/features`) runs only if no mate in the payload has a `mateLimits` key.
   - `fetch_mate_values=True` restores the server-side `/matevalues` call; `/api/set-pose` still uses `/matevalues` (needed for the POST body).
   - Assembly cache: workspace refs are reused only if `/currentmicroversion` equals the cached `rootAssembly.documentMicroversion` (moving/editing anything creates a new microversion); `m`/`v` refs are immutable. Keyed by per-user identity (`_cache_identity`) — never share across sessions. 4 entries, 15 min TTL, stored gzipped.
   - The panel calls `/api/inspect` directly when it has a document context (401 → Sign In card) instead of first hitting `/api/auth/status`.
10. **Performance Gotchas:**
   - **`python-fcl` holds the GIL** — threading FCL calls gives ~0.98× (no speedup). `_warm_geometries` is sequential; parallelism is only via POSIX `fork` (CLI), never in the Gunicorn server.
   - **`PartMesh.mesh` is lazy** (materializes a full transformed copy on first access). Engine/outputs internals must use `part._mesh` / `part.base_mesh` + `part.base_transform`; only touch `.mesh` in cold paths (e.g. `build_pose_scene`). `PartMesh` is a plain class (no dataclass equality / `dataclasses.replace`).
   - **`_group_transforms[g]` arrays are mutated in place** (with `_group_rot_seq` / `_group_tf_seq` bumps); copy them if you need a snapshot. Use `_update_group_translation` for translation-only (prismatic) moves so cached rotations are reused.
   - In fast-margin mode, `closest_pair_grid` holds *a* within-margin witness pair (first found under `stop_on_below_ub`), not necessarily the closest pair; only exact-clearance mode guarantees the true closest pair (ties may resolve to either mirror-image part).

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
