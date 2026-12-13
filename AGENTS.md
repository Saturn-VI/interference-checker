# Agent Handoff Notes — `interference-checker`

This project generates 2D `(x, θ)` configuration-space collision & clearance maps (plus an offline interactive HTML + 3D WebGL visualizer and minimal straight-line path planner) for a single-stage linear elevator with a pivoting arm modeled in **Onshape CAD** (or local STL/OBJ/GLB exports).

---

## 1. Environment & Quick Commands

- **Python / Package Manager:** `uv` pinned to **Python 3.13** (`.python-version` = `3.13`) because `python-fcl==0.7.0.11` has prebuilt Linux wheels for 3.13 (system default `python3` is 3.14). Always use `uv run ...`.
- **Credentials:** `.env` in repo root holds `ONSHAPE_ACCESS_KEY` and `ONSHAPE_SECRET_KEY` (gitignored — never print or commit `.env`).
- **Common commands:**
  ```bash
  # Run test suite (11 tests, ~0.7s)
  uv run pytest -v

  # Run offline synthetic robot demo
  uv run interference-checker demo

  # Inspect the user's real Onshape assembly without downloading STLs
  uv run interference-checker inspect-onshape --config config.robot.yaml

  # Run 5x finer (151x361 = 54,511 poses) fast exact collision sweep (~2.1s with cached STLs)
  uv run interference-checker run config.robot.yaml --fast

  # Run with exact Euclidean clearance distances (slower on dense grids; see §4)
  uv run interference-checker run config.robot.yaml

  # Export a single color-coded 3D GLB pose (red = colliding parts)
  uv run interference-checker preview-pose config.robot.yaml --x 6 --theta 80 --out output/onshape_test/pose.glb
  ```
- **JS validation tip:** `node` is installed — after editing `_HTML_TEMPLATE` in `outputs.py`, extract the `<script>` block and run `node --check` (and VM tests for `findMinimalStraightPath`).

---

## 2. Architecture & Key Files

| File | Responsibility |
| --- | --- |
| `src/interference_checker/config.py` | Dataclass config schema (`AppConfig`), YAML I/O, unit conversion (`m/cm/mm/in/ft`, `deg/rad`). Internal math is always SI (meters, radians). |
| `src/interference_checker/kinematics.py` | Generalized `TwoDofKinematics` & `JointSpec` (`prismatic`/`revolute`, `serial`/`parallel` topologies — covers arm+elevator, double arm, double elevator, and parallel independent mechanisms) + `ElevatorArmKinematics` compatibility wrapper. |
| `src/interference_checker/collision.py` | FCL engine (`CollisionManager` for solid-containment collision + `_BVHCollisionManager` for exact symmetric Euclidean distance to avoid `python-fcl`'s `fcl.Convex` GJK distance bug), 1D isometry caching for both serial & parallel 2-DOF topologies, exact AABB branch-and-bound pruning, filtered BVH sub-managers, and POSIX `fork` row parallelism. |
| `src/interference_checker/onshape.py` | Onshape REST API v6 client (Basic Auth + OAuth2 Bearer token + `POST /matevalues`), URL parser, assembly hierarchy & mate/matevalue parser, generalized serial/parallel 2-DOF mate-graph partitioning, Part-Studio batched `/tessellatedfaces` downloader (with per-part STL fallback), and `.onshape_cache/` disk cache. |
| `src/interference_checker/server.py` | Flask + Gunicorn Element Right Panel extension server (`/panel`, `/oauth/login`, `/oauth/callback`, `/api/inspect`, `/api/sweep`, `/api/jobs/<id>`, `/viewer/<id>`, `/api/set-pose`) with Onshape iframe CSP headers, `ProxyFix`, and popup postMessage OAuth token delivery. |
| `src/interference_checker/local_loader.py` | Local STL/OBJ/GLB/PLY/3MF loader with `units.mesh` scaling. |
| `src/interference_checker/outputs.py` | Exports PNG (Matplotlib), CSV, JSON (with per-$x$ safe $\theta$ intervals), and self-contained interactive HTML (2D heatmap + minimal straight-line path planner + embedded pure-WebGL1 3D robot visualizer with pure-NumPy grid vertex clustering decimation). |
| `src/interference_checker/demo.py` | Built-in synthetic FRC-style robot (chassis, bumper, mast, crossbar, carriage, pivoting arm) for offline testing. |
| `src/interference_checker/cli.py` | Click CLI (`init-config`, `inspect-onshape`, `run`, `preview-pose`, `demo`). |
| `config.robot.yaml` | Working config for the user's real Onshape robot (`e0599727569c5dcf9c2fd898`). |
| `tests/` | Unit & integration tests (`test_kinematics.py`, `test_collision.py`, `test_onshape.py`, `test_local_and_outputs.py`). |

---

## 3. Hard-Won Onshape API & Assembly Gotchas (Already Handled — Don't Regress!)

1. **307 Redirect Auth Stripping:** Onshape's `/parts/.../stl` endpoint responds with `307 Temporary Redirect` to a storage/modeling host. Python `requests` strips `Authorization` across hosts, causing `401`. `OnshapeClient._request` disables auto-redirects and manually re-attaches Basic Auth only when the redirect hostname matches `base_host` or `*.onshape.com`.
2. **External Linked Documents (`linkDocumentId`):** Parts from linked external libraries (e.g., REV / WCP parts) fail with HTTP 500 unless `?linkDocumentId=<root_did>` is passed. `download_part_stl` passes `linkDocumentId` whenever `occ.did != ref.did`, and `_request` retries transient HTTP `429, 500, 502, 503, 504` with exponential backoff (`5` download workers).
3. **`/matevalues` Keying:** Onshape v6 `/matevalues` keys mates by `(tuple(ownerOccurrencePath), featureId)` — **not** bare `mateName` or `mateId` (subassemblies like `REV MAX Planetary` reuse `Revolute 1` everywhere). Always match by `(scope_prefix, mate_id)` first.
4. **Mate-Graph Rigid Partitioning (`_assign_groups`):**
   - Only `FASTENED` mates and `mateGroup` features should form rigid edges; `PARALLEL`, `PLANAR`, `SLIDER`, `REVOLUTE`, `CYLINDRICAL` must **not** fuse stages.
   - Subassemblies at **any depth** that do not contain a cut mate (`elevator_mate` or `arm_mate`) are rigid cliques.
   - Build the graph over **all occurrence paths + all mate-referenced paths** (including hidden parts, standard-content fasteners, and virtual/suppressed sub-occurrences) *before* filtering out hidden/standard-content parts — otherwise fasteners/bearing blocks bridging parts (like `MAXSpline Shaft 11.75"` on the user's robot) get severed and misclassified as `static`.
5. **Sign Inversion with Live Onshape Workspaces (`invert_x` / `invert_theta`):** When `initial_x` is `null` and `invert_x: true` (as on the user's robot where `ELEVATOR SLIDER` points along `-Z` with negative `translationZ`), `_resolve_kinematics` negates the auto-read `translationZ` too so the `(x, θ)` coordinate frame stays invariant even when the user drags the elevator in Onshape.

---

## 4. Performance & Geometry Notes

- **User's real robot stats (`config.robot.yaml`):**
  - 1,197 leaf solid occurrences → 654 active meshes after `ignore_parts` (247 unique STLs cached in `.onshape_cache/`), totaling **~2.86M triangles** (individual drilled `MAXTube` parts have ~109k triangles; `REV UltraPlanetary` gears have ~68k triangles).
  - **Binary collision (`--fast`, `compute_clearance=False`):** `151 × 361` (**54,511 poses**) takes **~2.1 seconds** on 12 cores (~26,000 poses/sec).
  - **Exact clearance (`compute_clearance=True`):** much slower (~23–95 ms/pose) because FCL exact triangle-mesh `min_distance_other` traverses 109k-tri tubes / 68k-tri gears whenever AABBs are within the upper bound.
- **Note on `trimesh` optional deps:** `networkx` is **not** installed, so `mesh.convex_hull` raises `ModuleNotFoundError: networkx` during `fix_normals`. For 3D web visualization decimation, `outputs.py` uses pure-NumPy grid vertex clustering (`_cluster_decimate`, ~0.5s, reduces 2.86M tris → ~35k concave-preserving tris, `~1.45 MB` self-contained HTML).

---

## 5. Interactive HTML Explorer & Path Planner Internals (`outputs.py`)

- **Zero external dependencies** (works offline via `file://`).
- **2D Heatmap:** Cached onto an offscreen canvas (`heatmapOffscreen`) so hover/playhead redraws at 60 FPS even on `151 × 361` grids.
- **Minimal Straight-Line Path Planner (`findMinimalStraightPath`):**
  1. Direct 1-segment check via conservative corner-safe `lineOfSight`.
  2. Global 2-segment corner search (`findBestTwoSegmentPath`: L-corners + 24×24 free-space grid + local coordinate refinement) — finds 2-segment paths around obstacles like the Coral station intake in ~40 ms.
  3. Fallback for ≥3-segment mazes: binary-heap 8-connected A\* → exact DP minimum-segment simplification (`minimizeStraightSegments`) → `tryCollapseThreeToTwo`.
- **3D WebGL1 Visualizer (`createWebGLVisualizer`):**
  - Decodes quantized `uint16` base64 vertices + indices per group (`static`, `elevator`, `arm`), computes flat triangle normals for crisp CAD shading, and renders colliding parts in crimson red using `POLYGON_OFFSET_FILL`.
  - Syncs live with 2D map hover/click, `(x, θ)` sliders, and **▶ Play Path** animation.

---

## 6. Natural Next Extensions (If Requested)

- **Multi-stage / continuous / cascade elevators:** Extend `ElevatorArmKinematics` and `RobotModel` from a single `elevator` group to a list of `(stage_name, travel_ratio)` groups (e.g., `0.5x` stage 1 + `1.0x` carriage).
- **Fast near-boundary clearance / safety margin on dense grids:** Support an optional `clearance_cutoff` (e.g. `0.5 in`) or inflate/dilate the collision grid in C-space for fast margin-aware path planning on 50k+ pose grids without full-mesh `min_distance`.
- **Per-pose mesh decimation option for clearance:** Optionally decimate heavy meshes (>10k tris) for clearance queries, or support `fast-simplification` / `pyfqmr`.
- **Robot code export:** Add CLI/UI export of safe `θ(x)` lookup tables or piecewise-linear constraints directly to Java (WPILib) or C++.
- **Periodic / wrap-around `θ`:** For continuous-rotation arms (`-180°` wraps to `+180°`), allow path planner wrap-around across the left/right edges of the `θ` axis.
