# Interference Checker — Onshape Elevator + Arm `(x, θ)` Collision Map Generator

Automatically generates a 2D configuration-space collision & clearance map over `(x, θ)` for a single-stage linear elevator with a pivoting arm modeled in **Onshape CAD** (or exported local STL/OBJ/GLB files).

## How It Works

Instead of calling Onshape's API thousands of times per grid point, this tool:
1. **Pulls your Onshape Assembly once** via the Onshape REST API:
   - Reads the assembly hierarchy, occurrence world transforms, and mate features (`Slider` for the elevator, `Revolute` for the arm) + current mate values.
   - Automatically partitions parts into `static`, `elevator`, and `arm` rigid groups from the assembly mate graph (with optional pattern overrides).
   - Downloads deduplicated part STLs once and caches them locally in `.onshape_cache/`.
2. **Sweeps `(x, θ)` locally using FCL (`python-fcl` + `trimesh`)**:
   - Evaluates exact 3D triangle-mesh interference AND optional minimum Euclidean clearance distance.
   - Exploits rigid-body translational invariance (`arm vs elevator` depends only on `θ`; `elevator vs static` depends only on `x`), exact AABB branch-and-bound pruning, and multi-core row parallelism (~54,000+ poses in ~2 seconds with `--fast`).
3. **Generates rich outputs**:
   - **`*.png`** — High-resolution 2D collision & clearance heatmap.
   - **`*.html`** — Self-contained offline explorer with:
     - Interactive 2D `(x, θ)` map (hover/click pose inspection, live safety-margin slider, per-part-pair collision filter).
     - **Minimal straight-line path planner** (simplifies collision-free trajectories to the fewest straight-line segments with numbered waypoints and JSON export).
     - **Embedded 3D WebGL robot visualizer** (orbit/pan/zoom, live red highlighting of colliding parts, `(x, θ)` sliders, and **▶ Play Path** animation).
   - **`*.csv`** & **`*.json`** — Full grid data, colliding part pairs, and per-height safe `θ` intervals for robot motion planning.
   - **`*.glb`** (via `preview-pose`) — Color-coded 3D scene of any `(x, θ)` pose with colliding parts highlighted in red.

---

## Installation

```bash
uv sync --extra dev
```

---

## Quick Start (Offline Demo)

Try it immediately with the built-in 3D synthetic robot model (no Onshape account required):

```bash
uv run interference-checker demo
```

Outputs are written to `output/demo/` (`demo_collision_map.png`, `demo_collision_map.html`, `demo_collision_map.csv`, `demo_collision_map.json`, and `sample_colliding_pose.glb`).

---

## Using with Your Onshape Assembly

### 1. Set Onshape API Keys

Create API keys in Onshape (`My Account → Developer → API Keys`) and export them (or save in a `.env` file in the project root):

```bash
export ONSHAPE_ACCESS_KEY="your_access_key"
export ONSHAPE_SECRET_KEY="your_secret_key"
```

### 2. Inspect Your Assembly

Verify that your elevator `Slider` mate, arm `Revolute` mate, kinematics axes, and `static`/`elevator`/`arm` part grouping look right before downloading meshes:

```bash
uv run interference-checker inspect-onshape \
  --url "https://cad.onshape.com/documents/<DID>/w/<WID>/e/<EID>" \
  --elevator-mate "Elevator Slider" \
  --arm-mate "Arm Pivot"
```

### 3. Generate a Config and Run the Sweep

```bash
uv run interference-checker init-config config.yaml --source onshape
# Edit config.yaml with your URL, mate names, and (x, theta) sweep range
uv run interference-checker run config.yaml
```

### 4. Inspect a Specific `(x, θ)` Pose in 3D

```bash
uv run interference-checker preview-pose config.yaml --x 10 --theta -30 --out output/pose.glb
```

---

## Local STL / OBJ / GLB Fallback Mode (No API Keys Needed)

If you prefer exporting meshes manually from Onshape (export Static, Elevator, and Arm in the same assembly coordinate frame):

```bash
uv run interference-checker init-config config.local.yaml --source local
# Edit paths and elevator_axis / arm_pivot / arm_axis in config.local.yaml
uv run interference-checker run config.local.yaml
```

---

## Tips for Real CAD Assemblies

- **Joint/bearing press-fits:** Pivot shafts, bearings, and fasteners often touch or slightly interfere at *all* angles. Exclude them via `collision.ignore_parts` / `collision.ignore_pairs`, or pass `--ignore-always-colliding` to automatically ignore any part pair colliding in 100% of swept poses.
- **Axis sign convention:** If positive `x` moves your elevator down or positive `θ` rotates the wrong way, set `kinematics.invert_x: true` or `kinematics.invert_theta: true` and verify with `preview-pose`.
- **Faster coarse sweeps:** Pass `--fast` to skip exact clearance distance calculations and run binary collision checks only.
