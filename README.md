# Construction Estimating Visualization Workbench

A desktop estimating workbench plus a parallel geometry and cost engine:

**floor plan → room polygons → validated quantities + cost breakdown → versioned estimates**

The repo holds two packages. `workbench/` is the PySide6 desktop UI and stays
UI-only. `engine/` is a standalone Python package that owns geometry, material
rules, validation, the C++ kernels, and the parallel paths. The UI calls the
engine through `estimate_project`.

## Features

**Workbench** (`workbench/`)

- Import a plan underlay (PNG/JPEG/PDF) on a background thread with progress
  and cancel; scale it by sheet width, Shift-drag to position it.
- Draw and edit room polygons on a zoomable, pannable 2D canvas.
- Selectable layers (Spaces / Plans / Detail), list ↔ canvas selection sync,
  undo/redo via `QUndoStack`.
- Per-room and per-assembly cost breakdown.
- Save estimate versions and diff any two (added / changed / removed rooms).
  Stored in SQLite by default or PostgreSQL, with a cached read path.
- OpenGL rendering that stays interactive with 100,000+ line primitives
  (grid spatial index, level-of-detail culling, NumPy vectorization, batched
  GPU draws, cached viewport queries).

**Engine** (`engine/`)

- Spaces + material rules → areas, perimeters, volumes, waste, line items,
  assembly rollups, with explicit units and validation errors.
- C++ kernels (ctypes): shoelace area, perimeter, and a fused per-space
  quantity/cost kernel.
- Parallel estimate sections: process pool over shared-memory arrays.
- Property-based (Hypothesis), regression (JSON fixtures), and precision tests.

## Layout

```
construction-estimating-workbench/
  engine/             # geometry + cost API (NumPy, C++ kernels, parallel sections)
    native/           # shoelace.cpp → libshoelace.{dylib,so,dll}
  workbench/          # PySide6 UI (canvas, layers, undo, import, OpenGL, versions)
  benchmarks/         # end-to-end throughput benchmark
  tests/              # pytest + Hypothesis + fixtures
  samples/            # floor plan images for the import demo
  scripts/            # build_native.py, profile_engine.py, suggest_tests.py
  .github/workflows/  # CI: test matrix, Postgres, benchmark + profile, AI tests
  Dockerfile          # engine image: build native lib + run pytest
  docker-compose.yml  # local PostgreSQL for estimate versions
```

## Quick start

Requires Python 3.11+ and a C++ compiler (clang++ / g++).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/build_native.py    # compile the C++ kernels (rerun after editing .cpp)
python -m workbench               # or: workbench
```

The workbench needs a display (macOS / X11 / Wayland). Without the native
library the engine falls back to NumPy automatically.

### PostgreSQL (optional)

Estimate versions go to `data/estimates.sqlite` unless
`ESTIMATES_DATABASE_URL` is set.

```bash
# Local Postgres (e.g. Homebrew)
createdb estimates
export ESTIMATES_DATABASE_URL=postgresql://localhost/estimates

# or Docker
docker compose up -d postgres
export ESTIMATES_DATABASE_URL=postgresql://estimates:estimates@localhost:5432/estimates

python -m workbench    # versions panel shows "Saved versions (PostgreSQL)"
```

`unset ESTIMATES_DATABASE_URL` switches back to SQLite.

---

## Demo

A ~2-minute walkthrough. The app opens with **Kitchen** (10×12 ft @ $3.50/sq ft)
and **Bath** (5×8 ft @ $8.00/sq ft), both with 10% waste.

### 1. Estimate

1. Click **Estimate all rooms**.
2. Totals: **160 sq ft**, **$814**.
3. The breakdown lists raw quantity, waste, extended quantity, and cost per room.

### 2. Edit, undo, navigate

1. Select **Bath**, change its unit price, and press Tab to commit.
2. **Undo** (⌘Z / Ctrl+Z) restores the price.
3. Mouse wheel zooms; **Alt+drag** or middle-drag pans; **Reset view** resets.
4. Toggle **Spaces** / **Plans** / **Detail** in the Layers panel.

### 3. Versions and diff

1. **Save version** → `v1`.
2. Change Kitchen to $4.00 → **Estimate all rooms** → **Save version** → `v2`.
3. Select both versions → **Diff**: Δ total cost, Δ area, and per-room changes.

### 4. Import a floor plan

1. **Import plan…** → `samples/demo-simple-floor-plan.png`, sheet width **40 ft**.
2. Progress shows in the status line; **Cancel import** stops a large file.
3. The view fits to the plan. **Shift+drag** moves the plan under the rooms;
   **Fit plan** re-frames it.
4. Toggle the **Plans** layer to hide it; **Clear plan** removes it.

### 5. 100,000 primitives

This is a rendering stress test. Real drawings carry tens of thousands of line
segments (walls, dimensions, hatching), so the canvas must only draw what is
on screen.

1. **Load 100k primitives** adds 100,000 random line segments.
2. Zoom and pan. The HUD shows total `primitives`, how many were `drawn` this
   frame, frame time in ms, and viewport-cache hits/misses.
3. Toggle **Detail (100k)** to hide them; **Clear primitives** removes them.

---

## Engine

### API

```python
from engine import Assembly, MaterialRule, ProjectEstimateRequest, Space, estimate_project

result = estimate_project(
    ProjectEstimateRequest(
        spaces=[
            Space(id="kitchen", name="Kitchen",
                  polygon=[[0, 0], [10, 0], [10, 12], [0, 12]],
                  material_id="vinyl", assembly_id="L1"),
            Space(id="bath", name="Bath",
                  polygon=[[12, 0], [17, 0], [17, 8], [12, 8]],
                  material_id="tile", assembly_id="L1"),
        ],
        materials=[
            MaterialRule(id="vinyl", name="Vinyl", unit_price=3.5, waste_fraction=0.1),
            MaterialRule(id="tile", name="Tile", unit_price=8.0, waste_fraction=0.1),
        ],
        assemblies=[Assembly(id="L1", name="Level 1")],
    )
)
print(result.total_area, result.total_cost)  # 160.0  814.0
```

Invalid input returns an `EstimateFailure` with coded `ValidationIssue`s
(e.g. `unknown_material`, `missing_thickness`, `degenerate_polygon`) instead
of raising.

Options: `estimate_project(request, parallel=False, workers=None, kernel="auto", min_spaces_for_pool=1000)`.
`kernel` is `"auto"` (C++ when built), `"native"`, `"numpy"`, or `"python"`.

### Internals

- **Packing** (`engine/packing.py`): all polygons go into one flat `xy`
  array plus per-polygon `offsets` and `counts`.
- **C++ kernels** (`engine/native/shoelace.cpp`, `engine/native_lib.py`):
  `extern "C"` functions loaded with ctypes — area (single and batch),
  perimeter batch, and `estimate_section_batch`, which writes plan area,
  perimeter, raw quantity, extended quantity, and cost per space in one pass.
- **Parallel sections** (`engine/parallel.py`): spaces are grouped by
  assembly, and large sections are split into worker-sized chunks. Inputs
  (geometry + per-space material parameters) are copied once into a
  `multiprocessing.shared_memory` block. A reused `ProcessPoolExecutor` runs
  one task per chunk, and workers write rows into a shared output array, so
  only `(start, stop)` ranges cross the process boundary. The pool is used
  when `parallel=True` and there are at least `min_spaces_for_pool` spaces.

### Units

| Role | Values |
|------|--------|
| Length | `ft` / `feet` |
| Area price | `USD/sqft` |
| Volume price | `USD/cuft` (requires `thickness`) |
| Area out | `sq ft` |
| Volume out | `cu ft` |
| Currency | `USD` |

---

## Tests, benchmark, profiling

```bash
pytest                                        # Postgres store tests skip
ESTIMATES_TEST_DATABASE_URL=postgresql://localhost/estimates_test pytest
```

Use a disposable database for `ESTIMATES_TEST_DATABASE_URL` — the tests drop
and recreate the version tables.

```bash
python benchmarks/bench_throughput.py --spaces 5000 --vertices 128 \
  --json-out benchmarks/last_result.json
python scripts/profile_engine.py              # cProfile reports in reports/profile/
```

Measured on an Apple M-series laptop (10 cores), 8 assembly sections:

| Workload | Area kernel: Python → C++ | `estimate_project`: pure-Python serial → C++ | Pure-Python: serial → process pool |
|---|---|---|---|
| 5,000 spaces × 128 vertices | 510× | 5.3× | 2.8× |
| 20,000 spaces × 256 vertices | 440× | 5.6× | 2.9× |

With the C++ kernels built, the process pool adds no end-to-end gain at these
sizes: profiling shows most remaining time is converting input polygons to
arrays in the parent process, not geometry. Numbers vary by machine; CI
publishes its own run.

## CI

`.github/workflows/ci.yml`:

- **test** — pytest on Ubuntu, macOS, and Windows. Ubuntu also runs the
  PostgreSQL store tests against a `postgres:16` service container.
- **benchmark-profile** — throughput benchmark and cProfile reports,
  uploaded as artifacts and summarized on the run page.
- **ai-test-suggestions** — on pull requests, when the `AI_API_KEY` secret
  is set, `scripts/suggest_tests.py` drafts tests for the diff, runs them,
  and posts a report. Suggestions are never committed; useful ones are
  reviewed and added to `tests/` by hand.

## Docker (engine only)

```bash
docker build -t estimating-engine .
docker run --rm estimating-engine    # builds the C++ kernels and runs pytest
```
