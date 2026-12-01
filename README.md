# Construction Estimating Visualization Workbench

Cross-platform desktop workbench + parallel geometry/cost engine:

**plan / rooms → quantities + cost breakdown → versioned estimates**

Workbench (`workbench/`) stays UI-only. Engine (`engine/`) owns geometry, materials, validation, C++ kernels, and parallel paths.

## Layout

```
construction-estimating-workbench/
  engine/          # geometry + cost API (NumPy, C++ kernels, parallel sections)
  workbench/       # PySide6 UI (layers, undo, import, OpenGL, versions)
  benchmarks/      # end-to-end throughput benchmark
  tests/           # pytest + Hypothesis + fixtures
  scripts/         # build_native.py, profile_engine.py, suggest_tests.py
  .github/         # CI: test matrix, Postgres, benchmark + profile, AI tests
  Dockerfile       # engine image: build native lib + pytest
  docker-compose.yml  # local PostgreSQL for estimate versions
  pyproject.toml
  README.md
```

## Engine internals

- **C++ kernels** (`engine/native/shoelace.cpp`, loaded via ctypes): shoelace
  area, perimeter, and a fused per-space kernel that writes plan area,
  perimeter, raw/extended quantity, and cost in one pass.
- **Parallel estimate sections** (`engine/parallel.py`): spaces are grouped
  by assembly; inputs are packed once into a `multiprocessing.shared_memory`
  block (flat xy + offsets/counts + per-space material params). A reused
  `ProcessPoolExecutor` runs one task per section chunk and writes rows
  into a shared output array, so only `(start, stop)` ranges are pickled.
- `estimate_project(request, parallel=True, kernel="auto"|"native"|"numpy"|"python")`.

## Database (estimate versions)

SQLite by default (`data/estimates.sqlite`). Set a Postgres URL to switch:

```bash
docker compose up -d postgres
export ESTIMATES_DATABASE_URL=postgresql://estimates:estimates@localhost:5432/estimates
python -m workbench        # "Saved versions (PostgreSQL)"
```

Version lists and loaded versions go through an LRU + TTL query cache that is
cleared on save/delete. Postgres store tests run when
`ESTIMATES_TEST_DATABASE_URL` is set (CI does this on Linux).

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/build_native.py    # C++ shoelace shared library
```

## Test

```bash
pytest
```

## Launch

Requires a display (macOS / X11 / Wayland).

```bash
python -m workbench
# or: workbench
```

---

## Demo

A ~2-minute walkthrough of the main features.

### 0. Start

```bash
source .venv/bin/activate
python scripts/build_native.py   # if not already built
python -m workbench
```

Demo loads **Kitchen** (10×12 ft @ $3.50) and **Bath** (5×8 ft @ $8.00), both with 10% waste.

### 1. Multi-room estimate + breakdown

1. Click **Estimate all rooms**.
2. Confirm totals ≈ **160 sq ft** and **$814**.
3. Check the cost breakdown (per-room raw qty, waste, extended cost).

### 2. Undo / layers / zoom

1. Select **Bath**, change unit price, tab out (or finish edit) so it commits.
2. **Undo** (⌘Z / Ctrl+Z) — price restores.
3. Wheel to **zoom**, **Alt+drag** or middle-drag to **pan**; **Reset view** in the toolbar.
4. Toggle **Spaces** / **Plans** / **Detail** layers in the side panel.

### 3. Save a versioned estimate

1. After a good estimate, click **Save version** → label `v1`.
2. Change Kitchen price (e.g. $4.00) → **Estimate all rooms** → **Save version** as `v2`.
3. Select both versions (or select none) → **Diff**.
4. Breakdown shows Δ cost / Δ area and per-room added/changed/removed lines.
5. Versions live in `data/estimates.sqlite`.

### 4. Import a plan underlay (optional)

1. Toolbar → **Import plan…** (PNG/JPEG/… or PDF).
2. Set sheet width in feet when prompted.
3. Watch progress; try **Cancel import** on a larger file.
4. Plan draws under the grid; toggle the **Plans** layer to hide it.
5. **Clear plan** removes the underlay.

### 5. 100k primitives (spatial index + OpenGL)

1. Toolbar → **Load 100k primitives**.
2. Pan/zoom — HUD shows `primitives`, `drawn`, frame ms, cache hit/miss.
3. Toggle **Detail (100k)** to hide the soup without deleting it.
4. **Clear primitives** when done.

### 6. Engine / throughput (no GUI)

```bash
pytest
python benchmarks/bench_throughput.py --spaces 5000 --vertices 128 \
  --json-out benchmarks/last_result.json
python scripts/profile_engine.py          # cProfile reports in reports/profile
```

Measured on an Apple M-series laptop (10 cores), 8 assembly sections:

| Workload | Area kernel: Python → C++ | `estimate_project`: pure-Python serial → C++ | Pure-Python: serial → process pool |
|---|---|---|---|
| 5,000 spaces × 128 vertices | 510× | 5.3× | 2.8× |
| 20,000 spaces × 256 vertices | 440× | 5.6× | 2.9× |

With the C++ kernels built, the pool adds no end-to-end gain at these sizes:
profiling shows most remaining time is parsing input polygons in the parent
process, not geometry. Numbers vary by machine; CI publishes its own run.

## CI

`.github/workflows/ci.yml`:

- **test**: pytest on Ubuntu / macOS / Windows; Ubuntu also runs the
  PostgreSQL store tests against a `postgres:16` service.
- **benchmark-profile**: throughput benchmark + cProfile reports, uploaded
  as artifacts and summarized on the run page.
- **ai-test-suggestions** (PRs, when the `AI_API_KEY` secret is set):
  `scripts/suggest_tests.py` drafts tests for the diff, runs them, and posts
  a report. Suggestions are never committed; they are reviewed by hand.

### 7. Engine API (quick check)

```python
from engine import (
    Assembly,
    MaterialRule,
    ProjectEstimateRequest,
    Space,
    estimate_project,
)

result = estimate_project(
    ProjectEstimateRequest(
        spaces=[
            Space(
                id="kitchen",
                name="Kitchen",
                polygon=[[0, 0], [10, 0], [10, 12], [0, 12]],
                material_id="vinyl",
                assembly_id="L1",
            ),
            Space(
                id="bath",
                name="Bath",
                polygon=[[12, 0], [17, 0], [17, 8], [12, 8]],
                material_id="tile",
                assembly_id="L1",
            ),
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

---

## Units

| Role | Values |
|------|--------|
| Length | `ft` / `feet` |
| Area price | `USD/sqft` |
| Volume price | `USD/cuft` |
| Area out | `sq ft` |
| Volume out | `cu ft` |
| Currency | `USD` |

## Docker (engine)

```bash
docker build -t estimating-engine .
docker run --rm estimating-engine
```
