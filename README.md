# Construction Estimating Visualization Workbench

Cross-platform desktop workbench + parallel geometry/cost engine:

**plan / rooms → quantities + cost breakdown → versioned estimates**

Workbench (`workbench/`) stays UI-only. Engine (`engine/`) owns geometry, materials, validation, C++ kernels, and parallel paths.

## Layout

```
construction-estimating-workbench/
  engine/          # geometry + cost API (NumPy, C++ shoelace, parallel)
  workbench/       # PySide6 UI (layers, undo, import, OpenGL, versions)
  benchmarks/      # throughput bench (python serial → C++ batch)
  tests/           # pytest + Hypothesis + fixtures
  scripts/         # build_native.py (compile C++ kernel)
  Dockerfile       # engine image: build native lib + pytest
  pyproject.toml
  README.md
```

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

A ~2-minute walkthrough that hits the main resume claims.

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
python benchmarks/bench_throughput.py --json-out benchmarks/last_result.json
```

Kernel speedup is **python_serial → c_batch** (measured on your machine; see JSON).  
Do not invent a fixed “6.2×” — cite the number from `last_result.json`.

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
