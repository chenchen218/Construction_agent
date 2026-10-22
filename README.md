# Construction Estimating Visualization Workbench (slice)

Thin vertical slice of the workbench + parallel geometry/cost engine:

**room polygon → floor area + flooring cost → display**

No OpenGL LOD, C++ kernels, Postgres, or CAD import in this slice.

## Layout

```
construction-estimating-workbench/
  engine/          # cost/geometry engine (importable as `engine`)
  workbench/       # thin PySide6 UI (imports engine API only)
  tests/           # pytest for the engine
  pyproject.toml
  requirements.txt
  README.md
```

Package namespaces stay separate so the engine can later move to its own
distribution (C++/multiprocessing) without UI changes.

## Install

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run tests (engine)

```bash
pytest
```

Happy path covered: 10×12 ft rectangle at $3.50/sq ft → 120 sq ft, $420.
Also covers invalid polygons, bad units, and bad prices.

## Launch the workbench GUI

Requires a display (`DISPLAY` set; Wayland/X11 or a virtual framebuffer).

```bash
python -m workbench
```

Or, after editable install:

```bash
workbench
```

### How to use

1. The canvas starts with a default **10×12 ft** room (grid = 1 ft).
2. Optionally click two opposite corners to redefine the rectangle.
3. Set **Unit price (USD/sqft)**.
4. Click **Estimate flooring** — area and cost appear below (engine called in-process).

## Units

- Length: `ft` / `feet`
- Price: `USD/sqft` (USD per square foot)
- Area out: `sq ft`
- Currency out: `USD`

## Engine API (for integrators)

```python
from engine import EstimateRequest, estimate_flooring

result = estimate_flooring(
    EstimateRequest(
        polygon=[[0, 0], [10, 0], [10, 12], [0, 12]],
        unit_price=3.50,
        length_unit="ft",
        price_unit="USD/sqft",
    )
)
if result.ok:
    print(result.area, result.cost)
else:
    for issue in result.issues:
        print(issue.code, issue.message)
```

## Display / demo notes

If this environment has no graphical display, the GUI still installs and runs
wherever `DISPLAY` (or equivalent) is available; use `pytest` to verify the
engine without a display. When a display is available, a demo screenshot may be
saved under the Project store `media/room-flooring-demo.png` (Context backup).
# Construction_agent
