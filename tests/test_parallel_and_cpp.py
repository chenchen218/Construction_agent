"""C++ kernels, packed batch areas, parallel path, SQLite catalog."""

from __future__ import annotations

import numpy as np
import pytest

from engine import (
    MaterialRule,
    ProjectEstimateRequest,
    ProjectEstimateResult,
    Space,
    estimate_project,
)
from engine.catalog import MaterialCatalog
from engine.geometry import (
    has_cpp_kernels,
    polygon_area,
    polygon_area_numpy,
    polygon_area_python,
    polygon_areas_batch,
)
from engine.packing import pack_polygons
from engine.parallel import compute_areas_parallel, split_estimate_sections


def _rect(w: float, h: float, ox: float = 0.0, oy: float = 0.0) -> np.ndarray:
    return np.asarray(
        [[ox, oy], [ox + w, oy], [ox + w, oy + h], [ox, oy + h]], dtype=np.float64
    )


def test_python_numpy_cpp_areas_agree():
    coords = _rect(10, 12)
    py = polygon_area_python(coords)
    np_area = polygon_area_numpy(coords)
    hot = polygon_area(coords)
    assert py == pytest.approx(120.0)
    assert np_area == pytest.approx(120.0)
    assert hot == pytest.approx(120.0)


def test_batch_areas_match_serial():
    polys = [_rect(10, 12), _rect(5, 8, ox=20), _rect(3, 4, ox=40)]
    packed = pack_polygons(polys)
    batch = polygon_areas_batch(packed.flat_xy, packed.offsets, packed.counts)
    serial = np.asarray([polygon_area_numpy(p) for p in polys])
    assert batch == pytest.approx(serial)


def test_parallel_areas_match_serial():
    polys = [_rect(10 + i, 8 + (i % 3), ox=float(i * 12)) for i in range(80)]
    parallel = compute_areas_parallel(polys, workers=2)
    serial = np.asarray([polygon_area_numpy(p) for p in polys])
    assert parallel == pytest.approx(serial)


def test_estimate_project_parallel_matches_serial():
    spaces = [
        Space(
            id=f"r{i}",
            name=f"R{i}",
            polygon=_rect(10, 12, ox=float(i * 11)).tolist(),
            material_id="vinyl",
        )
        for i in range(40)
    ]
    request = ProjectEstimateRequest(
        spaces=spaces,
        materials=[MaterialRule(id="vinyl", name="Vinyl", unit_price=3.5)],
    )
    serial = estimate_project(request, parallel=False)
    parallel = estimate_project(request, parallel=True, workers=2)
    assert isinstance(serial, ProjectEstimateResult)
    assert isinstance(parallel, ProjectEstimateResult)
    assert parallel.total_area == pytest.approx(serial.total_area)
    assert parallel.total_cost == pytest.approx(serial.total_cost)
    assert len(parallel.line_items) == len(serial.line_items)


def test_split_estimate_sections():
    def compute(idxs: list[int]) -> np.ndarray:
        return np.asarray([float(i * i) for i in idxs], dtype=np.float64)

    out = split_estimate_sections(
        {"area": [1, 2, 3], "volume": [4, 5]},
        compute,
        workers=2,
    )
    assert out["area"].tolist() == [1.0, 4.0, 9.0]
    assert out["volume"].tolist() == [16.0, 25.0]


def test_material_catalog_roundtrip(tmp_path):
    db = tmp_path / "materials.sqlite"
    catalog = MaterialCatalog(db)
    rule = MaterialRule(
        id="tile",
        name="Tile",
        unit_price=8.0,
        waste_fraction=0.1,
    )
    catalog.upsert(rule)
    loaded = catalog.get("tile")
    assert loaded is not None
    assert loaded.unit_price == pytest.approx(8.0)
    assert loaded.waste_fraction == pytest.approx(0.1)
    assert catalog.list_all()[0].id == "tile"


@pytest.mark.skipif(not has_cpp_kernels(), reason="C++ extension not built")
def test_cpp_extension_loaded():
    assert has_cpp_kernels()
