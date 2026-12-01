"""C++ kernels, packed batch areas, parallel path, SQLite catalog."""

from __future__ import annotations

import numpy as np
import pytest

from engine import (
    Assembly,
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
    polygon_perimeter_numpy,
    polygon_perimeter_python,
    polygon_perimeters_batch,
)
from engine.packing import pack_polygons
from engine.parallel import (
    SharedArrays,
    attach_shared,
    compute_areas_parallel,
    compute_section_rows,
    section_chunks,
)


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


def test_perimeters_batch_match_python():
    polys = [_rect(10, 12), _rect(5, 8, ox=20), np.asarray([[0, 0], [3, 0], [0, 4]])]
    packed = pack_polygons(polys)
    batch = polygon_perimeters_batch(packed.flat_xy, packed.offsets, packed.counts)
    assert batch == pytest.approx([44.0, 26.0, 12.0])
    assert [polygon_perimeter_python(np.asarray(p, float)) for p in polys] == (
        pytest.approx(batch)
    )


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


def test_section_chunks_never_span_sections():
    section_ids = np.asarray([2, 0, 1, 0, 2, 2, 1, 0, 2], dtype=np.int64)
    order, chunks = section_chunks(section_ids, n_workers=4)
    covered = np.concatenate([order[a:b] for a, b in chunks])
    assert sorted(covered.tolist()) == list(range(len(section_ids)))
    for a, b in chunks:
        assert len(set(section_ids[order[a:b]].tolist())) == 1


def _section_inputs(n: int):
    polys = [_rect(4 + i % 5, 3 + i % 7, ox=float(i)) for i in range(n)]
    kind = np.asarray([i % 2 for i in range(n)], dtype=np.int8)
    return (
        pack_polygons(polys),
        polys,
        np.asarray([i % 3 for i in range(n)], dtype=np.int64),
        kind,
        np.where(kind == 1, 0.5, 0.0),
        np.full(n, 0.1),
        np.asarray([1.0 + i % 4 for i in range(n)], dtype=np.float64),
    )


@pytest.mark.parametrize("kernel", ["python", "numpy", "auto"])
def test_section_kernels_agree(kernel):
    packed, polys, sections, kind, thick, waste, price = _section_inputs(30)
    rows = compute_section_rows(
        packed,
        section_ids=sections,
        kind=kind,
        thickness=thick,
        waste=waste,
        unit_price=price,
        kernel=kernel,
    )
    for i, poly in enumerate(polys):
        area = polygon_area_numpy(poly)
        raw = area * thick[i] if kind[i] == 1 else area
        assert rows[i, 0] == pytest.approx(area)
        assert rows[i, 1] == pytest.approx(polygon_perimeter_numpy(poly))
        assert rows[i, 2] == pytest.approx(raw)
        assert rows[i, 3] == pytest.approx(raw * 1.1)
        assert rows[i, 4] == pytest.approx(raw * 1.1 * price[i])


def test_section_rows_parallel_pool_matches_serial():
    packed, _polys, sections, kind, thick, waste, price = _section_inputs(200)
    kwargs = dict(
        section_ids=sections, kind=kind, thickness=thick, waste=waste, unit_price=price
    )
    serial = compute_section_rows(packed, **kwargs)
    pooled = compute_section_rows(
        packed, **kwargs, parallel=True, workers=3, min_spaces_for_pool=0
    )
    np.testing.assert_allclose(pooled, serial, rtol=1e-12)


def test_estimate_project_parallel_sections_by_assembly():
    spaces = [
        Space(
            id=f"r{i}",
            name=f"R{i}",
            polygon=_rect(10, 12, ox=float(i * 11)).tolist(),
            material_id="slab" if i % 4 == 0 else "vinyl",
            assembly_id=f"L{i % 3}",
        )
        for i in range(60)
    ]
    request = ProjectEstimateRequest(
        spaces=spaces,
        materials=[
            MaterialRule(id="vinyl", name="Vinyl", unit_price=3.5, waste_fraction=0.1),
            MaterialRule(
                id="slab",
                name="Slab",
                unit_price=6.0,
                price_unit="USD/cuft",
                quantity_kind="volume",
                thickness=0.5,
            ),
        ],
        assemblies=[Assembly(id=f"L{k}", name=f"Level {k}") for k in range(3)],
    )
    serial = estimate_project(request)
    pooled = estimate_project(
        request, parallel=True, workers=3, min_spaces_for_pool=0
    )
    assert isinstance(serial, ProjectEstimateResult)
    assert isinstance(pooled, ProjectEstimateResult)
    assert pooled.line_items == serial.line_items
    assert pooled.assemblies == serial.assemblies
    assert serial.line_items[1].plan_perimeter == pytest.approx(44.0)


def test_shared_arrays_roundtrip_and_release():
    arrays = {
        "a": np.arange(5, dtype=np.float64),
        "b": np.asarray([1, 2, 3], dtype=np.int8),
    }
    shared = SharedArrays(arrays)
    shm, views = attach_shared(shared.layout)
    try:
        assert views["a"].tolist() == arrays["a"].tolist()
        assert views["b"].tolist() == [1, 2, 3]
    finally:
        del views
        shm.close()
    shared.release()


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
