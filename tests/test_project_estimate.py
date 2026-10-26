"""Project estimate: multi-space breakdown, waste, volume, assemblies."""

from __future__ import annotations

import pytest

from engine import (
    Assembly,
    EstimateFailure,
    MaterialRule,
    ProjectEstimateRequest,
    ProjectEstimateResult,
    Space,
    estimate_project,
)


def _rect(w: float, h: float) -> list[list[float]]:
    return [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]


def test_two_rooms_flooring_breakdown():
    """Kitchen 10×12 and bath 5×8 at different prices → line items + total."""
    request = ProjectEstimateRequest(
        spaces=[
            Space(
                id="kitchen",
                name="Kitchen",
                polygon=_rect(10, 12),
                material_id="vinyl",
            ),
            Space(
                id="bath",
                name="Bath",
                polygon=_rect(5, 8),
                material_id="tile",
            ),
        ],
        materials=[
            MaterialRule(
                id="vinyl",
                name="Vinyl plank",
                unit_price=3.50,
                price_unit="USD/sqft",
                quantity_kind="area",
            ),
            MaterialRule(
                id="tile",
                name="Ceramic tile",
                unit_price=8.00,
                price_unit="USD/sqft",
                quantity_kind="area",
            ),
        ],
    )
    result = estimate_project(request)
    assert isinstance(result, ProjectEstimateResult)
    assert result.ok
    assert result.total_area == pytest.approx(120.0 + 40.0)
    assert result.total_cost == pytest.approx(120 * 3.50 + 40 * 8.00)
    assert len(result.line_items) == 2
    by_space = {i.space_id: i for i in result.line_items}
    assert by_space["kitchen"].cost == pytest.approx(420.0)
    assert by_space["bath"].cost == pytest.approx(320.0)
    assert by_space["kitchen"].quantity_unit == "sq ft"


def test_waste_fraction_expands_billable_quantity():
    """10% waste on 100 sq ft → 110 sq ft billable."""
    request = ProjectEstimateRequest(
        spaces=[
            Space(
                id="room",
                name="Room",
                polygon=_rect(10, 10),
                material_id="carpet",
            )
        ],
        materials=[
            MaterialRule(
                id="carpet",
                name="Carpet",
                unit_price=2.0,
                waste_fraction=0.10,
            )
        ],
    )
    result = estimate_project(request)
    assert isinstance(result, ProjectEstimateResult)
    item = result.line_items[0]
    assert item.raw_quantity == pytest.approx(100.0)
    assert item.extended_quantity == pytest.approx(110.0)
    assert item.cost == pytest.approx(220.0)


def test_slab_volume_from_area_times_thickness():
    """10×12 ft plan × 0.5 ft thick → 60 cu ft at $4/cuft = $240."""
    request = ProjectEstimateRequest(
        spaces=[
            Space(
                id="slab",
                name="Garage slab",
                polygon=_rect(10, 12),
                material_id="concrete",
            )
        ],
        materials=[
            MaterialRule(
                id="concrete",
                name="Concrete",
                unit_price=4.0,
                price_unit="USD/cuft",
                quantity_kind="volume",
                thickness=0.5,
                thickness_unit="ft",
            )
        ],
    )
    result = estimate_project(request)
    assert isinstance(result, ProjectEstimateResult)
    item = result.line_items[0]
    assert item.plan_area == pytest.approx(120.0)
    assert item.raw_quantity == pytest.approx(60.0)
    assert item.quantity_unit == "cu ft"
    assert item.cost == pytest.approx(240.0)
    assert result.total_volume == pytest.approx(60.0)


def test_assembly_rollup():
    request = ProjectEstimateRequest(
        spaces=[
            Space(
                id="a",
                name="A",
                polygon=_rect(10, 10),
                material_id="vinyl",
                assembly_id="l1",
            ),
            Space(
                id="b",
                name="B",
                polygon=_rect(10, 5),
                material_id="vinyl",
                assembly_id="l1",
            ),
        ],
        materials=[
            MaterialRule(id="vinyl", name="Vinyl", unit_price=3.0),
        ],
        assemblies=[Assembly(id="l1", name="Level 1 floors")],
    )
    result = estimate_project(request)
    assert isinstance(result, ProjectEstimateResult)
    assert len(result.assemblies) == 1
    asm = result.assemblies[0]
    assert asm.assembly_name == "Level 1 floors"
    assert asm.line_item_count == 2
    assert asm.total_area == pytest.approx(150.0)
    assert asm.total_cost == pytest.approx(450.0)


def test_volume_requires_thickness():
    result = estimate_project(
        ProjectEstimateRequest(
            spaces=[
                Space(
                    id="s",
                    name="S",
                    polygon=_rect(10, 10),
                    material_id="concrete",
                )
            ],
            materials=[
                MaterialRule(
                    id="concrete",
                    name="Concrete",
                    unit_price=4.0,
                    price_unit="USD/cuft",
                    quantity_kind="volume",
                    thickness=None,
                )
            ],
        )
    )
    assert isinstance(result, EstimateFailure)
    assert any(i.code == "missing_thickness" for i in result.issues)


def test_unknown_material():
    result = estimate_project(
        ProjectEstimateRequest(
            spaces=[
                Space(
                    id="s",
                    name="S",
                    polygon=_rect(10, 10),
                    material_id="missing",
                )
            ],
            materials=[MaterialRule(id="vinyl", name="Vinyl", unit_price=1.0)],
        )
    )
    assert isinstance(result, EstimateFailure)
    assert any(i.code == "unknown_material" for i in result.issues)


def test_price_quantity_mismatch():
    result = estimate_project(
        ProjectEstimateRequest(
            spaces=[
                Space(
                    id="s",
                    name="S",
                    polygon=_rect(10, 10),
                    material_id="bad",
                )
            ],
            materials=[
                MaterialRule(
                    id="bad",
                    name="Bad",
                    unit_price=1.0,
                    price_unit="USD/cuft",
                    quantity_kind="area",
                )
            ],
        )
    )
    assert isinstance(result, EstimateFailure)
    assert any(i.code == "price_quantity_mismatch" for i in result.issues)
