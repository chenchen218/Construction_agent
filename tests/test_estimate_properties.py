"""Property-based tests for project cost estimates."""

from __future__ import annotations

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from engine import (
    EstimateFailure,
    MaterialRule,
    ProjectEstimateRequest,
    ProjectEstimateResult,
    Space,
    estimate_project,
)


def _rect(w: float, h: float, ox: float = 0.0, oy: float = 0.0) -> list[list[float]]:
    return [
        [ox, oy],
        [ox + w, oy],
        [ox + w, oy + h],
        [ox, oy + h],
    ]


positive = st.floats(
    min_value=0.5, max_value=40.0, allow_nan=False, allow_infinity=False
)
price = st.floats(
    min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False
)
waste = st.floats(
    min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False
)


@given(positive, positive, price, waste)
@settings(max_examples=80)
def test_cost_equals_extended_quantity_times_price(width, height, unit_price, waste_f):
    request = ProjectEstimateRequest(
        spaces=[
            Space(
                id="r",
                name="R",
                polygon=_rect(width, height),
                material_id="m",
            )
        ],
        materials=[
            MaterialRule(
                id="m",
                name="M",
                unit_price=unit_price,
                waste_fraction=waste_f,
            )
        ],
    )
    result = estimate_project(request)
    assert isinstance(result, ProjectEstimateResult)
    item = result.line_items[0]
    expected_raw = width * height
    expected_ext = expected_raw * (1.0 + waste_f)
    assert item.raw_quantity == pytest.approx(expected_raw, rel=1e-12, abs=1e-9)
    assert item.extended_quantity == pytest.approx(expected_ext, rel=1e-12, abs=1e-9)
    assert item.cost == pytest.approx(
        expected_ext * unit_price, rel=1e-12, abs=1e-9
    )
    assert result.total_cost == pytest.approx(item.cost, rel=1e-12, abs=1e-9)


@given(positive, positive, price, waste, waste)
@settings(max_examples=60)
def test_higher_waste_never_lowers_cost(width, height, unit_price, w_lo, w_hi):
    lo, hi = sorted((w_lo, w_hi))
    assume(hi > lo)

    def run(waste_f: float) -> float:
        result = estimate_project(
            ProjectEstimateRequest(
                spaces=[
                    Space(
                        id="r",
                        name="R",
                        polygon=_rect(width, height),
                        material_id="m",
                    )
                ],
                materials=[
                    MaterialRule(
                        id="m",
                        name="M",
                        unit_price=unit_price,
                        waste_fraction=waste_f,
                    )
                ],
            )
        )
        assert isinstance(result, ProjectEstimateResult)
        return result.total_cost

    assert run(hi) >= run(lo) - 1e-9


@given(positive, positive, price, st.integers(min_value=1, max_value=5))
@settings(max_examples=40)
def test_multi_room_total_is_sum_of_line_items(width, height, unit_price, n_rooms):
    spaces = []
    materials = []
    for i in range(n_rooms):
        spaces.append(
            Space(
                id=f"r{i}",
                name=f"R{i}",
                polygon=_rect(width, height, ox=i * (width + 1.0)),
                material_id=f"m{i}",
            )
        )
        materials.append(
            MaterialRule(id=f"m{i}", name=f"M{i}", unit_price=unit_price)
        )
    result = estimate_project(
        ProjectEstimateRequest(spaces=spaces, materials=materials)
    )
    assert isinstance(result, ProjectEstimateResult)
    assert len(result.line_items) == n_rooms
    assert result.total_cost == pytest.approx(
        sum(i.cost for i in result.line_items), rel=1e-12, abs=1e-9
    )
    assert result.total_area == pytest.approx(
        sum(i.plan_area for i in result.line_items), rel=1e-12, abs=1e-9
    )


@given(positive, positive)
@settings(max_examples=40)
def test_volume_is_area_times_thickness(width, height):
    thickness = 0.25
    result = estimate_project(
        ProjectEstimateRequest(
            spaces=[
                Space(
                    id="s",
                    name="S",
                    polygon=_rect(width, height),
                    material_id="c",
                )
            ],
            materials=[
                MaterialRule(
                    id="c",
                    name="Concrete",
                    unit_price=1.0,
                    price_unit="USD/cuft",
                    quantity_kind="volume",
                    thickness=thickness,
                )
            ],
        )
    )
    assert isinstance(result, ProjectEstimateResult)
    assert result.total_volume == pytest.approx(
        width * height * thickness, rel=1e-12, abs=1e-9
    )


def test_negative_waste_rejected():
    result = estimate_project(
        ProjectEstimateRequest(
            spaces=[
                Space(
                    id="r",
                    name="R",
                    polygon=_rect(10, 10),
                    material_id="m",
                )
            ],
            materials=[
                MaterialRule(id="m", name="M", unit_price=1.0, waste_fraction=-0.1)
            ],
        )
    )
    assert isinstance(result, EstimateFailure)
    assert any(i.code == "bad_waste" for i in result.issues)
