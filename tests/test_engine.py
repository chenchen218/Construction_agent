"""Engine unit tests: happy path, invalid polygon, bad units/price."""

from __future__ import annotations

import pytest

from engine import EstimateRequest, EstimateResult, estimate_flooring
from engine.api import EstimateFailure


def test_rectangle_room_flooring_cost():
    """10 ft × 12 ft room at $3.50 / sq ft → 120 sq ft, $420."""
    # Rectangle: (0,0), (10,0), (10,12), (0,12)
    polygon = [[0.0, 0.0], [10.0, 0.0], [10.0, 12.0], [0.0, 12.0]]
    result = estimate_flooring(
        polygon=polygon,
        unit_price=3.50,
        length_unit="ft",
        price_unit="USD/sqft",
    )

    assert isinstance(result, EstimateResult)
    assert result.ok
    assert result.area == pytest.approx(120.0)
    assert result.cost == pytest.approx(420.0)
    assert result.area_unit == "sq ft"
    assert result.currency == "USD"
    assert result.length_unit == "ft"
    assert result.price_unit == "USD/sqft"


def test_estimate_via_request_object():
    request = EstimateRequest(
        polygon=[(0, 0), (5, 0), (5, 4), (0, 4)],
        unit_price=2.0,
        length_unit="feet",
        price_unit="USD/sq ft",
    )
    result = estimate_flooring(request)
    assert isinstance(result, EstimateResult)
    assert result.area == pytest.approx(20.0)
    assert result.cost == pytest.approx(40.0)
    assert result.length_unit == "ft"


def test_invalid_polygon_too_few_vertices():
    result = estimate_flooring(
        polygon=[[0, 0], [1, 0]],
        unit_price=1.0,
    )
    assert isinstance(result, EstimateFailure)
    assert not result.ok
    codes = {i.code for i in result.issues}
    assert "bad_polygon" in codes


def test_invalid_polygon_wrong_shape():
    result = estimate_flooring(
        polygon=[[0, 0, 1], [1, 0, 1], [1, 1, 1]],
        unit_price=1.0,
    )
    assert isinstance(result, EstimateFailure)
    assert any(i.code == "bad_polygon" for i in result.issues)


def test_degenerate_polygon_zero_area():
    # Collinear points
    result = estimate_flooring(
        polygon=[[0, 0], [1, 0], [2, 0]],
        unit_price=1.0,
    )
    assert isinstance(result, EstimateFailure)
    assert any(i.code == "degenerate_polygon" for i in result.issues)


def test_bad_length_unit():
    result = estimate_flooring(
        polygon=[[0, 0], [10, 0], [10, 12], [0, 12]],
        unit_price=3.5,
        length_unit="meters",
    )
    assert isinstance(result, EstimateFailure)
    assert any(i.code == "bad_length_unit" for i in result.issues)


def test_bad_price_unit():
    result = estimate_flooring(
        polygon=[[0, 0], [10, 0], [10, 12], [0, 12]],
        unit_price=3.5,
        price_unit="EUR/m2",
    )
    assert isinstance(result, EstimateFailure)
    assert any(i.code == "bad_price_unit" for i in result.issues)


def test_negative_unit_price():
    result = estimate_flooring(
        polygon=[[0, 0], [10, 0], [10, 12], [0, 12]],
        unit_price=-1.0,
    )
    assert isinstance(result, EstimateFailure)
    assert any(i.code == "bad_price" for i in result.issues)


def test_non_finite_unit_price():
    result = estimate_flooring(
        polygon=[[0, 0], [10, 0], [10, 12], [0, 12]],
        unit_price=float("nan"),
    )
    assert isinstance(result, EstimateFailure)
    assert any(i.code == "bad_price" for i in result.issues)
