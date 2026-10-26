"""Regression + precision tests against curated JSON fixtures."""

from __future__ import annotations

import pytest

from engine import ProjectEstimateResult, estimate_project
from tests.fixture_loader import fixture_paths, load_fixture, request_from_fixture


@pytest.mark.parametrize("path", fixture_paths(), ids=lambda p: p.stem)
def test_fixture_matches_expected(path):
    data = load_fixture(path)
    request = request_from_fixture(data)
    result = estimate_project(request)
    assert isinstance(result, ProjectEstimateResult), getattr(result, "issues", result)

    expected = data["expected"]
    tol = data.get("tolerances", {})
    rel = float(tol.get("rel", 1e-12))
    abs_ = float(tol.get("abs", 1e-9))

    assert result.total_area == pytest.approx(
        expected["total_area"], rel=rel, abs=abs_
    )
    assert result.total_volume == pytest.approx(
        expected["total_volume"], rel=rel, abs=abs_
    )
    assert result.total_cost == pytest.approx(
        expected["total_cost"], rel=rel, abs=abs_
    )
    assert result.area_unit == expected["area_unit"]
    assert result.volume_unit == expected["volume_unit"]
    assert result.currency == expected["currency"]

    by_space = {item.space_id: item for item in result.line_items}
    assert len(by_space) == len(expected["line_items"])
    for exp_item in expected["line_items"]:
        got = by_space[exp_item["space_id"]]
        assert got.raw_quantity == pytest.approx(
            exp_item["raw_quantity"], rel=rel, abs=abs_
        )
        assert got.extended_quantity == pytest.approx(
            exp_item["extended_quantity"], rel=rel, abs=abs_
        )
        assert got.cost == pytest.approx(exp_item["cost"], rel=rel, abs=abs_)
        assert got.quantity_unit == exp_item["quantity_unit"]

    by_asm = {a.assembly_id: a for a in result.assemblies}
    assert len(by_asm) == len(expected["assemblies"])
    for exp_asm in expected["assemblies"]:
        got = by_asm[exp_asm["assembly_id"]]
        assert got.line_item_count == exp_asm["line_item_count"]
        assert got.total_area == pytest.approx(
            exp_asm["total_area"], rel=rel, abs=abs_
        )
        assert got.total_cost == pytest.approx(
            exp_asm["total_cost"], rel=rel, abs=abs_
        )


def test_at_least_three_curated_fixtures():
    paths = fixture_paths()
    assert len(paths) >= 3
    stems = {p.stem for p in paths}
    assert {"kitchen_bath_demo", "slab_volume", "triangle_precision"} <= stems
