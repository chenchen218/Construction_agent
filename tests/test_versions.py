"""Versioned estimate store: save, list, load, delete, diff."""

from __future__ import annotations

import pytest

from engine import (
    MaterialRule,
    ProjectEstimateRequest,
    ProjectEstimateResult,
    Space,
    estimate_project,
)
from workbench.versions import EstimateVersionStore


def _rect(w: float, h: float) -> list[list[float]]:
    return [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]


def _estimate_kitchen_bath(
    *, kitchen_price: float = 3.5, waste: float = 0.1
) -> ProjectEstimateResult:
    result = estimate_project(
        ProjectEstimateRequest(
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
                    name="Vinyl",
                    unit_price=kitchen_price,
                    waste_fraction=waste,
                ),
                MaterialRule(
                    id="tile",
                    name="Tile",
                    unit_price=8.0,
                    waste_fraction=waste,
                ),
            ],
        )
    )
    assert isinstance(result, ProjectEstimateResult)
    return result


def test_save_list_get_delete(tmp_path):
    store = EstimateVersionStore(tmp_path / "est.sqlite")
    result = _estimate_kitchen_bath()
    summary = store.save(result, project_id="demo", label="baseline")
    assert summary.id >= 1
    assert summary.label == "baseline"
    assert summary.total_cost == pytest.approx(result.total_cost)
    assert summary.line_count == 2

    listed = store.list_versions("demo")
    assert len(listed) == 1
    assert listed[0].id == summary.id

    loaded = store.get(summary.id)
    assert loaded is not None
    assert len(loaded.line_items) == 2
    by_space = {li.space_id: li for li in loaded.line_items}
    assert by_space["kitchen"].cost == pytest.approx(462.0)

    assert store.delete(summary.id) is True
    assert store.get(summary.id) is None
    assert store.list_versions("demo") == []


def test_diff_detects_price_change(tmp_path):
    store = EstimateVersionStore(tmp_path / "est.sqlite")
    v1 = store.save(_estimate_kitchen_bath(kitchen_price=3.5), label="v1")
    v2 = store.save(_estimate_kitchen_bath(kitchen_price=4.0), label="v2")
    diff = store.diff(v1.id, v2.id)
    assert diff.delta_total_cost == pytest.approx(120 * 1.1 * 0.5)
    kitchen = next(line for line in diff.lines if line.space_id == "kitchen")
    assert kitchen.status == "changed"
    assert kitchen.delta_cost == pytest.approx(66.0)
    bath = next(line for line in diff.lines if line.space_id == "bath")
    assert bath.status == "unchanged"
    text = EstimateVersionStore.format_diff(diff)
    assert "Kitchen" in text
    assert "Δ total cost" in text


def test_diff_added_and_removed_spaces(tmp_path):
    store = EstimateVersionStore(tmp_path / "est.sqlite")
    base = estimate_project(
        ProjectEstimateRequest(
            spaces=[
                Space(
                    id="a",
                    name="A",
                    polygon=_rect(10, 10),
                    material_id="m",
                )
            ],
            materials=[MaterialRule(id="m", name="M", unit_price=2.0)],
        )
    )
    assert isinstance(base, ProjectEstimateResult)
    expanded = estimate_project(
        ProjectEstimateRequest(
            spaces=[
                Space(
                    id="a",
                    name="A",
                    polygon=_rect(10, 10),
                    material_id="m",
                ),
                Space(
                    id="b",
                    name="B",
                    polygon=_rect(5, 5),
                    material_id="m",
                ),
            ],
            materials=[MaterialRule(id="m", name="M", unit_price=2.0)],
        )
    )
    assert isinstance(expanded, ProjectEstimateResult)
    old = store.save(base, label="one-room")
    new = store.save(expanded, label="two-rooms")
    diff = store.diff(old.id, new.id)
    statuses = {line.space_id: line.status for line in diff.lines}
    assert statuses["a"] == "unchanged"
    assert statuses["b"] == "added"
    # Reverse: B removed
    reverse = store.diff(new.id, old.id)
    rev = {line.space_id: line.status for line in reverse.lines}
    assert rev["b"] == "removed"
