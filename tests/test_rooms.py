"""Room document model used by the multi-room workbench."""

from __future__ import annotations

import pytest

from engine import (
    Assembly,
    MaterialRule,
    ProjectEstimateRequest,
    ProjectEstimateResult,
    Space,
    estimate_project,
)
from workbench.rooms import RoomDocument


def test_demo_has_kitchen_and_bath():
    doc = RoomDocument.demo()
    assert [r.name for r in doc.rooms] == ["Kitchen", "Bath"]
    assert doc.selected_id == "kitchen"
    kitchen = doc.selected()
    assert kitchen is not None
    assert kitchen.polygon_feet() == [
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 12.0],
        [0.0, 12.0],
    ]


def test_add_and_remove_room():
    doc = RoomDocument.demo()
    added = doc.add_room(name="Office")
    assert added.name == "Office"
    assert doc.selected_id == added.id
    assert len(doc.rooms) == 3
    doc.remove_selected()
    assert len(doc.rooms) == 2


def test_demo_estimate_matches_engine():
    """Kitchen 120 sqft @ $3.50 +10% and Bath 40 @ $8 +10%."""
    doc = RoomDocument.demo()
    spaces = []
    materials = []
    for room in doc.complete_rooms():
        mat_id = f"mat_{room.id}"
        spaces.append(
            Space(
                id=room.id,
                name=room.name,
                polygon=room.polygon_feet(),
                material_id=mat_id,
                assembly_id="project",
            )
        )
        materials.append(
            MaterialRule(
                id=mat_id,
                name=room.name,
                unit_price=room.unit_price,
                waste_fraction=room.waste_fraction,
            )
        )
    result = estimate_project(
        ProjectEstimateRequest(
            spaces=spaces,
            materials=materials,
            assemblies=[Assembly(id="project", name="Project floors")],
        )
    )
    assert isinstance(result, ProjectEstimateResult)
    # 120 * 1.1 * 3.5 + 40 * 1.1 * 8 = 462 + 352 = 814
    assert result.total_area == pytest.approx(160.0)
    assert result.total_cost == pytest.approx(814.0)
    assert len(result.line_items) == 2
    assert result.assemblies[0].line_item_count == 2
