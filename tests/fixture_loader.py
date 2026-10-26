"""Load curated estimate fixtures into engine request objects."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from engine import (
    Assembly,
    MaterialRule,
    ProjectEstimateRequest,
    Space,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def fixture_paths() -> list[Path]:
    return sorted(FIXTURES_DIR.glob("*.json"))


def load_fixture(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if "request" not in data or "expected" not in data:
        raise ValueError(f"Fixture {path.name} must include request and expected")
    return data


def request_from_fixture(data: dict[str, Any]) -> ProjectEstimateRequest:
    raw = data["request"]
    materials = [
        MaterialRule(
            id=m["id"],
            name=m["name"],
            unit_price=float(m["unit_price"]),
            price_unit=m.get("price_unit", "USD/sqft"),
            quantity_kind=m.get("quantity_kind", "area"),
            waste_fraction=float(m.get("waste_fraction", 0.0)),
            thickness=m.get("thickness"),
            thickness_unit=m.get("thickness_unit", "ft"),
        )
        for m in raw["materials"]
    ]
    spaces = [
        Space(
            id=s["id"],
            name=s["name"],
            polygon=s["polygon"],
            material_id=s["material_id"],
            length_unit=s.get("length_unit", "ft"),
            assembly_id=s.get("assembly_id"),
        )
        for s in raw["spaces"]
    ]
    assemblies = [
        Assembly(id=a["id"], name=a["name"]) for a in raw.get("assemblies", [])
    ]
    return ProjectEstimateRequest(
        spaces=spaces,
        materials=materials,
        assemblies=assemblies,
        currency=raw.get("currency", "USD"),
    )
