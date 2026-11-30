"""Domain models for project-level geometry and cost estimates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

QuantityKind = Literal["area", "volume"]


@dataclass(frozen=True)
class ValidationIssue:
    """A single clear validation failure."""

    code: str
    message: str


@dataclass(frozen=True)
class MaterialRule:
    """Material pricing rule applied to one or more spaces.

    ``quantity_kind``:
      - ``area``: floor finishes — price × plan area × (1 + waste)
      - ``volume``: slabs / pours — price × (area × thickness) × (1 + waste)
    """

    id: str
    name: str
    unit_price: float
    price_unit: str = "USD/sqft"
    quantity_kind: QuantityKind = "area"
    waste_fraction: float = 0.0
    thickness: float | None = None
    thickness_unit: str = "ft"


@dataclass(frozen=True)
class Space:
    """A named room / region defined by a plan polygon."""

    id: str
    name: str
    polygon: list[list[float]] | list[tuple[float, float]]
    material_id: str
    length_unit: str = "ft"
    assembly_id: str | None = None


@dataclass(frozen=True)
class Assembly:
    """Named grouping of spaces for rolled-up cost reporting."""

    id: str
    name: str


@dataclass(frozen=True)
class CostLineItem:
    """One space × material cost row after quantity and waste apply."""

    space_id: str
    space_name: str
    material_id: str
    material_name: str
    quantity_kind: QuantityKind
    raw_quantity: float
    waste_fraction: float
    extended_quantity: float
    quantity_unit: str
    unit_price: float
    price_unit: str
    cost: float
    assembly_id: str | None = None
    assembly_name: str | None = None
    plan_area: float = 0.0
    area_unit: str = "sq ft"
    plan_perimeter: float = 0.0
    perimeter_unit: str = "ft"


@dataclass(frozen=True)
class AssemblyBreakdown:
    """Rolled-up totals for one assembly."""

    assembly_id: str
    assembly_name: str
    line_item_count: int
    total_cost: float
    total_area: float
    total_volume: float
    area_unit: str
    volume_unit: str


@dataclass(frozen=True)
class ProjectEstimateRequest:
    """Inputs for a multi-space project estimate."""

    spaces: list[Space]
    materials: list[MaterialRule]
    assemblies: list[Assembly] = field(default_factory=list)
    currency: str = "USD"


@dataclass(frozen=True)
class ProjectEstimateResult:
    """Successful project estimate with line items and assembly rollups."""

    line_items: tuple[CostLineItem, ...]
    assemblies: tuple[AssemblyBreakdown, ...]
    total_cost: float
    total_area: float
    total_volume: float
    area_unit: str
    volume_unit: str
    currency: str
    issues: tuple[ValidationIssue, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0


@dataclass(frozen=True)
class EstimateFailure:
    """Failed estimate with validation issues only."""

    issues: tuple[ValidationIssue, ...]

    @property
    def ok(self) -> bool:
        return False
