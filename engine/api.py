"""Geometry and cost engine API: flooring shortcut + project estimates."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.geometry import Kernel
from engine.models import (
    Assembly,
    AssemblyBreakdown,
    CostLineItem,
    EstimateFailure,
    MaterialRule,
    ProjectEstimateRequest,
    ProjectEstimateResult,
    Space,
    ValidationIssue,
)
from engine.packing import pack_polygons
from engine.parallel import compute_section_rows
from engine.units import (
    AREA_LABEL,
    PRICE_QUANTITY,
    VOLUME_LABEL,
    normalize_length_unit,
    normalize_price_unit,
    quantity_label,
)

# Re-export domain types for ``from engine.api import ...`` callers.
__all__ = [
    "Assembly",
    "AssemblyBreakdown",
    "CostLineItem",
    "EstimateFailure",
    "EstimateRequest",
    "EstimateResult",
    "MaterialRule",
    "ProjectEstimateRequest",
    "ProjectEstimateResult",
    "Space",
    "ValidationIssue",
    "estimate_flooring",
    "estimate_project",
]


@dataclass(frozen=True)
class EstimateRequest:
    """Inputs for a flooring (planar area × unit price) estimate."""

    polygon: list[list[float]] | list[tuple[float, float]]
    unit_price: float
    length_unit: str = "ft"
    price_unit: str = "USD/sqft"


@dataclass(frozen=True)
class EstimateResult:
    """Successful flooring estimate (single-space shortcut)."""

    area: float
    cost: float
    area_unit: str
    currency: str
    length_unit: str
    price_unit: str
    issues: tuple[ValidationIssue, ...] = field(default_factory=tuple)
    # Populated when routed through the project estimator.
    line_items: tuple[CostLineItem, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0


def _parse_polygon(
    polygon: object, *, context: str
) -> tuple[np.ndarray | None, list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    if polygon is None:
        issues.append(
            ValidationIssue(
                code="missing_polygon",
                message=f"{context}: polygon is required.",
            )
        )
        return None, issues

    try:
        coords = np.asarray(polygon, dtype=float)
    except (TypeError, ValueError):
        issues.append(
            ValidationIssue(
                code="bad_polygon",
                message=(
                    f"{context}: polygon must be a sequence of "
                    "[x, y] numeric coordinates."
                ),
            )
        )
        return None, issues

    if coords.ndim != 2 or coords.shape[1] != 2:
        issues.append(
            ValidationIssue(
                code="bad_polygon",
                message=(
                    f"{context}: polygon must be an N×2 list of [x, y] points; "
                    f"got shape {coords.shape}."
                ),
            )
        )
        return None, issues
    if len(coords) < 3:
        issues.append(
            ValidationIssue(
                code="bad_polygon",
                message=(
                    f"{context}: polygon needs at least 3 vertices; "
                    f"got {len(coords)}."
                ),
            )
        )
        return None, issues
    if not np.isfinite(coords).all():
        issues.append(
            ValidationIssue(
                code="bad_polygon",
                message=f"{context}: polygon coordinates must be finite numbers.",
            )
        )
        return None, issues
    return coords, issues


def _validate_price(unit_price: object, *, context: str) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if unit_price is None:
        issues.append(
            ValidationIssue(
                code="missing_price",
                message=f"{context}: unit_price is required.",
            )
        )
        return issues
    if not isinstance(unit_price, (int, float)) or isinstance(unit_price, bool):
        issues.append(
            ValidationIssue(
                code="bad_price",
                message=(
                    f"{context}: unit_price must be a number; "
                    f"got {type(unit_price).__name__}."
                ),
            )
        )
    elif unit_price < 0:
        issues.append(
            ValidationIssue(
                code="bad_price",
                message=f"{context}: unit_price must be >= 0; got {unit_price}.",
            )
        )
    elif not np.isfinite(unit_price):
        issues.append(
            ValidationIssue(
                code="bad_price",
                message=f"{context}: unit_price must be a finite number.",
            )
        )
    return issues


def estimate_project(
    request: ProjectEstimateRequest,
    *,
    parallel: bool = False,
    workers: int | None = None,
    kernel: Kernel = "auto",
    min_spaces_for_pool: int = 1_000,
) -> ProjectEstimateResult | EstimateFailure:
    """Convert spaces + material rules into quantities, assemblies, and cost.

    Each space contributes one line item. Waste expands billable quantity.
    Volume materials require a positive thickness in length units.

    ``kernel`` picks the geometry/cost kernel (``auto`` → C++ when built).
    When ``parallel=True`` and there are at least ``min_spaces_for_pool``
    spaces, each assembly section runs in a process-pool worker over
    shared-memory arrays (see ``engine.parallel``).
    """
    issues: list[ValidationIssue] = []

    if not request.spaces:
        issues.append(
            ValidationIssue(
                code="missing_spaces",
                message="At least one space is required.",
            )
        )
    if not request.materials:
        issues.append(
            ValidationIssue(
                code="missing_materials",
                message="At least one material rule is required.",
            )
        )

    materials_by_id: dict[str, MaterialRule] = {}
    for mat in request.materials:
        if not mat.id:
            issues.append(
                ValidationIssue(
                    code="bad_material",
                    message="material id must be a non-empty string.",
                )
            )
            continue
        if mat.id in materials_by_id:
            issues.append(
                ValidationIssue(
                    code="duplicate_material",
                    message=f"Duplicate material id {mat.id!r}.",
                )
            )
            continue
        materials_by_id[mat.id] = mat

        price_issues = _validate_price(mat.unit_price, context=f"material {mat.id!r}")
        issues.extend(price_issues)

        price_canon = normalize_price_unit(mat.price_unit)
        if price_canon is None:
            issues.append(
                ValidationIssue(
                    code="bad_price_unit",
                    message=(
                        f"material {mat.id!r}: unsupported price unit "
                        f"{mat.price_unit!r}; use 'USD/sqft' or 'USD/cuft'."
                    ),
                )
            )
        elif price_canon in PRICE_QUANTITY:
            expected = PRICE_QUANTITY[price_canon]
            if mat.quantity_kind != expected:
                issues.append(
                    ValidationIssue(
                        code="price_quantity_mismatch",
                        message=(
                            f"material {mat.id!r}: price unit {price_canon} "
                            f"expects quantity_kind={expected!r}, "
                            f"got {mat.quantity_kind!r}."
                        ),
                    )
                )

        if mat.waste_fraction < 0 or not np.isfinite(mat.waste_fraction):
            issues.append(
                ValidationIssue(
                    code="bad_waste",
                    message=(
                        f"material {mat.id!r}: waste_fraction must be "
                        f">= 0 and finite; got {mat.waste_fraction}."
                    ),
                )
            )

        if mat.quantity_kind == "volume":
            if mat.thickness is None:
                issues.append(
                    ValidationIssue(
                        code="missing_thickness",
                        message=(
                            f"material {mat.id!r}: thickness is required "
                            "for volume quantities."
                        ),
                    )
                )
            elif (
                not isinstance(mat.thickness, (int, float))
                or isinstance(mat.thickness, bool)
                or mat.thickness <= 0
                or not np.isfinite(mat.thickness)
            ):
                issues.append(
                    ValidationIssue(
                        code="bad_thickness",
                        message=(
                            f"material {mat.id!r}: thickness must be a "
                            f"positive finite number; got {mat.thickness}."
                        ),
                    )
                )
            elif normalize_length_unit(mat.thickness_unit) is None:
                issues.append(
                    ValidationIssue(
                        code="bad_length_unit",
                        message=(
                            f"material {mat.id!r}: unsupported thickness_unit "
                            f"{mat.thickness_unit!r}; use 'ft' or 'feet'."
                        ),
                    )
                )
        elif mat.quantity_kind != "area":
            issues.append(
                ValidationIssue(
                    code="bad_quantity_kind",
                    message=(
                        f"material {mat.id!r}: quantity_kind must be "
                        f"'area' or 'volume'; got {mat.quantity_kind!r}."
                    ),
                )
            )

    assemblies_by_id: dict[str, Assembly] = {}
    for asm in request.assemblies:
        if not asm.id:
            issues.append(
                ValidationIssue(
                    code="bad_assembly",
                    message="assembly id must be a non-empty string.",
                )
            )
            continue
        if asm.id in assemblies_by_id:
            issues.append(
                ValidationIssue(
                    code="duplicate_assembly",
                    message=f"Duplicate assembly id {asm.id!r}.",
                )
            )
            continue
        assemblies_by_id[asm.id] = asm

    space_ids: set[str] = set()
    parsed_spaces: list[tuple[Space, np.ndarray, str]] = []

    for space in request.spaces:
        ctx = f"space {space.id!r}"
        if not space.id:
            issues.append(
                ValidationIssue(
                    code="bad_space",
                    message="space id must be a non-empty string.",
                )
            )
            continue
        if space.id in space_ids:
            issues.append(
                ValidationIssue(
                    code="duplicate_space",
                    message=f"Duplicate space id {space.id!r}.",
                )
            )
            continue
        space_ids.add(space.id)

        length_canon = normalize_length_unit(space.length_unit)
        if length_canon is None:
            issues.append(
                ValidationIssue(
                    code="bad_length_unit",
                    message=(
                        f"{ctx}: unsupported length unit {space.length_unit!r}; "
                        "use 'ft' or 'feet'."
                    ),
                )
            )

        if space.material_id not in materials_by_id:
            issues.append(
                ValidationIssue(
                    code="unknown_material",
                    message=(
                        f"{ctx}: material_id {space.material_id!r} "
                        "is not in materials."
                    ),
                )
            )

        if space.assembly_id is not None and space.assembly_id not in assemblies_by_id:
            issues.append(
                ValidationIssue(
                    code="unknown_assembly",
                    message=(
                        f"{ctx}: assembly_id {space.assembly_id!r} "
                        "is not in assemblies."
                    ),
                )
            )

        coords, poly_issues = _parse_polygon(space.polygon, context=ctx)
        issues.extend(poly_issues)
        if coords is not None and length_canon is not None:
            parsed_spaces.append((space, coords, length_canon))

    if issues:
        return EstimateFailure(issues=tuple(issues))

    # Quantities + cost per space: one fused kernel pass, optionally split into
    # per-assembly sections across a process pool (see ``engine.parallel``).
    packed = pack_polygons([coords for _, coords, _ in parsed_spaces])
    mats = [materials_by_id[space.material_id] for space, _, _ in parsed_spaces]
    section_codes: dict[str | None, int] = {}
    section_ids = np.asarray(
        [
            section_codes.setdefault(space.assembly_id, len(section_codes))
            for space, _, _ in parsed_spaces
        ],
        dtype=np.int64,
    )
    rows = compute_section_rows(
        packed,
        section_ids=section_ids,
        kind=np.asarray(
            [1 if m.quantity_kind == "volume" else 0 for m in mats], dtype=np.int8
        ),
        thickness=np.asarray(
            [float(m.thickness) if m.thickness is not None else 0.0 for m in mats],
            dtype=np.float64,
        ),
        waste=np.asarray([float(m.waste_fraction) for m in mats], dtype=np.float64),
        unit_price=np.asarray([float(m.unit_price) for m in mats], dtype=np.float64),
        parallel=parallel,
        workers=workers,
        kernel=kernel,
        min_spaces_for_pool=min_spaces_for_pool,
    )

    degenerate = np.flatnonzero(rows[:, 0] <= 0.0)
    if degenerate.size:
        space = parsed_spaces[int(degenerate[0])][0]
        return EstimateFailure(
            issues=(
                ValidationIssue(
                    code="degenerate_polygon",
                    message=(
                        f"space {space.id!r}: polygon has zero area "
                        "(points are collinear or coincident)."
                    ),
                ),
            )
        )

    line_items: list[CostLineItem] = []
    for (space, _coords, length_canon), mat, row in zip(
        parsed_spaces, mats, rows.tolist(), strict=True
    ):
        plan_area, perimeter, raw_qty, extended, cost = row
        price_canon = normalize_price_unit(mat.price_unit)
        assert price_canon is not None
        asm = (
            assemblies_by_id.get(space.assembly_id)
            if space.assembly_id is not None
            else None
        )

        line_items.append(
            CostLineItem(
                space_id=space.id,
                space_name=space.name,
                material_id=mat.id,
                material_name=mat.name,
                quantity_kind=mat.quantity_kind,
                raw_quantity=raw_qty,
                waste_fraction=float(mat.waste_fraction),
                extended_quantity=extended,
                quantity_unit=quantity_label(mat.quantity_kind, length_canon),
                unit_price=float(mat.unit_price),
                price_unit=price_canon,
                cost=cost,
                assembly_id=space.assembly_id,
                assembly_name=asm.name if asm else None,
                plan_area=plan_area,
                area_unit=AREA_LABEL[length_canon],
                plan_perimeter=perimeter,
                perimeter_unit=length_canon,
            )
        )

    # Assembly rollups
    rollup: dict[str, dict[str, float | int | str]] = {}
    for item in line_items:
        if item.assembly_id is None:
            continue
        bucket = rollup.setdefault(
            item.assembly_id,
            {
                "name": item.assembly_name or item.assembly_id,
                "count": 0,
                "cost": 0.0,
                "area": 0.0,
                "volume": 0.0,
                "area_unit": item.area_unit,
                "volume_unit": VOLUME_LABEL["ft"],
            },
        )
        bucket["count"] = int(bucket["count"]) + 1
        bucket["cost"] = float(bucket["cost"]) + item.cost
        bucket["area"] = float(bucket["area"]) + item.plan_area
        if item.quantity_kind == "volume":
            bucket["volume"] = float(bucket["volume"]) + item.raw_quantity

    assemblies = tuple(
        AssemblyBreakdown(
            assembly_id=aid,
            assembly_name=str(data["name"]),
            line_item_count=int(data["count"]),
            total_cost=float(data["cost"]),
            total_area=float(data["area"]),
            total_volume=float(data["volume"]),
            area_unit=str(data["area_unit"]),
            volume_unit=str(data["volume_unit"]),
        )
        for aid, data in rollup.items()
    )

    total_area = sum(i.plan_area for i in line_items)
    total_volume = sum(
        i.raw_quantity for i in line_items if i.quantity_kind == "volume"
    )
    total_cost = sum(i.cost for i in line_items)
    area_unit = line_items[0].area_unit if line_items else AREA_LABEL["ft"]
    volume_unit = VOLUME_LABEL["ft"]

    return ProjectEstimateResult(
        line_items=tuple(line_items),
        assemblies=assemblies,
        total_cost=total_cost,
        total_area=total_area,
        total_volume=total_volume,
        area_unit=area_unit,
        volume_unit=volume_unit,
        currency=request.currency,
    )


def estimate_flooring(
    request: EstimateRequest | None = None,
    *,
    polygon: list[list[float]] | list[tuple[float, float]] | None = None,
    unit_price: float | None = None,
    length_unit: str = "ft",
    price_unit: str = "USD/sqft",
) -> EstimateResult | EstimateFailure:
    """Compute floor area and material cost for a simple room polygon.

    Accept either an ``EstimateRequest`` or keyword arguments matching it.
    Implemented as a single-space project estimate so validation and math
    stay in one place.
    """
    if request is not None:
        polygon = request.polygon
        unit_price = request.unit_price
        length_unit = request.length_unit
        price_unit = request.price_unit

    # Pre-validate the shortcut shape so callers still get the same codes
    # when polygon/price are missing entirely (before building Space).
    early: list[ValidationIssue] = []
    if polygon is None:
        early.append(
            ValidationIssue(code="missing_polygon", message="polygon is required.")
        )
    early.extend(_validate_price(unit_price, context="estimate_flooring"))
    length_canon = normalize_length_unit(length_unit)
    if length_canon is None:
        early.append(
            ValidationIssue(
                code="bad_length_unit",
                message=(
                    f"Unsupported length unit {length_unit!r}; use 'ft' or 'feet'."
                ),
            )
        )
    price_canon = normalize_price_unit(price_unit)
    if price_canon is None:
        early.append(
            ValidationIssue(
                code="bad_price_unit",
                message=(
                    f"Unsupported price unit {price_unit!r}; "
                    "use 'USD/sqft' (USD per square foot)."
                ),
            )
        )
    elif price_canon != "USD/sqft":
        early.append(
            ValidationIssue(
                code="bad_price_unit",
                message=(
                    f"estimate_flooring requires an area price unit; "
                    f"got {price_canon!r}."
                ),
            )
        )

    if early:
        # Still run polygon parse for shape errors when polygon is present.
        if polygon is not None:
            _, poly_issues = _parse_polygon(polygon, context="estimate_flooring")
            # Prefer legacy message wording for missing-context floor path.
            remapped = []
            for issue in poly_issues:
                if issue.code == "bad_polygon" and "estimate_flooring:" in issue.message:
                    remapped.append(
                        ValidationIssue(
                            code=issue.code,
                            message=issue.message.removeprefix("estimate_flooring: "),
                        )
                    )
                elif issue.code == "missing_polygon":
                    remapped.append(
                        ValidationIssue(
                            code="missing_polygon",
                            message="polygon is required.",
                        )
                    )
                else:
                    remapped.append(
                        ValidationIssue(
                            code=issue.code,
                            message=issue.message.removeprefix("estimate_flooring: "),
                        )
                    )
            # Merge without duplicating missing_polygon
            codes = {i.code for i in early}
            for issue in remapped:
                if issue.code == "missing_polygon" and "missing_polygon" in codes:
                    continue
                early.append(issue)
        return EstimateFailure(issues=tuple(early))

    assert polygon is not None
    assert unit_price is not None
    assert length_canon is not None
    assert price_canon is not None

    # Polygon-only validation failures (shape) before project call
    coords, poly_issues = _parse_polygon(polygon, context="estimate_flooring")
    if poly_issues:
        cleaned = tuple(
            ValidationIssue(
                code=i.code,
                message=i.message.removeprefix("estimate_flooring: "),
            )
            for i in poly_issues
        )
        return EstimateFailure(issues=cleaned)

    assert coords is not None

    project = ProjectEstimateRequest(
        spaces=[
            Space(
                id="room",
                name="Room",
                polygon=polygon,
                material_id="flooring",
                length_unit=length_canon,
            )
        ],
        materials=[
            MaterialRule(
                id="flooring",
                name="Flooring",
                unit_price=float(unit_price),
                price_unit=price_canon,
                quantity_kind="area",
                waste_fraction=0.0,
            )
        ],
    )
    result = estimate_project(project)
    if isinstance(result, EstimateFailure):
        # Map space-scoped degenerate message back to the legacy wording.
        remapped_issues = []
        for issue in result.issues:
            if issue.code == "degenerate_polygon":
                remapped_issues.append(
                    ValidationIssue(
                        code="degenerate_polygon",
                        message=(
                            "polygon has zero area "
                            "(points are collinear or coincident)."
                        ),
                    )
                )
            else:
                remapped_issues.append(issue)
        return EstimateFailure(issues=tuple(remapped_issues))

    assert isinstance(result, ProjectEstimateResult)
    item = result.line_items[0]
    return EstimateResult(
        area=result.total_area,
        cost=result.total_cost,
        area_unit=result.area_unit,
        currency=result.currency,
        length_unit=length_canon,
        price_unit=price_canon,
        line_items=result.line_items,
    )
