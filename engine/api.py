"""Minimal flooring estimate API: polygon + unit price → area & cost."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.geometry import polygon_area
from engine.units import AREA_LABEL, normalize_length_unit, normalize_price_unit


@dataclass(frozen=True)
class ValidationIssue:
    """A single clear validation failure."""

    code: str
    message: str


@dataclass(frozen=True)
class EstimateRequest:
    """Inputs for a flooring (planar area × unit price) estimate."""

    polygon: list[list[float]] | list[tuple[float, float]]
    unit_price: float
    length_unit: str = "ft"
    price_unit: str = "USD/sqft"


@dataclass(frozen=True)
class EstimateResult:
    """Successful flooring estimate."""

    area: float
    cost: float
    area_unit: str
    currency: str
    length_unit: str
    price_unit: str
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
    On success returns ``EstimateResult``; on validation failure returns
    ``EstimateFailure`` with one or more ``ValidationIssue`` entries.
    """
    if request is not None:
        polygon = request.polygon
        unit_price = request.unit_price
        length_unit = request.length_unit
        price_unit = request.price_unit

    issues: list[ValidationIssue] = []

    length_canon = normalize_length_unit(length_unit)
    if length_canon is None:
        issues.append(
            ValidationIssue(
                code="bad_length_unit",
                message=f"Unsupported length unit {length_unit!r}; use 'ft' or 'feet'.",
            )
        )

    price_canon = normalize_price_unit(price_unit)
    if price_canon is None:
        issues.append(
            ValidationIssue(
                code="bad_price_unit",
                message=(
                    f"Unsupported price unit {price_unit!r}; "
                    "use 'USD/sqft' (USD per square foot)."
                ),
            )
        )

    if unit_price is None:
        issues.append(
            ValidationIssue(code="missing_price", message="unit_price is required.")
        )
    elif not isinstance(unit_price, (int, float)) or isinstance(unit_price, bool):
        issues.append(
            ValidationIssue(
                code="bad_price",
                message=f"unit_price must be a number; got {type(unit_price).__name__}.",
            )
        )
    elif unit_price < 0:
        issues.append(
            ValidationIssue(
                code="bad_price",
                message=f"unit_price must be >= 0; got {unit_price}.",
            )
        )
    elif not np.isfinite(unit_price):
        issues.append(
            ValidationIssue(
                code="bad_price",
                message="unit_price must be a finite number.",
            )
        )

    coords: np.ndarray | None = None
    if polygon is None:
        issues.append(
            ValidationIssue(code="missing_polygon", message="polygon is required.")
        )
    else:
        try:
            coords = np.asarray(polygon, dtype=float)
        except (TypeError, ValueError):
            issues.append(
                ValidationIssue(
                    code="bad_polygon",
                    message="polygon must be a sequence of [x, y] numeric coordinates.",
                )
            )
            coords = None
        else:
            if coords.ndim != 2 or coords.shape[1] != 2:
                issues.append(
                    ValidationIssue(
                        code="bad_polygon",
                        message=(
                            "polygon must be an N×2 list of [x, y] points; "
                            f"got shape {coords.shape}."
                        ),
                    )
                )
                coords = None
            elif len(coords) < 3:
                issues.append(
                    ValidationIssue(
                        code="bad_polygon",
                        message=(
                            f"polygon needs at least 3 vertices; got {len(coords)}."
                        ),
                    )
                )
                coords = None
            elif not np.isfinite(coords).all():
                issues.append(
                    ValidationIssue(
                        code="bad_polygon",
                        message="polygon coordinates must be finite numbers.",
                    )
                )
                coords = None
            else:
                # Degenerate (zero-area / collinear) check after area compute
                pass

    if issues:
        return EstimateFailure(issues=tuple(issues))

    assert coords is not None
    assert length_canon is not None
    assert price_canon is not None
    assert unit_price is not None

    area = polygon_area(coords)
    if area <= 0.0:
        return EstimateFailure(
            issues=(
                ValidationIssue(
                    code="degenerate_polygon",
                    message="polygon has zero area (points are collinear or coincident).",
                ),
            )
        )

    cost = area * float(unit_price)
    return EstimateResult(
        area=area,
        cost=cost,
        area_unit=AREA_LABEL[length_canon],
        currency="USD",
        length_unit=length_canon,
        price_unit=price_canon,
    )
