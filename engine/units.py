"""Explicit unit definitions for geometry and cost estimates."""

from __future__ import annotations

LENGTH_ALIASES = {
    "ft": "ft",
    "feet": "ft",
}

# Price units keyed by the quantity they multiply.
PRICE_ALIASES = {
    "USD/sqft": "USD/sqft",
    "USD/sq ft": "USD/sqft",
    "usd/sqft": "USD/sqft",
    "USD/cuft": "USD/cuft",
    "USD/cu ft": "USD/cuft",
    "usd/cuft": "USD/cuft",
}

AREA_LABEL = {
    "ft": "sq ft",
}

VOLUME_LABEL = {
    "ft": "cu ft",
}

# Which quantity dimension each price unit applies to.
PRICE_QUANTITY = {
    "USD/sqft": "area",
    "USD/cuft": "volume",
}


def normalize_length_unit(unit: str) -> str | None:
    key = unit.strip().lower() if unit else ""
    for raw, canonical in LENGTH_ALIASES.items():
        if key == raw.lower():
            return canonical
    return None


def normalize_price_unit(unit: str) -> str | None:
    key = unit.strip() if unit else ""
    if key in PRICE_ALIASES:
        return PRICE_ALIASES[key]
    lower = key.lower()
    for raw, canonical in PRICE_ALIASES.items():
        if lower == raw.lower():
            return canonical
    return None


def quantity_label(kind: str, length_unit: str) -> str:
    if kind == "area":
        return AREA_LABEL[length_unit]
    if kind == "volume":
        return VOLUME_LABEL[length_unit]
    raise ValueError(f"unknown quantity kind {kind!r}")
