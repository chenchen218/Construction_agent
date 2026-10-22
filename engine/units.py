"""Explicit unit definitions for the flooring estimate path."""

from __future__ import annotations

SUPPORTED_LENGTH_UNITS = frozenset({"ft", "feet"})
SUPPORTED_PRICE_UNITS = frozenset({"USD/sqft", "USD/sq ft", "usd/sqft"})

LENGTH_ALIASES = {
    "ft": "ft",
    "feet": "ft",
}

PRICE_ALIASES = {
    "USD/sqft": "USD/sqft",
    "USD/sq ft": "USD/sqft",
    "usd/sqft": "USD/sqft",
}

AREA_LABEL = {
    "ft": "sq ft",
}


def normalize_length_unit(unit: str) -> str | None:
    key = unit.strip().lower() if unit else ""
    # Preserve case-insensitive match against supported set via aliases
    for raw, canonical in LENGTH_ALIASES.items():
        if key == raw.lower():
            return canonical
    return None


def normalize_price_unit(unit: str) -> str | None:
    key = unit.strip() if unit else ""
    # Try exact then case-folded aliases
    if key in PRICE_ALIASES:
        return PRICE_ALIASES[key]
    lower = key.lower()
    for raw, canonical in PRICE_ALIASES.items():
        if lower == raw.lower():
            return canonical
    return None
