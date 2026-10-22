"""Polygon geometry helpers (pure NumPy)."""

from __future__ import annotations

import numpy as np


def polygon_area(coords: np.ndarray) -> float:
    """Shoelace area of a simple closed polygon in the same units as coords.

    ``coords`` is an (N, 2) array. The polygon need not repeat the first vertex;
    it is closed implicitly. Returns absolute area (orientation-independent).
    """
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must be an (N, 2) array")
    if len(coords) < 3:
        raise ValueError("polygon needs at least 3 vertices")

    x = coords[:, 0]
    y = coords[:, 1]
    # Close the ring
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    area = 0.5 * np.abs(np.sum(x * y_next - x_next * y))
    return float(area)
