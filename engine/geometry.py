"""Polygon geometry helpers (C kernels with NumPy / pure-Python fallbacks)."""

from __future__ import annotations

import numpy as np

from engine.native_lib import cpp_polygon_area, cpp_polygon_areas_batch, load_library

_HAS_CPP = load_library() is not None


def has_cpp_kernels() -> bool:
    """True when the compiled ``libshoelace`` shared library is loadable."""
    return load_library() is not None


def polygon_area_python(coords: np.ndarray) -> float:
    """Pure-Python shoelace (benchmark baseline; not used on the hot path)."""
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must be an (N, 2) array")
    n = len(coords)
    if n < 3:
        raise ValueError("polygon needs at least 3 vertices")
    acc = 0.0
    for i in range(n):
        j = (i + 1) % n
        acc += float(coords[i, 0]) * float(coords[j, 1])
        acc -= float(coords[j, 0]) * float(coords[i, 1])
    return 0.5 * abs(acc)


def polygon_area_numpy(coords: np.ndarray) -> float:
    """NumPy vectorized shoelace."""
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must be an (N, 2) array")
    if len(coords) < 3:
        raise ValueError("polygon needs at least 3 vertices")
    x = coords[:, 0]
    y = coords[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    return float(0.5 * np.abs(np.sum(x * y_next - x_next * y)))


def polygon_area(coords: np.ndarray) -> float:
    """Shoelace area of a simple closed polygon in the same units as coords.

    Prefers the C kernel when the shared library is built; otherwise NumPy.
    """
    if has_cpp_kernels():
        return float(cpp_polygon_area(np.asarray(coords, dtype=np.float64)))
    return polygon_area_numpy(np.asarray(coords, dtype=float))


def polygon_areas_batch(
    flat_xy: np.ndarray,
    offsets: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    """Batch shoelace for packed polygons (C or NumPy loop fallback)."""
    flat_xy = np.asarray(flat_xy, dtype=np.float64).reshape(-1)
    offsets = np.asarray(offsets, dtype=np.int64).reshape(-1)
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    if has_cpp_kernels():
        return np.asarray(
            cpp_polygon_areas_batch(flat_xy, offsets, counts), dtype=np.float64
        )

    areas = np.empty(len(offsets), dtype=np.float64)
    for i, (start, n) in enumerate(zip(offsets, counts, strict=True)):
        sl = flat_xy[start * 2 : (start + n) * 2].reshape(int(n), 2)
        areas[i] = polygon_area_numpy(sl)
    return areas
