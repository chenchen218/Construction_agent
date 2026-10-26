"""Uniform-grid spatial index for axis-aligned segment bounding boxes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GridSpatialIndex:
    """Hash segments into cells for fast viewport / pick queries.

    Each primitive is an axis-aligned bbox ``(minx, miny, maxx, maxy)``.
    """

    cell_size: float
    # cell key (ix, iy) -> list of primitive indices
    cells: dict[tuple[int, int], list[int]]
    n_primitives: int

    @classmethod
    def build(
        cls,
        minx: np.ndarray,
        miny: np.ndarray,
        maxx: np.ndarray,
        maxy: np.ndarray,
        *,
        cell_size: float | None = None,
    ) -> GridSpatialIndex:
        n = len(minx)
        if n == 0:
            return cls(cell_size=1.0, cells={}, n_primitives=0)

        span_x = float(np.max(maxx) - np.min(minx))
        span_y = float(np.max(maxy) - np.min(miny))
        span = max(span_x, span_y, 1.0)
        if cell_size is None:
            # ~sqrt(n) cells along the longer axis
            cell_size = max(span / max(np.sqrt(n), 1.0), 1e-3)

        cells: dict[tuple[int, int], list[int]] = {}
        inv = 1.0 / cell_size
        for i in range(n):
            x0 = int(np.floor(float(minx[i]) * inv))
            y0 = int(np.floor(float(miny[i]) * inv))
            x1 = int(np.floor(float(maxx[i]) * inv))
            y1 = int(np.floor(float(maxy[i]) * inv))
            for ix in range(x0, x1 + 1):
                for iy in range(y0, y1 + 1):
                    cells.setdefault((ix, iy), []).append(i)
        return cls(cell_size=float(cell_size), cells=cells, n_primitives=n)

    def query_aabb(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> np.ndarray:
        """Return candidate primitive indices overlapping the AABB."""
        if self.n_primitives == 0:
            return np.zeros(0, dtype=np.int64)
        xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
        ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
        inv = 1.0 / self.cell_size
        ix0 = int(np.floor(xa * inv))
        iy0 = int(np.floor(ya * inv))
        ix1 = int(np.floor(xb * inv))
        iy1 = int(np.floor(yb * inv))
        found: set[int] = set()
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                bucket = self.cells.get((ix, iy))
                if bucket:
                    found.update(bucket)
        if not found:
            return np.zeros(0, dtype=np.int64)
        return np.fromiter(found, dtype=np.int64)


def refine_aabb_hits(
    indices: np.ndarray,
    minx: np.ndarray,
    miny: np.ndarray,
    maxx: np.ndarray,
    maxy: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> np.ndarray:
    """Exact AABB overlap filter after coarse grid query."""
    if len(indices) == 0:
        return indices
    xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
    ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
    i = indices
    mask = (
        (maxx[i] >= xa)
        & (minx[i] <= xb)
        & (maxy[i] >= ya)
        & (miny[i] <= yb)
    )
    return i[mask]
