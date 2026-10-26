"""Pack many polygons into contiguous arrays for batch / shared-memory kernels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PackedPolygons:
    """Interleaved xy vertices with per-polygon offsets and counts."""

    flat_xy: np.ndarray  # float64, length 2 * total_vertices
    offsets: np.ndarray  # int64, start vertex index per polygon
    counts: np.ndarray  # int64, vertex count per polygon

    @property
    def n_polygons(self) -> int:
        return int(self.offsets.shape[0])


def pack_polygons(polygons: list[np.ndarray]) -> PackedPolygons:
    """Concatenate (N_i, 2) polygons into a single flat buffer."""
    if not polygons:
        return PackedPolygons(
            flat_xy=np.zeros(0, dtype=np.float64),
            offsets=np.zeros(0, dtype=np.int64),
            counts=np.zeros(0, dtype=np.int64),
        )
    offsets = np.empty(len(polygons), dtype=np.int64)
    counts = np.empty(len(polygons), dtype=np.int64)
    chunks: list[np.ndarray] = []
    cursor = 0
    for i, poly in enumerate(polygons):
        arr = np.asarray(poly, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"polygon {i} must be (N, 2)")
        if len(arr) < 3:
            raise ValueError(f"polygon {i} needs at least 3 vertices")
        offsets[i] = cursor
        counts[i] = len(arr)
        chunks.append(arr.reshape(-1))
        cursor += len(arr)
    flat_xy = np.concatenate(chunks).astype(np.float64, copy=False)
    return PackedPolygons(flat_xy=flat_xy, offsets=offsets, counts=counts)
