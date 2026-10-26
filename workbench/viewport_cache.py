"""Cached viewport → primitive-index queries (in-memory LRU)."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np


class ViewportQueryCache:
    """LRU cache of spatial+LOD query results keyed by quantized viewports."""

    def __init__(self, capacity: int = 64):
        self.capacity = max(1, capacity)
        self._data: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        self._data.clear()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        ppf: float,
        min_pixel_size: float,
        *,
        quantize: float = 0.5,
    ) -> tuple:
        """Quantize the viewport so nearby pans share a cache entry."""
        q = quantize
        return (
            int(np.floor(x0 / q)),
            int(np.floor(y0 / q)),
            int(np.ceil(x1 / q)),
            int(np.ceil(y1 / q)),
            round(ppf, 2),
            round(min_pixel_size, 2),
        )

    def get(self, key: tuple) -> np.ndarray | None:
        if key not in self._data:
            self.misses += 1
            return None
        self.hits += 1
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: tuple, indices: np.ndarray) -> None:
        self._data[key] = np.asarray(indices, dtype=np.int64)
        self._data.move_to_end(key)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)

    @property
    def size(self) -> int:
        return len(self._data)
