"""NumPy-backed line primitives with spatial index and LOD culling."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from workbench.spatial_index import GridSpatialIndex, refine_aabb_hits
from workbench.viewport_cache import ViewportQueryCache


@dataclass
class PrimitiveStore:
    """Segment soup stored as parallel NumPy arrays (feet).

    Layout for segment ``i``: ``(x0[i], y0[i]) → (x1[i], y1[i])``.
    """

    x0: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    y0: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    x1: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    y1: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    index: GridSpatialIndex | None = None
    cache: ViewportQueryCache = field(default_factory=ViewportQueryCache)

    @property
    def count(self) -> int:
        return int(self.x0.shape[0])

    @property
    def minx(self) -> np.ndarray:
        return np.minimum(self.x0, self.x1)

    @property
    def miny(self) -> np.ndarray:
        return np.minimum(self.y0, self.y1)

    @property
    def maxx(self) -> np.ndarray:
        return np.maximum(self.x0, self.x1)

    @property
    def maxy(self) -> np.ndarray:
        return np.maximum(self.y0, self.y1)

    def clear(self) -> None:
        self.x0 = np.zeros(0, dtype=np.float64)
        self.y0 = np.zeros(0, dtype=np.float64)
        self.x1 = np.zeros(0, dtype=np.float64)
        self.y1 = np.zeros(0, dtype=np.float64)
        self.index = None
        self.cache.clear()

    def rebuild_index(self, *, cell_size: float | None = None) -> None:
        if self.count == 0:
            self.index = None
            self.cache.clear()
            return
        self.index = GridSpatialIndex.build(
            self.minx, self.miny, self.maxx, self.maxy, cell_size=cell_size
        )
        self.cache.clear()

    @classmethod
    def generate_stress(
        cls,
        n: int = 100_000,
        *,
        width_ft: float = 200.0,
        height_ft: float = 150.0,
        seed: int = 42,
    ) -> PrimitiveStore:
        """Synthetic construction-line soup for interactive stress tests."""
        rng = np.random.default_rng(seed)
        # Mix of short hatch marks and longer wall-like strokes.
        x0 = rng.uniform(0.0, width_ft, size=n)
        y0 = rng.uniform(0.0, height_ft, size=n)
        length = rng.choice([0.5, 1.0, 2.0, 4.0, 8.0], size=n, p=[0.35, 0.25, 0.2, 0.15, 0.05])
        angle = rng.uniform(0.0, np.pi, size=n)
        x1 = x0 + length * np.cos(angle)
        y1 = y0 + length * np.sin(angle)
        store = cls(
            x0=x0.astype(np.float64),
            y0=y0.astype(np.float64),
            x1=x1.astype(np.float64),
            y1=y1.astype(np.float64),
        )
        store.rebuild_index()
        return store

    def query_viewport(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        ppf: float,
        min_pixel_size: float = 0.75,
        use_cache: bool = True,
    ) -> np.ndarray:
        """Indices visible in the world AABB after spatial + LOD filters."""
        if self.count == 0:
            return np.zeros(0, dtype=np.int64)

        cache_key = None
        if use_cache:
            cache_key = self.cache.make_key(x0, y0, x1, y1, ppf, min_pixel_size)
            hit = self.cache.get(cache_key)
            if hit is not None:
                return hit

        if self.index is None:
            candidates = np.arange(self.count, dtype=np.int64)
        else:
            candidates = self.index.query_aabb(x0, y0, x1, y1)
            candidates = refine_aabb_hits(
                candidates,
                self.minx,
                self.miny,
                self.maxx,
                self.maxy,
                x0,
                y0,
                x1,
                y1,
            )

        # LOD: drop segments whose screen length is under min_pixel_size.
        if len(candidates) and ppf > 0 and min_pixel_size > 0:
            dx = self.x1[candidates] - self.x0[candidates]
            dy = self.y1[candidates] - self.y0[candidates]
            screen_len = np.hypot(dx, dy) * ppf
            candidates = candidates[screen_len >= min_pixel_size]

        if use_cache and cache_key is not None:
            self.cache.put(cache_key, candidates)
        return candidates

    def packed_xy_for_indices(self, indices: np.ndarray) -> np.ndarray:
        """Return interleaved endpoints as float32 ``(N*2, 2)`` for GPU upload."""
        if len(indices) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        a = np.column_stack([self.x0[indices], self.y0[indices]])
        b = np.column_stack([self.x1[indices], self.y1[indices]])
        # GL_LINES wants pairs of vertices sequentially.
        out = np.empty((len(indices) * 2, 2), dtype=np.float32)
        out[0::2] = a.astype(np.float32)
        out[1::2] = b.astype(np.float32)
        return out
