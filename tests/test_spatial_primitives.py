"""Spatial index, LOD culling, and 100k primitive store."""

from __future__ import annotations

import numpy as np
import pytest

from workbench.primitives import PrimitiveStore
from workbench.spatial_index import GridSpatialIndex, refine_aabb_hits
from workbench.viewport_cache import ViewportQueryCache


def test_grid_index_finds_overlapping_segment():
    # One segment from (0,0)-(10,0), one far away.
    minx = np.array([0.0, 100.0])
    miny = np.array([0.0, 100.0])
    maxx = np.array([10.0, 110.0])
    maxy = np.array([0.0, 110.0])
    index = GridSpatialIndex.build(minx, miny, maxx, maxy, cell_size=5.0)
    hits = index.query_aabb(-1, -1, 5, 1)
    hits = refine_aabb_hits(hits, minx, miny, maxx, maxy, -1, -1, 5, 1)
    assert 0 in set(hits.tolist())
    assert 1 not in set(hits.tolist())


def test_generate_stress_builds_index():
    store = PrimitiveStore.generate_stress(5_000, width_ft=50, height_ft=40, seed=1)
    assert store.count == 5_000
    assert store.index is not None
    assert store.index.n_primitives == 5_000


def test_viewport_query_returns_subset():
    store = PrimitiveStore.generate_stress(10_000, width_ft=100, height_ft=100, seed=2)
    # Small window in the corner should not return everything.
    visible = store.query_viewport(0, 0, 10, 10, ppf=20.0, use_cache=False)
    assert 0 < len(visible) < store.count


def test_lod_drops_subpixel_segments():
    # Tiny segment vs long segment in the same viewport.
    store = PrimitiveStore(
        x0=np.array([0.0, 0.0]),
        y0=np.array([0.0, 1.0]),
        x1=np.array([0.01, 10.0]),  # 0.01 ft * 20 ppf = 0.2 px < 0.75
        y1=np.array([0.0, 1.0]),
    )
    store.rebuild_index(cell_size=5.0)
    visible = store.query_viewport(
        -1, -1, 20, 20, ppf=20.0, min_pixel_size=0.75, use_cache=False
    )
    assert set(visible.tolist()) == {1}


def test_viewport_cache_hits():
    cache = ViewportQueryCache(capacity=4)
    key = cache.make_key(0, 0, 10, 10, 20.0, 0.75)
    assert cache.get(key) is None
    assert cache.misses == 1
    cache.put(key, np.array([1, 2, 3], dtype=np.int64))
    hit = cache.get(key)
    assert hit is not None
    assert hit.tolist() == [1, 2, 3]
    assert cache.hits == 1


def test_packed_xy_interleaves_endpoints():
    store = PrimitiveStore(
        x0=np.array([0.0, 1.0]),
        y0=np.array([0.0, 1.0]),
        x1=np.array([2.0, 3.0]),
        y1=np.array([4.0, 5.0]),
    )
    packed = store.packed_xy_for_indices(np.array([0, 1], dtype=np.int64))
    assert packed.shape == (4, 2)
    assert packed[0].tolist() == pytest.approx([0.0, 0.0])
    assert packed[1].tolist() == pytest.approx([2.0, 4.0])
    assert packed[2].tolist() == pytest.approx([1.0, 1.0])
    assert packed[3].tolist() == pytest.approx([3.0, 5.0])


def test_query_100k_is_much_smaller_than_full_scan():
    store = PrimitiveStore.generate_stress(100_000, seed=7)
    visible = store.query_viewport(10, 10, 30, 25, ppf=15.0, use_cache=True)
    assert len(visible) < 20_000
    # Second identical query should hit the cache.
    again = store.query_viewport(10, 10, 30, 25, ppf=15.0, use_cache=True)
    assert again.tolist() == visible.tolist()
    assert store.cache.hits >= 1
