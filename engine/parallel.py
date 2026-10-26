"""Parallel / batched area computation with optional process pools."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import shared_memory
from typing import Callable

import numpy as np

from engine.geometry import has_cpp_kernels, polygon_areas_batch
from engine.packing import pack_polygons


def _areas_chunk_from_shm(
    shm_name: str,
    flat_len: int,
    offsets: np.ndarray,
    counts: np.ndarray,
    start: int,
    stop: int,
) -> np.ndarray:
    """Worker: compute shoelace areas for polygons[start:stop] from shared xy."""
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        flat = np.ndarray((flat_len,), dtype=np.float64, buffer=shm.buf)
        return polygon_areas_batch(flat, offsets[start:stop], counts[start:stop])
    finally:
        shm.close()


def compute_areas_parallel(
    polygons: list[np.ndarray],
    *,
    workers: int | None = None,
    min_polygons_for_pool: int | None = None,
) -> np.ndarray:
    """Compute plan areas for many polygons.

    Fast path: pack once and run the C (or NumPy) batch kernel in-process.
    Process-pool + shared-memory is used only for large jobs when the C library
    is unavailable, so pool overhead does not dominate the hot path.
    """
    packed = pack_polygons(polygons)
    n = packed.n_polygons
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    # Prefer in-process batch whenever the native kernel is present — it already
    # vectorizes across polygons without IPC.
    if has_cpp_kernels():
        return polygon_areas_batch(packed.flat_xy, packed.offsets, packed.counts)

    threshold = (
        min_polygons_for_pool
        if min_polygons_for_pool is not None
        else 2_000
    )
    n_workers = workers if workers is not None else max(1, os.cpu_count() or 2)
    n_workers = max(1, min(n_workers, n))

    if n < threshold or n_workers == 1:
        return polygon_areas_batch(packed.flat_xy, packed.offsets, packed.counts)

    shm = shared_memory.SharedMemory(create=True, size=int(packed.flat_xy.nbytes))
    try:
        shared = np.ndarray(packed.flat_xy.shape, dtype=np.float64, buffer=shm.buf)
        np.copyto(shared, packed.flat_xy)

        bounds = np.linspace(0, n, n_workers + 1, dtype=int)
        chunks = [
            (int(bounds[i]), int(bounds[i + 1]))
            for i in range(n_workers)
            if int(bounds[i]) < int(bounds[i + 1])
        ]

        areas = np.empty(n, dtype=np.float64)
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            futures = [
                (
                    start,
                    stop,
                    pool.submit(
                        _areas_chunk_from_shm,
                        shm.name,
                        int(packed.flat_xy.shape[0]),
                        packed.offsets,
                        packed.counts,
                        start,
                        stop,
                    ),
                )
                for start, stop in chunks
            ]
            for start, stop, fut in futures:
                areas[start:stop] = fut.result()
        return areas
    finally:
        shm.close()
        shm.unlink()


def split_estimate_sections(
    indices_by_kind: dict[str, list[int]],
    compute_fn: Callable[[list[int]], np.ndarray],
    *,
    workers: int | None = None,
) -> dict[str, np.ndarray]:
    """Run independent estimate sections (e.g. area vs volume) concurrently."""
    active = {k: v for k, v in indices_by_kind.items() if v}
    if not active:
        return {}
    max_workers = workers if workers is not None else len(active)
    max_workers = max(1, min(max_workers, len(active)))
    if max_workers == 1 or len(active) == 1:
        return {k: compute_fn(v) for k, v in active.items()}

    results: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {kind: pool.submit(compute_fn, idxs) for kind, idxs in active.items()}
        for kind, fut in futs.items():
            results[kind] = fut.result()
    return results
