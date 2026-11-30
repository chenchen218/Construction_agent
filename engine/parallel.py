"""Parallel estimate sections: process pools over shared-memory arrays."""

from __future__ import annotations

import atexit
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np

from engine.geometry import (
    SECTION_COLS,
    Kernel,
    estimate_section_rows,
    has_cpp_kernels,
    polygon_areas_batch,
    resolve_kernel,
)
from engine.packing import PackedPolygons, pack_polygons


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


@dataclass(frozen=True)
class SharedLayout:
    """Picklable description of named arrays packed into one shared block."""

    shm_name: str
    fields: tuple[tuple[str, int, tuple[int, ...], str], ...]


class SharedArrays:
    """Several NumPy arrays backed by a single ``SharedMemory`` block.

    The creating process owns the block and must call ``release()``; workers
    attach read/write views via ``attach_shared``.
    """

    _ALIGN = 64

    def __init__(self, arrays: dict[str, np.ndarray]):
        fields: list[tuple[str, int, tuple[int, ...], str]] = []
        offset = 0
        for name, arr in arrays.items():
            offset = -(-offset // self._ALIGN) * self._ALIGN
            fields.append((name, offset, tuple(arr.shape), arr.dtype.str))
            offset += arr.nbytes
        self._shm = shared_memory.SharedMemory(create=True, size=max(offset, 1))
        self.layout = SharedLayout(self._shm.name, tuple(fields))
        self.views = _views(self._shm, self.layout)
        for name, arr in arrays.items():
            np.copyto(self.views[name], arr)

    def release(self) -> None:
        self.views = {}
        self._shm.close()
        self._shm.unlink()


def _views(
    shm: shared_memory.SharedMemory, layout: SharedLayout
) -> dict[str, np.ndarray]:
    return {
        name: np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf, offset=offset)
        for name, offset, shape, dtype in layout.fields
    }


def attach_shared(
    layout: SharedLayout,
) -> tuple[shared_memory.SharedMemory, dict[str, np.ndarray]]:
    shm = shared_memory.SharedMemory(name=layout.shm_name)
    return shm, _views(shm, layout)


_POOL: ProcessPoolExecutor | None = None
_POOL_WORKERS = 0


def get_pool(workers: int) -> ProcessPoolExecutor:
    """Reuse one process pool across estimates so spawn cost is paid once."""
    global _POOL, _POOL_WORKERS
    if _POOL is None or _POOL_WORKERS != workers:
        shutdown_pool()
        _POOL = ProcessPoolExecutor(max_workers=workers)
        _POOL_WORKERS = workers
    return _POOL


def shutdown_pool() -> None:
    global _POOL, _POOL_WORKERS
    if _POOL is not None:
        _POOL.shutdown(wait=True, cancel_futures=True)
    _POOL = None
    _POOL_WORKERS = 0


atexit.register(shutdown_pool)


def _section_task(
    inputs: SharedLayout,
    outputs: SharedLayout,
    start: int,
    stop: int,
    kernel: Kernel,
) -> int:
    """Worker: compute rows for ``order[start:stop]`` straight into shared out."""
    in_shm, src = attach_shared(inputs)
    out_shm, dst = attach_shared(outputs)
    try:
        estimate_section_rows(
            src["flat_xy"],
            src["offsets"],
            src["counts"],
            src["order"][start:stop],
            src["kind"],
            src["thickness"],
            src["waste"],
            src["unit_price"],
            dst["rows"],
            kernel=kernel,
        )
        return stop - start
    finally:
        del src, dst
        in_shm.close()
        out_shm.close()


def section_chunks(
    section_ids: np.ndarray, n_workers: int
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Order spaces by section and split each section into worker-sized chunks.

    Returns the stable ordering plus ``(start, stop)`` ranges into it. A chunk
    never spans two sections, so each task is one independent piece of work.
    """
    order = np.argsort(section_ids, kind="stable").astype(np.int64)
    n = len(order)
    if n == 0:
        return order, []
    max_chunk = max(1, -(-n // max(1, n_workers)))
    sorted_ids = section_ids[order]
    boundaries = np.flatnonzero(np.diff(sorted_ids)) + 1
    starts = np.concatenate([[0], boundaries])
    stops = np.concatenate([boundaries, [n]])
    chunks: list[tuple[int, int]] = []
    for s0, s1 in zip(starts.tolist(), stops.tolist(), strict=True):
        for c0 in range(s0, s1, max_chunk):
            chunks.append((c0, min(c0 + max_chunk, s1)))
    return order, chunks


def compute_section_rows(
    packed: PackedPolygons,
    *,
    section_ids: np.ndarray,
    kind: np.ndarray,
    thickness: np.ndarray,
    waste: np.ndarray,
    unit_price: np.ndarray,
    parallel: bool = False,
    workers: int | None = None,
    kernel: Kernel = "auto",
    min_spaces_for_pool: int = 1_000,
) -> np.ndarray:
    """Per-space (N, 5) rows of area, perimeter, raw/extended qty, and cost.

    Serial: one in-process kernel call over all spaces. Parallel: spaces are
    grouped into estimate sections (one per assembly), inputs are copied once
    into shared memory, and pool workers write their rows into a shared output
    array, so only small (start, stop) ranges cross the process boundary.
    """
    kernel = resolve_kernel(kernel)
    n = packed.n_polygons
    rows = np.zeros((n, len(SECTION_COLS)), dtype=np.float64)
    if n == 0:
        return rows

    n_workers = workers if workers is not None else max(1, os.cpu_count() or 2)
    n_workers = max(1, min(n_workers, n))
    use_pool = parallel and n_workers > 1 and n >= min_spaces_for_pool

    if not use_pool:
        estimate_section_rows(
            packed.flat_xy,
            packed.offsets,
            packed.counts,
            np.arange(n, dtype=np.int64),
            kind,
            thickness,
            waste,
            unit_price,
            rows,
            kernel=kernel,
        )
        return rows

    order, chunks = section_chunks(np.asarray(section_ids), n_workers)
    inputs = SharedArrays(
        {
            "flat_xy": packed.flat_xy,
            "offsets": packed.offsets,
            "counts": packed.counts,
            "order": order,
            "kind": np.asarray(kind, dtype=np.int8),
            "thickness": np.asarray(thickness, dtype=np.float64),
            "waste": np.asarray(waste, dtype=np.float64),
            "unit_price": np.asarray(unit_price, dtype=np.float64),
        }
    )
    outputs = SharedArrays({"rows": rows})
    try:
        pool = get_pool(n_workers)
        futures = [
            pool.submit(_section_task, inputs.layout, outputs.layout, a, b, kernel)
            for a, b in chunks
        ]
        done = sum(f.result() for f in futures)
        if done != n:
            raise RuntimeError(f"section workers covered {done} of {n} spaces")
        np.copyto(rows, outputs.views["rows"])
    finally:
        inputs.release()
        outputs.release()
    return rows
