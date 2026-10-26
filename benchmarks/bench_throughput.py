#!/usr/bin/env python3
"""Throughput benchmark: pure-Python serial vs C batch (+ parallel estimate).

Primary speedup is ``python_serial`` → ``c_batch`` (native shoelace kernel).
Also times end-to-end ``estimate_project`` serial vs parallel.

    python scripts/build_native.py
    python benchmarks/bench_throughput.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from engine import MaterialRule, ProjectEstimateRequest, Space, estimate_project
from engine.geometry import (
    has_cpp_kernels,
    polygon_area_numpy,
    polygon_area_python,
    polygon_areas_batch,
)
from engine.packing import pack_polygons
from engine.parallel import compute_areas_parallel


def make_regular_polygon(
    n_vertices: int, *, radius: float = 10.0, cx: float = 0.0, cy: float = 0.0
) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, n_vertices, endpoint=False)
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)
    return np.column_stack([xs, ys]).astype(np.float64)


def build_workload(n_spaces: int, n_vertices: int) -> list[np.ndarray]:
    return [
        make_regular_polygon(
            n_vertices, radius=5.0 + (i % 7), cx=float(i % 50), cy=float(i // 50)
        )
        for i in range(n_spaces)
    ]


def time_call(fn, repeats: int) -> float:
    fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats


def build_request(polygons: list[np.ndarray]) -> ProjectEstimateRequest:
    spaces = [
        Space(
            id=f"s{i}",
            name=f"S{i}",
            polygon=poly.tolist(),
            material_id="m0",
        )
        for i, poly in enumerate(polygons)
    ]
    return ProjectEstimateRequest(
        spaces=spaces,
        materials=[MaterialRule(id="m0", name="Flooring", unit_price=3.5)],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spaces", type=int, default=2_000)
    parser.add_argument("--vertices", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    polygons = build_workload(args.spaces, args.vertices)
    packed = pack_polygons(polygons)
    request = build_request(polygons)
    n = args.spaces

    def baseline_python() -> np.ndarray:
        return np.asarray([polygon_area_python(p) for p in polygons], dtype=np.float64)

    def numpy_serial() -> np.ndarray:
        return np.asarray([polygon_area_numpy(p) for p in polygons], dtype=np.float64)

    def c_batch() -> np.ndarray:
        return polygon_areas_batch(packed.flat_xy, packed.offsets, packed.counts)

    def parallel_areas() -> np.ndarray:
        return compute_areas_parallel(polygons, workers=args.workers)

    def estimate_serial():
        return estimate_project(request, parallel=False)

    def estimate_parallel():
        return estimate_project(request, parallel=True, workers=args.workers)

    t_python = time_call(baseline_python, args.repeats)
    t_numpy = time_call(numpy_serial, args.repeats)
    t_batch = time_call(c_batch, args.repeats)
    t_parallel_areas = time_call(parallel_areas, args.repeats)
    t_est_serial = time_call(estimate_serial, max(1, args.repeats // 2 or 1))
    t_est_parallel = time_call(estimate_parallel, max(1, args.repeats // 2 or 1))

    ref = numpy_serial()
    for label, arr in (
        ("python", baseline_python()),
        ("c_batch", c_batch()),
        ("parallel_areas", parallel_areas()),
    ):
        if not np.allclose(arr, ref, rtol=1e-9, atol=1e-9):
            raise SystemExit(f"mismatch vs numpy serial: {label}")

    serial_res = estimate_serial()
    parallel_res = estimate_parallel()
    if abs(serial_res.total_cost - parallel_res.total_cost) > 1e-6:
        raise SystemExit("estimate_project serial/parallel cost mismatch")

    kernel_speedup = t_python / t_batch if t_batch > 0 else float("inf")
    e2e_speedup = t_est_serial / t_est_parallel if t_est_parallel > 0 else float("inf")

    result = {
        "spaces": args.spaces,
        "vertices": args.vertices,
        "repeats": args.repeats,
        "cpp_kernels": has_cpp_kernels(),
        "seconds": {
            "python_serial": t_python,
            "numpy_serial": t_numpy,
            "c_batch": t_batch,
            "parallel_areas": t_parallel_areas,
            "estimate_serial": t_est_serial,
            "estimate_parallel": t_est_parallel,
        },
        "spaces_per_sec": {
            "python_serial": n / t_python,
            "c_batch": n / t_batch,
            "estimate_parallel": n / t_est_parallel,
        },
        "speedup_kernel_vs_python_serial": kernel_speedup,
        "speedup_estimate_parallel_vs_serial": e2e_speedup,
    }

    print("Construction estimating engine — throughput benchmark")
    print(f"  workload : {args.spaces} spaces × {args.vertices} vertices")
    print(f"  cpp built: {has_cpp_kernels()}")
    print(f"  python_serial     : {t_python*1e3:.2f} ms")
    print(f"  numpy_serial      : {t_numpy*1e3:.2f} ms")
    print(f"  c_batch           : {t_batch*1e3:.2f} ms")
    print(f"  parallel_areas    : {t_parallel_areas*1e3:.2f} ms")
    print(f"  estimate_serial   : {t_est_serial*1e3:.2f} ms")
    print(f"  estimate_parallel : {t_est_parallel*1e3:.2f} ms")
    print(f"  kernel speedup (python→c_batch): {kernel_speedup:.2f}x")
    print(f"  estimate speedup (serial→parallel): {e2e_speedup:.2f}x")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"  wrote {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
