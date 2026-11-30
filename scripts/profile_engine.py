#!/usr/bin/env python3
"""cProfile ``estimate_project`` on the benchmark workload and write reports.

    python scripts/profile_engine.py --out-dir reports/profile

Writes ``estimate_<mode>.prof`` (load with snakeviz / pstats) and a
human-readable ``estimate_<mode>.txt`` top-N table per mode.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.bench_throughput import build_request, build_workload  # noqa: E402
from engine import estimate_project  # noqa: E402
from engine.parallel import shutdown_pool  # noqa: E402

MODES = {
    "python_serial": dict(kernel="python"),
    "native_serial": dict(kernel="auto"),
    "native_parallel": dict(kernel="auto", parallel=True),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spaces", type=int, default=5_000)
    parser.add_argument("--vertices", type=int, default=128)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "profile")
    args = parser.parse_args()

    request = build_request(build_workload(args.spaces, args.vertices))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for mode, kwargs in MODES.items():
        estimate_project(request, **kwargs)  # warm caches / process pool
        profiler = cProfile.Profile()
        profiler.enable()
        estimate_project(request, **kwargs)
        profiler.disable()

        prof_path = args.out_dir / f"estimate_{mode}.prof"
        profiler.dump_stats(prof_path)
        buf = io.StringIO()
        stats = pstats.Stats(profiler, stream=buf).sort_stats("cumulative")
        buf.write(f"# estimate_project {mode}: {args.spaces} spaces × "
                  f"{args.vertices} vertices\n")
        stats.print_stats(args.top)
        (args.out_dir / f"estimate_{mode}.txt").write_text(buf.getvalue())
        print(f"{mode}: {stats.total_tt * 1e3:.1f} ms → {prof_path}")

    shutdown_pool()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
