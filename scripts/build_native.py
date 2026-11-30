#!/usr/bin/env python3
"""Compile engine/native/shoelace.cpp into a platform shared library."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine" / "native" / "shoelace.cpp"
OUT_DIR = ROOT / "engine" / "native"


def library_name() -> str:
    system = platform.system()
    if system == "Darwin":
        return "libshoelace.dylib"
    if system == "Windows":
        return "shoelace.dll"
    return "libshoelace.so"


def build() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / library_name()
    system = platform.system()
    default_cxx = "clang++" if system == "Darwin" else "c++"
    cxx = os.environ.get("CXX") or default_cxx

    if system == "Darwin":
        cmd = [
            cxx,
            "-dynamiclib",
            "-O3",
            "-std=c++17",
            "-fPIC",
            str(SRC),
            "-o",
            str(out),
            "-lm",
        ]
    elif system == "Windows":
        cmd = [cxx, "-shared", "-O3", "-std=c++17", str(SRC), "-o", str(out)]
    else:
        cmd = [
            cxx,
            "-shared",
            "-O3",
            "-std=c++17",
            "-fPIC",
            str(SRC),
            "-o",
            str(out),
            "-lm",
        ]

    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)
    print("Wrote", out)
    return out


def main() -> int:
    if not SRC.is_file():
        print(f"missing source: {SRC}", file=sys.stderr)
        return 1
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
