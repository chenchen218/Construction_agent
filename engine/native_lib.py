"""ctypes loader for the compiled shoelace shared library."""

from __future__ import annotations

import ctypes
import platform
from pathlib import Path

import numpy as np

_LIB = None
_LOAD_ERROR: str | None = None


def _candidate_paths() -> list[Path]:
    here = Path(__file__).resolve().parent / "native"
    system = platform.system()
    names = []
    if system == "Darwin":
        names = ["libshoelace.dylib"]
    elif system == "Windows":
        names = ["shoelace.dll"]
    else:
        names = ["libshoelace.so"]
    return [here / n for n in names]


def load_library():
    """Return the loaded ctypes CDLL, or None if unavailable."""
    global _LIB, _LOAD_ERROR
    if _LIB is not None:
        return _LIB
    if _LOAD_ERROR is not None:
        return None

    for path in _candidate_paths():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            lib.shoelace_polygon_area.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int64,
            ]
            lib.shoelace_polygon_area.restype = ctypes.c_double
            lib.shoelace_polygon_areas_batch.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.shoelace_polygon_areas_batch.restype = ctypes.c_int
            lib.polygon_perimeters_batch.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.polygon_perimeters_batch.restype = ctypes.c_int
            lib.estimate_section_batch.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int8),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.estimate_section_batch.restype = ctypes.c_int
            _LIB = lib
            return _LIB
        except OSError as exc:  # pragma: no cover
            _LOAD_ERROR = str(exc)
            return None

    _LOAD_ERROR = "shared library not found; run: python scripts/build_native.py"
    return None


def cpp_polygon_area(coords: np.ndarray) -> float:
    lib = load_library()
    if lib is None:
        raise RuntimeError(_LOAD_ERROR or "native library unavailable")
    arr = np.ascontiguousarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("coords must be an (N, 2) array")
    n = arr.shape[0]
    ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    area = float(lib.shoelace_polygon_area(ptr, ctypes.c_int64(n)))
    if area < 0.0:
        raise ValueError("polygon needs at least 3 vertices")
    return area


def cpp_polygon_areas_batch(
    flat_xy: np.ndarray, offsets: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    lib = load_library()
    if lib is None:
        raise RuntimeError(_LOAD_ERROR or "native library unavailable")
    flat = np.ascontiguousarray(flat_xy, dtype=np.float64).reshape(-1)
    off = np.ascontiguousarray(offsets, dtype=np.int64).reshape(-1)
    cnt = np.ascontiguousarray(counts, dtype=np.int64).reshape(-1)
    out = np.empty(off.shape[0], dtype=np.float64)
    rc = lib.shoelace_polygon_areas_batch(
        flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_int64(off.shape[0]),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise ValueError(f"batch shoelace failed with code {rc}")
    return out


def _f64(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i64(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def cpp_polygon_perimeters_batch(
    flat_xy: np.ndarray, offsets: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    lib = load_library()
    if lib is None:
        raise RuntimeError(_LOAD_ERROR or "native library unavailable")
    flat = np.ascontiguousarray(flat_xy, dtype=np.float64).reshape(-1)
    off = np.ascontiguousarray(offsets, dtype=np.int64).reshape(-1)
    cnt = np.ascontiguousarray(counts, dtype=np.int64).reshape(-1)
    out = np.empty(off.shape[0], dtype=np.float64)
    rc = lib.polygon_perimeters_batch(
        _f64(flat), _i64(off), _i64(cnt), ctypes.c_int64(off.shape[0]), _f64(out)
    )
    if rc != 0:
        raise ValueError(f"batch perimeter failed with code {rc}")
    return out


def cpp_estimate_section(
    flat_xy: np.ndarray,
    offsets: np.ndarray,
    counts: np.ndarray,
    idx: np.ndarray,
    kind: np.ndarray,
    thickness: np.ndarray,
    waste: np.ndarray,
    unit_price: np.ndarray,
    out: np.ndarray,
) -> None:
    """Fill ``out[idx]`` rows in place (``out`` must be C-contiguous (N, 5))."""
    lib = load_library()
    if lib is None:
        raise RuntimeError(_LOAD_ERROR or "native library unavailable")
    if out.dtype != np.float64 or not out.flags.c_contiguous or out.shape[1] != 5:
        raise ValueError("out must be a C-contiguous float64 (N, 5) array")
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    kind = np.ascontiguousarray(kind, dtype=np.int8)
    rc = lib.estimate_section_batch(
        _f64(np.ascontiguousarray(flat_xy, dtype=np.float64)),
        _i64(np.ascontiguousarray(offsets, dtype=np.int64)),
        _i64(np.ascontiguousarray(counts, dtype=np.int64)),
        _i64(idx),
        ctypes.c_int64(idx.shape[0]),
        kind.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        _f64(np.ascontiguousarray(thickness, dtype=np.float64)),
        _f64(np.ascontiguousarray(waste, dtype=np.float64)),
        _f64(np.ascontiguousarray(unit_price, dtype=np.float64)),
        _f64(out),
    )
    if rc != 0:
        raise ValueError(f"estimate section kernel failed with code {rc}")
