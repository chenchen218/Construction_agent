"""Property-based tests for polygon_area (Hypothesis)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine.geometry import polygon_area

# Axis-aligned rectangles keep properties simple and numerically stable.
rects = st.tuples(
    st.floats(min_value=-50, max_value=50, allow_nan=False, allow_infinity=False),
    st.floats(min_value=-50, max_value=50, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.01, max_value=50, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.01, max_value=50, allow_nan=False, allow_infinity=False),
).map(lambda t: (t[0], t[1], t[0] + t[2], t[1] + t[3]))


def _rect_coords(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


@given(rects)
@settings(max_examples=80)
def test_area_non_negative(rect):
    x0, y0, x1, y1 = rect
    area = polygon_area(_rect_coords(x0, y0, x1, y1))
    assert area >= 0.0
    assert area == pytest.approx(abs(x1 - x0) * abs(y1 - y0), rel=1e-12, abs=1e-9)


@given(rects)
@settings(max_examples=80)
def test_area_invariant_under_vertex_reversal(rect):
    coords = _rect_coords(*rect)
    forward = polygon_area(coords)
    reversed_coords = coords[::-1].copy()
    assert polygon_area(reversed_coords) == pytest.approx(forward, rel=1e-12, abs=1e-9)


@given(
    rects,
    st.floats(min_value=-100, max_value=100, allow_nan=False, allow_infinity=False),
    st.floats(min_value=-100, max_value=100, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=80)
def test_area_invariant_under_translation(rect, dx, dy):
    coords = _rect_coords(*rect)
    base = polygon_area(coords)
    shifted = coords + np.asarray([dx, dy], dtype=float)
    assert polygon_area(shifted) == pytest.approx(base, rel=1e-12, abs=1e-9)


@given(
    rects,
    st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=80)
def test_area_scales_with_square_of_scale(rect, scale):
    coords = _rect_coords(*rect)
    base = polygon_area(coords)
    scaled = coords * scale
    assert polygon_area(scaled) == pytest.approx(
        base * scale * scale, rel=1e-9, abs=1e-9
    )


@given(st.integers(min_value=0, max_value=3), rects)
@settings(max_examples=80)
def test_area_invariant_under_cyclic_rotation(shift, rect):
    coords = _rect_coords(*rect)
    base = polygon_area(coords)
    rolled = np.roll(coords, shift=shift, axis=0)
    assert polygon_area(rolled) == pytest.approx(base, rel=1e-12, abs=1e-9)
