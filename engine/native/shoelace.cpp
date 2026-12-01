/* Hot-path geometry kernels (compiled as C++ with C headers + extern "C"):
 * shoelace area, perimeter, and a fused per-section quantity/cost kernel.
 *
 * Uses C standard headers so the library still builds on toolchains where
 * the C++ STL headers (cmath/cstddef) are incomplete, while remaining a
 * C++ translation unit for the native geometry kernel.
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define SHOELACE_API __declspec(dllexport)
#else
#define SHOELACE_API __attribute__((visibility("default")))
#endif

extern "C" {

SHOELACE_API double shoelace_polygon_area(const double *xy, int64_t n) {
  if (xy == NULL || n < 3) {
    return -1.0;
  }
  double acc = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t j = (i + 1) % n;
    const double x0 = xy[2 * i];
    const double y0 = xy[2 * i + 1];
    const double x1 = xy[2 * j];
    const double y1 = xy[2 * j + 1];
    acc += x0 * y1 - x1 * y0;
  }
  return 0.5 * fabs(acc);
}

SHOELACE_API int shoelace_polygon_areas_batch(
    const double *flat_xy,
    const int64_t *offsets,
    const int64_t *counts,
    int64_t n_poly,
    double *out_areas) {
  if (flat_xy == NULL || offsets == NULL || counts == NULL || out_areas == NULL) {
    return -1;
  }
  for (int64_t i = 0; i < n_poly; ++i) {
    const int64_t start = offsets[i];
    const int64_t n = counts[i];
    if (start < 0 || n < 3) {
      return -2;
    }
    const double area = shoelace_polygon_area(flat_xy + start * 2, n);
    if (area < 0.0) {
      return -3;
    }
    out_areas[i] = area;
  }
  return 0;
}

SHOELACE_API double polygon_perimeter(const double *xy, int64_t n) {
  if (xy == NULL || n < 2) {
    return -1.0;
  }
  double acc = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t j = (i + 1) % n;
    const double dx = xy[2 * j] - xy[2 * i];
    const double dy = xy[2 * j + 1] - xy[2 * i + 1];
    acc += sqrt(dx * dx + dy * dy);
  }
  return acc;
}

SHOELACE_API int polygon_perimeters_batch(
    const double *flat_xy,
    const int64_t *offsets,
    const int64_t *counts,
    int64_t n_poly,
    double *out_perimeters) {
  if (flat_xy == NULL || offsets == NULL || counts == NULL ||
      out_perimeters == NULL) {
    return -1;
  }
  for (int64_t i = 0; i < n_poly; ++i) {
    const int64_t start = offsets[i];
    const int64_t n = counts[i];
    if (start < 0 || n < 3) {
      return -2;
    }
    out_perimeters[i] = polygon_perimeter(flat_xy + start * 2, n);
  }
  return 0;
}

/* Fused per-space quantity + cost kernel for one estimate section.
 *
 * For each space index idx[k], writes one row of ``out`` (row-major, stride
 * ESTIMATE_OUT_COLS): plan area, perimeter, raw quantity, extended quantity
 * (raw × (1 + waste)), cost (extended × unit price). ``kind`` is 0 for area
 * materials and 1 for volume materials (raw = area × thickness).
 */
#define ESTIMATE_OUT_COLS 5

SHOELACE_API int estimate_section_batch(
    const double *flat_xy,
    const int64_t *offsets,
    const int64_t *counts,
    const int64_t *idx,
    int64_t n_idx,
    const int8_t *kind,
    const double *thickness,
    const double *waste,
    const double *unit_price,
    double *out) {
  if (flat_xy == NULL || offsets == NULL || counts == NULL || idx == NULL ||
      kind == NULL || thickness == NULL || waste == NULL ||
      unit_price == NULL || out == NULL) {
    return -1;
  }
  for (int64_t k = 0; k < n_idx; ++k) {
    const int64_t i = idx[k];
    if (i < 0) {
      return -2;
    }
    const int64_t start = offsets[i];
    const int64_t n = counts[i];
    if (start < 0 || n < 3) {
      return -2;
    }
    const double *xy = flat_xy + start * 2;
    const double area = shoelace_polygon_area(xy, n);
    const double perimeter = polygon_perimeter(xy, n);
    const double raw = kind[i] == 1 ? area * thickness[i] : area;
    const double extended = raw * (1.0 + waste[i]);
    double *row = out + i * ESTIMATE_OUT_COLS;
    row[0] = area;
    row[1] = perimeter;
    row[2] = raw;
    row[3] = extended;
    row[4] = extended * unit_price[i];
  }
  return 0;
}

}  // extern "C"
