/* Hot-path shoelace kernels (compiled as C++ with C headers + extern "C").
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

}  // extern "C"
