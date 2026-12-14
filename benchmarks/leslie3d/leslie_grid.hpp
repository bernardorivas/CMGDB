#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <utility>
#include <vector>
namespace leslie3 {
using namespace std;
using K = uint64_t;
using I = uint32_t;
// Internally x varies fastest, to put horizontal runs in one page.
// The files are lexicographic in (x,y,z) and store a single 64-bit ID.
constexpr int stride = 21;
constexpr K mask = (K(1) << stride) - 1;
constexpr I nil = UINT32_MAX;
constexpr K one = K(1) << 60;
constexpr double ext[3] = {110, 77, 54};
constexpr double theta[3] = {28.9, 29.8, 22};
struct Range {
  I a, b;
};
struct Rect {
  Range x, y, z;
};
inline K volume(const Rect &r) {
  return K(r.x.b + 1 - r.x.a) * (r.y.b + 1 - r.y.a) * (r.z.b + 1 - r.z.a);
}
struct Grid {
  I n[3];
  int bits[3];
  double h[3];
  vector<Range> yout, zout;
  // Inclusive intersection with CMGDB TreeGrid's normalized 60-bit
  // boundaries and tolerance, specialized to the absorbing box.
  Range cover(int j, double lo, double hi) const {
    auto left = max<int64_t>(0, int64_t((lo / ext[j]) * one) - 1025);
    auto right = min<int64_t>(one - 1, int64_t((hi / ext[j]) * one) + 1024);
    return {I(left >> (60 - bits[j])), I(right >> (60 - bits[j]))};
  }
  explicit Grid(int d) {
    for (int i = 0; i < 3; i++) {
      bits[i] = (d + 2 - i) / 3;
      n[i] = 1u << bits[i];
      h[i] = ext[i] / n[i];
    }
    for (I i = 0; i < n[0]; i++)
      yout.push_back(cover(1, .7 * (i * h[0]), .7 * ((i + 1) * h[0])));
    for (I i = 0; i < n[1]; i++)
      zout.push_back(cover(2, .7 * (i * h[1]), .7 * ((i + 1) * h[1])));
  }
  K export_id(K k) const {
    return (((k & mask) * n[1] + ((k >> stride) & mask)) * n[2] + (k >> (2 * stride)));
  }
  Rect image(K k, bool outer) const {
    I ix = (k & mask), iy = ((k >> stride) & mask), iz = k >> (2 * stride);
    double a[3] = {ix * h[0], iy * h[1], iz * h[2]};
    auto w = [](double x, double y, double z) { return 28.9 * x + 29.8 * y + 22 * z; };
    auto f = [&](double x, double y, double z) { return w(x, y, z) * exp(-.1 * (x + y + z)); };
    double lo = f(a[0], a[1], a[2]), hi = f(a[0] + h[0], a[1] + h[1], a[2] + h[2]);
    if (hi < lo)
      swap(hi, lo);
    // Away from the critical slab the function is monotone on all axes.
    if (w(a[0], a[1], a[2]) <= 298.00001 && w(a[0] + h[0], a[1] + h[1], a[2] + h[2]) >= 219.99999) {
      for (int c = 0; c < 8; ++c) {
        double x = a[0] + (c & 1) * h[0], y = a[1] + ((c >> 1) & 1) * h[1],
               z = a[2] + (c >> 2) * h[2];
        double u = f(x, y, z);
        lo = min(lo, u);
        hi = max(hi, u);
        // Distinct fertilities make simultaneous stationary partials
        // impossible. Interior extrema on edges satisfy W=10*theta.
        if (outer)
          for (int j = 0; j < 3; j++)
            if (!(c & (1 << j))) {
              double t = 10 - w(x, y, z) / theta[j];
              if (t > 0 && t < h[j])
                hi = max(hi, 10 * theta[j] * exp(-.1 * (x + y + z + t)));
            }
      }
    }
    double eps = outer ? 1.e-10 : 0.;
    return {cover(0, lo - eps, hi + eps), yout[ix], zout[iy]};
  }
};
} // namespace leslie3
