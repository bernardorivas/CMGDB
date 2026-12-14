#pragma once
// Curvature bounds on the classical RK4 map for Lorenz (10,28,8/3).
// Domain [-32,32] x [-32,32] x [-8,56]. See README.md.
// Compile with ordinary IEEE binary64 arithmetic, no fast-math/reassociation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace lorenz_interval {
namespace detail {
static_assert(std::numeric_limits<double>::is_iec559, "IEEE binary64 required");
constexpr double eps = std::numeric_limits<double>::epsilon();
// Enlarge both endpoints by several ulps, including a floor for tiny values.
// All trajectory and derivative intervals in the tested range stay finite.
inline double guard(double a) { return 4 * eps * std::abs(a) + 1.e-280; }
inline double up(double a) { return a + guard(a); }
struct I {
  double lo = 0., hi = 0.;
  double mag() const { return std::max(std::abs(lo), std::abs(hi)); }
};
inline I outward(double a, double b) { return {a - guard(a), up(b)}; }
inline I operator+(I a, I b) { return outward(a.lo + b.lo, a.hi + b.hi); }
inline I operator-(I a, I b) { return outward(a.lo - b.hi, a.hi - b.lo); }
inline I operator*(double c, I a) { // all scalar coefficients here are positive
  return outward(c * a.lo, c * a.hi);
}
inline I operator*(I a, I b) {
  const double p = a.lo * b.lo, q = a.lo * b.hi, r = a.hi * b.lo, s = a.hi * b.hi;
  return outward(std::min(std::min(p, q), std::min(r, s)),
                 std::max(std::max(p, q), std::max(r, s)));
}
// v encloses both the real-polynomial and rounded stage values. e tracks
// an absolute bound for their difference at the same input. g and d are
// first derivatives and diagonal second derivatives of the real polynomial.
struct Jet {
  I v;
  double e = 0.;
  std::array<I, 3> g{}, d{};
  Jet() = default;
  explicit Jet(double a) : v{a, a} {}
  Jet(I range, int axis) : v(range) { g[axis] = {1., 1.}; }
};
inline Jet operator+(const Jet &a, const Jet &b) {
  Jet r;
  r.v = a.v + b.v;
  r.e = up(a.e + b.e + guard(r.v.mag()));
  for (int j = 0; j < 3; ++j) {
    r.g[j] = a.g[j] + b.g[j];
    r.d[j] = a.d[j] + b.d[j];
  }
  return r;
}
inline Jet operator-(const Jet &a, const Jet &b) {
  Jet r;
  r.v = a.v - b.v;
  r.e = up(a.e + b.e + guard(r.v.mag()));
  for (int j = 0; j < 3; ++j) {
    r.g[j] = a.g[j] - b.g[j];
    r.d[j] = a.d[j] - b.d[j];
  }
  return r;
}
inline Jet operator*(double c, const Jet &a) {
  Jet r;
  r.v = c * a.v;
  r.e = up(c * a.e + guard(r.v.mag()));
  for (int j = 0; j < 3; ++j) {
    r.g[j] = c * a.g[j];
    r.d[j] = c * a.d[j];
  }
  return r;
}
inline Jet operator*(const Jet &a, const Jet &b) {
  Jet r;
  r.v = a.v * b.v;
  r.e = up(a.e * b.v.mag() + b.e * a.v.mag() + guard(r.v.mag()));
  for (int j = 0; j < 3; ++j) {
    r.g[j] = a.g[j] * b.v + a.v * b.g[j];
    r.d[j] = a.d[j] * b.v + 2. * (a.g[j] * b.g[j]) + a.v * b.d[j];
  }
  return r;
}
using State = std::array<Jet, 3>;
inline State rhs(const State &p) {
  return {10. * (p[1] - p[0]), p[0] * (Jet(28.) - p[2]) - p[1], p[0] * p[1] - (8. / 3.) * p[2]};
}
inline State add(const State &p, double t, const State &v) {
  return {p[0] + t * v[0], p[1] + t * v[1], p[2] + t * v[2]};
}
inline void step(State &p) {
  constexpr double h = .00125;
  const State a = rhs(p), b = rhs(add(p, .5 * h, a)), c = rhs(add(p, .5 * h, b)),
              d = rhs(add(p, h, c));
  for (int j = 0; j < 3; ++j)
    p[j] = p[j] + (h / 6.) * (a[j] + 2. * b[j] + 2. * c[j] + d[j]);
}
struct Entry {
  std::array<double, 3> curve, round;
};
inline Entry evaluate(int x, int y, int z, int blocks, int steps) {
  const double w = 64. / blocks;
  auto axis = [&](int k, int i) {
    double l = (i == 2 ? -8. : -32.) + k * w;
    return Jet(I{l, l + w}, i);
  };
  State p = {axis(x, 0), axis(y, 1), axis(z, 2)};
  for (int k = 0; k < steps; ++k)
    step(p);
  Entry result;
  for (int j = 0; j < 3; ++j) {
    const auto &t = p[j];
    result.curve[j] = up((t.d[0].mag() + t.d[1].mag() + t.d[2].mag()) / 6.);
    result.round[j] = up(2. * t.e + 1.e-12);
    if (!std::isfinite(result.curve[j]) || !std::isfinite(result.round[j]))
      throw std::overflow_error("Lorenz bounds overflowed. Increase blocks.");
  }
  return result;
}
} // namespace detail

class MarginGrid {
  int blocks_;
  std::vector<detail::Entry> table_;
  std::size_t index(int x, int y, int z) const {
    return (std::size_t(x) * blocks_ + y) * blocks_ + z;
  }

public:
  // Coarse cells must nest inside a single block. e.g. blocks=16, n>=16 dyadic.
  explicit MarginGrid(int steps, int blocks = 16) : blocks_(blocks) {
    if (blocks < 1 || blocks > 128 || (blocks & (blocks - 1)) || steps < 1 || steps > 80)
      throw std::invalid_argument(
          "Lorenz interval grid expects 1..80 steps and a dyadic block count <=128.");
    table_.resize(std::size_t(blocks) * blocks * blocks);
    for (int x = 0; x < blocks; ++x)
      for (int y = 0; y < blocks; ++y)
        for (int z = 0; z < blocks; ++z)
          table_[index(x, y, z)] = detail::evaluate(x, y, z, blocks, steps);
  }
  // Add/subtract this in physical units at every pruning level. Leave the
  // requested final vertex-only graph unpadded. ix,iy,iz are in [0,n).
  std::array<double, 3> margin(int ix, int iy, int iz, int n) const {
    if (n < blocks_ || n > (1 << 22) || (n & (n - 1)))
      throw std::invalid_argument("n must be dyadic, at least the block count and <=2^22.");
    const unsigned lg = __builtin_ctz(static_cast<unsigned>(n));
    const unsigned shift = lg - __builtin_ctz(static_cast<unsigned>(blocks_));
    const auto &c = table_[index(ix >> shift, iy >> shift, iz >> shift)];
    double w = 64. / n;
    double levels = 23. - lg;
    return {w * w * c.curve[0] + levels * c.round[0], w * w * c.curve[1] + levels * c.round[1],
            w * w * c.curve[2] + levels * c.round[2]};
  }
};
} // namespace lorenz_interval
