#pragma once
#include "../flow.hpp"
#include "data.hpp"

// The same 60-bit inclusive cover and RK4 parameters as the unpadded
// graph sweep. Reject any box that needs domain clipping.
struct Box {
  int low[3], high[3];
  explicit Box(const Point *p, int n) {
    Point lo = p[0], hi = p[0];
    for (int i = 1; i < 8; i++) {
      lo.x = min(lo.x, p[i].x);
      lo.y = min(lo.y, p[i].y);
      lo.z = min(lo.z, p[i].z);
      hi.x = max(hi.x, p[i].x);
      hi.y = max(hi.y, p[i].y);
      hi.z = max(hi.z, p[i].z);
    }
    for (int i = 0; i < 8; i++)
      if (!isfinite(p[i].x) || !isfinite(p[i].y) || !isfinite(p[i].z))
        throw runtime_error("nonfinite corner");
    double a[] = {lo.x, lo.y, lo.z}, b[] = {hi.x, hi.y, hi.z}, orig[] = {-32, -32, -8};
    for (int i = 0; i < 3; i++) {
      double x = (a[i] - orig[i]) / 64., y = (b[i] - orig[i]) / 64.;
      if (x < 0 || y > 1)
        throw runtime_error("clipped image");
      constexpr int64_t scale = int64_t(1) << 60;
      low[i] = max<int64_t>(0, int64_t(x * scale) - 1025) / (scale / n);
      high[i] = min<int64_t>(scale - 1, int64_t(y * scale) + 1024) / (scale / n);
    }
  }
};

struct Certificate {
  const Data &d;
  const Lattice &S;
  unordered_map<K, int> depth;
  Certificate(const Data &d, const Lattice &S) : d(d), S(S) {}

  // Every path through the FULL rectangles must hit S. Mark active
  // recursion nodes -1 so a cycle can never yield a certificate.
  int reaches(K t, int lev = 0) {
    auto [x, y, z] = d.xyz(t);
    if (d.has(x, y, z, S))
      return 0;
    auto [it, ok] = depth.emplace(t, -1);
    if (!ok) {
      if (it->second < 0)
        throw runtime_error("cycle outside S");
      return it->second;
    }
    if (depth.size() > 4000000 || lev > 1024)
      throw runtime_error("search limit");
    double w = 64.0 / d.n;
    Point p[8];
    int next = 0;
    for (int i = x; i <= x + 1; i++)
      for (int j = y; j <= y + 1; j++)
        for (int k = z; k <= z + 1; k++)
          p[next++] = flow({-32 + w * i, -32 + w * j, -8 + w * k}, d.steps);
    Box b(p, d.n);
    int worst = 0;
    for (int i = b.low[0]; i <= b.high[0]; ++i)
      for (int j = b.low[1]; j <= b.high[1]; ++j)
        for (int k = b.low[2]; k <= b.high[2]; ++k)
          worst = max(worst, reaches(d.id(i, j, k), lev + 1));
    return depth[t] = worst + 1;
  }

  // Check F(S) = S independently. Compute the corner samples once on
  // two successive x planes, then discard them. A target run can certify
  // all z successors at once. Incoming bits check S is covered.
  K closure() const {
    I n = d.n, q = n + 1, plane = q * q;
    vector<Point> points(2ull * plane);
    vector<I> mark(plane, nil), slots;
    vector<K> seen((K(S.count) + 63) / 64);
    K edges = 0;
    double w = 64. / n;
    size_t a = 0, b = 0;
    for (I x = 0; x <= n; x++) {
      size_t c = b;
      while (c < S.lines.size() && I(S.lines[c].x) == x)
        ++c;
      slots.clear();
      for (size_t j = a; j < c; j++) {
        auto &line = S.lines[j];
        for (auto r : line.solid)
          for (I y = line.y; y <= I(line.y + 1); y++)
            for (int z = r.lo; z <= r.hi + 1; z++) {
              I pos = y * q + z;
              if (mark[pos] != x) {
                mark[pos] = x;
                slots.push_back(pos);
              }
            }
      }
      Point *now = points.data() + (x & 1) * plane, *prev = points.data() + ((x + 1) & 1) * plane;
      constexpr I batch = 1024;
      alignas(64) double u[batch], v[batch], z[batch];
      for (I j = 0; j < slots.size(); j += batch) {
        I len = min<I>(batch, slots.size() - j);
        for (I i = 0; i < len; i++) {
          u[i] = -32 + w * x;
          v[i] = -32 + w * (slots[j + i] / q);
          z[i] = -8 + w * (slots[j + i] % q);
        }
        for (int k = 0; k < d.steps; k++) {
#pragma omp simd
          for (I i = 0; i < len; i++) {
            Point p = flow({u[i], v[i], z[i]}, 1);
            u[i] = p.x;
            v[i] = p.y;
            z[i] = p.z;
          }
        }
        for (I i = 0; i < len; i++)
          now[slots[j + i]] = {u[i], v[i], z[i]};
      }
      for (size_t j = a; j < b; j++) {
        auto &line = S.lines[j];
        for (auto r : line.solid)
          for (int l = r.lo; l <= r.hi; l++) {
            I t = line.y * q + l;
            Point p[] = {prev[t], prev[t + 1], prev[t + q], prev[t + q + 1],
                         now[t],  now[t + 1],  now[t + q],  now[t + q + 1]};
            Box image(p, n);
            for (int i = image.low[0]; i <= image.high[0]; i++)
              for (int h = image.low[1]; h <= image.high[1]; h++) {
                auto line2 = S.line(i, h);
                int lo = image.low[2], hi = image.high[2];
                bool contained = false;
                if (line2)
                  for (auto r2 : line2->solid) {
                    if (r2.lo > lo)
                      break;
                    if (r2.hi < hi)
                      continue;
                    contained = true;
                    edges += hi - lo + 1;
                    for (int k = lo; k <= hi; k++) {
                      I cell = r2.base + (k - r2.lo);
                      seen[cell / 64] |= K(1) << (cell % 64);
                    }
                    break;
                  }
                if (!contained)
                  throw runtime_error("not closed");
              }
          }
      }
      a = b;
      b = c;
    }
    for (I i = 0; i < S.count; i++)
      if (!(seen[i / 64] & (K(1) << (i % 64))))
        throw runtime_error("S not covered");
    return edges;
  }
};
