#pragma once
// Absolute homology of a finite union of closed cubes in R^3.
// Run-based companion to the CHomP relative-pair computation.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
using K = uint64_t;
using I = uint32_t;
constexpr I nil = UINT32_MAX;

struct Components {
  vector<I> parent;
  I count = 0;
  I add() {
    I i = parent.size();
    parent.push_back(i);
    ++count;
    return i;
  }
  I root(I i) {
    while (parent[i] != i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  }
  void join(I a, I b) {
    a = root(a);
    b = root(b);
    if (a != b) {
      parent[max(a, b)] = min(a, b);
      --count;
    }
  }
};
struct Run {
  int lo, hi;
  I id;
  I base = nil;
};
struct Line {
  int x, y;
  vector<Run> solid, air;
};

// Union adjacent column runs. Closed cubes touch at corners, but two
// complementary open regions connect only through an uncovered face.
void link_runs(const vector<Run> &a, const vector<Run> &b, Components &c, int gap) {
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    const auto &p = a[i], &q = b[j];
    if (p.lo <= q.hi + gap && q.lo <= p.hi + gap)
      c.join(p.id, q.id);
    if (p.hi <= q.hi)
      ++i;
    if (q.hi <= p.hi)
      ++j;
  }
}
struct Lattice {
  vector<Line> lines;
  vector<I> by_xy;
  I count = 0;
  Components cubes, voids;
  int nz;
  const Line *line(int x, int y) const {
    if (x < 0 || y < 0 || x >= nz || y >= nz)
      return nullptr;
    I i = by_xy[x * nz + y];
    return i == nil ? nullptr : &lines[i];
  }
  // A run is a contractible interval of successive z cubes. Store only runs
  // and xy offsets, even when the input is hundreds of millions of cubes.
  explicit Lattice(int n) : by_xy(n * n, nil), nz(n) {}
  void append(int x, int y, int a, int b) {
    if (K(count) + b - a + 1 >= nil)
      throw runtime_error("too many cubes");
    if (lines.empty() || x != lines.back().x || y != lines.back().y) {
      by_xy[x * nz + y] = lines.size();
      lines.push_back({x, y, {}, {}});
    }
    auto &s = lines.back().solid;
    if (!s.empty() && s.back().hi + 1 == a)
      s.back().hi = b;
    else
      s.push_back({a, b, cubes.add(), count});
    count += b - a + 1;
  }
  void finish() {
    // Exterior interval ID 0 joins both ends of every column.
    voids.add();
    for (auto &t : lines) {
      int start = -1;
      for (auto r : t.solid) {
        t.air.push_back({start, r.lo - 1, start == -1 ? 0 : voids.add()});
        start = r.hi + 1;
      }
      t.air.push_back({start, nz, 0});
    }
  }
  array<int64_t, 4> betti() {
    int64_t chi = 0;
    vector<pair<int, int>> intervals;
    auto runs = [&](initializer_list<const Line *> touching) {
      intervals.clear();
      for (auto t : touching)
        if (t)
          for (auto q : t->solid)
            intervals.emplace_back(q.lo, q.hi);
      sort(intervals.begin(), intervals.end());
      int end = -2, k = 0;
      for (auto [lo, hi] : intervals) {
        k += lo > end + 1;
        end = max(end, hi);
      }
      return k;
    };
    for (const auto &t : lines) {
      for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++) {
          if (!dx && !dy)
            continue;
          const auto *u = line(t.x + dx, t.y + dy);
          bool face = !dx || !dy;
          if (!u) {
            if (face)
              for (auto a : t.air)
                voids.join(a.id, 0);
          } else if (dx < 0 || (!dx && dy < 0)) {
            link_runs(t.solid, u->solid, cubes, 1);
            if (face)
              link_runs(t.air, u->air, voids, 0);
          }
        }
      // Euler integration over the xy projection. Each open grid
      // face, edge and vertex contributes +runs, -runs, +runs of
      // its vertical fiber respectively. Count each feature once.
      chi += t.solid.size();
      for (int sign : {-1, 1}) {
        auto a = line(t.x + sign, t.y), b = line(t.x, t.y + sign);
        if (!a || sign == 1)
          chi -= runs({&t, a});
        if (!b || sign == 1)
          chi -= runs({&t, b});
      }
      for (int i : {-1, 1})
        for (int j : {-1, 1}) {
          auto a = line(t.x + i, t.y), b = line(t.x, t.y + j), c = line(t.x + i, t.y + j);
          if ((i < 0 && (a || c)) || (j < 0 && b))
            continue;
          chi += runs({&t, a, b, c});
        }
    }
    // Alexander duality gives b2 = number of bounded complementary
    // components. A finite union of cubes in R^3 has b3 = 0.
    int64_t b0 = cubes.count, b2 = voids.count - 1;
    return {b0, b0 + b2 - chi, b2, 0};
  }
};
