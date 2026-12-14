#pragma once
#include "data.hpp"

// Heuristics for finding a small acyclic enlargement. Correctness does
// not rely on a local move preserving or killing any particular cycle.
template <class F> void gaps(Data &d, const Lattice &mesh, int gap, F f) {
  for (auto &t : mesh.lines) {
    for (auto &q : t.air)
      if (q.lo >= 0 && q.hi < d.n && q.hi - q.lo + 1 == gap)
        f(t.x, t.y, q.lo, 2);
    for (int dx = 0; dx <= 1; ++dx) {
      int dy = 1 - dx;
      auto a = mesh.line(t.x + dx, t.y + dy),
           b = mesh.line(t.x + (gap + 1) * dx, t.y + (gap + 1) * dy);
      if (!b)
        continue;
      for (auto p : t.solid)
        for (auto q : b->solid) {
          int z = max(p.lo, q.lo), end = min(p.hi, q.hi);
          if (a)
            for (auto s : a->solid) {
              if (z > end)
                break;
              if (s.hi < z)
                continue;
              while (z <= end && z < s.lo)
                f(t.x + dx, t.y + dy, z++, dy);
              z = max(z, s.hi + 1);
            }
          while (z <= end)
            f(t.x + dx, t.y + dy, z++, dy);
        }
    }
  }
}
void heal(Data &d, const Lattice &mesh, unordered_set<K> &extra) {
  vector<K> work;
  gaps(d, mesh, 1, [&](int x, int y, int z, int) { work.push_back(d.id(x, y, z)); });
  auto solid = [&](int x, int y, int z) {
    return d.has(x, y, z, mesh) || extra.count(d.id(x, y, z));
  };
  // With an occupied cube on either side of a gap, at least
  // one other neighbouring cube touching both sides connects them.
  auto qualifies = [&](int x, int y, int z) {
    for (int axis = 0; axis < 3; axis++) {
      auto around = [&](int i, int j, int k) {
        int q[3];
        q[axis] = i;
        q[(axis + 1) % 3] = j;
        q[(axis + 2) % 3] = k;
        return solid(x + q[0], y + q[1], z + q[2]);
      };
      if (!around(-1, 0, 0) || !around(1, 0, 0))
        continue;
      for (int j = -1; j <= 1; j++)
        for (int k = -1; k <= 1; k++)
          if ((j || k) && around(0, j, k))
            return true;
    }
    return false;
  };
  auto neighbours = [&](int x, int y, int z) {
    for (int a = x - 1; a <= x + 1; a++)
      for (int b = y - 1; b <= y + 1; b++)
        for (int c = z - 1; c <= z + 1; c++)
          if (min({a, b, c}) > 0 && max({a, b, c}) < d.n - 1 && !solid(a, b, c))
            work.push_back(d.id(a, b, c));
  };
  for (auto t : extra) {
    auto [x, y, z] = d.xyz(t);
    neighbours(x, y, z);
  }
  for (size_t i = 0; i < work.size(); i++) {
    K t = work[i];
    auto [x, y, z] = d.xyz(t);
    if (solid(x, y, z) || !qualifies(x, y, z))
      continue;
    extra.insert(t);
    neighbours(x, y, z);
  }
}
void bridge(Data &d, const Lattice &mesh, unordered_set<K> &extra, int width) {
  vector<pair<K, int>> work;
  gaps(d, mesh, width,
       [&](int x, int y, int z, int axis) { work.emplace_back(d.id(x, y, z), axis); });
  auto solid = [&](int x, int y, int z) {
    return d.has(x, y, z, mesh) || extra.count(d.id(x, y, z));
  };
  for (auto [id, axis] : work) {
    auto [x, y, z] = d.xyz(id);
    auto key = [&](int i, int j, int k) {
      int q[3];
      q[axis] = i;
      q[(axis + 1) % 3] = j;
      q[(axis + 2) % 3] = k;
      return d.id(x + q[0], y + q[1], z + q[2]);
    };
    auto near = [&](int i, int j, int k) {
      auto [x, y, z] = d.xyz(key(i, j, k));
      return solid(x, y, z);
    };
    // A vertex in each transverse section must touch occupied
    // neighbours along the whole gap. Track its four possible positions.
    int common = 15;
    for (int i = 0; i < width && common; i++) {
      if (near(i, 0, 0)) {
        common = 0;
        break;
      }
      int mask = 0;
      for (int c = 0; c < 4; c++) {
        int j = 2 * (c & 1) - 1, k = (c & 2) - 1;
        if (near(i, j, 0) || near(i, 0, k) || near(i, j, k))
          mask |= 1 << c;
      }
      common &= mask;
    }
    if (common)
      for (int i = 0; i < width; i++)
        extra.insert(key(i, 0, 0));
  }
}

vector<K> generate(Data &d, Lattice &S) {
  vector<K> extra;
  unique_ptr<Lattice> T;
  for (int width = 1; width <= 3; width++) {
    unordered_set<K> added;
    if (width > 1)
      bridge(d, T ? *T : S, added, width);
    heal(d, T ? *T : S, added);
    extra.insert(extra.end(), added.begin(), added.end());
    sort(extra.begin(), extra.end());
    T.reset();
    T = make_unique<Lattice>(d.extend(S, extra));
    auto b = T->betti();
    if (!b[1]) {
      // Fill bounded components of the complement.
      for (auto &line : T->lines)
        for (auto &r : line.air)
          if (T->voids.root(r.id) != 0)
            for (int z = r.lo; z <= r.hi; z++)
              extra.push_back(d.id(line.x, line.y, z));
      sort(extra.begin(), extra.end());
      return extra;
    }
  }
  throw runtime_error("witness search still has tunnels");
}
