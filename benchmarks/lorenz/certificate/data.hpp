#pragma once
#include "topology.hpp"

struct Data {
  int n, steps;
  K id(int x, int y, int z) const { return (K(x) * n + y) * n + z; }
  array<int, 3> xyz(K i) const { return {int(i / n / n), int(i / n % n), int(i % n)}; }
  bool has(int x, int y, int z, const Lattice &l) const {
    auto p = l.line(x, y);
    if (!p)
      return false;
    for (auto &r : p->solid) {
      if (r.lo > z)
        return false;
      if (r.hi >= z)
        return true;
    }
    return false;
  }

  // Read strict x-major order, z fastest. Reject contact with the
  // domain boundary here and independently check image clipping later.
  template <class Fn> void read(const string &path, Fn emit) const {
    ifstream f(path, ios::binary);
    if (!f)
      throw runtime_error("cannot open " + path);
    vector<K> block(1 << 17);
    K prev = UINT64_MAX;
    while (f.read(reinterpret_cast<char *>(block.data()), block.size() * 8) || f.gcount()) {
      if (f.gcount() % 8)
        throw runtime_error("partial cell ID");
      for (int j = 0; j < f.gcount() / 8; j++) {
        K t = block[j];
        if (t >= K(n) * n * n || (prev != UINT64_MAX && t <= prev))
          throw runtime_error("invalid cell order or range");
        auto [x, y, z] = xyz(t);
        if (min({x, y, z}) == 0 || max({x, y, z}) == n - 1)
          throw runtime_error("set touches boundary");
        emit(t);
        prev = t;
      }
    }
    if (!f.eof() || f.bad())
      throw runtime_error("I/O failure");
  }
  Lattice load(const string &path) const {
    Lattice mesh(n);
    read(path, [&](K t) {
      auto [x, y, z] = xyz(t);
      mesh.append(x, y, z, z);
    });
    if (!mesh.count)
      throw runtime_error("empty set");
    mesh.finish();
    return mesh;
  }
  Lattice extend(const Lattice &S, const vector<K> &extra) const {
    Lattice m(n);
    m.lines.reserve(S.lines.size() + extra.size() / 10);
    auto it = extra.begin();
    auto insert = [&]() {
      if (*it >= K(n) * n * n)
        throw runtime_error("witness cell out of range");
      auto [x, y, z] = xyz(*it++);
      if (min({x, y, z}) == 0 || max({x, y, z}) == n - 1)
        throw runtime_error("witness touches boundary");
      m.append(x, y, z, z);
    };
    for (auto &line : S.lines)
      for (auto &r : line.solid) {
        while (it != extra.end() && *it < id(line.x, line.y, r.lo))
          insert();
        if (it != extra.end() && *it <= id(line.x, line.y, r.hi))
          throw runtime_error("witness overlaps S");
        m.append(line.x, line.y, r.lo, r.hi);
      }
    while (it != extra.end())
      insert();
    m.finish();
    return m;
  }
};
