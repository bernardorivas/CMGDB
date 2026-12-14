// Fast homology and induced map for closed 3D Leslie sets. No periodic axes.
// Reject nonzero H1 or H2 and non-closed inputs: use full CHomP there.
#include "leslie_grid.hpp"
#include <array>
#include <unordered_map>
using namespace std;
using namespace leslie3;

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
  unordered_map<K, I> by_xy;
  Components cubes, voids;
  int nz;
  static K key(int x, int y) { return (K(I(x)) << 32) + I(y); }
  const Line *line(int x, int y) const {
    auto it = by_xy.find(key(x, y));
    return it == by_xy.end() ? nullptr : &lines[it->second];
  }
  Lattice(const vector<K> &ids, const Grid &g) : nz(g.n[2]) {
    // One interval is a contractible union of successive z cubes.
    for (K id : ids) {
      int z = id % g.n[2], y = id / g.n[2] % g.n[1], x = id / g.n[2] / g.n[1];
      if (lines.empty() || x != lines.back().x || y != lines.back().y) {
        by_xy.emplace(key(x, y), lines.size());
        lines.push_back({x, y, {}, {}});
      }
      auto &s = lines.back().solid;
      if (!s.empty() && s.back().hi + 1 == z)
        s.back().hi = z;
      else
        s.push_back({z, z, cubes.add()});
    }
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
  void index(const Grid &grid) {
    // Because every incident cube includes each shared corner among
    // its samples, incident image rectangles have a common point.
    // The resulting closed fibers are acyclic. Verify containment and
    // the induced permutation, checking entire target runs at once.
    vector<I> next(cubes.parent.size(), nil);
    K edges = 0;
    for (const auto &t : lines)
      for (auto r : t.solid) {
        I &dest = next[cubes.root(r.id)];
        for (int z = r.lo; z <= r.hi; ++z) {
          K key = K(t.x) + (K(t.y) << stride) + (K(z) << (2 * stride));
          Rect box = grid.image(key, false);
          edges += volume(box);
          for (I x = box.x.a; x <= box.x.b; x++)
            for (I y = box.y.a; y <= box.y.b; y++) {
              auto u = line(x, y);
              if (!u)
                throw runtime_error("not a closed set");
              auto it = lower_bound(u->solid.begin(), u->solid.end(), int(box.z.a),
                                    [](Run v, int k) { return v.hi < k; });
              if (it == u->solid.end() || it->lo > int(box.z.a) || it->hi < int(box.z.b))
                throw runtime_error("target run leaves set");
              I target = cubes.root(it->id);
              if (dest != nil && dest != target)
                throw runtime_error("ambiguous component image");
              dest = target;
            }
        }
      }
    I v = cubes.root(0);
    for (I i = 1; i <= cubes.count; i++) {
      v = next.at(v);
      if ((v == cubes.root(0)) != (i == cubes.count))
        throw runtime_error("not a single cycle");
    }
    cout << ",\"edges\":" << edges << ",\"index\":[\"x";
    if (cubes.count > 1)
      cout << "^" << cubes.count;
    cout << "-1\",\"0\",\"0\",\"0\"]";
  }
};
int main(int argc, char **argv) try {
  if (argc < 3 || argc > 4)
    return 1;
  int d = stoi(argv[1]);
  if (d < 3 || d > 63)
    return 1;
  auto start = chrono::steady_clock::now();
  Grid grid(d);
  ifstream f(argv[2], ios::ate | ios::binary);
  streamoff bytes = f.tellg();
  if (bytes <= 0 || bytes % 8 || bytes / 8 >= nil / 2)
    throw runtime_error("invalid length");
  vector<K> ids(bytes / 8);
  f.seekg(0);
  f.read((char *)ids.data(), bytes);
  if (!f || !is_sorted(ids.begin(), ids.end()) ||
      adjacent_find(ids.begin(), ids.end()) != ids.end() || ids.back() >= (K(1) << d))
    throw runtime_error("invalid IDs");
  Lattice mesh(ids, grid);
  auto [b0, b1, b2, b3] = mesh.betti();
  cout << "{\"cells\":" << ids.size() << ",\"betti\":[" << b0 << "," << b1 << "," << b2 << "," << b3
       << "]";
  if (argc == 3) {
    if (b1 || b2) {
      cout << ",\"index\":null}" << endl;
      return 2;
    }
    mesh.index(grid);
  } else if (string(argv[3]) != "--betti")
    return 1;
  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  cout << ",\"seconds\":" << chrono::duration<double>(chrono::steady_clock::now() - start).count()
       << ",\"peak_kib\":" << usage.ru_maxrss << "}" << endl;
} catch (const exception &e) {
  cerr << e.what() << endl;
  return 1;
}
