// Sparse forward pruning and direct enumeration of the Lorenz corner graph.
#include "flow.hpp"
#include "interval/lorenz_margin.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <sys/resource.h>
#include <unordered_map>
#include <vector>
using namespace std;
using I = uint32_t;
using K = uint64_t;
using Clock = chrono::steady_clock;
constexpr I nil = UINT32_MAX;
double sec(Clock::time_point t) { return chrono::duration<double>(Clock::now() - t).count(); }
long rss() {
  rusage r{};
  getrusage(RUSAGE_SELF, &r);
  return r.ru_maxrss;
}
// A vertical run stores inclusive z limits and the local ID of its first cell.
struct Run {
  I xy, a, b, base;
};
struct Grid {
  I n, total = 0;
  vector<Run> r;
  vector<I> off;
  explicit Grid(I n) : n(n) {}
  void append(I xy, I a, I b) {
    if (K(total) + b - a + 1 >= nil)
      throw runtime_error("Local vertex limit");
    if (!r.empty() && r.back().xy == xy && r.back().b + 1 == a)
      r.back().b = b;
    else
      r.push_back({xy, a, b, total});
    total += b - a + 1;
  }
  void seal() {
    off.resize(n * n + 1);
    I j = 0;
    for (I k = 0; k <= n * n; ++k) {
      while (j < r.size() && r[j].xy < k)
        ++j;
      off[k] = j;
    }
  }
  static Grid full(I n) {
    Grid g(n);
    for (I xy = 0; xy < n * n; ++xy)
      g.append(xy, 0, n - 1);
    g.seal();
    return g;
  }
  Grid children() const {
    Grid g(2 * n);
    for (I x = 0; x < n; ++x)
      for (I i = 0; i < 2; ++i)
        for (I y = 0; y < n; ++y)
          for (I j = 0; j < 2; ++j) {
            I xy = x * n + y;
            for (I l = off[xy]; l < off[xy + 1]; ++l)
              g.append((2 * x + i) * g.n + 2 * y + j, 2 * r[l].a, 2 * r[l].b + 1);
          }
    g.seal();
    return g;
  }
};
struct Box {
  uint16_t a[3], b[3];
  bool empty() const { return a[0] > b[0]; }
  I size() const { return empty() ? 0 : (b[0] - a[0] + 1) * (b[1] - a[1] + 1) * (b[2] - a[2] + 1); }
  template <class F> void each(const Grid &g, F f) const {
    slice(g, 0, g.n, f);
  }
  template <class F> void slice(const Grid &g, I x0, I x1, F f) const {
    I end = min<I>(b[0] + 1, x1);
    for (I x = max<I>(a[0], x0); x < end; ++x)
      for (I y = a[1]; y <= b[1]; ++y) {
        I xy = x * g.n + y;
        for (I j = g.off[xy]; j < g.off[xy + 1]; ++j) {
          auto t = g.r[j];
          if (t.a > b[2])
            break;
          I l = max<I>(t.a, a[2]), h = min<I>(t.b, b[2]);
          for (I z = l; z <= h; ++z)
            f(t.base + (z - t.a));
        }
      }
  }
};
#include "frontiers.hpp"
const double origin[] = {-32, -32, -8};
inline Box cover(Point lo, Point hi, I n, const array<double, 3> &margin, bool &clips) {
  const double lower[] = {lo.x, lo.y, lo.z}, upper[] = {hi.x, hi.y, hi.z};
  Box out{};
  for (int i = 0; i < 3; ++i) {
    double a = (lower[i] - margin[i] - origin[i]) / 64.,
           b = (upper[i] + margin[i] - origin[i]) / 64.;
    if (a < 0 || b > 1)
      clips = true;
    if (b < 0 || a > 1) {
      out.a[0] = 1;
      out.b[0] = 0;
      return out;
    }
    // Inclusive endpoints and CMGDB TreeGrid's 60-bit tolerance.
    constexpr int64_t unit = int64_t(1) << 60;
    out.a[i] = max<int64_t>(0, int64_t(max(0., a) * unit) - 1025) / (unit / n);
    out.b[i] = min<int64_t>(unit - 1, int64_t(min(1., b) * unit) + 1024) / (unit / n);
  }
  return out;
}
struct Stats {
  double ode = 0, planes = 0, boxes = 0, degree = 0, peel = 0, compact = 0, tarjan = 0;
  I certified = 0;
  K points = 0, full_edges = 0, clips = 0, escapes = 0, active_edges = 0;
};
// Integrate each distinct vertex once per pass in blocks sized for cache.
// Different initial conditions share the step count and vectorize across lanes.
void integrate(Point *dest, const vector<I> &slots, I n, I plane, int steps, double h) {
  constexpr I bs = 1024;

  double w = 64. / n;
#pragma omp parallel for schedule(static) if(slots.size() >= 16384 && omp_get_max_threads() > 1)
  for (I base = 0; base < slots.size(); base += bs) {
    alignas(64) double x[bs], y[bs], z[bs];
    I count = min<I>(bs, slots.size() - base);
    for (I i = 0; i < count; ++i) {
      I j = slots[base + i];
      x[i] = -32 + plane * w;
      y[i] = -32 + (j / (n + 1)) * w;
      z[i] = -8 + (j % (n + 1)) * w;
    }
    for (int k = 0; k < steps; ++k) {
#pragma omp simd
      for (I i = 0; i < count; ++i) {
        Point v = flow_h({x[i], y[i], z[i]}, 1, h);
        x[i] = v.x;
        y[i] = v.y;
        z[i] = v.z;
      }
    }
    for (I i = 0; i < count; ++i)
      dest[slots[base + i]] = {x[i], y[i], z[i]};
  }
}
// Each adjacency list is a rectangular cover stored in 12 bytes.
struct Graph {
  Grid g;
  vector<Box> rows;
  vector<unsigned char> boundary;
  Graph(Grid &&grid, bool allocate = true)
      : g(move(grid)), rows(allocate ? g.total : 0), boundary(allocate ? g.total : 0) {}
  void build(Stats &st, int steps, double h, bool pad) {
    I n = g.n, q = n + 1, plane = q * q;
    vector<Point> cache(2ull * plane);
    vector<I> mark(plane, nil), slots;
    slots.reserve(plane);
    static unique_ptr<lorenz_interval::MarginGrid> mg; // One horizon per process.
    if (pad && !mg)
      mg = make_unique<lorenz_interval::MarginGrid>(steps, 16);

    for (I x = 0; x <= n; ++x) {
      auto t = Clock::now();
      slots.clear();
      for (I j = g.off[(x ? x - 1 : 0) * n]; j < g.off[min(x + 1, n) * n]; ++j) {
        const Run &r = g.r[j];
        I y = r.xy % n;
        for (I u = y; u <= y + 1; ++u)
          for (I z = r.a; z <= r.b + 1; ++z) {
            I pos = u * q + z;
            if (mark[pos] != x) {
              mark[pos] = x;
              slots.push_back(pos);
            }
          }
      }
      st.planes += sec(t);
      t = Clock::now();
      Point *now = cache.data() + (x & 1) * plane;
      Point *prev = cache.data() + ((x + 1) & 1) * plane;
      integrate(now, slots, n, x, steps, h);
      st.points += slots.size();
      st.ode += sec(t);
      t = Clock::now();
      if (!x)
        continue;
      K clips = 0, escapes = 0, edges = 0;
#pragma omp parallel for reduction(+:clips,escapes,edges) schedule(static) if(slots.size() >= 16384 && omp_get_max_threads() > 1)
      for (I j = g.off[(x - 1) * n]; j < g.off[x * n]; ++j) {
        const Run &r = g.r[j];
        I y = r.xy % n;
        for (I z = r.a; z <= r.b; ++z) {
          I id = r.base + z - r.a;
          I pos = y * q + z;
          Point lo = prev[pos], hi = lo;
          auto add = [&](Point v) {
            lo.x = min(lo.x, v.x);
            lo.y = min(lo.y, v.y);
            lo.z = min(lo.z, v.z);
            hi.x = max(hi.x, v.x);
            hi.y = max(hi.y, v.y);
            hi.z = max(hi.z, v.z);
          };
          add(prev[pos + 1]);
          add(prev[pos + q]);
          add(prev[pos + q + 1]);
          add(now[pos]);
          add(now[pos + 1]);
          add(now[pos + q]);
          add(now[pos + q + 1]);
          array<double, 3> m{};
          if (pad)
            m = mg->margin(x - 1, y, z, n);
          bool cut = false;
          rows[id] = cover(lo, hi, n, m, cut);
          boundary[id] = cut;
          clips += cut;
          escapes += rows[id].empty();
          edges += rows[id].size();
        }
      }
      st.clips += clips;
      st.escapes += escapes;
      st.full_edges += edges;
      st.boxes += sec(t);
    }
  }
  int workers() const {
    return g.total >= 200000 ? omp_get_max_threads() : 1;
  }
  // Delete every in-degree-zero cell to exhaustion. All paths from a
  // cycle survive, including transient paths between different SCCs.
  Graph pruned(Stats &st, bool exact) {
    auto t = Clock::now();
    vector<I> indeg(g.total);
    Slabs slabs(g, workers());
    const I p = slabs.cut.size();
#pragma omp parallel for num_threads(p) if(p > 1) schedule(static)
    for (I i = 0; i < p; ++i) {
      auto range = slabs.cut[i];
      for (const Box &b : rows)
        if (b.a[0] < range.x1 && b.b[0] >= range.x0)
          b.slice(g, range.x0, range.x1, [&](I v) { ++indeg[v]; });
    }
    st.degree = sec(t);
    t = Clock::now();
    slabs.propagate(g, rows, [&](Slabs::Range range, auto send) {
      for (I v = range.begin; v < range.end; ++v)
        if (!indeg[v])
          send(v);
    }, [&](I w) { return !--indeg[w]; });
    st.peel = sec(t);
    t = Clock::now();
    Grid out(g.n);
    for (const auto &r : g.r) {
      I z = r.a;
      while (z <= r.b) {
        while (z <= r.b && !indeg[r.base + z - r.a])
          ++z;
        I start = z;
        while (z <= r.b && indeg[r.base + z - r.a])
          st.active_edges += indeg[r.base + z++ - r.a];
        if (z > start)
          out.append(r.xy, start, z - 1);
      }
    }
    vector<I>().swap(indeg);
    out.seal();
    // A padded pass only needs the grid. On an exact pass copy entire
    // retained runs in order after releasing the in-degree counters.
    Graph ret(move(out), false);
    if (exact) {
      ret.rows.reserve(ret.g.total);
      ret.boundary.reserve(ret.g.total);
      I src = 0;
      for (const auto &run : ret.g.r) {
        while (g.r[src].xy < run.xy || g.r[src].b < run.a)
          ++src;
        const I first = g.r[src].base + run.a - g.r[src].a;
        const I end = first + run.b - run.a + 1;
        ret.rows.insert(ret.rows.end(), rows.begin() + first, rows.begin() + end);
        ret.boundary.insert(ret.boundary.end(), boundary.begin() + first, boundary.begin() + end);
      }
      K count = 0;
      for (auto b : ret.rows)
        count += b.size();
      if (count != st.active_edges)
        throw runtime_error("pruning dropped a reachable target");
    }
    st.compact = sec(t);
    return ret;
  }
  // The cyclic SCCs have reverse topological Tarjan IDs. Stop a search at
  // its first cyclic hits, then take the partial order and its reduction
  // on this much smaller graph. All cells off the recurrent sets traversed
  // by these searches were retained by the zero-indegree pruning.
  void reduction(const vector<I> &label, const vector<I> &ids, const vector<bool> &sink,
                 vector<I> &next, vector<I> &seen, const string &path, const vector<I> &transient) {
    const I n = ids.size(), words = (n + 63) / 64;
    vector<I> head(n, nil), rank(n), hit(n, nil), dest;
    for (I j = 0; j < n; ++j)
      rank[ids[j]] = j;
    // Memoize the set of first cyclic hits for each transient vertex.
    // Tarjan pops transient vertices in successor-first order. Singleton
    // references use the component ID, larger sets share interned storage.
    struct Hash {
      size_t operator()(const vector<I> &a) const {
        K h = 17;
        for (I j : a)
          h = h * 1000003 + j;
        return h;
      }
    };
    unordered_map<vector<I>, I, Hash> dict;
    vector<const vector<I> *> pool;
    vector<I> refs, found;
    auto unpack = [&](I ref, auto emit) {
      if (ref == nil)
        return;
      if (ref < n)
        emit(ref);
      else
        for (I j : *pool[ref - n])
          emit(j);
    };
    for (I v : transient) {
      refs.clear();
      rows[v].each(g, [&](I w) {
        I ref = label[w] == nil ? seen[w] : label[w];
        if (ref != nil && find(refs.begin(), refs.end(), ref) == refs.end())
          refs.push_back(ref);
      });
      if (refs.size() < 2) {
        seen[v] = refs.empty() ? nil : refs[0];
        continue;
      }
      found.clear();
      for (I ref : refs)
        unpack(ref, [&](I j) {
          if (hit[j] != v) {
            hit[j] = v;
            found.push_back(j);
          }
        });
      sort(found.begin(), found.end());
      auto item = dict.emplace(found, n + pool.size());
      if (item.second)
        pool.push_back(&item.first->first);
      seen[v] = item.first->second;
    }
    fill(hit.begin(), hit.end(), nil);
    for (I v = 0; v < g.total; ++v)
      if (label[v] != nil && !sink[label[v]]) {
        I i = label[v];
        next[v] = head[i];
        head[i] = v;
      }
    if (K(n) * words > 250000000)
      throw runtime_error("reachability matrix exceeds 2 GB");
    vector<K> bits(K(n) * words);
    ofstream file(path + "/edges.csv");
    file << "source,target\n";
    K edges = 0, paths = 0, sinks = 0, visited = transient.size();
    for (I i = 0; i < n; ++i) {
      dest.clear();
      auto visit = [&](I w) {
        unpack(label[w] == nil ? seen[w] : label[w], [&](I j) {
          if (j != i && hit[j] != i) {
            if (j > i)
              throw runtime_error("bad SCC order");
            hit[j] = i;
            dest.push_back(j);
          }
        });
      };
      for (I v = head[i]; v != nil; v = next[v])
        rows[v].each(g, visit);
      sort(dest.rbegin(), dest.rend());
      if (dest.empty())
        ++sinks;
      K *reached = bits.data() + size_t(i) * words;
      for (I j : dest) {
        K mask = K(1) << (j % 64);
        if (reached[j / 64] & mask)
          continue;
        file << rank[i] << "," << rank[j] << "\n";
        ++edges;
        reached[j / 64] |= mask;
        const K *row = bits.data() + size_t(j) * words;
        for (I w = 0; w <= j / 64; ++w)
          reached[w] |= row[w];
      }
      for (I w = 0; w < words; ++w)
        paths += __builtin_popcountll(reached[w]);
    }
    if (!file)
      throw runtime_error("failed graph output");
    cout << ",\"reduced_edges\":" << edges << ",\"ordered_pairs\":" << paths
         << ",\"terminal\":" << sinks << ",\"transient_visits\":" << visited;
  }

  void analyze(Stats &st, const string &path) {
    auto t = Clock::now();
    I n = g.total, seq = 0;
    vector<I> transient;
    vector<I> pre(n, nil), low(n), active_stack, pending, label(n, nil), sizes;
    vector<pair<I, size_t>> dfs;
    vector<unsigned char> active(n), self(n), outside(n);
    vector<bool> sink, touch;
    if (workers() > 1 && none_of(rows.begin(), rows.end(), [](Box b) { return b.empty(); })) {
      vector<unsigned char> reached(n);
      st.certified = SinkSearch(g, rows).certify(Slabs(g, workers()), reached);
      if (st.certified) {
        sizes.push_back(st.certified);
        sink.push_back(true);
        int clipped = 0;
#pragma omp parallel for reduction(|:clipped)
        for (I v = 0; v < n; ++v)
          if (reached[v]) {
            pre[v] = 0;
            label[v] = 0;
            clipped |= boundary[v];
          }
        touch.push_back(clipped != 0);
        ++seq;
      }
    }
    auto enter = [&](I v) {
      pre[v] = low[v] = seq++;
      active[v] = 1;
      active_stack.push_back(v);
      dfs.emplace_back(v, pending.size());
      rows[v].each(g, [&](I w) {
        pending.push_back(w);
        self[v] |= w == v;
      });
    };
    for (I v0 = 0; v0 < n; ++v0)
      if (pre[v0] == nil) {
        enter(v0);
        while (!dfs.empty()) {
          I v = dfs.back().first;
          if (pending.size() > dfs.back().second) {
            I w = pending.back();
            pending.pop_back();
            if (pre[w] == nil)
              enter(w);
            else if (active[w])
              low[v] = min(low[v], pre[w]);
            else
              outside[v] = 1;
            continue;
          }
          if (low[v] == pre[v]) {
            size_t head = active_stack.size() - 1;
            while (active_stack[head] != v)
              --head;
            I count = active_stack.size() - head, id = nil;
            if (count > 1 || self[v]) {
              id = sizes.size();
              sizes.push_back(count);
              sink.push_back(true);
              touch.push_back(false);
            } else
              transient.push_back(v);
            while (active_stack.size() > head) {
              I w = active_stack.back();
              active_stack.pop_back();
              active[w] = 0;
              label[w] = id;
              if (id != nil) {
                if (outside[w])
                  sink[id] = false;
                if (boundary[w])
                  touch[id] = true;
              }
            }
          }
          dfs.pop_back();
          if (!dfs.empty()) {
            I p = dfs.back().first;
            low[p] = min(low[p], low[v]);
            if (!active[v])
              outside[p] = 1;
          }
        }
      }
    st.tarjan = sec(t);
    vector<I> ids;
    vector<vector<K>> vals(sizes.size());
    for (I i = 0; i < sizes.size(); ++i) {
      ids.push_back(i);
      vals[i].reserve(sizes[i]);
    }
    for (auto r : g.r)
      for (I z = r.a; z <= r.b; ++z) {
        I id = label[r.base + z - r.a];
        if (id != nil)
          vals[id].push_back(K(r.xy) * g.n + z);
      }
    sort(ids.begin(), ids.end(), [&](I a, I b) {
      return sizes[a] == sizes[b] ? vals[a][0] < vals[b][0] : sizes[a] > sizes[b];
    });
    filesystem::create_directories(path);
    auto reach_start = Clock::now();
    reduction(label, ids, sink, pre, low, path, transient);
    cout << ",\"reach_s\":" << sec(reach_start);
    ofstream of(path + "/components.csv"), bin(path + "/cells.u64", ios::binary);
    of << "node,cells,closed,clipped,first_id\n";
    K recur = 0, single = 0, closed = 0, touched = 0;
    for (I j = 0; j < ids.size(); ++j) {
      I i = ids[j];
      recur += sizes[i];
      single += sizes[i] == 1;
      closed += sink[i];
      touched += touch[i];
      of << j << ',' << sizes[i] << ',' << sink[i] << ',' << touch[i] << ',' << vals[i][0] << '\n';
      bin.write((char *)vals[i].data(), sizes[i] * 8ull);
      if (j < 10) {
        ofstream tmp(path + "/node" + to_string(j) + ".u64", ios::binary);
        tmp.write((char *)vals[i].data(), sizes[i] * 8ull);
      }
    }
    if (!of || !bin)
      throw runtime_error("output failed");
    cout << ",\"scc\":" << sizes.size() << ",\"singletons\":" << single << ",\"closed\":" << closed
         << ",\"clipped_scc\":" << touched << ",\"recurrent\":" << recur
         << ",\"largest\":" << (ids.empty() ? 0 : sizes[ids[0]])
         << ",\"second\":" << (ids.size() > 1 ? sizes[ids[1]] : 0);
  }
};
int main(int argc, char **argv) try {
  if (argc < 3 || argc > 5)
    throw invalid_argument(
        "Usage: sweep start_depth tau_in_thousandths [end_depth [step_refinement]]");
  int d = stoi(argv[1]), ms = stoi(argv[2]), goal = argc > 3 ? stoi(argv[3]) : d,
      refine = argc > 4 ? stoi(argv[4]) : 1;
  if (d % 3 || d < 12 || d > 27 || goal < d || goal % 3 || goal > 36 || ms % 5 || ms < 5 ||
      ms > 100 || refine < 1 || refine > 16 || (refine > 1 && goal > d))
    throw invalid_argument(
        "Use a start depth 12..27 and end depth up to 36 in multiples of 3, a time 5..100 in "
        "multiples of 5 and step refinement 1..16 only on a single grid.");
  if (!getenv("OMP_NUM_THREADS"))
    omp_set_num_threads(1);
  int steps = ms * 4 / 5 * refine;
  double h = .00125 / refine;
  auto all = Clock::now();
  Grid grid = Grid::full(1u << (d / 3));
  for (int level = d; level <= goal; level += 3) {
    // The unpadded graph is the requested result. The separate padded
    // pass selects descendants only and never changes that result.
    for (int padded = 0; padded <= (level < goal); ++padded) {
      auto t = Clock::now();
      Stats st;
      string path = "runs/t" + to_string(ms) + "d" + to_string(level) +
                    (refine > 1 ? "h" + to_string(refine) : "");
      I count = grid.total;
      if (count > 420000000)
        throw runtime_error("candidate budget exceeded");
      Graph src{padded || level == goal ? move(grid) : Grid(grid)};
      src.build(st, steps, h, padded);
      auto core = src.pruned(st, !padded);
      src = Graph(Grid(1));
      cout << "{\"depth\":" << level << ",\"tau_ms\":" << ms << ",\"steps\":" << steps
           << ",\"outer\":" << padded << ",\"candidates\":" << count << ",\"points\":" << st.points
           << ",\"edges\":" << st.full_edges << ",\"clipped\":" << st.clips
           << ",\"escaped\":" << st.escapes << ",\"active\":" << core.g.total
           << ",\"active_edges\":" << st.active_edges;
      if (!padded)
        core.analyze(st, path);
      else
        grid = core.g.children();
      cout << ",\"integration_s\":" << st.ode << ",\"planes_s\":" << st.planes
           << ",\"cover_s\":" << st.boxes << ",\"degree_s\":" << st.degree
           << ",\"peel_s\":" << st.peel << ",\"compact_s\":" << st.compact
           << ",\"threads\":" << omp_get_max_threads() << ",\"certified\":" << st.certified
           << ",\"scc_s\":" << st.tarjan << ",\"wall_s\":" << sec(t)
           << ",\"cumulative_s\":" << sec(all) << ",\"rss_kib\":" << rss() << "}" << endl;
    }
  }
} catch (const exception &err) {
  cerr << err.what() << endl;
  return 1;
}
