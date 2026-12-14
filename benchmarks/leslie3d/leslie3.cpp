// Independent sparse search on the paper's dyadic, nonperiodic grid.
// g++ -std=c++17 -O3 -ffp-contract=off -mpopcnt leslie3.cpp -o leslie3
#include "leslie_grid.hpp"
using namespace leslie3;
using namespace std;
// Index occupied 64-cell x blocks. Rank within a block gives a compact
// vertex ID. A consecutive interval of nonempty bits maps to one local run.
struct Pages {
  struct Page {
    K key, mask;
    I base;
  };
  vector<Page> pages;
  vector<I> slots;
  size_t slot(K key) const {
    size_t i = ((key * 0x9e3779b97f4a7c15ULL) ^ (key >> 19));
    i = (i ^ (i >> 32)) & (slots.size() - 1);
    while (slots[i] != nil && pages[slots[i]].key != key)
      i = (i + 1) & (slots.size() - 1);
    return i;
  }
  explicit Pages(const vector<K> &keys) {
    for (I i = 0; i < keys.size(); i++) {
      K k = keys[i];
      if (!i || (k >> 6) != pages.back().key)
        pages.push_back({k >> 6, 0, i});
      pages.back().mask |= K(1) << (k & 63);
    }
    size_t n = 2;
    while (n < pages.size() * 2)
      n *= 2;
    slots.assign(n, nil);
    for (I i = 0; i < pages.size(); ++i)
      slots[slot(pages[i].key)] = i;
  }
  template <class F> void each(const Rect &r, F fn) const {
    for (K z = r.z.a; z <= r.z.b; ++z)
      for (K y = r.y.a; y <= r.y.b; ++y) {
        K base = (z << (2 * stride - 6)) + (y << (stride - 6));
        for (I p = r.x.a >> 6; p <= (r.x.b >> 6); ++p) {
          I s = slots[slot(base + p)];
          if (s == nil)
            continue;
          const auto &q = pages[s];
          K left = p == (r.x.a >> 6) ? (K(1) << (r.x.a & 63)) - 1 : 0;
          K right = p == (r.x.b >> 6) ? (~K(0) >> (63 - (r.x.b & 63))) : ~K(0);
          I a = q.base + __builtin_popcountll(q.mask & left);
          I b = q.base + __builtin_popcountll(q.mask & right);
          for (; a < b; ++a)
            fn(a);
        }
      }
  }
};

struct Pass {
  vector<I> labels, counts;
  vector<bool> closed;
  K nedges = 0;
  Pass(const vector<K> &keys, const Grid &grid, bool outer) {
    I n = keys.size();
    // Iterative Tarjan with a stack of the *remaining* neighbors of
    // open frames. No edge list or n-dimensional dense array survives.
    Pages idx(keys);
    vector<I> pre(n, nil), low(n), stack, pending;
    vector<pair<I, size_t>> dfs;
    vector<unsigned char> active(n, 0), self(n, 0), outside(n, 0);
    labels.assign(n, nil);
    I seq = 0;
    auto enter = [&](I v) {
      pre[v] = low[v] = seq++;
      active[v] = 1;
      stack.push_back(v);
      dfs.emplace_back(v, pending.size());
      Rect r = grid.image(keys[v], outer);
      idx.each(r, [&](I w) {
        pending.push_back(w);
        if (v == w)
          self[v] = 1;
      });
      size_t added = pending.size() - dfs.back().second;
      nedges += added;
      if (added != volume(r))
        outside[v] = 1;
    };
    for (I v0 = 0; v0 < n; v0++)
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
            size_t head = stack.size() - 1;
            while (stack[head] != v)
              --head;
            I count = stack.size() - head, id = nil;
            if (count > 1 || self[v]) {
              id = counts.size();
              counts.push_back(count);
              closed.push_back(true);
            }
            while (stack.size() > head) {
              I w = stack.back();
              stack.pop_back();
              active[w] = 0;
              labels[w] = id;
              if (id != nil && outside[w])
                closed[id] = false;
            }
          }
          dfs.pop_back();
          if (!dfs.empty()) {
            I parent = dfs.back().first;
            low[parent] = min(low[parent], low[v]);
            if (!active[v])
              outside[parent] = 1;
          }
        }
      }
  }
};
void save(const string &path, vector<K> &a) {
  sort(a.begin(), a.end());
  ofstream f(path, ios::binary);
  f.write((const char *)a.data(), a.size() * 8);
  if (!f)
    throw runtime_error("write failed " + path);
}
int main(int argc, char **argv) {
  auto t0 = chrono::steady_clock::now();
  int dmax = argc > 1 ? stoi(argv[1]) : 33;
  int check = argc > 2 ? stoi(argv[2]) : 24;
  if (dmax > 3 * stride || dmax < 1 || argc > 3) {
    cerr << "Usage: leslie3 [max_depth (1..63)] [first_output_depth]\n";
    return 1;
  }
  // Use only recurrent parents as candidates. Each fine cycle
  // projects to a closed walk in the parent enclosure graph. Corner
  // sampling alone lacks this nesting property, so the pruning pass
  // also checks interior extrema on edges of the source box.
  vector<K> core{0};
  for (int d = 1; d <= dmax; ++d) {
    auto start = chrono::steady_clock::now();
    Grid grid(d);
    if (core.size() > (nil - 1) / 2)
      throw runtime_error("local IDs no longer fit in 32 bits");
    vector<K> a(2 * core.size());
    int s = stride * ((d - 1) % 3);
    for (size_t i = 0; i < core.size(); ++i) {
      K u = core[i] + (core[i] & (mask << s));
      a[2 * i] = u;
      a[2 * i + 1] = u + (K(1) << s);
    }
    core.clear();
    sort(a.begin(), a.end());
    K outer_n;
    {
      Pass p(a, grid, true);
      outer_n = p.nedges;
      for (I i = 0; i < a.size(); i++)
        if (p.labels[i] != nil)
          core.push_back(a[i]);
    }
    if (d < check && d != 18 && d != 21 && d != dmax)
      continue;
    string dir = "runs/" + to_string(d) + "/";
    filesystem::create_directories(dir);
    // The reported SCCs use the paper's unpadded corner samples.
    // A missing target signals an exit, even if the target was pruned.
    Pass p(core, grid, false);
    vector<vector<K>> out(p.counts.size());
    for (I i = 0; i < core.size(); i++)
      if (p.labels[i] != nil)
        out[p.labels[i]].push_back(grid.export_id(core[i]));
    for (I i = 0; i < out.size(); i++)
      save(dir + "node" + to_string(i) + ".u64", out[i]);
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    cout << "{\"depth\":" << d << ",\"candidates\":" << a.size() << ",\"outer_edges\":" << outer_n
         << ",\"retained\":" << core.size() << ",\"edges\":" << p.nedges << ",\"nodes\":[";
    for (I i = 0; i < p.counts.size(); i++)
      cout << (i ? "," : "") << "[" << p.counts[i] << "," << p.closed[i] << "]";
    cout << "],\"seconds\":"
         << chrono::duration<double>(chrono::steady_clock::now() - start).count()
         << ",\"cumulative_s\":"
         << chrono::duration<double>(chrono::steady_clock::now() - t0).count()
         << ",\"peak_kib\":" << usage.ru_maxrss << "}" << endl;
  }
}
