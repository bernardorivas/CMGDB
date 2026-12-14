// Forward graph traversals on rectangular images. A worker owns whole
// consecutive x planes of *targets*. It is the only writer of their state.
#pragma once
#include <atomic>
#include <omp.h>

struct Slabs {
  struct Range {
    I x0, x1, begin, end;  // half-open
  };
  vector<Range> cut;
  vector<I> owner;

  Slabs(const Grid &g, int workers) : owner(g.n) {
    // Balance by the number of vertices, skipping empty cuts.
    I x0 = 0, begin = 0;
    for (I x = 1; x <= g.n; ++x) {
      I run = g.off[x * g.n];
      I end = run < g.r.size() ? g.r[run].base : g.total;
      if (x == g.n || (end != g.total && end != begin &&
                       K(end) * workers >= K(g.total) * (cut.size() + 1))) {
        fill(owner.begin() + x0, owner.begin() + x, cut.size());
        cut.push_back({x0, x, begin, end});
        x0 = x;
        begin = end;
      }
    }
  }

  // The caller supplies initial source IDs and a monotone update of a
  // single target. Each source is sent once per intersected target slab,
  // regardless of the number of individual edges entering that slab.
  template <class Init, class Visit>
  void propagate(const Grid &g, const vector<Box> &rows, Init init, Visit visit) const {
    struct alignas(64) Mailbox {
      vector<I> ids;
    };
    const I p = cut.size();
    vector<Mailbox> in(p * p), out(p * p);
    K pending = 0;
    bool first = true;
    do {
      pending = 0;
#pragma omp parallel for num_threads(p) if(p > 1) reduction(+:pending) schedule(static)
      for (I i = 0; i < p; ++i) {
        auto send = [&](I v) {
          const auto &b = rows[v];
          if (!b.empty())
            for (I j = owner[b.a[0]]; j <= owner[b.b[0]]; ++j)
              out[i * p + j].ids.push_back(v);
        };
        if (first) {
          init(cut[i], send);
        } else {
          for (I j = 0; j < p; ++j) {
            auto &q = in[j * p + i].ids;
            for (I v : q)
              rows[v].slice(g, cut[i].x0, cut[i].x1, [&](I w) {
                if (visit(w))
                  send(w);
              });
            q.clear();
          }
        }
        for (I j = 0; j < p; ++j)
          pending += out[i * p + j].ids.size();
      }
      first = false;
      in.swap(out);
    } while (pending);
  }
};

// Try to certify a large sink SCC. Start with a genuine directed cycle.
// Its forward closure is a single SCC iff every reached vertex can also
// get back to the cycle. Use bounded walks to exhibit these return paths.
// Failure to find a witness (including any budget limit) simply leaves
// the entire graph to the regular Tarjan traversal.
class SinkSearch {
  const Grid &g;
  const vector<Box> &rows;
  static constexpr I limit = 65536;

  static I mix(I x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
  }

  // Only used after pruning on an exact grid. Every covered cell is
  // present, so an ordinal in the rectangular cover specifies an edge.
  I step(I v, I key) const {
    auto b = rows[v];
    if (b.empty())
      return nil;
    I offset = (K(key) * b.size()) >> 32;
    I nz = b.b[2] - b.a[2] + 1, ny = b.b[1] - b.a[1] + 1;
    I z = b.a[2] + offset % nz;
    offset /= nz;
    I xy = (b.a[0] + offset / ny) * g.n + b.a[1] + offset % ny;
    for (I j = g.off[xy]; j < g.off[xy + 1]; ++j) {
      const auto &r = g.r[j];
      if (r.a <= z && z <= r.b)
        return r.base + z - r.a;
    }
    return nil;
  }

public:
  SinkSearch(const Grid &grid, const vector<Box> &boxes) : g(grid), rows(boxes) {}

  I certify(const Slabs &slabs, vector<unsigned char> &reached) const {
    vector<I> cycle;
    {
      unordered_map<I, I> pos;
      // Use a long closed walk, allowing repeats. All its vertices are
      // mutually reachable. The hash merely picks one *existing* edge.
      I v = g.total / 3, first = 0, length = 0;
      for (I k = 0; k < min(g.total / 256, limit) && v != nil; ++k) {
        auto it = pos.emplace(v, k);
        if (!it.second && k - it.first->second > length) {
          first = it.first->second;
          length = k - first;
        }
        cycle.push_back(v);
        v = step(v, mix(v + k * 2654435769u));
      }
      if (!length)
        return 0;
      cycle.resize(first + length);
      cycle.erase(cycle.begin(), cycle.begin() + first);
    }
    slabs.propagate(g, rows, [&](Slabs::Range range, auto send) {
      for (I v : cycle)
        if (range.begin <= v && v < range.end && !reached[v]) {
          reached[v] = 1;
          send(v);
        }
    }, [&](I v) {
      if (reached[v])
        return false;
      reached[v] = 1;
      return true;
    });

    // A flag only changes from false to true. The witness ends at a
    // previously proved vertex. No thread ever depends on an unfinished
    // walk in another thread. Recheck the whole closure after the barrier.
    vector<atomic<unsigned char>> back(g.total);
    for (auto &b : back)
      b.store(0, memory_order_relaxed);
    for (I v : cycle)
      back[v].store(1, memory_order_relaxed);
    const I p = slabs.cut.size();
#pragma omp parallel num_threads(p) if(p > 1)
    {
      vector<I> path;
      I cap = limit;
      K budget = K(3) * g.total / p + limit;
#pragma omp for schedule(static)
      for (I u = 0; u < g.total; ++u) {
        if (!budget || !reached[u] || back[u].load(memory_order_relaxed))
          continue;
        I v = u;
        path.clear();
        while (v != nil && budget && path.size() < cap) {
          if (back[v].load(memory_order_acquire)) {
            for (auto it = path.rbegin(); it != path.rend(); ++it)
              back[*it].store(1, memory_order_release);
            cap = 512;
            break;
          }
          --budget;
          path.push_back(v);
          v = step(v, mix(v + I(path.size()) * 2654435769u));
        }
      }
    }
    I count = 0, missing = 0;
#pragma omp parallel for num_threads(p) if(p > 1) reduction(+:count,missing)
    for (I v = 0; v < g.total; ++v)
      if (reached[v]) {
        ++count;
        missing += !back[v].load(memory_order_acquire);
      }
    // A capped walk can stall near an equilibrium. Test all successors
    // of the remaining vertices while the amount of work stays bounded.
    if (missing && missing < g.total / 16) {
      vector<I> left;
      for (I v = 0; v < g.total; ++v)
        if (reached[v] && !back[v].load(memory_order_relaxed))
          left.push_back(v);
      K work = g.total;
      while (!left.empty() && left.size() <= work) {
        work -= left.size();
        I unresolved = 0;
        for (I v : left) {
          bool ok = false;
          rows[v].each(g, [&](I w) { ok |= back[w].load(memory_order_relaxed); });
          if (ok)
            back[v].store(1, memory_order_relaxed);
          else
            left[unresolved++] = v;
        }
        if (unresolved == left.size())
          break;
        left.resize(unresolved);
      }
      missing = left.size();
    }
    return missing ? 0 : count;
  }
};
