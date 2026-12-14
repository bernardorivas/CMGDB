// Standalone Lorenz vertex experiment. All tests use the same fine grid.
#include "../flow.hpp"
#include "../interval/lorenz_margin.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <sys/resource.h>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;
constexpr int batch = 1024;
double seconds(Clock::time_point start) {
  return chrono::duration<double>(Clock::now() - start).count();
}
size_t count(int n) { return size_t(n + 1) * (n + 1) * (n + 1); }
int id(int i, int j, int k, int n) { return (i * (n + 1) + j) * (n + 1) + k; }

// Use the same SIMD batch for regular lattice nodes and for adaptive samples.
struct Integrator {
  int steps, used = 0;
  alignas(64) double x[batch], y[batch], z[batch];
  int slot[batch];
  explicit Integrator(int steps) : steps(steps) {}
  void flush(vector<Point> &out) {
    for (int step = 0; step < steps; ++step) {
#pragma omp simd
      for (int i = 0; i < used; ++i) {
        Point q = flow({x[i], y[i], z[i]}, 1);
        x[i] = q.x;
        y[i] = q.y;
        z[i] = q.z;
      }
    }
    for (int i = 0; i < used; ++i)
      out[slot[i]] = {x[i], y[i], z[i]};
    used = 0;
  }
  void push(vector<Point> &out, int index, double a, double b, double c) {
    slot[used] = index;
    x[used] = a;
    y[used] = b;
    z[used] = c;
    if (++used == batch)
      flush(out);
  }
  void all(vector<Point> &out, int n) {
    const double w = 64. / n;
    for (int i = 0; i <= n; ++i)
      for (int j = 0; j <= n; ++j)
        for (int k = 0; k <= n; ++k)
          push(out, id(i, j, k, n), w * i - 32, w * j - 32, w * k - 8);
    flush(out);
  }
};

Point lerp(Point a, Point b, double t) {
  return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)};
}
inline bool ambiguous(double displacement, double bound) {
  return abs(displacement - nearbyint(displacement)) <= bound;
}

// A trilinear interpolant reproduces the identity exactly. Subtracting the
// source position therefore interpolates displacement, with the same bound.
template <int stride>
void sample(Integrator &rk, const lorenz_interval::MarginGrid &table, int n, vector<Point> &out,
            vector<unsigned char> &kind) {
  int m = n / stride;
  vector<Point> anchors(count(m));
  rk.all(anchors, m);
  const double w = 64. / n;
  for (int i = 0; i <= n; ++i) {
    int a = min(i / stride, m - 1);
    double u = double(i - a * stride) / stride, x = w * i - 32;
    for (int j = 0; j <= n; ++j) {
      int b = min(j / stride, m - 1);
      double v = double(j - b * stride) / stride, y = w * j - 32;
      auto displacement = [&](int c) {
        int t = id(a, b, c, m), s = m + 1;
        Point p = lerp(lerp(anchors[t], anchors[t + s], v),
                       lerp(anchors[t + s * s], anchors[t + s * s + s], v), u);
        return Point{(p.x - x) / w, (p.y - y) / w, (p.z + 8) / w - c * stride};
      };
      Point right = displacement(0);
      bool anchor_line = i % stride == 0 && j % stride == 0;
      for (int c = 0; c < m; ++c) {
        Point left = right;
        right = displacement(c + 1);
        auto pad = table.margin(a, b, c, m);
        // Physical to cell widths. The additional term dominates the
        // normalized 60-bit cover tolerance and interpolation rounding.
        for (double &p : pad)
          p = p / w + 0x1p-42 * n;
        int last = c == m - 1 ? stride : stride - 1;
        for (int k = 0; k <= last; ++k) {
          int iz = c * stride + k, index = id(i, j, iz, n);
          if (anchor_line && k % stride == 0) {
            out[index] = anchors[id(i / stride, j / stride, iz / stride, m)];
            kind[index] = 1;
            continue;
          }
          Point d = lerp(left, right, double(k) / stride);
          double z = w * iz - 8;
          if (ambiguous(d.x, pad[0]) | ambiguous(d.y, pad[1]) | ambiguous(d.z, pad[2])) {
            rk.push(out, index, x, y, z);
            kind[index] = 2;
          } else {
            out[index] = {x + w * d.x, y + w * d.y, z + w * d.z};
            kind[index] = 0;
          }
        }
      }
    }
  }
  rk.flush(out);
}

// A vertex contributes a lower and upper integer limit along each axis.
// Separate sentinels preserve domain clipping, including empty rows. Equal
// signatures imply identical extrema for every incident fine cell.
pair<int, int> limits(double value, double origin, int n) {
  double u = (value - origin) / 64.;
  if (u < 0)
    return {-1, -1};
  if (u > 1)
    return {n, n};
  constexpr int64_t unit = int64_t(1) << 60;
  int64_t q = int64_t(u * unit);
  return {int(max<int64_t>(0, q - 1025) / (unit / n)), int(min(unit - 1, q + 1024) / (unit / n))};
}

struct Stats {
  int64_t cells = 0, integrated = 0;
  // Distinct scalar reductions avoid incorrect predicated sums on GCC 14 (AVX512).
  [[gnu::noinline]] void add(int solves) {
    ++cells;
    integrated += solves;
  }
  void print(const char *name) const {
    if (integrated < 0 || integrated > 8 * cells)
      throw runtime_error("invalid corner totals");
    cout << ",\"" << name << "_cells\":" << cells << ",\"" << name
         << "_solved_corners\":" << integrated;
  }
};

void audit(int n, const vector<Point> &direct, const vector<Point> &approx,
           const vector<unsigned char> &kind) {
  int anchors = 0, extra = 0;
  for (size_t i = 0; i < direct.size(); ++i) {
    anchors += kind[i] == 1;
    extra += kind[i] == 2;
    Point p = direct[i], q = approx[i];
    if (limits(p.x, -32, n) != limits(q.x, -32, n) || limits(p.y, -32, n) != limits(q.y, -32, n) ||
        limits(p.z, -8, n) != limits(q.z, -8, n))
      throw runtime_error("vertex cover mismatch at index " + to_string(i));
  }
  // Cell classifications are diagnostics from direct samples. They never
  // inform the adaptive algorithm. Count corner incidences within each group.
  const double w = 64. / n, eq = sqrt(72.);
  Stats near, slow, fast;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < n; ++k) {
        double x = w * (i + .5) - 32, y = w * (j + .5) - 32, z = w * (k + .5) - 8;
        Point sum{};
        int calls = 0;
        for (int a = 0; a < 8; ++a) {
          int p = id(i + (a >> 2), j + ((a >> 1) & 1), k + (a & 1), n);
          sum = add(sum, .125, direct[p]);
          calls += kind[p] != 0;
        }
        double shift = max({abs(sum.x - x), abs(sum.y - y), abs(sum.z - z)}) / w;
        if (shift < 1)
          slow.add(calls);
        if (shift >= 4)
          fast.add(calls);
        auto close = [&](double a, double b) {
          return (x - a) * (x - a) + (y - a) * (y - a) + (z - b) * (z - b) <= 4;
        };
        if (close(0, 0) || close(eq, 27) || close(-eq, 27))
          near.add(calls);
      }
  cout << ",\"checked_vertices\":" << direct.size() << ",\"anchors\":" << anchors
       << ",\"extra\":" << extra;
  near.print("near");
  slow.print("slow");
  fast.print("fast");
}

int main(int argc, char **argv) try {
  if (argc != 5 && argc != 6) {
    cerr << "usage: adaptive depth milliseconds stride repeats [vertices.f64]\n";
    return 1;
  }
  int depth = stoi(argv[1]), ms = stoi(argv[2]), stride = stoi(argv[3]), repeats = stoi(argv[4]);
  if (depth < 15 || depth > 24 || depth % 3 || ms < 5 || ms > 100 || ms % 5 || repeats < 1 ||
      repeats > 99 || (stride != 2 && stride != 4 && stride != 8 && stride != 16))
    throw invalid_argument("depth 15..24 in threes, ms 5..100 in fives, stride 2/4/8/16");
  int n = 1 << (depth / 3);
  if (n / stride < 16)
    throw invalid_argument("coarse grid needs at least 16 cells per axis");
  int steps = ms * 4 / 5;
  vector<Point> direct(count(n)), out(count(n));
  vector<unsigned char> kind(count(n));
  Integrator rk(steps);
  auto t = Clock::now();
  lorenz_interval::MarginGrid table(steps);
  double build = seconds(t);
  vector<double> direct_s, adaptive_s;
  auto run = [&](bool adaptive) {
    auto begin = Clock::now();
    if (!adaptive)
      rk.all(direct, n);
    else if (stride == 2)
      sample<2>(rk, table, n, out, kind);
    else if (stride == 4)
      sample<4>(rk, table, n, out, kind);
    else if (stride == 8)
      sample<8>(rk, table, n, out, kind);
    else
      sample<16>(rk, table, n, out, kind);
    (adaptive ? adaptive_s : direct_s).push_back(seconds(begin));
  };
  for (int i = 0; i < repeats; ++i) {
    run(i % 2);
    run(!(i % 2));
  }
  auto median = [](vector<double> v) {
    sort(v.begin(), v.end());
    return .5 * (v[v.size() / 2] + v[(v.size() - 1) / 2]);
  };
  cout << "{\"depth\":" << depth << ",\"tau_ms\":" << ms << ",\"stride\":" << stride
       << ",\"repeats\":" << repeats << ",\"direct_s\":" << median(direct_s)
       << ",\"table_s\":" << build << ",\"adaptive_s\":" << median(adaptive_s);
  audit(n, direct, out, kind);
  if (argc == 6) {
    static_assert(sizeof(Point) == 3 * sizeof(double));
    ofstream file(argv[5], ios::binary);
    file.write(reinterpret_cast<const char *>(out.data()), sizeof(Point) * out.size());
    file.close();
    if (!file)
      throw runtime_error("writing vertex table failed");
  }
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  cout << ",\"rss_kib\":" << ru.ru_maxrss << "}" << endl;
} catch (const exception &err) {
  cerr << err.what() << '\n';
  return 1;
}
