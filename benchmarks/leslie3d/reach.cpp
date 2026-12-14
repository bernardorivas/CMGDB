// Exhaust paths including transient cells, with one representative per SCC.
// Each occupied (y,z) row uses nx bits. Depth <= 36 for this benchmark.
#include "leslie_grid.hpp"
using namespace leslie3;
using namespace std;
#include <deque>
struct Visited {
  vector<I> row;
  vector<K> words;
  const I ny, width;
  Visited(const Grid &g) : row(g.n[1] * g.n[2], nil), ny(g.n[1]), width((g.n[0] + 63) / 64) {}
  bool insert(K k) {
    I &base = row[(k >> (2 * stride)) * ny + ((k >> stride) & mask)];
    if (base == nil) {
      if (words.size() + width >= nil)
        throw runtime_error("row overflow");
      base = words.size();
      words.resize(words.size() + width, 0);
    }
    K &v = words[base + ((k & mask) >> 6)];
    K bit = K(1) << (k & 63);
    if (v & bit)
      return false;
    v |= bit;
    return true;
  }
  void clear() {
    fill(row.begin(), row.end(), nil);
    words.clear();
  }
};
int main(int argc, char **argv) {
  int d = argc > 1 ? stoi(argv[1]) : 33;
  if (d < 1 || d > 36 || argc > 2) {
    cerr << "Usage: reach [depth (1..36)]\n";
    return 1;
  }
  Grid grid(d);
  vector<K> seeds;
  string dir = "runs/" + to_string(d) + "/";
  for (I i = 0;; i++) {
    ifstream f(dir + "node" + to_string(i) + ".u64", ios::binary);
    if (!f)
      break;
    K key;
    if (!f.read((char *)&key, 8))
      throw runtime_error("empty seed");
    K z = key % grid.n[2], y = (key / grid.n[2]) % grid.n[1], x = key / grid.n[2] / grid.n[1];
    seeds.push_back((z << (2 * stride)) + (y << stride) + x);
  }
  if (seeds.empty())
    throw runtime_error("no seeds");
  Visited seen(grid);
  for (I i = 0; i < seeds.size(); i++) {
    auto start = chrono::steady_clock::now();
    seen.clear();
    deque<K> q{seeds[i]};
    seen.insert(seeds[i]);
    K visited = 0, edges = 0;
    while (!q.empty()) {
      Rect r = grid.image(q.front(), false);
      q.pop_front();
      ++visited;
      edges += volume(r);
      for (K z = r.z.a; z <= r.z.b; ++z)
        for (K y = r.y.a; y <= r.y.b; ++y) {
          K p = (z << (2 * stride)) + (y << stride);
          for (K v = p + r.x.a; v <= p + r.x.b; ++v)
            if (seen.insert(v))
              q.push_back(v);
        }
    }
    cout << "{\"node\":" << i << ",\"cells\":" << visited << ",\"edges\":" << edges
         << ",\"reaches\":[";
    bool comma = false;
    for (I j = 0; j < seeds.size(); ++j)
      if (!seen.insert(seeds[j])) {
        cout << (comma ? "," : "") << j;
        comma = true;
      }
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    cout << "],\"seconds\":"
         << chrono::duration<double>(chrono::steady_clock::now() - start).count()
         << ",\"peak_kib\":" << usage.ru_maxrss << "}" << endl;
  }
}
