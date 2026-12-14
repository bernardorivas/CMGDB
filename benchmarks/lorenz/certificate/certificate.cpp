#include "verify.hpp"
#include "witness.hpp"
#include <charconv>
int number(string s) {
  int value = 0;
  auto result = from_chars(s.data(), s.data() + s.size(), value);
  if (result.ec != errc{} || result.ptr != s.data() + s.size())
    throw runtime_error("invalid integer");
  return value;
}
int main(int argc, char **argv) try {
  if (argc != 4 && argc != 6)
    throw runtime_error("usage: certificate tau_ms depth node0.u64 [--write|--verify extra.u64]");
  auto start = chrono::steady_clock::now();
  auto elapsed = [&]() {
    return chrono::duration<double>(chrono::steady_clock::now() - start).count();
  };
  int ms = number(argv[1]), depth = number(argv[2]);
  if (ms <= 0 || ms > 1000 || ms % 5 || depth < 3 || depth > 36 || depth % 3)
    throw runtime_error("expected tau_ms in 5,10,...,1000 and depth in 3,6,...,36");
  string mode = argc == 6 ? argv[4] : "";
  if (argc == 6 && mode != "--write" && mode != "--verify")
    throw runtime_error("invalid option");
  Data d{1 << (depth / 3), ms * 4 / 5};
  auto S = d.load(argv[3]);
  auto b = S.betti();
  if (b[0] != 1)
    throw runtime_error("disconnected S");
  Certificate cert(d, S);
  auto edges = cert.closure();
  auto closed = elapsed();
  vector<K> extra;
  if (mode == "--verify")
    d.read(argv[5], [&](K t) { extra.push_back(t); });
  else if (b[1] || b[2])
    extra = generate(d, S);
  auto search = elapsed();
  if (!is_sorted(extra.begin(), extra.end()) ||
      adjacent_find(extra.begin(), extra.end()) != extra.end())
    throw runtime_error("witness must be sorted and unique");
  if (d.extend(S, extra).betti() != array<int64_t, 4>{1, 0, 0, 0})
    throw runtime_error("witness does not give an acyclic enlargement");
  int bound = 0;
  for (K t : extra)
    bound = max(bound, cert.reaches(t));
  if (mode == "--write") {
    ifstream existing(argv[5]);
    if (existing)
      throw runtime_error("witness file exists");
    ofstream output(argv[5], ios::binary);
    output.write(reinterpret_cast<const char *>(extra.data()), extra.size() * 8);
    output.close();
    if (!output)
      throw runtime_error("cannot save witness");
  }
  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  cout << "{\"tau_ms\":" << ms << ",\"depth\":" << depth << ",\"cells\":" << S.count
       << ",\"edges\":" << edges << ",\"betti\":[" << b[0] << "," << b[1] << "," << b[2]
       << ",0],\"extra\":" << extra.size() << ",\"outside_checked\":" << cert.depth.size()
       << ",\"return_bound\":" << bound << ",\"closure_and_input_s\":" << closed
       << ",\"search_or_load_s\":" << search - closed << ",\"wall_s\":" << elapsed()
       << ",\"peak_kib\":" << usage.ru_maxrss << ",\"index\":[\"x-1\",\"0\",\"0\",\"0\"]}" << endl;
  return 0;
} catch (const exception &e) {
  cerr << "uncertified: " << e.what() << endl;
  return 1;
}
