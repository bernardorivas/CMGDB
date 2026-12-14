# CMGDB Benchmarks

A timed, correctness-validated benchmark suite for CMGDB. Every scenario
checks its mathematical output (Morse sets, reachability edges, Conley
indices) against a frozen reference before its timings can be trusted —
a performance change that alters the computed dynamics fails loudly.
`references.json` holds the size and the minimum box of each Morse set, and
`references.digests.json` a SHA-256 digest of its boxes. A scenario missing
from the digest file is checked only on sizes and minimum boxes, and the
run says so.

## Running

```bash
python benchmarks/benchmark.py              # quick suite (~1 min, 3 reps each)
python benchmarks/benchmark.py --heavy      # heavy suite (~3 min, 1 rep each)
python benchmarks/benchmark.py --all        # quick + heavy
python benchmarks/benchmark.py --chafee     # Chafee-Infante 3D suite (opt-in, large)
python benchmarks/benchmark.py --list       # list scenarios
python benchmarks/benchmark.py --scenario leslie2d_python --repeat 5
```

Exit code is nonzero if any scenario fails validation, so the suite can
gate CI.

## Optional acceleration experiments

The [Lorenz time-map benchmark](lorenz/README.md) profiles shared-corner
RK4 integration, pruning, strongly connected components and reachability.
It checks cell sets and the reduced order against full-grid CMGDB runs.
The driver supports OpenMP and has separate [sampling](lorenz/adaptive/README.md)
and [index](lorenz/certificate/README.md) experiments.
Run `python benchmarks/torch_rk4.py --device auto` to compare the
[Python time map](../docs/torch_box_map.md) on NumPy, Torch CPU and available CUDA devices.

The [sparse 3D Leslie benchmark](leslie3d/README.md) searches for recurrent
cells through depth 63. It includes a separate forward-closure check, a
closed-set homology shortcut and comparisons with full-grid CMGDB runs.

Run `python benchmarks/torch_cover.py --sweep` with PyTorch installed to
compare sparse row offsets and ordered target IDs with the native cache.
The sweep covers dimensions 1 through 4 at depths up to 16. It runs on CPU
and also on CUDA when available. For timings, use
`python benchmarks/torch_cover.py --depth 16 --repeat 5`. The timer starts
with the image bounds already on the device and excludes transfers and the
rest of the graph computation. This experimental implementation lives in
the benchmark. For the production API for Torch point maps, see
[TorchBoxMap](../docs/torch_box_map.md).

Run `python benchmarks/parallelism.py` for CPU checks of packed reachability
and exact arithmetic over the field with five elements. See the
[algorithm notes](../docs/parallelism.md) for the interpretation of the
edge counts.

## Scenarios

The suite covers the main CMGDB usage modes on Leslie population models:

| Scenario | Suite | Mode exercised |
|----------|-------|----------------|
| `leslie2d_python` | quick | Python box map (`BoxMap` corners), 2D |
| `leslie3d_python` | quick | Python box map, 3D |
| `leslie2d_data` | quick | Data-driven `BoxMapData` (`examples/Leslie_500.dat`) |
| `leslie2d_interval` | quick | Built-in C++ interval map (no Python callback) |
| `leslie2d_conley` | quick | Conley-Morse graph (homology computation) |
| `leslie2d_python_deep` | heavy | 2D Python map at deep subdivision |
| `leslie3d_python_deep` | heavy | 3D Python map at deep subdivision |
| `leslie4d_python` | heavy | 4D Python map |
| `leslie2d_data_large` | heavy | `BoxMapData` with 50k synthetic points |

All scenarios are deterministic (corner-mode box maps, seeded data
generation), so references are exact.

## The Chafee-Infante 3D suite

The `chafee` suite (opt-in via `--chafee`; excluded from `--all`) runs the
five computations of a real research workload: the learned 3D
latent-dynamics map of the Chafee-Infante PDE, a tanh MLP
(3 &rarr; 32 &rarr; 32 &rarr; 3) whose trained weights and phase-space
bounds ship in `chafee3d_latent_map.npz` (12 KB). The box map takes
corner images with width padding, evaluated live in vectorized float64
NumPy.

| Scenario | Computation |
|----------|-------------|
| `chafee3d_uniform_16` | Conley-Morse graph, uniform subdiv 16 (65k cells) |
| `chafee3d_uniform_18` | Conley-Morse graph, uniform subdiv 18 (262k cells) |
| `chafee3d_adaptive_18_20_22` | Conley-Morse graph, init 18, subdiv 20/22 |
| `chafee3d_adaptive_21_24_33` | Conley-Morse graph, init 21, subdiv 24/33 (the full-depth adaptive computation) |
| `chafee3d_uniform_24` | Morse graph only, uniform subdiv 24 (16.7M cells, ~1e9 edges, **needs ~10 GB RAM**) |

This is the workload class where the fiber-preboundary and edge-array
reservation behavior matter most (large box images &rarr; large Conley
fibers; a multi-gigabyte CSR edge array at subdiv 24), which the Leslie
and Henon scenarios do not reach at benchmark depths. Total runtime is
roughly 10-15 minutes.

## Reading the results

- **wall (median)** — median wall time over the repetitions.
- **map%** — share of wall time spent inside the Python map function
  (measured by wrapping it). This splits every run into "Python map" vs
  "C++ core" cost, which is the diagnostic for map-evaluation
  optimizations. The interval scenario is 0% by construction.
- **boxes** — final phase-space grid size (where available).
- **MB** — peak RSS of the scenario's subprocess.

Each scenario runs in its own subprocess (clean memory measurement, C++
stdout chatter silenced, one crash cannot kill the suite) from a temporary
working directory (output files like `morse_intval.csv` do not litter the
repo).

## Comparing runs

```bash
python benchmarks/benchmark.py --all --json before.json
# ... apply an optimization, rebuild/reinstall ...
python benchmarks/benchmark.py --all --json after.json
python benchmarks/benchmark.py --compare before.json after.json
```

Two result files are committed in this directory: `baseline_<gitsha>.json`
(timings of the original, unoptimized code) and `optimized_<gitsha>.json`
(timings after the optimization work) — comparing them shows the overall
effect. Machine details are in each file's `meta` block; timings are only
comparable on the same machine. Transient comparison runs named
`after_*.json` are gitignored.

Note that the harness benchmarks the **installed** `CMGDB` package — after
changing C++ code, reinstall (`pip install .`) before benchmarking.

## Comparing against an older revision

`compare_versions.py` builds the current working tree and an older git
revision into two isolated virtual environments, runs an identical
scenario suite under both (feature-detecting mechanisms the old revision
lacks), and writes a Markdown speedup table:

```bash
python benchmarks/compare_versions.py                  # vs 857ec8b (pre-optimization)
python benchmarks/compare_versions.py --old-rev <rev>  # vs any revision
python benchmarks/compare_versions.py --scenarios leslie2d_python henon3d
```

The old revision's worktree and build are cached under
`build/version_compare/` (gitignored), one per commit, and the table names
that commit; the current working tree is rebuilt on every run. Note that old
revisions using the pre-vendoring build require a system sdsl-lite v2
installation to compile.

## Updating references

```bash
python benchmarks/benchmark.py --all --update-refs
```

This overwrites the selected scenarios' entries in `references.json` and
`references.digests.json`. It is only legitimate when the mathematical output
is *intended* to change (new scenario, changed scenario parameters). If an
optimization changes a reference, that optimization has a bug — the entire
point of the gate.

`--no-validate` skips the reference check (for calibrating new scenarios);
`--refs PATH` points at an alternative references file, whose digests are
read from and written to `<stem>.digests.json` beside it (`--digests PATH`
names another digest file).
