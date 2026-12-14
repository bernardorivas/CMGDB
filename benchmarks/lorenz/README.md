# Lorenz time-map benchmark

This standalone Linux CPU experiment computes recurrent components and their transitive reduction for the classic Lorenz field with σ = 10, ρ = 28 and β = 8/3. It uses the box [−32,32]² × [−8,56]. The time map is classical RK4 with step 0.00125. The final graph uses eight corner samples per cell, no padding, and the fork's inclusive rectangular cover. A cell whose image misses the domain has no successors. This is a numerical model. Corner samples need not enclose the interior or account for ODE solver error.

## Run

From the repository root, build in a scratch directory with GCC, OpenMP and C++17. The optional validation uses NumPy and the installed CMGDB fork. The first example checks τ = 0.010 at depth 18 and computes a refined graph through depth 24.

```bash
src="$PWD/benchmarks/lorenz"
work="$(mktemp -d)"
cd "$work"
bash "$src/compile.sh"
./sweep 18 10 24 > profile.jsonl
python "$src/validate.py" 18 10
```

Arguments are the initial depth, τ in thousandths of a time unit, optional final depth, and optional step refinement factor for a single grid. Depth increases in steps of three, doubling all three axes. The domain is fully enumerated only at the initial depth. Start at 18 or 21 for deep runs. The following commands use separate output directories under the current directory by time and depth. A repeated run overwrites matching files.

```bash
./sweep 21 50 33 > tau50.jsonl
./sweep 24 10 24 2 > half_step.jsonl
```

The largest test, `./sweep 21 10 36`, takes several minutes. Allow at least 10 GiB of free RAM and 4 GiB of output space on a similar machine. At depth 36 the uniform grid has 4096 cells per axis. The implementation stops above 420 million candidates or a 2 GB component reachability table. These guards do not guarantee a particular process memory limit.

## Algorithm and interpretation

1. Integrate each distinct lattice vertex once per pass. Stream two adjacent planes, vectorizing over initial conditions. Each source box stores six 16-bit limits, avoiding a materialized edge list.
2. Remove cells with no incoming edges repeatedly. Every cycle and every path from a cycle survives. The unpadded pass verifies that no successor of a retained cell has been dropped.
3. For further refinement only, repeat with [curvature margins](interval/README.md) for the discrete RK4 map. These are needed because plain corner samples need not nest under subdivision. Refine every retained cell of the padded pass.
4. Use iterative Tarjan decomposition, optionally after finding a sink by parallel search. Process transient vertices in successor-first order and reuse their sets of first reachable recurrent components. Compute the reduction with packed bit sets on recurrent components.

Each JSON line times one pass. Rows with `outer=1` are only for pruning. `points` counts distinct vertex integrations and `edges` counts the sum of target rectangle sizes before pruning. `terminal` counts sinks in the reduced graph. `closed` counts recurrent components with no outgoing edges to other cells in the clipped grid. Check `clipped` in the per-node CSV separately. Reaching a computational boundary can compromise the interpretation of a terminal component.

For each reported run, `runs/t10d24` or similar contains `components.csv` in descending order of size, `edges.csv` with reduced edges, and `cells.u64` with sorted cell lists concatenated in component order. IDs are unsigned little-endian 64-bit integers encoded as `(x*n+y)*n+z` on the tested x86-64 host. The ten largest components are also written individually. The sparse driver computes the Morse graph. Conley indices require a separate computation.

## Parallel execution

The default is one thread unless `OMP_NUM_THREADS` is set. In the scratch directory above, run

```bash
OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 ./sweep 21 10 30 > profile4.jsonl
python "$src/check_parallel.py"
```

The second command runs a one-thread reference and two- and four-thread versions for all four times through depth 24. It compares pruning counts, recurrent cells, node metadata and the reduced edge sets. Use `--depth 30 --times 10 50 --threads 4` to exercise larger sinks. Running to depth 36 requires a lot more disk space for multiple copies.

The driver parallelizes RK4 blocks and image construction within large planes. For degree counting and pruning, contiguous slabs of target x planes have exclusive writers. Every newly removed source goes once to each intersected target slab. That slab processes just its part of the rectangle. Switching queues at a barrier prevents an incoming edge from being counted or removed twice. Each worker reads the source boxes when initializing its degree counts, so small thread counts are preferable. Passive waiting can help on shared hosts.

When the retained graph is large and has no empty rows, the parallel search tries to certify a sink. A bounded walk picks existing edges and extracts a closed subwalk. All its vertices are mutually reachable. A parallel forward traversal from that walk gives a closed set. To prove the converse, the code marks vertices only after exhibiting a path to an already verified vertex. Unfinished walks contribute no marks. A final scan checks every vertex in the closure. If any return path is missing, or the search fails to find a closed walk, ordinary Tarjan processes the whole graph. Otherwise the sink can be recorded first in successor-first order, with Tarjan on the remaining graph. This avoids storing the transpose. The JSON field `certified` counts the cells handled by this shortcut. Zero is a normal fallback. The `scc_s` timer includes the search, checks and remaining Tarjan work.

## Related experiments

- [Adaptive sampling](adaptive/README.md) skips fine-grid RK4 solves when displacement bounds determine the target cell. This comparison is separate from the graph sweep.
- [Closed-set index certificate](certificate/README.md) handles some closed components with nonzero higher Betti numbers. It verifies an acyclic enlargement and a finite return bound. The search can fail, in which case it leaves the index unresolved.
- [Torch RK4](../../docs/torch_box_map.md) provides a device-aware time map through CMGDB's Python API. The standalone C++ sweep runs on CPU.
