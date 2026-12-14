# Parallel graph and Conley computations

Keep the CPU graph traversal as the reference. Test parallel frontiers first
on large, cached graphs with many simultaneous queries. For Conley indices,
start with image gathering and cubical incidence. The best matrix operation
depends on the algebra and on how much of the graph or complex it touches.

## A small reproducible check

Run `python benchmarks/parallelism.py` from the repository root with CMGDB and
NumPy installed. This CPU probe uses the [CSR view](map_graph_csr.md). Each
bit represents a pivot chosen from one known Morse set. For every edge
`i → j`, a reverse step ORs the old mask at `j` into the new mask at `i`.
The forward step swaps the endpoints. Both keep previous bits.

| Uniform graph | Cells | Edges | Morse sets | Reverse passes | Full edge visits | Visits from changed rows only |
|---|---:|---:|---:|---:|---:|---:|
| Shift to next cell, last cell fixed | 256 | 256 | 1 | 256 | 65,536 | 256 |
| Padded two-class Leslie, depth 14 | 16,384 | 211,402 | 2 | 14 | 2,959,628 | 211,408 |

These are operation counts. Passes include the final convergence check.
The last column sums the reverse degrees of cells gaining bits, including
initial seeds. A parallel implementation would also pay for a reverse index,
frontier compaction and synchronization. The long chain exposes very little
parallel work even with a frontier of changed cells.

The probe checks every cell against `MorseReachabilityMasks`, intersects
forward and reverse masks to recover each seeded strongly connected component
(SCC), checks singleton self-loops and compares `edges_unreduced()`. It uses
known pivots, so it does not establish the cost of discovering all SCCs.
Neither example measures GPU speed.

## Graph experiments in order

1. **Keep the two graph semantics separate.** At each decomposition level,
   `database/GraphTheory.hpp` runs iterative Tarjan, retains cyclic SCCs and
   propagates packed masks in topological order, up to 128 sources per pass
   (64 without compiler support). Transient cells can carry paths between
   sets. In contrast, `CMGDB.cpp`'s `ReachabilitySweep` answers queries on
   the final cached grid, including zero-length paths, with a 64-node limit
   for masks. On adaptive runs its relation can differ from the hierarchical
   Morse graph. Compare each against its own CPU result.
2. **Reduce CPU work first.** For a single cyclic component the cached
   decomposition records the self relation directly and skips the sweep.
   Both edge-building loops in `Compute_Morse_Graph.hpp` skip self edges.
   Lazy graphs retain the traversal to preserve callback behavior.
   For larger counts, test narrower mask storage and independent mask groups
   with a scratch-memory budget. One group offers no group-level parallelism.
3. **Prototype parallel SCCs on immutable CSR.** Trim vertices with zero
   in-degree or out-degree for cycle discovery only. On each remaining
   induced subgraph, intersect forward and backward searches from a pivot,
   then process forward-only, backward-only and untouched regions separately.
   Record a singleton as recurrent only with an original self-loop. Recover
   reachability through the full graph, including trimmed cells. Measure
   transpose construction, transfers, scratch memory, synchronization and
   output ordering. Fall back to CPU on narrow frontiers or insufficient
   memory. Compare partitions by cell membership, then check public node
   order, reduced and unreduced edges, including the adaptive cases.

## Exact algebra and the Conley path

The [explicit chain API](explicit_relative_chain_maps.md) starts after a
chain map is supplied. The probe reflects two triangle loops sharing one
vertex and fills one loop. It checks the matrix products ∂² = 0 and
∂F = F∂ modulo five. Both explicit solvers recover homology dimensions
`[1, 1, 0]` and shift classes `[x-1, x+1, 0]`. For larger dense blocks use
residues 0 through 4, bounded integer accumulation (at most 16 times the
inner dimension per dot product) and reduction modulo five before overflow.
Profile block sizes and sparsity before choosing a device kernel.

The cubical path must first construct the index pair, oriented boundaries
and checked fiber lifts. Those data cannot be recovered from adjacency
alone. Instrument `chomp/ConleyIndex.h` and `chomp/RelativeMapHomology.h`
per node with wall times for image cover, pair construction, coreduction,
lifts and induced solves. Time annotation extraction separately.

Try bounded image chunks and gather missing fiber images within one lift
degree, retaining lazy evaluation and failure behavior. Schedule independent
nodes only with separate mutable caches, a safe Python callback policy and
a memory cap. Keep exact sparse reductions and invariant factors on CPU
until measured costs justify a change. Check undefined indices, boundary
projection retries, acyclicity failures and invalid pairs as well as valid
annotations. Include `test_native_morse_reachability.py`,
`test_conley_batch.py`, `test_conley_*regressions.py` and
`test_relative_shift_class.py` in parity runs. Require a repeatable
end-to-end gain on target hardware before enabling a new backend.
