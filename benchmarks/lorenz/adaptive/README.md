# Adaptive sampling of Lorenz displacement

This opt-in CPU benchmark asks how often the RK4 solve at a fine-grid vertex can be skipped **without changing its rectangular cover**. It keeps the uniform subdivision depth fixed. All fine-grid vertices are visited, with fresh integration reserved for coarse anchors and ambiguous displacements. The standard [Lorenz sweep](../README.md) runs independently.

## Run

From the repository root, compile with GCC in a scratch directory.

```bash
src="$PWD/benchmarks/lorenz"
work="$(mktemp -d)"
cd "$work"
bash "$src/adaptive/compile.sh"
./adaptive 18 10 4 1
for ms in 10 20 50; do
  for stride in 4 2 8; do
    ./adaptive 24 "$ms" "$stride" 5
  done
done | tee sampling.jsonl
```

The arguments are depth, time in thousandths, stride and repetitions. Depths 15, 18, 21 and 24 are supported, with times from 5 through 100 in steps of 5. A stride of 2, 4, 8 or 16 must leave at least 16 anchor intervals per axis. The program times direct RK4 and adaptive sampling in alternating order, then checks the lower and upper cover limits on all three axes of every vertex. It exits with an error on any mismatch.

An optional fifth argument writes the sampled endpoints to a file, overwriting that path. These little-endian binary64 triples are in lattice order with z varying fastest. Some endpoints are interpolated approximations. Use them only for the tested unpadded corner graph on this grid. They do not carry a trajectory-accuracy guarantee.

To compare the Morse sets and reduced edges against a fresh direct run, use the installed CMGDB fork and NumPy. In the same scratch directory, run

```bash
bash "$src/compile.sh"
for ms in 10 20 50; do
  ./sweep 18 "$ms"
  ./adaptive 18 "$ms" 4 1 vertices.f64
  python "$src/adaptive/compare.py" 18 vertices.f64 "runs/t${ms}d18"
done
```

## Selection rule

Let \(w=64/n\), where \(n=2^{d/3}\) is the number of fine cells per axis, and define displacement in cell widths by \(D(p)=(F(p)-p)/w\). The solver uses [the same RK4 map](../flow.hpp), including the step 0.00125. Integrate every stride-th vertex along each axis. Trilinearly interpolate the displacement from each anchor box's eight corners. This has the same curvature error as interpolating \(F\) and subtracting the identity, divided by \(w\).

For each output coordinate, use the [interval table](../interval/README.md) at the anchor spacing to bound the displacement error. Add \(2^{-42}n\) in fine-cell units for interpolation rounding and the inclusive cover tolerance. The source is a fine-grid vertex, so every target grid face corresponds to an integer displacement. Integrate the vertex directly when **any** coordinate interval can touch an integer. This includes near-zero displacement and shifts close to any whole number of cells. The criterion also handles the domain faces.

The audit compares the reference and sampled lower and upper cell indices at each vertex, including the 60-bit tolerance and distinct below-domain and above-domain sentinels. Identical limits imply identical extrema over the eight corners of every incident source cell, including clipping and empty covers. This gives a stronger check of the sampled graph than matching only the recurrent sets. The numerical interpolation bounds concern the discrete RK4 map. They do not establish an enclosure of the exact Lorenz flow.

## Measurements

One AMD EPYC 9V45 CPU core, GCC 14.2, depth 24, stride 4, 256 cells per axis. The table shows medians over five repetitions for the sampling passes. Setup is one separately timed construction of the 16³ interval table. The last column divides direct time by the sum of setup and adaptive sampling. Each direct pass integrates 16,974,593 vertices. Each adaptive pass starts with 274,625 anchors.

| τ | Added solves | Total solves | Saved | Direct (s) | Setup (s) | Adaptive (s) | Speedup with setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 102,300 | 376,925 | 97.78% | 0.187 | 0.028 | 0.092 | 1.56× |
| 0.02 | 410,086 | 684,711 | 95.97% | 0.406 | 0.039 | 0.126 | 2.46× |
| 0.05 | 2,812,720 | 3,087,345 | 81.81% | 0.930 | 0.110 | 0.293 | 2.31× |

These timings cover sampling only. They exclude the audit, file output, graph construction and graph algorithms. The benchmark holds both full vertex arrays in memory for comparison. Peak RSS stayed below 845 MiB across all nine runs. Setup can dominate small workloads. For example, at depth 21 and τ = 0.01 the direct pass took 0.023 s versus 0.012 s adaptive plus 0.019 s setup.

A larger stride reduces the number of anchors but increases interpolation error. The percentage of fine vertices requiring direct integration, including anchors, was

| τ | Stride 2 | Stride 4 | Stride 8 |
|---|---:|---:|---:|
| 0.01 | 12.78% | 2.22% | 2.65% |
| 0.02 | 13.19% | 4.03% | 9.81% |
| 0.05 | 16.48% | 18.19% | 56.70% |

For cell-level diagnostics, average the eight direct RK4 images and subtract the cell center. Measure this displacement in fine-cell widths using the maximum norm. A separate geometric test locates centers within Euclidean distance 2 of the origin or either of the two equilibria \((\pm\sqrt{72},\pm\sqrt{72},27)\) with matching signs. These groups can overlap. The percentages count integrated corners divided by eight times the group size, so a shared vertex contributes once per incident cell.

| τ | Near equilibria (6,548 cells) | Shift below one cell | Shift at least four cells |
|---|---:|---:|---:|
| 0.01 | 2.55% | 2.22% | 2.18% |
| 0.02 | 4.01% | 4.51% | 3.99% |
| 0.05 | 13.25% | 19.42% | 18.11% |

Slower regions did not consistently require more samples. Proximity to an integer shift and the local curvature bound determined whether the cover was ambiguous.

## Independent checks

The depth-24 vertex audit passed at all three times and all three strides. At stride 4, CMGDB computed the following graphs from the adaptive tables and matched every component membership and reduced edge from the direct sweep.

| Depth | τ | Components | Recurrent cells | Reduced edges |
|---|---:|---:|---:|---:|
| 18 | 0.01 | 549 | 79,112 | 1,022 |
| 18 | 0.02 | 288 | 44,420 | 504 |
| 18 | 0.05 | 58 | 23,830 | 92 |
| 21 | 0.01 | 2,156 | 290,242 | 4,998 |
