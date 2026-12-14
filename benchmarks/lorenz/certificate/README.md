# Checking the Lorenz sink index

This standalone C++17 experiment certifies one particular index label for an interior, closed Morse set of the sampled Lorenz map. It can also check a saved witness without running the search. A failed check leaves the index unresolved. The code does not change the CMGDB library.

## Run

Use the parent benchmark's unpadded eight-corner RK4 grid with step 0.00125 and no step refinement. Use Linux on a little-endian host with GCC. From the repository root, build in a scratch directory.

```bash
src="$PWD/benchmarks/lorenz"
work="$(mktemp -d)"
cd "$work"
export OMP_NUM_THREADS=1
bash "$src/compile.sh"
bash "$src/certificate/compile.sh"
./sweep 18 50 27 > profile.jsonl
./certificate 50 27 runs/t50d27/node0.u64 --write witness.u64
./certificate 50 27 runs/t50d27/node0.u64 --verify witness.u64
python "$src/certificate/test_certificate.py" -v
```

The first argument is the time horizon in thousandths of a time unit, in multiples of 5 up to 1000. The depth must be a multiple of three through 36. Both binary files contain strictly increasing unsigned 64-bit IDs `(x*n+y)*n+z`, with `n=2^(depth/3)`. The witness stores only the extra cubes. An empty file is valid when the original set is already acyclic. Omit both optional arguments to generate and check in memory. Each success prints a JSON record. Failure prints a diagnostic on standard error and exits nonzero.

The sweep identifies the strongly connected component S. The checker uses its supplied cells, independently checks connectedness of their closed union and verifies every incoming and outgoing cover condition needed for F(S) = S. It does not rerun SCC discovery. An open set, clipping or contact with the domain boundary prevents certification. As elsewhere in this benchmark, the numerical corner map need not enclose the actual flow on cube interiors.

## Why the check implies the label

Work over the same field F₅ as the benchmark index computation. Each source cube Q has a rectangular union of target cubes R(Q) from the inclusive grid cover. The graph is the union of Q × R(Q). Since F(S) = S, the pair used in the benchmark has no exit set.

On S and every cube visited by the return check, take each lattice vertex to the center of the target cell obtained by flooring its normalized RK4 sample onto the grid, using the last cell at an upper domain endpoint. This common choice belongs to every incident cube's rectangle by monotonicity and the inclusive endpoint rule. Interpolate trilinearly on each cube to obtain a continuous map g. On shared faces the interpolants coincide, and convexity gives g(Q) ⊆ R(Q).

Write p and q for the source and target projections of the graph. The section x ↦ (x,g(x)) induces the inverse of p on homology. In fact the fiber above x is a union of rectangles all containing g(x). Straight-line contraction in the target coordinate to g(x) gives a deformation retraction of the graph onto the section. Thus the induced map q_* p_*⁻¹ equals g_* for this sampled map.

The checker verifies two conditions on an enlargement T containing S.

1. T has Betti numbers (1,0,0,0). The run-based computation joins touching solid cubes and joins complementary regions through faces. Alexander duality gives b₂ as the number of bounded complementary components. A finite cube union in three-space has b₃ = 0. Counting vertical runs over every open face, edge and vertex of the planar projection with signs +, −, + gives the Euler characteristic and hence b₁.
2. Starting from any cube of T outside S, **every** rectangular-cover path reaches S in at most m steps. A memoized depth-first search follows the entire relation, including intermediate cubes outside T. An active-stack revisit, a clipped image or a resource limit fails the check. The current limits are four million outside cubes and a recursion depth of 1,024.

Since S is closed under F, gᵐ maps all of T into S. Its restriction to S factors through the inclusion S → T. For every k > 0, the endomorphism induced by g on Hₖ(S, F₅) therefore has zero m-th power. If no extra cubes are needed, higher homology vanishes already. On H₀ the connected nonempty set gives the identity. After removal of the nilpotent part the index is **(x−1,0,0,0)**. The reported return bound is sufficient and need not be the smallest nilpotence exponent.

The search adds short bridges across gaps of up to three cubes and fills bounded voids. These are heuristics. The verifier recomputes the topology of the enlarged union and checks the return bound independently of how the extra cells were chosen.

## Checks and scale

The integration test rebuilds three depth-27 components in a temporary directory. It checks the exact cell hashes, edge counts, absolute Betti numbers and index labels against recorded CHomP results for the same rectangular cover over F₅. It also checks witness replay, malformed data and an acyclic enlargement that fails the return check because an added cube has a self-loop. For the CHomP reference the target intervals were specified by the centers of the first and last covered cells, ensuring the same target cubes as the sweep.

In the reference experiment all eleven rows below passed. The checker recomputed the full set of image rectangles for each row. Times for graph discovery are separate. Each bound refers to the particular witness generated in that run.

| τ | Depth | Cubes in S | b₁ | b₂ | Extra cubes | Return bound |
|---:|---:|---:|---:|---:|---:|---:|
| 0.010 | 27 | 3,488,016 | 0 | 0 | 0 | 0 |
| 0.020 | 27 | 1,928,128 | 0 | 14 | 2,824 | 15 |
| 0.050 | 27 | 1,096,098 | 34 | 40 | 1,874 | 7 |
| 0.010 | 30 | 12,676,082 | 30 | 20 | 11,240 | 36 |
| 0.020 | 30 | 7,308,306 | 88 | 100 | 11,000 | 25 |
| 0.050 | 30 | 4,293,882 | 156 | 212 | 7,566 | 9 |
| 0.010 | 33 | 48,429,458 | 202 | 260 | 75,548 | 53 |
| 0.020 | 33 | 28,643,812 | 490 | 658 | 71,441 | 25 |
| 0.050 | 33 | 17,180,250 | 902 | 1,270 | 59,512 | 13 |
| 0.010 | 36 | 190,922,698 | 1,180 | 1,346 | 421,038 | 75 |
| 0.050 | 36 | 69,501,680 | 4,632 | 6,080 | 252,973 | 13 |
