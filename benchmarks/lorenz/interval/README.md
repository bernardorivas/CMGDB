# Conservatively pruning the Lorenz RK4 corner graph

Use the table only to select candidate cells. Build the reported graph from the original, unpadded eight-corner images. The table bounds interpolation of the **numerical RK4 map** on each source box. It supplies no error bound between RK4 and the exact ODE flow. The fine graph still uses a sampled corner enclosure.

## Interface

```cpp
#include "interval/lorenz_margin.hpp"
lorenz_interval::MarginGrid bounds(steps, 16);  // once for this RK4 step count
auto pad = bounds.margin(ix, iy, iz, n);        // source coordinates, 0 to n-1
for (int j=0; j<3; ++j) {
    lo[j] -= pad[j];
    hi[j] += pad[j];
}
```

Apply the margins in physical coordinates before clipping or converting to cell indices. Construct the same table for all pruning levels in the sweep. The test harness uses the original evaluator in [flow.hpp](../flow.hpp). Its constants are σ = 10, ρ = 28 and β = 8/3, with classical RK4 step 0.00125. The rectangular domain is [−32, 32]² × [−8, 56]. The dyadic cell count per axis is \(n = 2^{d/3}\), with \(n\) at least the number of blocks per axis. The implementation supports 1 to 80 steps and up to 2²² cells per axis for the table lookup. Other parts of the solver have their own size limits. Use ordinary binary64 temporaries, `-ffp-contract=off` and no fast-math or reassociation.

## Why the margins work

Take a coordinate \(F_j\) of the RK4 map viewed as a real polynomial with the evaluator's binary64 constants. Let \(I_i\) interpolate linearly along source coordinate \(i\) on a cell of width \(w=64/n\). Each interpolation operator is a contraction in the supremum norm. The identity

\[
1-I_1I_2I_3=(1-I_1)+I_1(1-I_2)+I_1I_2(1-I_3)
\]

and the one-dimensional linear interpolation remainder imply

\[
\|F_j-I_1I_2I_3 F_j\|_\infty
\le \frac{w^2}{8}S_j,
\qquad S_j = \sum_{i=1}^3 \sup_B |\partial_{ii} F_j|.
\]

Each block \(B\) contains all of its aligned source cells and their descendants. The interpolant takes convex combinations of the eight corner values. Thus every child corner's image lies within \(w^2S_j/8\) of the parent corner range, before rounding errors. No mixed derivatives are needed.

The table propagates intervals for the state, three first partials and three pure second partials of each coordinate through **every RK4 stage of every step**. Initial first derivatives are the identity and initial second derivatives vanish. For each product \(ab\) the second derivative in coordinate \(i\) is \(a_{ii}b + 2 a_i b_i + a b_{ii}\). The second-derivative intervals at the final stage bound \(S_j\).

Let \(e_j\) bound the difference between the rounded evaluator and the real polynomial at a fixed input. Replacing both the sampled image and the eight interpolating vertices by rounded values adds at most \(2e_j\). The implementation pads each parent range by

\[
P_j(w) = \frac{w^2 S_j}{6} +
(23-\log_2 n)(2e_j+10^{-12}).
\]

Halving the width reduces the curvature term by a factor of four. Therefore \(P_j(w)-P_j(w/2)=w^2 S_j/8+2e_j+10^{-12}\), apart from rounding of the bounds. The reserve also covers the child's own padding. Dyadic alignment ensures parent and child use identical block coefficients. The small absolute allowance protects the conversion to physical endpoints.

Consequently the padded child range projects into the padded parent range. The inclusive grid-cover policy is monotone under this nesting. Each fine cycle projects to a coarser closed walk. Repeatedly removing zero-indegree cells at a coarse level preserves every such walk and all its forward paths, including connections through transient cells.

## Numerical qualifications

The implementation expands arithmetic intervals on both sides by several floating-point ulps using \(4\epsilon |v|+10^{-280}\), where \(\epsilon=2^{-52}\). State intervals enclose intermediate values and the separate absolute evaluator-error estimate accounts for roundoff at each arithmetic operation. Addition and subtraction add the input errors. Multiplication propagates \(\max|a|\,e_b+\max|b|\,e_a\). Each estimate also includes local roundoff and a positive inflation of the bound calculation. Constants and RK4 expression order must match the evaluator. The supplied checks are numerical tests of this implementation. They do not constitute a formal machine-checked floating-point proof or a validated flow enclosure.

## Timings and checks

A single CPU run of `bash test.sh` produced the following table. Maxima are over all blocks and output coordinates at depth 24, where each cell has width 0.25. The leading part of the margin decreases fourfold at each axis doubling. Tables of 16³ and 32³ entries require 192 KiB and 1.5 MiB, respectively. Peak test process RSS was below 3.3 MiB.

| τ | Steps | 16³ build time (s) | 16³ max margin | 32³ build time (s) | 32³ max margin |
|---|---:|---:|---:|---:|---:|
| 0.005 | 4 | 0.010 | 0.00001256 | 0.078 | 0.00001253 |
| 0.010 | 8 | 0.020 | 0.00005165 | 0.157 | 0.00005129 |
| 0.020 | 16 | 0.039 | 0.00021348 | 0.317 | 0.00020843 |
| 0.050 | 40 | 0.119 | 0.00161172 | 0.818 | 0.00143272 |
| 0.100 | 80 | 0.220 | 0.180898 | 1.686 | 0.0238271 |

For both block counts at each time, [nesting.cpp](nesting.cpp) samples one source cell in every block at each depth 24, 27 and 30. It evaluates all 27 vertices of the eight children and five additional dyadic points, comparing with the trilinear interpolant. It also checks that the full child padding fits in the padded parent range. Across 552,960 source cells, 14,929,920 child-vertex positions and 2,764,800 additional samples, no violations occurred. The largest absolute interpolation residual divided by the margin was 0.74962. The smallest remaining slack was about 3.30 × 10⁻¹⁰ in physical coordinates.

The generated `stats.log` lists step count, blocks per axis, table construction seconds, peak RSS in KiB, three mean margins and three maximum margins. The generated `nesting.log` lists step count, blocks per axis, source cells, child-vertex positions, additional samples, largest residual fraction, smallest slack and peak RSS in KiB.
