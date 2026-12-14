# 3D maps and time maps

Run these scripts from the root of this fork with CMGDB installed. Graphviz's
`dot` command renders the graphs. Use `--no-figures` for numerical output alone.

```bash
python examples/map_morse_graphs.py --system leslie --depth 24
python examples/map_morse_graphs.py --system henon
python examples/map_morse_graphs.py --system ricker
python examples/ode_morse_graphs.py --system aizawa --depth 21
python examples/ode_morse_graphs.py --system oscillator --depth 21
python examples/ode_morse_graphs.py --system busse --depth 21
python examples/ode_morse_graphs.py --system lorenz --depth 21
```

Each run writes the reduced edges, vertex indices and settings to `graph.json`.
The array `M0` in `cells.npz` gives the boxes of vertex 0 in the order
`[xlo, ylo, zlo, xhi, yhi, zhi]`. Vertex numbers are local to a run.
Use `--out DIR` to select a directory, especially when varying the time or step size.

The plots use the fork's default colors, ellipses and arrows. With a live
Conley–Morse graph `g`, the plotting calls are

```python
import CMGDB as cm
cm.PlotMorseGraph(g, morse_labels=True)
cm.PlotMorseSets3D(g)
```

For example, `M(1) : (0, x⁴-1, 0, 0)` lists the four index annotations
in order from degree 0 through 3. Omit `morse_labels` for the original numeric
IDs. The plots and terminal display powers as superscripts. In the saved
JSON and in `g.annotations(v)`, powers keep their original caret notation.
The 3D plot draws the exterior faces of the actual grid boxes at scale 1.

## Direct maps

- **Leslie** uses the [paper's three-class model](https://github.com/begelb/latent_dynamics/blob/e25e03e62d8b13c60e8cf2341e773a16ff455801/docs/figure_contracts/leslie3d_ground_truth.md)
  on [0,110] × [0,77] × [0,54]. Its image is
  ((28.9x + 29.8y + 22z) exp(−0.1(x+y+z)), 0.7x, 0.7y).
  At depth 24 the graph has six vertices and one sink. The two published
  period-four attractors separate on finer grids. For the sparse search
  and uniform-depth reachability see [the benchmark](../benchmarks/leslie3d/README.md).
- **Generalized Hénon** sends (x,y,z) to (1 − 1.16y² + 0.04z, x, y).
  The cube [−1.25,1.25]³ is translated by (2.5/256, 0, −2.5/256).
  This places the two shift coordinates halfway between grid planes at
  depth 21 and keeps y = 0 on a grid plane. The full graph has three
  vertices, an attracting four-cycle, a saddle four-cycle and a saddle fixed point.
- **Ricker** uses three competing populations on [0,1.5]³, cyclic subscripts
  and immigration. One step is
  Fᵢ(x) = 0.032 + xᵢ exp(1.6(1 − xᵢ − 1.5xᵢ₊₁ − 1.8xᵢ₊₂)).
  The default computes the eighth iterate by advancing the corner points
  eight times before forming one image box. At depth 18 it has seven
  vertices, including three sinks. Try `--iterations 1` for a one-generation
  comparison. Time sampling can change the graph and the induced index maps.

## ODEs

All fields are in [ode_morse_graphs.py](ode_morse_graphs.py). Each row gives
the default time and the number of classical RK4 steps. Counts are for depth
21, including all vertices, with edges after transitive reduction.

| Field | Domain | τ | Steps | Vertices | Edges |
|---|---|---:|---:|---:|---:|
| Aizawa | [−2,2]² × [−3,2.5] | 1.65 | 132 | 4 | 3 |
| Bistable oscillator | [−1.5,1.5]³ | 2.15 | 86 | 6 | 7 |
| Busse–Heikes | [−1.25,1.25]³ | 3 | 240 | 27 | 56 |
| Lorenz | [−12,12]² × [−3,21] | 0.5 | 100 | 3 | 2 |

The Aizawa flow has x′ = (z−a)x − by, y′ = bx + (z−a)y and
z′ = c + dz − z³/3 − (x²+y²)(1+ez) + fzx³. Here
(a,b,c,d,e,f) = (1.4,3.5,0.1,1,0.25,0.1). The two attracting sets
contain an equilibrium and a periodic orbit, respectively.

The oscillator in cylindrical coordinates is r′ = r(1 + z/2 − r²),
θ′ = 1 + z/3 and z′ = z(1−z²). The attracting circles have
(z,r) = (−1,√0.5) and (1,√1.5). The circle at (0,1) is a saddle.
The other three sets contain the equilibria on the axis.
For an independent check use `--solver radial` with SciPy. This integrates
z, the linear radial growth factor s, the integral of s² and the angle once
per z level using DOP853. The final radius is r₀s / √(1 + 2r₀²∫s²dt).

The real Busse–Heikes amplitudes satisfy x′ = x(1 − x² − 2.3y² − 1.7z²)
and its cyclic permutations. Both signs are allowed, giving 27 equilibria
including the six axial sinks. The Lorenz equations are
x′ = 10(y−x), y′ = x(8−z)−y and z′ = xy−8z/3. At ρ = 8 the two nonzero
equilibria are stable and the origin is a saddle.

## Numerical scope

Depth d means 2ᵈ cells in total. Each additional three subdivisions halve
all side lengths and multiply the cell count by eight. The examples use
`PrecomputedBoxMap` on the full lattice. Start with depth 18 or 21.
The ODE solver also supports `--solver torch --device cpu` and, with a
CUDA-enabled PyTorch installation and GPU, `--solver torch --device cuda`.
This example keeps double precision, so automatic selection skips Apple
MPS. For single-precision MPS integration, see the
[TorchBoxMap example](../docs/torch_box_map.md). CUDA and MPS are
experimental and still need comparison with CPU results on real GPUs.
The graph and homology stages run on the CPU.

The sampling rule takes the coordinatewise hull of eight corner images
without padding. Interior extrema and integration errors can escape this
hull. The graphs describe the sampled dynamics. Vary the depth, time
horizon and integration step to check sensitivity before interpreting
individual vertices or connections.
