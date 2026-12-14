# Sparse 3D Leslie benchmark

This standalone experiment uses the [three-class Leslie example](https://github.com/begelb/latent_dynamics/blob/e25e03e62d8b13c60e8cf2341e773a16ff455801/docs/figure_contracts/leslie3d_ground_truth.md) and the fork's nonperiodic dyadic cover convention. It runs on Linux with a C++17 compiler and 64-bit little-endian IDs. The model, domain and enclosure are fixed. It is separate from CMGDB's general Python calls.

Run in a scratch directory so generated cells and executables stay out of the checkout. Set `src` to the absolute path of this directory first.

```bash
src="$PWD/benchmarks/leslie3d"
work="$(mktemp -d)"
cd "$work"
bash "$src/compile.sh"
./leslie3 33 > results.jsonl
./reach 33 > reach33.jsonl
./sink_index 33 runs/33/node1.u64
./sink_index 33 runs/33/node7.u64
python "$src/check_betti.py"
python "$src/validate.py" 18 21 24
```

The last check needs NumPy and an installed CMGDB. It recomputes the reference graphs on the full grids and checks every recurrent cell and all ordered reachability pairs. On the test machine the native depth-24 reference needed more than 2 GiB. The independent Betti-number test needs only Python 3.9+ and the compiled program.

## What is computed

For `s = x + y + z`, the map sends a point to
`((28.9x + 29.8y + 22z) exp(-0.1s), 0.7x, 0.7y)` on the box with lower corner zero and upper corner (110, 77, 54). Each subdivision halves one axis, cycling through x, y, z.

* `leslie3 max_depth [first_output_depth]` starts with the entire domain. It retains only cyclic strongly connected components of a conservative parent graph. A fine cycle projects to a closed walk among its parent boxes, so no other parents are needed to find cyclic components. Corner-only images need not nest. During pruning, the code includes edge extrema where the weighted population equals ten times the corresponding fertility, plus a small numerical margin on the nonlinear coordinate. Since the three fertilities are distinct, no stationary point can lie in the interior of a face or the box. The linear coordinates use their exact endpoint rule.
* For reported levels the code switches to the paper's unpadded corner images. Compact 32-bit local IDs, bit masks for occupied rows and iterative Tarjan traversal avoid a dense grid and a full edge list. Every target outside a component counts as an exit, including targets removed by pruning. The sweep writes results for depths 18, 21, the last level, and all levels from the first output depth (default 24). Depth 63 is the three-axis key limit, with 21 bits per coordinate. The standard sweep to 63 produces about 1 GiB of files.
* Each JSON line reports `nodes` as pairs of cell count and closed flag. Node numbers are local to that depth. Files named `runs/D/nodeI.u64` hold sorted IDs `(x*ny + y)*nz + z`. The `edges` field counts edges within the retained candidates. It excludes transient paths.
* `reach D` starts from one representative per component and follows **every** corner-map edge, including paths through discarded cells. Its row table supports D up to 36. Reachability needs to be restricted to the desired nodes **before** transitive reduction. The six published sets at depth 33 correspond to local nodes 1, 7, 13, 4, 19, 0. There are 14 additional components containing 82 cells.
* `sink_index D file` computes all four Betti numbers of a union of closed cubes using vertical runs. It counts components through all 26 contacts, bounded complementary components through face adjacency, and the Euler characteristic by summing the numbers of vertical intervals over open grid faces, edges and vertices with alternating signs. By Alexander duality the number of bounded complementary components equals the second Betti number. The third vanishes in this bounded subset of 3-space. Thus `b1 = b0 + b2 - chi`. The test script checks these counts independently by reducing cubical boundary matrices over the field with five elements.
* The index shortcut requires a closed recurrent component, zero positive-degree homology and a single cyclic permutation of spatial components. The code checks every image interval for containment and a consistent successor. Images of cubes sharing a vertex include that corner's common image, so their closed rectangular fibers have a common point. For a cycle of length k the result is `(x^k-1,0,0,0)` over the field with five elements. Use `--betti` to check the space alone. An exit code of 2 with a null index means higher homology is present and the general induced-map computation is needed. Other errors reject invalid inputs. Use CMGDB/CHomP for all non-sinks, relative pairs, periodic domains and other dimensions.

The search uses floating-point arithmetic. The sampled graph alone cannot certify the global dynamics of the continuous map. At depth 33 it reproduces all six published cell lists and the reachability relation among them. The two closed sets separate at depth 29. Both first have four cyclic components at depth 32.
