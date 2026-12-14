"""Small CPU correctness and work-count probes for docs/parallelism.md."""

import math

import numpy as np

import CMGDB


def propagate(seed, source, target):
    """Synchronous packed Boolean propagation, including the last no-change pass."""
    masks = seed.copy()
    active = masks != 0
    degree = np.bincount(source, minlength=len(seed))
    passes = active_edges = 0
    while active.any():
        passes += 1
        # Count the work of a hypothetical frontier that visits only changed rows.
        active_edges += int(degree[active].sum())
        updated = masks.copy()
        np.bitwise_or.at(updated, target, masks[source])
        active = updated != masks
        masks = updated
    return masks, passes, active_edges


def check_graph(name, model):
    # On a single uniform level the output sets are the cyclic SCCs of this CSR.
    morse, graph = CMGDB.ComputeMorseGraph(model, cache_map_graph=True)
    offsets, target = graph.csr_view()
    n = len(offsets) - 1
    source = np.repeat(np.arange(n), np.diff(offsets))
    groups = [np.asarray(morse.morse_set(i)) for i in morse.vertices()]
    if not 1 <= len(groups) <= 64:
        raise ValueError("The probe requires 1 to 64 Morse sets")
    # Use one pivot per known set. This checks recovery, not SCC discovery.
    seed = np.zeros(n, dtype=np.uint64)
    for i, cells in enumerate(groups):
        seed[cells[0]] = 1 << i
    forward, _, _ = propagate(seed, source, target)
    backward, passes, active_edges = propagate(seed, target, source)
    edges = set()
    for i, cells in enumerate(groups):
        component = np.flatnonzero((forward & backward) & (1 << i))
        np.testing.assert_array_equal(component, np.sort(cells))
        v = cells[0]
        if len(cells) == 1 and v not in target[offsets[v]:offsets[v + 1]]:
            raise AssertionError("A singleton Morse set needs a one-step self-loop")
        for j in range(len(groups)):
            if i != j and int(backward[v]) & (1 << j):
                edges.add((i, j))
    if edges != set(morse.edges_unreduced()):
        raise AssertionError("Unreduced Morse relation differs")
    native = CMGDB.MorseReachabilityMasks(graph, morse, list(range(n)))
    np.testing.assert_array_equal(backward, native)
    print(f"{name}: {n} cells, {len(target)} edges, {len(groups)} sets, "
          f"{passes} reverse passes, {passes * len(target)} full edge visits, "
          f"{active_edges} changed-row edge visits")


def shift(rect):
    # Send each of 256 intervals to the next midpoint. The last is fixed.
    point = min(rect[0] + 1.5, 255.5)
    return [point, point]


def leslie(rect):
    def point(z):
        x, y = z
        return [(23.5 * x + 23.5 * y) * math.exp(-0.1 * (x + y)), 0.7 * x]

    return CMGDB.BoxMap(point, rect, padding=True)


def entries(matrix):
    return [(int(i), int(j), int(matrix[i, j])) for i, j in zip(*np.nonzero(matrix))]


def check_field():
    # Two triangle loops share a vertex. Fill the first and reflect both.
    d1 = np.zeros((5, 6), dtype=np.int64)
    for j, (a, b) in enumerate([(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)]):
        d1[a, j], d1[b, j] = -1, 1
    d2 = np.array([[1, 1, 1, 0, 0, 0]], dtype=np.int64).T
    f0 = np.eye(5, dtype=np.int64)[:, [0, 2, 1, 4, 3]]
    f1 = -np.eye(6, dtype=np.int64)[:, [2, 1, 0, 5, 4, 3]]
    f2 = np.array([[-1]], dtype=np.int64)
    np.testing.assert_array_equal((d1 @ d2) % 5, 0)
    for d, f, g in [(d1, f1, f0), (d2, f2, f1)]:
        left = ((d % 5) @ (f % 5)) % 5
        right = ((g % 5) @ (d % 5)) % 5
        np.testing.assert_array_equal(left, right)
    args = ([5, 6, 1], [[], entries(d1), entries(d2)], [entries(f) for f in (f0, f1, f2)])
    for solve in (CMGDB.ComputeRelativeShiftClass, CMGDB.ComputeRelativeHomologyShiftClass):
        result = solve(*args)
        np.testing.assert_array_equal(result["homology_dimensions"], [1, 1, 0])
        np.testing.assert_array_equal(result["shift_class"], ["x-1", "x+1", "0"])
    print("F5 reflection: both solvers recovered x-1, x+1, 0")


if __name__ == "__main__":
    check_graph("chain", CMGDB.Model(8, [0.0], [256.0], shift))
    check_graph("Leslie", CMGDB.Model(14, [0.0, 0.0], [90.0, 70.0], leslie))
    check_field()
