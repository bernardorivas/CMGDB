"""Cubical pairs on which the lowered image can differ from its generator by a boundary."""

from itertools import permutations, product

import pytest

import CMGDB


ORDERS = [pytest.param(order, id="".join(map(str, order))) for order in permutations(range(3))]

# The cover maps each listed cube to the block from itself to the opposite cube and fixes every other cube.
# The identity is a selector on the pair, so each relative Betti number counts the expected copies of x-1.
OPPOSITE = {
    (1, 1, 1): (1, 1, 1),
    (1, 5, 5): (2, 5, 6),
    (2, 4, 3): (2, 2, 3),
    (3, 1, 4): (3, 1, 4),
    (3, 4, 4): (3, 4, 4),
    (3, 5, 3): (3, 5, 3),
    (3, 6, 4): (3, 6, 4),
    (4, 5, 4): (4, 5, 4),
    (5, 1, 5): (5, 1, 3),
    (5, 5, 4): (5, 5, 4),
    (5, 6, 1): (5, 5, 3),
    (6, 2, 6): (6, 2, 6),
}


def permute(v, order):
    return tuple(v[k] for k in order)


def linear(v, sizes):
    return v[0] + sizes[0] * (v[1] + sizes[1] * v[2])


def check_blocks(opposite, betti, *, check_annotation=False):
    n = 8

    def corner(rect):
        return tuple(round(x * n) for x in rect[:3])

    def box_map(rect):
        v = corner(rect)
        w = opposite.get(v, v)
        # Shrink off grid faces to cover exactly the designated block.
        return ([(min(a, b) + 0.001) / n for a, b in zip(v, w)]
                + [(max(a, b) + 0.999) / n for a, b in zip(v, w)])

    model = CMGDB.Model(9, [0.0] * 3, [1.0] * 3, box_map)
    compute = CMGDB.ComputeConleyMorseGraph if check_annotation else CMGDB.ComputeMorseGraph
    graph, transitions = compute(model)
    cells = {corner(graph.phase_space_box(i)): i for i in range(transitions.num_vertices())}
    assert len(cells) == n**3
    for v, i in cells.items():
        w = opposite.get(v, v)
        block = product(*(range(min(a, b), max(a, b) + 1) for a, b in zip(v, w)))
        assert set(transitions.adjacencies(i)) == {cells[u] for u in block}

    expected = ["x-1" * b or "0" for b in betti]
    S = [cells[v] for v in opposite]

    def annotation(morse_graph):
        target = set(S)
        (vertex,) = (v for v in morse_graph.vertices() if set(morse_graph.morse_set(v)) == target)
        return morse_graph.annotations(vertex)

    if check_annotation:
        assert annotation(graph) == expected

    # The explicit API uses linear cube indices, while the grid uses tree order.
    sizes = [n] * 3
    index = {i: linear(v, sizes) for v, i in cells.items()}
    X = sorted({j for i in S for j in transitions.adjacencies(i)})
    A = sorted(set(X) - set(S))
    images = {index[i]: [index[j] for j in transitions.adjacencies(i)] for i in X}
    explicit = CMGDB.ComputeConleyIndex([index[i] for i in X], [index[i] for i in A],
                                        sizes, [False] * 3, images, True)
    scalar = CMGDB.ComputeConleyIndexForCells(model, graph, S)
    model.set_batch_map(lambda rows: [box_map(row) for row in rows])
    batch = CMGDB.ComputeConleyIndexForCells(model, graph, S, batch_chunk_size=3)
    assert scalar == expected
    assert batch == expected
    assert explicit == expected
    if check_annotation:
        batched_graph = CMGDB.ComputeConleyMorseGraphOnly(model, batch_chunk_size=3)
        assert annotation(batched_graph) == expected


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("omit, betti", [
    pytest.param((2, 4, 3), (2, 2, 0, 0), id="omit-243"),
    pytest.param(None, (1, 3, 0, 0), id="all-12"),
    pytest.param((3, 1, 4), (1, 3, 0, 0), id="omit-314"),
])
def test_relative_identity_selector(omit, betti, order):
    # Ranks from the cubical boundary matrices of cl(X) relative to cl(A) over F_5.
    opposite = {permute(v, order): permute(w, order) for v, w in OPPOSITE.items() if v != omit}
    check_blocks(opposite, betti)


def test_automatically_selected_morse_set():
    # Each block contains its successor and the other 26 cubes of X are fixed exits. The cycle is exactly one Morse set and F(A) = A.
    cycle = [
        (3, 5, 2), (2, 5, 2), (2, 5, 3), (4, 5, 3), (5, 5, 3), (5, 4, 2),
        (5, 5, 4), (5, 6, 4), (3, 6, 6), (2, 5, 4), (1, 5, 4), (3, 3, 4),
        (4, 3, 4), (4, 3, 3), (4, 2, 3), (3, 3, 3), (3, 4, 3), (3, 4, 2),
        (4, 4, 2), (4, 4, 1), (4, 3, 1), (3, 4, 1), (3, 5, 1),
    ]
    check_blocks(dict(zip(cycle, cycle[1:] + cycle[:1])), (0, 2, 0, 0), check_annotation=True)


@pytest.mark.parametrize("order", ORDERS)
def test_explicit_identity_on_relative_cubes(order):
    sizes = permute((8, 6, 4), order)
    cubes = [
        (5, 0, 0), (6, 1, 0), (6, 4, 0), (0, 5, 0), (3, 5, 0), (5, 2, 1),
        (1, 5, 1), (1, 0, 2), (5, 1, 2), (6, 2, 2), (2, 3, 2), (4, 3, 2),
        (0, 1, 3), (7, 1, 3), (4, 2, 3), (5, 3, 3),
    ]
    X = [linear(permute(v, order), sizes) for v in cubes]
    A = [X[0], X[11], X[14]]
    labels = CMGDB.ComputeConleyIndex(X, A, sizes, [False] * 3, {i: [i] for i in X}, True)
    assert labels == ["x-1" * 5, "x-1" * 3, "0", "0"]
