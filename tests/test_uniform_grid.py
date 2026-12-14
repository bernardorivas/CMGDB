"""Compare batched transition building with scalar TreeGrid geometry and cover."""

import numpy as np
import pytest

import CMGDB


def check_against_tree(model, image):
    # The lazy path evaluates the scalar map and covers each image on demand.
    ref, lazy = CMGDB.ComputeMorseGraph(
        model, cache_transition_graph=False, cache_map_graph=False)
    seen = []

    def batch(rects):
        seen.extend(rects.tolist())
        return [image(rect) for rect in rects]

    model.set_batch_map(batch)
    graph, cached = CMGDB.ComputeMorseGraph(
        model, cache_transition_graph=True, cache_map_graph=True, batch_chunk_size=13)
    n = lazy.num_vertices()
    assert cached.num_vertices() == n
    # The last pass builds the returned graph on the joined grid.
    assert seen[-n:] == [ref.phase_space_box(i) for i in range(n)]
    offsets, targets = cached.csr_view()
    for i in range(n):
        assert targets[offsets[i]:offsets[i + 1]].tolist() == lazy.adjacencies(i)
    assert graph.edges_unreduced() == ref.edges_unreduced()
    assert [graph.morse_set(v) for v in graph.vertices()] == [
        ref.morse_set(v) for v in ref.vertices()]
    return cached


@pytest.mark.parametrize("dim,depth", [(1, 7), (2, 8), (2, 9), (3, 8), (4, 9), (4, 2)])
def test_shifted_uniform_grid(dim, depth):
    # Identity images touch neighbors across faces, edges and vertices.
    lo = [-1.7, 0.1, -3.0, 100.1][:dim]
    hi = [0.2, 10.0, -0.3, 100.7][:dim]

    def image(rect):
        return list(rect)

    model = CMGDB.Model(depth, lo, hi, image)
    assert check_against_tree(model, image).num_vertices() == 2**depth


def test_inclusive_ties_clipping_and_escape():
    images = [
        [-0.5, -0.1], [-0.1, 0.0], [0.5, 0.5], [1.0, 1.1], [1.1, 1.2],
        [np.nextafter(0.5, 1.0)] * 2, [0.5 + 2**-40] * 2, [-1.0, 2.0],
    ]

    def image(rect):
        return images[int(rect[0] * 8)]

    model = CMGDB.Model(3, [0.0], [1.0], image)
    graph = check_against_tree(model, image)
    assert [graph.adjacencies(i) for i in range(8)] == [
        [], [0], [3, 4], [7], [], [3, 4], [4], list(range(8))]


def test_periodic_seam():
    def image(rect):
        return [x + 0.25 for x in rect]

    model = CMGDB.Model(4, [0.0], [1.0], [True], image)
    assert check_against_tree(model, image).adjacencies(15) == [2, 3, 4]


def test_adaptive_grid_with_power_of_two_size():
    # Refining only the cell containing this point leaves eight mixed-depth
    # cells. A power-of-two vertex count is insufficient to infer uniformity.
    def image(rect):
        return [0.33] * 4

    model = CMGDB.Model(6, 6, 2, 10000, [0.0, 0.0], [1.0, 1.0], image)
    assert check_against_tree(model, image).num_vertices() == 8
