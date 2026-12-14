"""The Morse graph and its returned map graph must share final cell IDs."""

import pytest

import CMGDB


def _check_grid(mg, graph, boundaries, rows):
    assert graph.num_vertices() == len(boundaries) - 1
    assert [mg.phase_space_box(i) for i in range(graph.num_vertices())] == [
        [a, b] for a, b in zip(boundaries, boundaries[1:])
    ]
    assert [graph.adjacencies(i) for i in range(graph.num_vertices())] == rows


def test_single_root_grid_preserves_cell_order():
    def image(rect):
        return [0.14, 0.14] if rect[0] < 0.5 else [0.85, 0.85]

    model = CMGDB.Model(2, [0.0], [1.0], image)
    mg, graph = CMGDB.ComputeMorseGraph(model)
    _check_grid(mg, graph, [0, 0.25, 0.5, 0.75, 1], [[0], [0], [3], [3]])
    assert sorted(mg.morse_set(v) for v in mg.vertices()) == [[0], [3]]


@pytest.mark.parametrize("minimum", [1, 2])
def test_all_spurious_root_keeps_descendant_refinements(minimum):
    # The shift exceeds 1/8 but is smaller than 1/4. Both halves and their
    # children look recurrent until the grandchildren disprove recurrence.
    model = CMGDB.Model(minimum, 3, 1, 10000, [0.0], [1.0],
                        lambda rect: [x + 0.13 for x in rect])
    mg, graph = CMGDB.ComputeMorseGraph(model)
    assert mg.num_vertices() == 0
    _check_grid(mg, graph, [i / 8 for i in range(9)],
                [[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7], []])


def test_filtered_child_refines_only_its_half_after_failed_computation():
    fail = True

    def image(rect):
        if fail and rect[1] - rect[0] < 0.5:
            raise ValueError("failed on a refined cell")
        if rect[0] < 0.5:
            return [x + 0.33 for x in rect]
        return [0.85, 0.85]

    model = CMGDB.Model(1, 3, 1, 10000, [0.0], [1.0], image)
    with pytest.raises(ValueError, match="failed on a refined cell"):
        CMGDB.ComputeMorseGraph(model)

    fail = False
    mg, graph = CMGDB.ComputeMorseGraph(model)
    # Initial and minimum depth agree. The spurious left child still
    # contributes two cells; the surviving right half remains coarse.
    _check_grid(mg, graph, [0, 0.25, 0.5, 1], [[1, 2], [2], [2]])
    assert mg.num_vertices() == 1
    assert mg.morse_set(0) == [2]
