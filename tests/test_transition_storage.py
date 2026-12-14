"""Internal transition targets are narrow, exported MapGraph views stay int64."""

import numpy as np
import pytest

import CMGDB


def _image(rect):
    # Four cells. Source 2 reaches both sinks, one via the transient cell 1.
    return [[0.125, 0.125], [0.125, 0.125], [0.375, 0.875], [0.875, 0.875]][
        int(4 * rect[0])
    ]


def _check_morse_graph(graph):
    cells = {v: tuple(graph.morse_set(v)) for v in graph.vertices()}
    assert sorted(cells.values()) == [(0,), (2,), (3,)]
    assert {(cells[u], cells[v]) for u, v in graph.edges()} == {
        ((2,), (0,)), ((2,), (3,))
    }


@pytest.mark.parametrize("batched", [False, True])
def test_cache_byte_limit_accounts_for_actual_target_width(monkeypatch, batched):
    # Exercise both the generic cover and direct batched uniform cover.
    model = CMGDB.Model(2, [0.0], [1.0], _image)
    if batched:
        model.set_batch_map(lambda rects: [_image(r) for r in rects])
    monkeypatch.setenv("CMGDB_MAPGRAPH_RESERVE_MIN_VERTICES", "1")
    monkeypatch.setenv("CMGDB_MAPGRAPH_RESERVE_EDGES", "1000")
    cap = "CMGDB_MAPGRAPH_HARD_MAX_CACHE_BYTES"
    # All caches have 5 offsets and 6 targets. Only temporary graphs use
    # 32-bit targets, even when the same computation also returns a graph.
    monkeypatch.setenv(cap, str(5 * 8 + 6 * 4 - 1))
    with pytest.raises(RuntimeError, match="edge/cache-byte"):
        CMGDB.ComputeMorseGraphOnly(model)
    monkeypatch.setenv(cap, str(5 * 8 + 6 * 4))
    _check_morse_graph(CMGDB.ComputeMorseGraphOnly(model))
    mg, lazy = CMGDB.ComputeMorseGraph(model, cache_map_graph=False)
    _check_morse_graph(mg)
    assert not lazy.has_cache()
    monkeypatch.setenv(cap, str(5 * 8 + 6 * 8 - 1))
    with pytest.raises(RuntimeError, match="edge/cache-byte"):
        CMGDB.ComputeMorseGraph(model)
    monkeypatch.setenv(cap, str(5 * 8 + 6 * 8))
    mg, cached = CMGDB.ComputeMorseGraph(model)
    _check_morse_graph(mg)
    offsets, targets = cached.csr_view()
    assert offsets.dtype == targets.dtype == np.int64
    assert not offsets.flags.writeable and not targets.flags.writeable
    assert offsets.tolist() == [0, 1, 2, 5, 6]
    assert targets.tolist() == [0, 0, 1, 2, 3, 3]


@pytest.mark.parametrize("limit", [5, 6])
def test_soft_edge_limit_does_not_repeat_batch_build(limit):
    scalar_calls, batch_sizes = [], []

    def scalar(rect):
        scalar_calls.append(rect)
        return _image(rect)

    def batch(rects):
        batch_sizes.append(len(rects))
        return [_image(r) for r in rects]

    model = CMGDB.Model(2, [0.0], [1.0], scalar)
    model.set_batch_map(batch)
    mg = CMGDB.ComputeMorseGraphOnly(model, max_cached_edges=limit, batch_chunk_size=2)
    _check_morse_graph(mg)
    assert batch_sizes == [2, 2]
    assert bool(scalar_calls) == (limit < 6)
