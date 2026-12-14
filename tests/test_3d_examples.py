"""Small numerical checks on the 3D example scripts."""

from collections import Counter
from pathlib import Path

import numpy as np


def test_ricker_example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from map_morse_graphs import compute

    graph = compute("ricker", depth=18, iterations=8)
    sources = {v for v, _ in graph.edges()}
    assert len(graph.edges()) == 9
    assert Counter(tuple(graph.annotations(v)) for v in graph.vertices()) == {
        ("x-1", "0", "0", "0"): 3,
        ("0", "x-1", "0", "0"): 3,
        ("0", "0", "x-1", "0"): 1,
    }
    assert all((v not in sources) == (graph.annotations(v)[0] == "x-1")
               for v in graph.vertices())


def test_oscillator_rk4_on_periodic_orbits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from ode_morse_graphs import oscillator, rk4

    z = np.array([-1., 0., 1.])
    r = np.sqrt(1+z/2)
    start = np.column_stack((r, np.zeros(3), z))
    tau = 2.15
    angle = (1+z/3)*tau
    expected = np.column_stack((r*np.cos(angle), r*np.sin(angle), z))
    np.testing.assert_allclose(rk4(oscillator, start, tau, 86), expected,
                               rtol=0, atol=1e-7)
