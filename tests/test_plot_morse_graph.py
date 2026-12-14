import CMGDB


class CountingMorseGraph:
    def __init__(self):
        self.edge_calls = 0

    @staticmethod
    def vertices():
        return (0, 1, 2)

    def edges(self):
        self.edge_calls += 1
        return ((0, 1), (0, 2), (1, 2))

    @staticmethod
    def adjacencies(_vertex):
        raise AssertionError("PlotMorseGraph must not issue per-node adjacency queries")

    @staticmethod
    def annotations(vertex):
        return ("index",) if vertex == 1 else ()


def test_plot_morse_graph_caches_reduced_edges_once():
    morse_graph = CountingMorseGraph()

    source = CMGDB.PlotMorseGraph(morse_graph, clist=["#112233"])

    assert morse_graph.edge_calls == 1
    assert "0 -> 1;" in source.source
    assert "0 -> 2;" in source.source
    assert "1 -> 2;" in source.source
    assert '1 [label="1 : (index)"' in source.source
    assert "{rank=same; 2 };" in source.source
    assert "{rank=same; 0 };" in source.source


def test_morse_labels_change_only_the_displayed_vertex_ids():
    graph = CountingMorseGraph()
    original = CMGDB.PlotMorseGraph(graph).source
    labeled = CMGDB.PlotMorseGraph(graph, morse_labels=True).source
    assert '0 [label="M(0)"' in labeled
    assert '1 [label="M(1) : (index)"' in labeled
    for v in graph.vertices():
        labeled = labeled.replace(f'label="M({v})', f'label="{v}')
    assert labeled == original


def test_index_superscripts_round_trip_through_dot(tmp_path):
    graph = CountingMorseGraph()
    index = ("x^12-1", "x^3+x^2+x+1", "0", "0")
    graph.annotations = lambda v: index if v == 1 else ("0",) * 4
    for use_m in (False, True):
        prefix = "M(1)" if use_m else "1"
        source = CMGDB.PlotMorseGraph(graph, morse_labels=use_m).source
        displayed = f'{prefix} : (x¹²-1, x³+x²+x+1, 0, 0)'
        assert f'label="{displayed}"' in source
        assert graph.annotations(1) == index
        path = tmp_path / "graph.dot"
        path.write_text(source)
        parsed = CMGDB.MorseGraph.from_dot(path)
        assert parsed.labels[1] == f"{prefix} : ({', '.join(index)})"
        assert f'label="{displayed}"' in CMGDB.plot_derived_graph(parsed).source
        reduced = CMGDB.nontrivial_cmgraph(parsed)
        assert reduced.nodes == [1]
        assert 'x¹²-1, x³+x²+x+1' in CMGDB.plot_derived_graph(reduced).source
