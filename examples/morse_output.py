"""Save numerical Conley–Morse graphs and 3D Morse sets with CMGDB."""
import json

import CMGDB as cm
import numpy as np

from CMGDB.morse_graph_parser import _display_powers


def plot(graph, output, rows=None):
    """Pass rows of box bounds plus node IDs to replot a saved computation."""
    from matplotlib import pyplot as plt

    source = cm.PlotMorseGraph(graph, morse_labels=True)
    (output/'graph.dot').write_text(source.source)
    for fmt in ('pdf', 'png', 'svg'):
        (output/f'graph.{fmt}').write_bytes(source.pipe(format=fmt))
    fig, _ = cm.PlotMorseSets3D(graph if rows is None else rows, show=False,
                                elev=19, azim=-53, rasterize=True)
    for fmt in ('pdf', 'png'):
        fig.savefig(output/f'sets.{fmt}', dpi=280, bbox_inches='tight')
    plt.close(fig)


def save(graph, output, settings, figures=True):
    output.mkdir(parents=True, exist_ok=True)
    nodes = []
    boxes = {}
    for v in graph.vertices():
        data = np.array(graph.morse_set_boxes(v))
        boxes[f'M{v}'] = data
        nodes.append(dict(id=v, cells=len(data), index=graph.annotations(v),
                          lower=data[:, :3].min(axis=0).tolist(),
                          upper=data[:, 3:].max(axis=0).tolist()))
    result = dict(**settings, edges=graph.edges(), nodes=nodes)
    np.savez_compressed(output/'cells.npz', **boxes)
    (output/'graph.json').write_text(json.dumps(result, indent=2)+'\n')
    if figures:
        plot(graph, output)
    return result


def print_indices(result):
    for node in result['nodes']:
        index = _display_powers(', '.join(node['index']))
        print(f"M({node['id']}) : ({index})")
