"""Compare an adaptive vertex table to a previously computed sweep graph."""

import argparse
import csv
from pathlib import Path

import CMGDB
import numpy as np


def compare(depth, vertices, reference):
    n = 1 << (depth // 3)
    lower, upper = [-32., -32., -8.], [32., 32., 56.]
    table = np.memmap(vertices, mode="r", dtype="<f8").reshape((n+1, n+1, n+1, 3))

    def sampled(points):
        indices = (np.asarray(points) - lower) * (n / 64.)
        if not np.array_equal(indices, np.rint(indices)):
            raise ValueError("A query did not fall on the fine vertex lattice")
        return table[tuple(indices.astype(int).T)]

    def batch(rects):
        return CMGDB.BoxMapBatch(sampled, np.asarray(rects), padding=False)

    model = CMGDB.Model(depth, lower, upper, lambda r: batch([r])[0].tolist())
    model.set_batch_map(batch)
    graph = CMGDB.ComputeMorseGraphOnly(model, batch_chunk_size=1024)
    # Reference cell files concatenate sorted components. Their order is
    # descending cardinality, then increasing first cell ID.
    identifiers = {}
    for node in graph.vertices():
        p = np.asarray(graph.morse_set_boxes(node))
        x, y, z = ((p[:, :3] - lower) * (n / 64.)).astype("<u8").T
        identifiers[node] = np.sort((x*n+y)*n+z)
    ordered = sorted(identifiers, key=lambda v: (-len(identifiers[v]), identifiers[v][0]))
    order = {node: i for i, node in enumerate(ordered)}
    with (reference / "components.csv").open() as f:
        sizes = [int(row["cells"]) for row in csv.DictReader(f)]
    if sizes != [len(identifiers[v]) for v in ordered]:
        raise ValueError("Component sizes differ")
    expected = np.memmap(reference / "cells.u64", mode="r", dtype="<u8")
    if not np.array_equal(expected, np.concatenate([identifiers[v] for v in ordered])):
        raise ValueError("Component memberships differ")
    with (reference / "edges.csv").open() as f:
        edges = {(int(r["source"]), int(r["target"])) for r in csv.DictReader(f)}
    if {(order[u], order[v]) for u, v in graph.edges()} != edges:
        raise ValueError("Reduced graph edges differ")
    print(f"{reference.name} matched {len(order)} components, {len(expected)} cells "
          f"and {len(edges)} reduced edges.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("depth", type=int, choices=range(15, 25, 3))
    parser.add_argument("vertices", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    compare(args.depth, args.vertices, args.reference)
