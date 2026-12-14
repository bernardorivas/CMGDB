"""Compare the sparse graph with a full CMGDB grid in the current directory."""
import argparse
import csv
import hashlib
from pathlib import Path

import CMGDB
import numpy as np


def rhs(x, y, z):
    return 10*(y-x), x*(28-z)-y, x*y-(8./3.)*z


def check(depth, ms):
    n = 2**(depth//3)
    lo = [-32., -32., -8.]
    hi = [32., 32., 56.]
    h = 0.00125

    def flow(points):
        x, y, z = np.ascontiguousarray(points.T)
        for _ in range(ms*4//5):
            a, b, c = rhs(x, y, z)
            e, f, g = rhs(x+h/2*a, y+h/2*b, z+h/2*c)
            i, j, k = rhs(x+h/2*e, y+h/2*f, z+h/2*g)
            l, m, o = rhs(x+h*i, y+h*j, z+h*k)
            x = x+h/6*(a+2*e+2*i+l)
            y = y+h/6*(b+2*f+2*j+m)
            z = z+h/6*(c+2*g+2*k+o)
        return np.column_stack((x, y, z))

    def batch(rects):
        return CMGDB.BoxMapBatch(flow, np.asarray(rects), padding=False)

    root = Path('runs')/f't{ms}d{depth}'
    cells = np.memmap(root/'cells.u64', mode='r', dtype='<u8')
    by_digest = {}
    start = 0
    with (root/'components.csv').open() as f:
        for row in csv.DictReader(f):
            stop = start + int(row['cells'])
            by_digest[hashlib.sha256(cells[start:stop]).digest()] = int(row['node'])
            start = stop
    with (root/'edges.csv').open() as f:
        edges = {(int(r['source']), int(r['target'])) for r in csv.DictReader(f)}

    model = CMGDB.Model(depth, lo, hi, lambda rect: batch([rect])[0].tolist())
    model.set_batch_map(batch)
    graph = CMGDB.ComputeMorseGraphOnly(model, batch_chunk_size=1024)
    order = {}
    for i in graph.vertices():
        p = np.asarray(graph.morse_set_boxes(i))
        x, y, z = np.rint((p[:, :3]-lo)*(n/64)).astype('<u8').T
        ids = np.sort((x*n+y)*n+z)
        order[i] = by_digest.pop(hashlib.sha256(ids).digest())
    if by_digest or start != len(cells):
        raise ValueError('Unmatched components')
    if {(order[i], order[j]) for i, j in graph.edges()} != edges:
        raise ValueError('Reduced graph mismatch')
    print(f'Depth {depth}, tau {ms/1000:g} matched {len(order)} components, '
          f'{start} cells and {len(edges)} reduced edges.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('depth', type=int, choices=(12, 15, 18, 21, 24))
    parser.add_argument('ms', type=int, choices=range(5, 101, 5))
    opts = parser.parse_args()
    check(opts.depth, opts.ms)
