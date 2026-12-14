"""Compare sparse Leslie cells and forward closures with the installed CMGDB."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import CMGDB
import numpy as np


UPPER = np.array([110., 77., 54.])


def image(points):
    x, y, z = points.T
    head = (28.9*x + 29.8*y + 22*z) * np.exp(-0.1*(x + y + z))
    return np.column_stack((head, 0.7*x, 0.7*y))


def enclose(rects):
    return CMGDB.BoxMapBatch(image, np.asarray(rects), padding=False)


def check(depth):
    """Verify SCC membership and reachability, including transient paths."""
    model = CMGDB.Model(depth, [0.]*3, UPPER.tolist(),
                        lambda rect: enclose([rect])[0].tolist())
    model.set_batch_map(enclose)
    graph = CMGDB.ComputeMorseGraphOnly(model)
    counts = 2**((depth + 2 - np.arange(3)) // 3)
    sizes = UPPER / counts
    source = Path('runs') / str(depth)
    by_digest = {}
    for path in source.glob('node*.u64'):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        by_digest[digest] = int(path.stem[4:])
    order = {}
    for node in graph.vertices():
        rect = np.asarray(graph.morse_set_boxes(node))
        ijk = (rect[:, :3]/sizes).astype(np.int64)
        np.testing.assert_array_equal(rect[:, :3], ijk*sizes)
        np.testing.assert_array_equal(rect[:, 3:], (ijk+1)*sizes)
        ids = np.ravel_multi_index(ijk.T, counts).astype('<u8')
        order[node] = by_digest[hashlib.sha256(np.sort(ids)).hexdigest()]
    bfs = subprocess.check_output(['./reach', str(depth)], text=True)
    rows = [json.loads(line) for line in bfs.splitlines()]
    if len(order) != len(rows) or set(order.values()) != set(range(len(rows))):
        raise ValueError(f'SCC mismatch at {depth}')
    pairs = {(r['node'], j) for r in rows for j in r['reaches'] if j != r['node']}
    if pairs != {(order[i], order[j]) for i, j in graph.edges_unreduced()}:
        raise ValueError(f'Reachability mismatch at {depth}')
    print(f'Depth {depth} matched {len(rows)} cyclic SCCs and {len(pairs)} ordered pairs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('depths', nargs='*', type=int, default=[18, 21])
    for depth in parser.parse_args().depths:
        check(depth)
