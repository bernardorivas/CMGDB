"""Direct 3D maps. See ode_morse_graphs.md for domains and time maps."""
import argparse
from pathlib import Path
import time

import CMGDB as cm
import numpy as np


def leslie(points):
    x, y, z = points.T
    births = (28.9*x + 29.8*y + 22*z) * np.exp(-.1*(x+y+z))
    return np.column_stack((births, .7*x, .7*y))


def henon(points):
    x, y, z = points.T
    return np.column_stack((1 - 1.16*y*y + .04*z, x, y))


def ricker(points):
    """One generation of three-species cyclic competition with immigration."""
    nxt = np.roll(points, -1, axis=1)
    prev = np.roll(points, 1, axis=1)
    return .032 + points * np.exp(1.6*(1 - points - 1.5*nxt - 1.8*prev))


# Keep the domain fixed across depths. Stagger the two shift coordinates of
# the Hénon map by half a cell at depth 21 to avoid coincident grid faces.
OFFSET = 2.5 / 256
MAPS = {
    'leslie': (leslie, [0.]*3, [110., 77., 54.], 21, 1),
    'henon': (henon, [-1.25+OFFSET, -1.25, -1.25-OFFSET],
              [1.25+OFFSET, 1.25, 1.25-OFFSET], 21, 1),
    'ricker': (ricker, [0.]*3, [1.5]*3, 18, 8),
}


def compute(system, depth, iterations):
    func, lower, upper, _, _ = MAPS[system]
    if iterations < 1 or depth < 1:
        raise ValueError("depth and iterations must be positive")

    def evaluate(points):
        for _ in range(iterations):
            points = func(points)
        return points

    image = cm.PrecomputedBoxMap(evaluate, lower, upper, depth, padding=False,
                                 batch_points=32768)
    model = cm.Model(depth, lower, upper, image)
    model.set_batch_map(image.batch)
    # Limit the initial reservation on the 256^3 Leslie grid.
    reserve = 160_000_000 if system == 'leslie' and depth == 24 else 0
    return cm.ComputeConleyMorseGraphOnly(model, batch_chunk_size=4096, reserve_edges=reserve)


if __name__ == '__main__':
    if __package__:
        from .morse_output import print_indices, save
    else:
        from morse_output import print_indices, save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system', choices=MAPS, default='leslie')
    parser.add_argument('--depth', type=int)
    parser.add_argument('--iterations', type=int, help='map iterations per transition')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    _, lower, upper, depth, iterations = MAPS[args.system]
    if args.depth is not None:
        depth = args.depth
    if args.iterations is not None:
        iterations = args.iterations
    start = time.perf_counter()
    graph = compute(args.system, depth, iterations)
    settings = dict(system=args.system, bounds=[lower, upper], depth=depth,
                    iterations=iterations, seconds=time.perf_counter()-start)
    out = args.out or Path(f'{args.system}-{depth}-iter{iterations}')
    result = save(graph, out, settings, not args.no_figures)
    print_indices(result)
