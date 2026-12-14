"""Opt-in PyTorch benchmark for the cover stage on complete nonperiodic grids.

Run with CMGDB and PyTorch 2.x installed, e.g.
    python benchmarks/torch_cover.py --device cpu --depth 12
    python benchmarks/torch_cover.py --device cuda --depth 15
    python benchmarks/torch_cover.py --sweep

Compares both CSR arrays with MapGraph.csr_view(), including row order.
Timings cover already-resident float64 images through ordered sparse output.
They exclude the model, transfers, SCC decomposition and Conley indices.
The CPU exercise always runs. The default --device auto also runs a CUDA
exercise if available. The sweep checks all supported depths without timing.
Limits are 65,536 rows and 4,000,000 edges. This script does not change
the CMGDB backend.
"""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
import torch

import CMGDB as cm


# 64-bit packed (source, target) keys and whole-device sorting. Keep even
# extreme images bounded before expanding rows. The benchmark is for small
# experiments, with no adaptive, periodic or subgrid dispatch.
MAX_DEPTH = 16
MAX_EDGES = 4_000_000
UNIT = 1 << 60
PAD = 1 << 10


@torch.no_grad()
def cover_csr(images, lower, upper, depth, max_edges=MAX_EDGES):
    """Convert one image per source, in TreeGrid order, to int64 CSR."""
    if images.ndim != 2 or images.dtype != torch.float64:
        raise ValueError("expected a matrix of float64 image bounds")
    dim = images.shape[1] // 2
    if not (1 <= dim <= 4 and dim <= depth <= MAX_DEPTH):
        raise ValueError(f"need 1 to 4 dimensions and dim <= depth <= {MAX_DEPTH}")
    n = 1 << depth
    if images.shape != (n, 2 * dim) or lower.shape != (dim,) or upper.shape != (dim,):
        raise ValueError("wrong shape for a complete grid")
    if not 0 < max_edges <= MAX_EDGES:
        raise ValueError(f"edge limit must be in [1, {MAX_EDGES}]")
    device = images.device
    if any(x.device != device or x.dtype != images.dtype for x in (lower, upper)):
        raise ValueError("domain and images must be float64 on the same device")
    extent = upper - lower
    a, b = images.chunk(2, dim=1)
    left = (a - lower) / extent
    right = (b - lower) / extent
    valid = ((extent > 0) & extent.isfinite()).all()
    valid &= (left.isfinite() & right.isfinite() & (a <= b)).all()
    if not valid.item():
        raise ValueError("expected positive finite domain and finite ordered images")

    # Match TreeGrid::coverAccept(RectGeo). Reject outside rows BEFORE
    # clamping. The extra lower unit includes the left neighbor at equality.
    bits = [(depth + dim - 1 - d) // dim for d in range(dim)]
    shift = torch.tensor([60 - k for k in bits], device=device)
    outside = ((right < 0) | (left > 1)).any(dim=1)
    lb = (left.clamp(0, 1) * UNIT).long() - PAD - 1
    ub = (right.clamp(0, 1) * UNIT).long() + PAD
    first = lb.clamp_min_(0) >> shift
    last = ub.clamp_max_(UNIT - 1) >> shift
    widths = last - first + 1
    counts = widths.prod(dim=1).masked_fill_(outside, 0)
    offsets = counts.new_zeros(n + 1)
    torch.cumsum(counts, dim=0, out=offsets[1:])
    total = offsets[-1].item()
    if total > max_edges:
        raise MemoryError(f"{total:,} edges exceed the limit of {max_edges:,}")
    if not total:
        return offsets, counts.new_empty(0)

    # Expand just the edges. Decode a mixed-radix position in each image,
    # then interleave coordinate bits in the tree's cyclic split order.
    src = torch.repeat_interleave(counts, output_size=total)
    rank = torch.arange(total, device=device) - offsets[src]
    if dim == 1:
        return offsets, first[src, 0] + rank
    keys = src << depth
    for d in reversed(range(dim)):
        width = widths[src, d]
        coord = first[src, d] + rank % width
        if d:
            rank = rank // width
        axis = torch.arange(1 << bits[d], device=device)
        spread = torch.zeros_like(axis)
        start = (depth - 1 - d) % dim
        for k in range(bits[d]):
            spread |= ((axis >> k) & 1) << (start + dim * k)
        keys |= spread[coord]
    # TreeGrid visits targets in ascending leaf order, not Cartesian order.
    return offsets, torch.sort(keys).values & (n - 1)


def benchmark_map(dim):
    """A nonlinear map and a flow, then two population maps."""
    if dim == 1:
        def logistic(r):
            a, b = r.T
            def f(x):
                return 3.2 * x * (1 - x)
            return np.column_stack((np.minimum(f(a), f(b)), f(np.clip(0.5, a, b))))
        return "logistic", [0.], [1.], logistic

    if dim == 2:
        # Time-one map of r'=r(1-r^2), theta'=1.
        def hopf(p):
            x, y = p.T
            scale = 1 / np.sqrt(np.exp(-2.) + (1 - np.exp(-2.)) * (x*x + y*y))
            return np.column_stack((x*np.cos(1.) - y*np.sin(1.),
                                    x*np.sin(1.) + y*np.cos(1.))) * scale[:, None]
        return "Hopf", [-1.4]*2, [1.4]*2, lambda r: cm.BoxMapBatch(hopf, r)

    if dim == 3:
        def leslie(p):
            x, y, z = p.T
            births = (28.9*x + 29.8*y + 22*z) * np.exp(-0.1*(x + y + z))
            return np.column_stack((births, 0.7*x, 0.7*y))
        return "Leslie", [0.]*3, [110., 77., 54.], lambda r: cm.BoxMapBatch(leslie, r)

    def leslie4(r):
        lo, hi = np.split(r, 2, axis=1)
        a, b = lo.sum(axis=1), hi.sum(axis=1)
        def f(x):
            return 80*x*np.exp(-0.1*x)
        survival = [0.5, 0.7, 0.7]
        return np.column_stack((np.minimum(f(a), f(b)), lo[:, :3]*survival,
                                f(np.clip(10., a, b)), hi[:, :3]*survival))
    return "Leslie", [0.]*4, [295., 148., 104., 73.], leslie4


def probes(dim, depth):
    """Exact faces, the integer padding threshold, clipping and empty rows."""
    shape = 1 << ((depth + dim - 1 - np.arange(dim)) // dim)
    delta = np.spacing(0.5)
    values = np.array([-1., 0., 0.5-9*delta, 0.5-8*delta, 0.5,
                       0.5+8*delta, 0.5+9*delta, 1., 2.])
    def batch(r):
        ij = (r[:, :dim] * shape).astype(int)
        row = np.ravel_multi_index(ij.T, tuple(shape))
        points = values[row % len(values), None]
        boxes = np.broadcast_to(points, (len(row), 2*dim)).copy()
        boxes[row == 0, :dim] = -1.
        boxes[row == 0, dim:] = 2.
        boxes[row == 1] = r[row == 1]
        return boxes
    return "boundary", [0.]*dim, [1.]*dim, batch


def reference(case, depth):
    """Capture the exact image stream used by a real MapGraph cache build."""
    name, lo, hi, mapping = case
    chunks = []
    capture = False

    def batch(rects):
        result = mapping(np.asarray(rects))
        if capture:
            chunks.append(result)
        return result

    model = cm.Model(depth, lo, hi, lambda r: batch([r])[0].tolist())
    model.set_batch_map(batch)
    _, graph = cm.ComputeMorseGraph(model, cache_map_graph=False,
                                    cache_transition_graph=True,
                                    max_cached_edges=MAX_EDGES)
    capture = True
    graph.build_cache(max_cached_edges=MAX_EDGES)
    images = np.concatenate(chunks)
    return name, (images, lo, hi), graph.csr_view()


def exercise(case, depth, devices, repeat):
    name, inputs, reference_arrays = reference(case, depth)
    for device in devices:
        tensors = [torch.as_tensor(x, dtype=torch.float64, device=device) for x in inputs]
        offsets, indices = cover_csr(*tensors, depth)
        for actual, expected in zip((offsets, indices), reference_arrays):
            np.testing.assert_array_equal(actual.cpu().numpy(), expected)
        if not repeat:
            continue
        timings = []
        for _ in range(repeat):
            if device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            cover_csr(*tensors, depth)
            if device == "cuda":
                torch.cuda.synchronize()
            timings.append((perf_counter() - start) * 1000)
        print(f"PASS {device:4} {name:8} {len(inputs[1])}D depth={depth:2} "
              f"rows={len(offsets)-1:6} edges={len(indices):8} "
              f"cover={median(timings):8.3f} ms", flush=True)
    return len(reference_arrays[1])


def sweep(devices):
    comparisons = edges = 0
    for dim in range(1, 5):
        for depth in range(dim, MAX_DEPTH + 1):
            for case in (benchmark_map(dim), probes(dim, depth)):
                edges += exercise(case, depth, devices, 0)
                comparisons += 1
    print(f"PASS {', '.join(devices)}: {comparisons} CSR comparisons "
          f"and {edges:,} ordered edges per device")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--depth", type=int, default=12, choices=range(4, MAX_DEPTH + 1))
    mode.add_argument("--sweep", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    devices = ["cpu"]
    if args.device != "cpu":
        if torch.cuda.is_available():
            devices.append("cuda")
        elif args.device == "cuda":
            parser.error("CUDA requested but unavailable")
        else:
            print("CUDA unavailable, exercising CPU only")
    torch.set_num_threads(1)
    if args.sweep:
        sweep(devices)
        return
    print(f"PyTorch {torch.__version__}, median of {args.repeat} warm calls, 1 CPU thread")
    for dim in range(1, 5):
        exercise(probes(dim, 9), 9, devices, args.repeat)
        exercise(benchmark_map(dim), args.depth, devices, args.repeat)


if __name__ == "__main__":
    main()
