"""Check and time the streamed Lorenz time map against NumPy.

    python benchmarks/torch_rk4.py --device auto --depth 15 --tau .01

The default runs NumPy and Torch CPU, plus CUDA when present. All timings
are medians after warmup. The graph timing includes both returned objects
and all transfers. Checks occur outside the timer. No files are written.
"""

import argparse
from hashlib import sha256
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

import CMGDB as cm


LOW = [-32., -32., -8.]
HIGH = [32., 32., 56.]


def lorenz(t, p):
    x, y, z = p.unbind(dim=1)
    return torch.stack((10*(y-x), x*(28-z)-y, x*y-(8/3)*z), dim=1)


def numpy_flow(points, tau, steps):
    def field(p):
        x, y, z = p
        return np.array([10*(y-x), x*(28-z)-y, x*y-(8/3)*z])

    p = np.ascontiguousarray(points.T)
    h = tau / steps
    for _ in range(steps):
        a = field(p)
        b = field(p + (0.5*h)*a)
        c = field(p + (0.5*h)*b)
        d = field(p + h*c)
        p = p + (h/6)*(a + 2*b + 2*c + d)
    return p.T


def time_call(call, repeat, cuda):
    # Warm up and release the previous result before timing a new graph.
    result = call()
    runs = []
    for _ in range(repeat):
        del result
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        result = call()
        if cuda:
            torch.cuda.synchronize()
        runs.append(perf_counter() - start)
    return median(runs), result


def signature(graph, transitions):
    # Comparing the ordered arrays catches single-row changes even where
    # the recurrent sets and the Morse graph happen to stay unchanged.
    offsets, targets = transitions.csr_view()
    return {
        "offsets": sha256(np.asarray(offsets, dtype="<u8")).hexdigest(),
        "targets": sha256(np.asarray(targets, dtype="<u8")).hexdigest(),
        "components": [sha256(np.asarray(graph.morse_set(v), dtype="<u8")).hexdigest()
                       for v in graph.vertices()],
        "edges": sorted(graph.edges()),
    }


def run(args, name, points, boxes, reference=None):
    cuda = name == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    if name == "numpy":
        def flow(x):
            return numpy_flow(x, args.tau, args.steps)

        def batch(r):
            return cm.BoxMapBatch(flow, r)

        def scalar(r):
            return batch([r])[0].tolist()

        states = points
    else:
        states = torch.as_tensor(points, device=name)

        def flow(x):
            return cm.torch_rk4(lorenz, x, tau=args.tau, steps=args.steps)

        scalar = cm.TorchBoxMap.rk4(lorenz, tau=args.tau, steps=args.steps,
                                    device=name, batch_points=len(points))
        batch = scalar.batch

    model = cm.Model(args.depth, LOW, HIGH, scalar)
    model.set_batch_map(batch)

    def compute():
        return cm.ComputeMorseGraph(model, batch_chunk_size=len(boxes),
                                    cache_transition_graph=True, cache_map_graph=True)

    times = {}
    times["resident_points_s"], y = time_call(lambda: flow(states), args.repeat, cuda)
    times["host_boxes_s"], images = time_call(lambda: batch(boxes), args.repeat, cuda)
    times["morse_and_csr_s"], pair = time_call(compute, args.repeat, cuda)
    if name != "numpy":
        y = y.cpu().numpy()
    sig = signature(*pair)
    result = dict(backend=name, status="passed", median=times, points=len(points),
                  boxes=len(boxes), components=len(sig["components"]),
                  transitions=pair[1].num_cached_edges(), target_sha256=sig["targets"])
    if cuda:
        result.update(device=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated())
    if reference is not None:
        want, bounds, truth = reference
        np.testing.assert_allclose(y, want, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(images, bounds, rtol=1e-12, atol=1e-12)
        result["max_endpoint_error"] = float(np.max(np.abs(y - want)))
        for key in truth:
            if sig[key] != truth[key]:
                raise RuntimeError(f"{name} disagrees with NumPy on {key}")
    print(json.dumps(result), flush=True)
    return y, images, sig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--depth", type=int, choices=[12, 15, 18], default=15)
    parser.add_argument("--tau", type=float, choices=[.005, .01, .02, .05], default=.01)
    parser.add_argument("--steps", type=int, help="default uses h = .00125")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--batch-points", type=int, default=65536)
    args = parser.parse_args()
    if args.steps is None:
        args.steps = round(args.tau / .00125)
    if args.repeat < 1 or args.steps < 1:
        parser.error("repeat and steps must be positive")
    if args.batch_points < 8 or args.batch_points % 8:
        parser.error("batch-points must be a positive multiple of 8")
    torch.set_num_threads(1)
    print(json.dumps(dict(settings=vars(args), torch=torch.__version__, numpy=np.__version__)))
    rng = np.random.default_rng(732)
    points = rng.uniform(LOW, HIGH, size=(args.batch_points, 3))
    side = 1 << (args.depth // 3)
    lo = LOW + rng.integers(side, size=(args.batch_points // 8, 3)) * (64 / side)
    boxes = np.column_stack((lo, lo + 64 / side))
    baseline = run(args, "numpy", points, boxes)
    for device in (["cpu", "cuda"] if args.device == "auto" else [args.device]):
        if device == "cuda" and not torch.cuda.is_available():
            print(json.dumps(dict(backend="cuda", status="skipped", reason="CUDA unavailable")))
            continue
        run(args, device, points, boxes, baseline)


if __name__ == "__main__":
    main()
