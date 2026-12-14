# Streaming a Torch point map

Use `CMGDB.TorchBoxMap` for an expensive neural map or a batch of ODE
trajectories when a full corner lattice would be too large. It only samples
the boxes requested by CMGDB. Each chunk sends rectangle bounds to the
selected device, generates the points, evaluates the map and reduces
the images, then returns bounds to the CPU. Grid traversal, graph operations
and Conley indices still run on the CPU. Install PyTorch separately for the
target device. Importing CMGDB does not require PyTorch.

> **Experimental GPU support.** We tested these routines on CPU. We have
> not yet verified agreement on physical CUDA or Apple MPS hardware.
> `TorchBoxMap`, `TorchBoxMap.rk4` and `torch_rk4` issue a shared
> `RuntimeWarning` on the first use of each GPU backend. Small differences
> at grid boundaries can change transitions and Conley indices. Compare
> with a float64 CPU run at the same subdivision depth.

## A Lorenz time map

Each row holds one trajectory. Here the time interval is 0.01 and eight
classical Runge–Kutta steps give a step size of 0.00125. All four stages
of each step run on the selected device. Use `device="cuda"` to require
CUDA. The default `"auto"` uses CPU when no compatible GPU is available.
For Apple silicon, explicitly choose `device="mps", dtype=torch.float32`
in the call below. MPS cannot run the default float64 integration.
CMGDB does not silently reduce precision.

```python
import CMGDB
import torch


def lorenz(t, p):
    x, y, z = p.unbind(dim=1)
    return torch.stack((10*(y-x), x*(28-z)-y, x*y-(8/3)*z), dim=1)


with CMGDB.TorchBoxMap.rk4(lorenz, tau=.01, steps=8,
                           device="auto", batch_points=65536) as F:
    print(F.device)
    model = CMGDB.Model(12, [-32, -32, -8], [32, 32, 56], F)
    model.set_batch_map(F.batch)
    graph, transitions = CMGDB.ComputeConleyMorseGraph(model)
    print(len(graph.vertices()), transitions.num_cached_edges())
```

The vector field `rhs(t, p)` takes a Python float and a tensor of shape
`(n, dim)`. Return a tensor with exactly the same shape, device and dtype.
Keep each row independent, avoid in-place changes and use Torch operations
throughout the field to avoid host transfers. A `torch.nn.Module` can
implement the field via `forward(self, t, p)`.

Each map evaluation integrates from `t0` (default 0) to `t0 + tau`, restarting
the clock for every batch. For a time-dependent field, iterating this map
repeats the same time interval. Use a forcing period for a stroboscopic map
or include the phase in the state. Negative `tau` integrates backwards,
zero gives the identity before padding, and `steps` must be a positive integer.

For trajectories already on the device, use the same integrator directly.
The caller controls module placement, evaluation mode and gradient tracking.

```python
points = torch.tensor([[1., 1., 1.], [12., 15., 30.]],
                      dtype=torch.float64, device=F.device)
endpoints = CMGDB.torch_rk4(lorenz, points, tau=.01, steps=8)
refined = CMGDB.torch_rk4(lorenz, points, tau=.01, steps=16)
print(torch.max(torch.abs(endpoints - refined)).item())
```

Fixed-step integration has no automatic error control. Check step refinement,
grid resolution, sampled points inside each box and changes in transition rows
before interpreting the dynamics. Corner images and padding alone do not
certify an enclosure. The box adapter checks for non-finite output bounds
after transfer. Check endpoint finiteness yourself in the direct tensor API.

## A trained neural map

For a trained `torch.nn.Module` called `net`, let `lower` and `upper` be the
bounds in the input coordinates used during training. The model must return
one state of the same dimension per input row.

```python
with CMGDB.TorchBoxMap(net, padding=True, device="cuda") as F:
    model = CMGDB.Model(16, lower, upper, F)
    model.set_batch_map(F.batch)
    graph = CMGDB.ComputeConleyMorseGraphOnly(model)
```

The context moves the module once and selects evaluation mode. It restores
the original device and training flags on exit. Use a single-device module
and avoid concurrent training or evaluation of the same module. Without
the context, each call enters and leaves evaluation mode separately.

## Choosing parameters

- The point map takes a Torch tensor of shape `(n, dim)` and returns a tensor
  of the same shape, device and dtype. A one-dimensional map may return
  `(n,)`. Rows must be independent and deterministic. Autograd is disabled.
- `mode="corners"` uses all `2**dim` corners and defaults to `padding=False`.
  `mode="center"` uses one midpoint and always pads. Padding adds one input
  box width on each side of the corresponding output coordinate. The width
  is computed in float64, on the device for double-precision maps and on
  the CPU for single-precision maps.
- Plain tensor functions default to `torch.float64`. Modules use their own
  floating dtype. Use `dtype=torch.float32` for an explicitly single-precision
  function. The returned NumPy bounds are always float64. Single precision
  can collapse narrow boxes, and widening the result cannot recover them.
  Even float64 GPU math can differ from CPU math at cover boundaries.
- `device="auto"` tries MPS for float32, then CUDA, then CPU. Use an explicit
  device to benchmark it. Compare CSR rows, Morse boxes and indices with a
  CPU reference. Include transfers and synchronize before stopping a GPU timer.
- `batch_points="auto"` uses CMGDB's memory estimate. Set a positive integer
  for a hard limit per point-map call. Each batch must fit at least one whole
  box's samples. The separate `batch_chunk_size` computation argument controls
  the number of rectangles sent to the Python callback. Small runs may favor
  NumPy. Compare with `PrecomputedBoxMap` when a full table fits in memory.

## Comparing Lorenz runs

From the checkout with CMGDB and PyTorch installed, run

```sh
python benchmarks/torch_rk4.py --device auto --depth 15 --tau .01
```

This compares NumPy with Torch CPU and, when available, CUDA in float64.
It checks endpoint and image tolerances, then compares the complete CSR,
Morse set membership and graph edges exactly. The three timings cover
different workloads. `resident_points_s` measures integration of one batch
already on the device. `host_boxes_s` measures one batch of rectangles,
including transfers, corner construction and reduction. `morse_and_csr_s`
times the whole grid through the Morse graph and cached transitions,
including transfers and excluding Conley index computation. Timings are
medians after warmup with CUDA synchronization. A skipped CUDA result
means no GPU timing was collected.
