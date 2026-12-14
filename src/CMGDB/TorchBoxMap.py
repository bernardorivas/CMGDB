"""On-demand rectangular images for batched Torch point maps."""

from contextlib import nullcontext
from functools import cache
from itertools import chain
from math import isfinite
from numbers import Integral, Real
import warnings

import numpy as np

from .ComputeBoxMap import _nan_image_message
from .precomputed_grid import (
    _import_torch,
    _lent_module,
    _max_linear_width,
    resolve_batch_points,
    select_torch_device,
)

__all__ = ["TorchBoxMap", "torch_rk4"]


@cache
def _warn_experimental_gpu(backend):
    """Warn once per backend, even when torch_rk4 is called in a batch loop."""
    if backend in ("cuda", "mps"):
        warnings.warn(
            f"CMGDB's {backend.upper()} support is experimental. Parity with CPU "
            "results is unverified on GPU hardware. Precision differences near "
            "box boundaries can change transitions. Check against a CPU reference.",
            RuntimeWarning, stacklevel=3,
        )


def _rk4_parameters(t0, tau, steps):
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if any(isinstance(t, bool) or not isinstance(t, Real) for t in (t0, tau)):
        raise TypeError("t0 and tau must be real scalars")
    t0, tau, steps = float(t0), float(tau), int(steps)
    if not all(map(isfinite, (t0, tau, t0 + tau))):
        raise ValueError("t0, tau and the final time must be finite")
    h = tau / steps
    if tau != 0.0 and h / 6 == 0.0:
        raise ValueError("RK4 step size is too small to represent")
    return t0, h, steps


def _rk4(torch, rhs, x, t0, h, steps):
    # Validate metadata only. Reading tensor values here would synchronize
    # the GPU at every stage. In particular, forbid silent broadcasting.
    def derivative(t, state):
        y = rhs(t, state)
        if not isinstance(y, torch.Tensor):
            raise TypeError("rhs must return a Torch tensor")
        if y.shape != state.shape:
            raise ValueError(f"rhs returned shape {tuple(y.shape)}, "
                             f"expected {tuple(state.shape)}")
        if y.device != state.device or y.dtype != state.dtype:
            raise ValueError("rhs must preserve the state device and dtype")
        return y

    if h == 0.0:
        return x
    half = 0.5 * h
    for i in range(steps):
        t = t0 + i * h
        a = derivative(t, x)
        b = derivative(t + half, x + half * a)
        c = derivative(t + half, x + half * b)
        d = derivative(t0 + (i + 1) * h, x + h * c)
        x = x + (h / 6) * (a + 2 * b + 2 * c + d)
    return x


def torch_rk4(rhs, points, *, tau, steps, t0=0.0):
    """Return the time-tau map on a batch of Torch states already on device.

    Integrate from t0 to t0 + tau using `steps` classical fixed RK4 steps.
    `rhs(t, x)` takes a Python float and a (count, dim) tensor and returns
    derivatives of the same shape, dtype and device. This function leaves
    module placement, training mode and gradient tracking to the caller.
    Use TorchBoxMap.rk4 for CMGDB's NumPy rectangle interface.
    """
    torch = _import_torch(required=True)
    if not callable(rhs):
        raise TypeError("rhs must be callable")
    if not isinstance(points, torch.Tensor):
        raise TypeError("points must be a Torch tensor")
    if points.ndim != 2 or not points.shape[1]:
        raise ValueError("expected points of shape (count, dim)")
    if points.dtype not in (torch.float32, torch.float64):
        raise ValueError("points must have dtype torch.float32 or torch.float64")
    params = _rk4_parameters(t0, tau, steps)
    _warn_experimental_gpu(points.device.type)
    return _rk4(torch, rhs, points, *params)


class TorchBoxMap:
    """Stream boxes through a Torch point map, without a precomputed lattice.

    `f` maps a tensor of shape (n, dim) to one of the same shape. Each row
    must be independent. A module uses its own floating-point dtype. Plain
    callables default to float64. The device must support that dtype.
    `batch_points` bounds the number of points in a single call (one full
    box must fit). Center mode always pads, as in BoxMapBatch.

    Use `with TorchBoxMap(f) as F:` around model construction and computation
    to keep a module in eval mode on the chosen device across callbacks.
    Pass F to Model and register `model.set_batch_map(F.batch)`.
    """

    def __init__(self, f, *, mode="corners", padding=False, device="auto",
                 dtype=None, batch_points="auto"):
        torch = _import_torch(required=True)
        if mode not in ("corners", "center"):
            raise ValueError("mode must be 'corners' or 'center'")
        if not callable(f):
            raise TypeError("f must be a batched Torch callable")
        self._module = isinstance(f, torch.nn.Module)
        self._width = _max_linear_width(f) if self._module else 1
        if self._module:
            tensors = list(chain(f.parameters(), f.buffers()))
            if len({t.device for t in tensors}) > 1:
                raise ValueError("TorchBoxMap requires a single-device module")
            floating = next((t for t in tensors if t.is_floating_point()), None)
            if floating is not None:
                if dtype is not None and dtype != floating.dtype:
                    raise ValueError("dtype must match the module's floating-point dtype")
                dtype = floating.dtype
        self.dtype = torch.float64 if dtype is None else dtype
        if self.dtype not in (torch.float64, torch.float32):
            raise ValueError("TorchBoxMap supports torch.float64 and torch.float32")
        if isinstance(device, torch.device):
            device = str(device)
        self.device = select_torch_device(device, dtype=self.dtype)
        if self.device.type == "mps" and self.dtype == torch.float64:
            raise ValueError("MPS does not support float64")
        self.f = f
        self.mode = mode
        self.padding = padding or mode == "center"
        if batch_points != "auto":
            resolve_batch_points(batch_points, n_total=1)  # validate before moving a module
        _warn_experimental_gpu(self.device.type)
        self.batch_points = batch_points
        self._lease = None
        self._mask = None
        self._rk4_params = None

    @classmethod
    def rk4(cls, rhs, *, tau, steps, t0=0.0, **kwargs):
        """Stream the ODE time map of `rhs(t, x)` through TorchBoxMap.

        Each trajectory starts at t0 and advances by tau in `steps` fixed
        Runge–Kutta steps. The field follows the torch_rk4 contract. Pass
        TorchBoxMap options such as device, padding and batch_points by
        keyword. The state and every RK stage stay on the selected device.
        """
        params = _rk4_parameters(t0, tau, steps)
        box_map = cls(rhs, **kwargs)
        box_map._rk4_params = params
        return box_map

    def _evaluation(self):
        if self._module and self._lease is None:
            return _lent_module(self.f, self.device)
        return nullcontext(self.f)

    def __enter__(self):
        if self._lease is not None:
            raise RuntimeError("TorchBoxMap is already active")
        lease = self._evaluation()
        lease.__enter__()
        self._lease = lease
        return self

    def __exit__(self, *exc):
        lease, self._lease = self._lease, None
        return lease.__exit__(*exc)

    def __call__(self, rect):
        return self.batch([rect])[0].tolist()

    def batch(self, rects):
        """Map rows [lower..., upper...] to a float64 NumPy array."""
        torch = _import_torch(required=True)
        rects = np.asarray(rects, dtype=np.float64)
        if rects.ndim != 2 or not rects.shape[1] or rects.shape[1] % 2:
            raise ValueError("expected rectangles of shape (count, 2 * dim)")
        out = np.empty_like(rects, order="C")
        if not len(rects):
            return out
        dim = rects.shape[1] // 2
        samples = 1 << dim if self.mode == "corners" else 1
        # Budget for the initial and current states, four derivatives and
        # intermediate arithmetic tensors, in addition to any network.
        width = self._width
        if self._rk4_params is not None:
            width += 10 * dim
        limit = resolve_batch_points(
            self.batch_points, n_total=len(rects) * samples, input_dim=dim,
            evaluator_width=width, device=self.device,
        )
        chunk = limit // samples
        if not chunk:
            raise ValueError(f"batch_points must allow at least {samples} points per box")
        if self.mode == "corners" and (self._mask is None or self._mask.shape[1] != dim):
            # Same corner order as BoxMapBatch, shared across all boxes.
            bits = np.arange(samples)
            mask = np.empty((samples, dim), dtype=bool)
            for d in range(dim):
                mask[:, d] = bits & (1 << d)
            self._mask = torch.as_tensor(mask, device=self.device)

        with self._evaluation() as evaluate, torch.no_grad():
            for start in range(0, len(rects), chunk):
                rows = rects[start:start + chunk]
                # torch.tensor copies even on CPU. CMGDB owns the read-only input.
                bounds = torch.tensor(rows, dtype=self.dtype, device=self.device)
                lo, hi = bounds.split(dim, dim=1)
                if self.mode == "corners":
                    points = torch.where(self._mask, hi[:, None], lo[:, None])
                    points = points.reshape(-1, dim)
                else:
                    points = (lo + hi) / 2
                if self._rk4_params is None:
                    y = evaluate(points)
                else:
                    y = _rk4(torch, evaluate, points, *self._rk4_params)
                if not isinstance(y, torch.Tensor):
                    raise TypeError("f must return a Torch tensor")
                if dim == 1 and y.shape == (len(points),):
                    y = y[:, None]
                if y.shape != points.shape:
                    raise ValueError(f"expected f to return shape {tuple(points.shape)}, "
                                     f"got {tuple(y.shape)}")
                if y.device != points.device or y.dtype != self.dtype:
                    raise ValueError("f must preserve the input device and dtype")
                y = y.reshape(len(rows), samples, dim)
                lower, upper = y.amin(dim=1), y.amax(dim=1)
                if self.padding and self.dtype == torch.float64:
                    pad = hi - lo
                    lower, upper = lower - pad, upper + pad
                images = torch.cat((lower, upper), dim=1)
                result = out[start:start + chunk]
                result[:] = images.cpu().numpy()
                if self.padding and self.dtype == torch.float32:
                    # Avoid losing the pad when two nearby endpoints round
                    # to one float32 value. MPS cannot do this in float64.
                    pad = rows[:, dim:] - rows[:, :dim]
                    result[:, :dim] -= pad
                    result[:, dim:] += pad
        bad = np.isnan(out).any(axis=1)
        if bad.any():
            raise ValueError(_nan_image_message(rects[np.argmax(bad)]))
        if self._rk4_params is not None and np.isinf(out).any():
            raise ValueError("non-finite RK4 image bounds")
        return out
