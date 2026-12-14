"""Optional on-demand point-map backend, including the native graph path."""

import subprocess
import sys
from unittest.mock import Mock
import warnings

import numpy as np
import pytest

import CMGDB


def test_import_without_torch():
    subprocess.run([sys.executable, "-c", """
import sys
sys.modules['torch'] = None
import CMGDB
try:
    CMGDB.TorchBoxMap(lambda x: x)
except RuntimeError as error:
    assert 'torch' in str(error)
else:
    raise AssertionError('TorchBoxMap did not report missing torch')
"""], check=True)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


@pytest.mark.parametrize("entry,backend", [
    ("box", "cuda"), ("rk4", "mps"), ("points", "cuda"),
])
def test_experimental_gpu_warning(entry, backend, monkeypatch, request):
    torch = pytest.importorskip("torch")
    from CMGDB.TorchBoxMap import _warn_experimental_gpu

    _warn_experimental_gpu.cache_clear()
    request.addfinalizer(_warn_experimental_gpu.cache_clear)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    dtype = torch.float32 if backend == "mps" else torch.float64
    # Zero time only needs tensor metadata. No accelerator is required.
    points = Mock(spec=torch.Tensor, device=torch.device(backend),
                  dtype=dtype, ndim=2, shape=(2, 1))
    with pytest.warns(RuntimeWarning, match=f"{backend.upper()} support is experimental") as seen:
        for _ in range(3):
            if entry == "points":
                assert CMGDB.torch_rk4(lambda t, x: x, points, tau=0, steps=1) is points
            elif entry == "rk4":
                flow = CMGDB.TorchBoxMap.rk4(lambda t, x: x, tau=1, steps=4,
                                             dtype=dtype, device=backend)
                assert flow.dtype == dtype
            else:
                assert CMGDB.TorchBoxMap(lambda x: x, device="auto").dtype == dtype
    assert len(seen) == 1
    message = str(seen[0].message)
    assert "unverified" in message and "box boundaries" in message and "CPU reference" in message


def test_cpu_no_gpu_warning():
    torch = pytest.importorskip("torch")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        CMGDB.TorchBoxMap(lambda x: x, device="cpu")
        flow = CMGDB.TorchBoxMap.rk4(lambda t, x: x, tau=0, steps=1, device="cpu")
        assert flow([0, 1]) == [0., 1.]
        points = torch.ones((2, 1), device="cpu")
        assert CMGDB.torch_rk4(lambda t, x: x, points, tau=0, steps=1) is points


@pytest.mark.parametrize("mode,padding", [
    ("corners", False), ("corners", True), ("center", False)
])
def test_bounds_and_streaming(device, mode, padding):
    import torch

    def point(x):
        return x * x - 2 * x

    calls = []

    def record(x):
        assert x.device.type == device
        assert x.dtype == torch.float64
        assert not torch.is_grad_enabled()
        calls.append(len(x))
        return point(x)

    rows = np.arange(68, dtype=float).reshape(-1, 4) / 16
    rows.setflags(write=False)
    f = CMGDB.TorchBoxMap(record, device=device, mode=mode,
                          padding=padding, batch_points=9)
    expected = CMGDB.BoxMapBatch(point, rows, mode=mode, padding=padding)
    actual = f.batch(rows)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, expected)
    assert max(calls) <= 9
    assert sum(calls) == len(rows) * (4 if mode == "corners" else 1)
    assert f(rows[0]) == expected[0].tolist()
    assert f.batch(rows[:0]).shape == (0, 4)


def test_module_lent_once_and_restored_on_exception(device):
    import torch

    net = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout())
    net[0].eval()
    moves = []
    original_to = net.to

    def move(where):
        moves.append(where)
        return original_to(where)

    net.to = move
    f = CMGDB.TorchBoxMap(net, device=device)
    with pytest.raises(ValueError, match="NaN"):
        with f:
            assert f.dtype == torch.float32
            assert all(not layer.training for layer in net.modules())
            assert net[0].weight.device.type == device
            f([0, 0, 1, 1])
            f.batch([[0, 0, 2, 2]])
            assert len(moves) == 1
            f([0, 0, np.nan, 1])
    assert len(moves) == 2
    assert net[0].weight.device.type == "cpu"
    assert [layer.training for layer in net.modules()] == [True, False, True]


def test_bad_results_and_inputs():
    torch = pytest.importorskip("torch")

    def make(f, **kw):
        return CMGDB.TorchBoxMap(f, device="cpu", **kw)

    with pytest.raises(ValueError, match="shape"):
        make(lambda x: x[:, :1])([0, 0, 1, 1])
    with pytest.raises(ValueError, match="dtype"):
        make(lambda x: x.float())([0, 1])
    with pytest.raises(TypeError, match="tensor"):
        make(lambda x: x.numpy())([0, 1])
    with pytest.raises(ValueError, match="at least 4"):
        make(lambda x: x, batch_points=3)([0, 0, 1, 1])
    with pytest.raises(ValueError, match="mode"):
        make(lambda x: x, mode="random")
    with pytest.raises(ValueError, match="shape"):
        make(lambda x: x)([0, 0, 1])
    with pytest.raises(ValueError, match="NaN"):
        make(lambda x: x * torch.nan)([0, 1])
    with pytest.raises(ValueError, match="positive"):
        make(lambda x: x, batch_points=0)
    with pytest.raises(ValueError, match="dtype"):
        make(torch.nn.Linear(1, 1).float(), dtype=torch.float64)
    assert make(lambda x: x[:, 0])([0, 1]) == [0, 1]


def test_float32_uses_full_input_width_for_padding(device):
    import torch

    f = CMGDB.TorchBoxMap(lambda x: x, device=device, dtype=torch.float32, padding=True)
    width = 2.0**-28  # both samples round to 1.0
    assert f([1.0, 1.0 + width]) == [1.0 - width, 1.0 + width]


def test_graph_parity(device):
    def point(x):
        return x / (2 - x)

    def compute(f, batch):
        model = CMGDB.Model(6, 10, 4, 10000, [0, 0], [1.2, 1.2], f)
        model.set_batch_map(batch)
        graph, transitions = CMGDB.ComputeConleyMorseGraph(model, batch_chunk_size=7)
        return (graph.edges(), [(graph.morse_set(v), graph.annotations(v))
                                for v in graph.vertices()],
                [a.copy() for a in transitions.csr_view()])

    edges, sets, csr = compute(lambda r: CMGDB.BoxMapBatch(point, [r])[0],
                               lambda r: CMGDB.BoxMapBatch(point, r))
    with CMGDB.TorchBoxMap(point, device=device, batch_points=12) as f:
        got_edges, got_sets, got_csr = compute(f, f.batch)
    assert got_edges == edges
    assert got_sets == sets
    for actual, expected in zip(got_csr, csr):
        np.testing.assert_array_equal(actual, expected)
