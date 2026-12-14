"""The ODE path runs on CPU and, when available, on CUDA."""

import numpy as np
import pytest

import CMGDB as cm


torch = pytest.importorskip("torch")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def lorenz(t, p):
    x, y, z = p.unbind(dim=1)
    return torch.stack((10*(y-x), x*(28-z)-y, x*y-(8/3)*z), dim=1)


def test_lorenz_convergence(device):
    states = torch.tensor([[1, 1, 1], [12, 15, 30], [-24, 10, 52]],
                          device=device, dtype=torch.float64)
    # Independent scipy.integrate.solve_ivp DOP853, rtol=atol=3e-14.
    reference = np.array([
        [1.2875547703617383, 2.4001604471603453, 0.9638061868677971],
        [12.553115117509895, 11.670980720382662, 34.118288678089534],
        [-7.348417165119581, 21.209141374197532, 33.36278858685932],
    ])
    errors = []
    for steps in (40, 80):
        y = cm.torch_rk4(lorenz, states, tau=.05, steps=steps)
        assert y.device == states.device and y.dtype == states.dtype
        errors.append(np.max(np.abs(y.cpu().numpy() - reference)))
    assert errors[0] < 3e-8
    assert errors[1] < errors[0] / 12


def test_time_dependent_module_and_batches(device):
    calls = []

    class Field(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.tensor([3.0], dtype=torch.float32))

        def forward(self, t, p):
            assert not self.training and not torch.is_grad_enabled()
            assert p.device.type == device and p.dtype == self.scale.dtype
            calls.append(len(p))
            return self.scale * (t**2) * torch.ones_like(p)

    field = Field()
    rows = np.array([[0., 1.], [1., 2.], [2., 4.]])
    # Integral of 3t² from 2 back to 1. Restart the clock for each batch.
    with cm.TorchBoxMap.rk4(field, t0=2, tau=-1, steps=2,
                            batch_points=4, device=device) as flow:
        np.testing.assert_allclose(flow.batch(rows), rows - 7)
        assert calls == [4]*8 + [2]*8
    assert field.training and field.scale.device.type == "cpu"


def test_zero_duration_and_auto_selection():
    def unreachable(t, p):
        raise AssertionError("zero-duration map should be the identity")

    flow = cm.TorchBoxMap.rk4(unreachable, tau=0, steps=1)
    assert flow.device.type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert flow([0, 1]) == [0, 1]
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="cuda"):
            cm.TorchBoxMap.rk4(unreachable, tau=1, steps=1, device="cuda")


def test_validation():
    for steps in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="steps"):
            cm.TorchBoxMap.rk4(lorenz, tau=.01, steps=steps)
    for t0, tau in [(np.nan, .01), (0, np.inf), (1e308, 1e308)]:
        with pytest.raises(ValueError, match="finite"):
            cm.TorchBoxMap.rk4(lorenz, tau=tau, steps=8, t0=t0)
    with pytest.raises(ValueError, match="step size"):
        cm.TorchBoxMap.rk4(lorenz, tau=5e-324, steps=8)

    def solve(field, x=torch.ones((2, 3), dtype=torch.float64)):
        return cm.torch_rk4(field, x, tau=.01, steps=8)

    with pytest.raises(ValueError, match="dtype"):
        solve(lorenz, torch.ones((2, 3), dtype=torch.int64))
    with pytest.raises(TypeError, match="tensor"):
        solve(lambda t, p: p.numpy())
    with pytest.raises(ValueError, match="shape"):
        solve(lambda t, p: p[:, :1])
    with pytest.raises(ValueError, match="dtype"):
        solve(lambda t, p: p.float())
    with pytest.raises(ValueError, match="finite"):
        cm.TorchBoxMap.rk4(lambda t, p: torch.full_like(p, torch.inf),
                           tau=1, steps=1, device="cpu")([0, 1])


def test_lorenz_graph_parity(device):
    def numpy_flow(p):
        def field(p):
            x, y, z = p.T
            return np.column_stack((10*(y-x), x*(28-z)-y, x*y-(8/3)*z))

        h = .01 / 8
        for _ in range(8):
            a = field(p)
            b = field(p + h*a/2)
            c = field(p + h*b/2)
            d = field(p + h*c)
            p = p + (h/6)*(a + 2*b + 2*c + d)
        return p

    def compute(batch):
        model = cm.Model(9, [-32, -32, -8], [32, 32, 56], lambda r: batch([r])[0])
        model.set_batch_map(batch)
        graph, transitions = cm.ComputeConleyMorseGraph(model, batch_chunk_size=256)
        sets = [(graph.morse_set(v), graph.annotations(v)) for v in graph.vertices()]
        return (sets, graph.edges()), [r.copy() for r in transitions.csr_view()]

    reference, rows = compute(lambda r: cm.BoxMapBatch(numpy_flow, r))
    flow = cm.TorchBoxMap.rk4(lorenz, tau=.01, steps=8, device=device, batch_points=512)
    graph, result = compute(flow.batch)
    assert graph == reference
    for actual, expected in zip(result, rows):
        np.testing.assert_array_equal(actual, expected)
