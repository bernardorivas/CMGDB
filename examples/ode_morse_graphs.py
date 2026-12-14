"""Compute and plot Conley–Morse graphs for four three-dimensional ODEs.

Run with the CMGDB fork, NumPy, Matplotlib and Graphviz installed. The optional
radial solver requires SciPy. See ode_morse_graphs.md for the equations.
"""
import argparse
from pathlib import Path
import time

import CMGDB as cm
import numpy as np


def oscillator(x, y, z):
    growth = 1 + z/2 - x*x - y*y
    speed = 1 + z/3
    return growth*x - speed*y, growth*y + speed*x, z*(1-z*z)


def lorenz(x, y, z):
    return 10*(y-x), x*(8-z)-y, x*y-(8/3)*z


def aizawa(x, y, z):
    a, b, c, d, e, f = 1.4, 3.5, 0.1, 1.0, 0.25, 0.1
    return ((z-a)*x-b*y, b*x+(z-a)*y,
            c+d*z-z*z*z/3-(x*x+y*y)*(1+e*z)+f*z*x*x*x)


def busse(x, y, z):
    mu, delta = 1., .3
    a, b = 1+mu+delta, 1+mu-delta
    return (x*(1-x*x-a*y*y-b*z*z), y*(1-y*y-a*z*z-b*x*x), z*(1-z*z-a*x*x-b*y*y))


# Each preset gives the field, domain, elapsed time and RK4 step count.
SYSTEMS = {
    'oscillator': (oscillator, [-1.5]*3, [1.5]*3, 2.15, 86),
    'aizawa': (aizawa, [-2, -2, -3], [2, 2, 2.5], 1.65, 132),
    'busse': (busse, [-1.25]*3, [1.25]*3, 3., 240),
    'lorenz': (lorenz, [-12, -12, -3], [12, 12, 21], .5, 100),
}


def rk4(field, points, tau, steps):
    """Classical RK4 on a batch of initial states."""
    x, y, z = np.ascontiguousarray(points.T)
    h = tau / steps
    for _ in range(steps):
        a, b, c = field(x, y, z)
        e, f, g = field(x+h/2*a, y+h/2*b, z+h/2*c)
        i, j, k = field(x+h/2*e, y+h/2*f, z+h/2*g)
        l, m, o = field(x+h*i, y+h*j, z+h*k)
        x = x + (h/6)*(a+2*e+2*i+l)
        y = y + (h/6)*(b+2*f+2*j+m)
        z = z + (h/6)*(c+2*g+2*k+o)
    return np.stack((x, y, z), axis=1)


def radial_solver(tau, n):
    """Integrate the coefficients of the polar-coordinate solution once per z."""
    from scipy.integrate import solve_ivp

    def derivatives(t, state):
        z, s, integral, angle = state.reshape(4, -1)
        return np.concatenate((z*(1-z*z), (1+z/2)*s, s*s, 1+z/3))

    levels = np.linspace(-1.5, 1.5, n+1)
    initial = np.concatenate((levels, np.ones(n+1), np.zeros(2*(n+1))))
    solution = solve_ivp(derivatives, (0, tau), initial, method="DOP853",
                         rtol=1e-12, atol=1e-14, t_eval=[tau])
    if not solution.success:
        raise RuntimeError(solution.message)
    z_end, s, integral, angle = solution.y[:, -1].reshape(4, -1)
    cosine, sine = np.cos(angle), np.sin(angle)

    def evaluate(points):
        x, y, z = points.T
        j = np.rint((z+1.5)*n/3).astype(int)
        if not np.array_equal(levels[j], z):
            raise ValueError("radial lookup expects a lattice vertex")
        scale = s[j] / np.sqrt(1 + 2*integral[j]*(x*x+y*y))
        return np.column_stack((scale*(cosine[j]*x - sine[j]*y),
                                scale*(sine[j]*x + cosine[j]*y), z_end[j]))
    return evaluate


def compute(system="oscillator", depth=18, tau=None, steps=None, solver="rk4",
            device="auto"):
    field, lower, upper, default_tau, default_steps = SYSTEMS[system]
    tau = default_tau if tau is None else tau
    steps = default_steps if steps is None else steps
    if depth < 1:
        raise ValueError("depth must be positive")
    if not np.isfinite(tau) or tau <= 0 or steps < 1:
        raise ValueError("use positive finite time and a positive step count")
    if solver == "torch":
        import torch

        def rhs(t, states):
            return torch.stack(field(*states.unbind(dim=1)), dim=1)

        class TimeMap(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # PrecomputedBoxMap obtains precision from module tensors.
                self.register_buffer("precision", torch.empty(0, dtype=torch.float64))

            def forward(self, points):
                return cm.torch_rk4(rhs, points, tau=tau, steps=steps)

        time_map = TimeMap()
    elif solver == "radial":
        if system != "oscillator":
            raise ValueError("the radial solver is specific to the oscillator")
        time_map = radial_solver(tau, 2**(depth//3))
    elif solver == "rk4":
        def time_map(points):
            return rk4(field, points, tau, steps)
    else:
        raise ValueError("unknown solver")
    image = cm.PrecomputedBoxMap(time_map, lower, upper, depth,
                                 padding=False, batch_points=32768, device=device)
    model = cm.Model(depth, lower, upper, image)
    model.set_batch_map(image.batch)
    return cm.ComputeConleyMorseGraphOnly(model, batch_chunk_size=4096)


if __name__ == '__main__':
    if __package__:
        from .morse_output import print_indices, save
    else:
        from morse_output import print_indices, save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system', choices=SYSTEMS, default='oscillator')
    parser.add_argument('--depth', type=int, default=18)
    parser.add_argument('--tau', type=float)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--solver', choices=('rk4', 'radial', 'torch'), default='rk4')
    parser.add_argument('--device', default='auto', help='Torch device, e.g. cpu or cuda')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    _, lower, upper, default_tau, default_steps = SYSTEMS[args.system]
    tau = default_tau if args.tau is None else args.tau
    steps = default_steps if args.steps is None else args.steps
    start = time.perf_counter()
    G = compute(args.system, args.depth, tau, steps, args.solver, args.device)
    settings = dict(system=args.system, bounds=[lower, upper], depth=args.depth, tau=tau,
                    solver=args.solver, steps=None if args.solver == 'radial' else steps,
                    seconds=time.perf_counter()-start)
    output = args.out or Path(f'{args.system}-{args.depth}-{args.solver}')
    result = save(G, output, settings, not args.no_figures)
    print_indices(result)
