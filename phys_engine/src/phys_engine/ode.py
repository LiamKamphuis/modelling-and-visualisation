"""Fixed-step solver for y' = f(t, y), for problems that are not Hamiltonian systems."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

RightHandSide = Callable[[float, np.ndarray], np.ndarray]


def solve_rk4(
    f: RightHandSide, y0: np.ndarray, t_span: tuple[float, float], n_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Classic fourth-order Runge-Kutta. Returns t, shape (n_steps + 1,), and y, shape (n_steps + 1, *y0.shape).

    Energy drifts over long runs, so prefer VelocityVerlet for oscillators and orbits.
    """
    dt = (t_span[1] - t_span[0]) / n_steps
    t = np.linspace(t_span[0], t_span[1], n_steps + 1)
    dtype = np.result_type(y0, f(t[0], y0), np.float64)  # complex if either y0 or f is
    y = np.empty((n_steps + 1, *y0.shape), dtype)
    y[0] = y0
    for i in range(n_steps):
        k1 = dt * f(t[i], y[i])
        k2 = dt * f(t[i] + dt / 2, y[i] + k1 / 2)
        k3 = dt * f(t[i] + dt / 2, y[i] + k2 / 2)
        k4 = dt * f(t[i] + dt, y[i] + k3)
        y[i + 1] = y[i] + (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return t, y
