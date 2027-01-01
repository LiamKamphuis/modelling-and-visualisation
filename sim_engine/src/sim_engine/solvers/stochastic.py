"""Thermostats."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from sim_engine.models.base import HamiltonianSystem, PhaseSpaceState
from sim_engine.parameters import parameter
from sim_engine.solvers.base import Stepper


class LangevinBAOAB(Stepper):
    """Langevin dynamics: particles coupled to a heat bath at constant temperature.

    Integrates dq = p/m dt, dp = F(q) dt - gamma p dt + sqrt(2 gamma m T) dW by
    splitting each step into half kick (B), half drift (A), O, half drift (A), half
    kick (B). O is the exact Ornstein-Uhlenbeck update with c = exp(-gamma dt):
        p <- c p + sqrt((1 - c^2) m T) xi,   xi ~ N(0, 1)

    Parameters
    ----------
    temperature : float
        Thermal energy (k_B = 1), in the energy units of the system's potential.
        Must be >= 0; zero leaves pure damping.
    gamma : float
        Friction rate (>= 0), in 1/time, giving a drag force -gamma p. It affects how
        long the system takes to reach equilibrium, but not the averages once there
        (e.g. <q^2>, <p^2>), which are set by the temperature.

    Notes
    -----
    Discard the steps before equilibrium when computing averages.

    The system's kinetic energy must be p^2 / (2 m), because the noise assumes it.

    Energy fluctuates by design, so fractional_drift does not measure error here.

    Keep dt small compared with the fastest oscillation in the system. For a harmonic
    oscillator of frequency omega, <p^2> is too small by a factor 1 - (omega dt)^2 / 4.
    """

    dt: Array = parameter()
    temperature: Array = parameter()
    gamma: Array = parameter()

    def step(self, model: HamiltonianSystem, state: PhaseSpaceState, t: Array, key: Array) -> PhaseSpaceState:
        p = state.p + 0.5 * self.dt * model.force(state.q)
        q = state.q + 0.5 * self.dt * model.velocity(p)
        c = jnp.exp(-self.gamma * self.dt)
        sigma = jnp.sqrt((1 - c**2) * model.mass * self.temperature)
        p = c * p + sigma * jax.random.normal(key, p.shape)
        q = q + 0.5 * self.dt * model.velocity(p)
        p = p + 0.5 * self.dt * model.force(q)
        return PhaseSpaceState(q, p)
