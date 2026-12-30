"""Thermostats and Monte Carlo built on the deterministic steppers.

Each takes its random generator explicitly, so a seed reproduces a run exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from phys_engine.observables.energy import total_energy
from phys_engine.core.protocols import Integrator
from phys_engine.core.state import PhaseSpaceState
from phys_engine.core.systems import NewtonianSystem


@dataclass(frozen=True)
class LangevinBAOAB:
    """Langevin dynamics: particles coupled to a heat bath at constant temperature.

    Integrates dq = p/m dt, dp = F(q) dt - gamma p dt + sqrt(2 gamma m kT) dW by
    splitting each step into half kick (B), half drift (A), O, half drift (A), half
    kick (B). O is the exact Ornstein-Uhlenbeck update with c = exp(-gamma dt):
        p <- c p + sqrt((1 - c^2) m kT) xi,   xi ~ N(0, 1)

    Parameters
    ----------
    kT : float
        Thermal energy, in the energy units of the system's potential.
        Must be >= 0; kT = 0 leaves pure damping.
    gamma : float
        Friction rate (>= 0), in 1/time, giving a drag force -gamma p. It affects how
        long the system takes to reach equilibrium, but not the averages once there
        (e.g. <q^2>, <p^2>), which are set by kT.
    rng : np.random.Generator
        Source of the noise. To repeat a run, pass a new generator with the same seed.

    Notes
    -----
    Discard the steps before equilibrium when computing averages.

    The system's kinetic energy must be p^2 / (2 m), because the noise assumes it.

    Energy fluctuates by design, so fractional_drift does not measure error here.

    Keep dt small compared with the fastest oscillation in the system. For a harmonic
    oscillator of frequency omega, <p^2> is too small by a factor 1 - (omega dt)^2 / 4.
    """

    kT: float
    gamma: float
    rng: np.random.Generator

    def step(self, state: PhaseSpaceState, system: NewtonianSystem, dt: float) -> None:
        state.p += system.force(state.q) * 0.5 * dt
        state.q += system.velocity(state.p) * 0.5 * dt
        c = np.exp(-self.gamma * dt)
        sigma = np.sqrt(1 - c**2) * np.sqrt(system.mass * self.kT)
        state.p *= c
        state.p += sigma * self.rng.normal(size=state.p.shape)
        state.q += system.velocity(state.p) * 0.5 * dt
        state.p += system.force(state.q) * 0.5 * dt


@dataclass(frozen=True)
class HybridMonteCarlo:
    """HMC: a Metropolis test wrapped around ``n_inner`` steps of a symplectic stepper.

    Draw p ~ N(0, m kT), integrate, then accept with probability min(1, exp(-dH / kT)).
    On rejection q and p must return to their old value. ``stepper`` has to be time-reversible
    for detailed balance to hold: VelocityVerlet is, SymplecticEuler is not.
    """

    kT: float
    n_inner: int
    stepper: Integrator
    rng: np.random.Generator

    def propose(self, state: PhaseSpaceState, system: NewtonianSystem, dt: float) -> bool:
        """Make one HMC move in place and return whether it was accepted."""
        sigma = np.sqrt(system.mass * self.kT)
        state.p[:] = self.rng.normal(0, sigma, state.p.shape)
        old = state.copy()
        for _ in range(self.n_inner):
            self.stepper.step(state, system, dt)
        dE = total_energy(state, system) - total_energy(old, system)
        accepted = np.exp(-dE / self.kT) > self.rng.uniform()
        if not accepted:
            state.q[:] = old.q
            state.p[:] = old.p
        return accepted

    def step(self, state: PhaseSpaceState, system: NewtonianSystem, dt: float) -> None:
        self.propose(state, system, dt)
