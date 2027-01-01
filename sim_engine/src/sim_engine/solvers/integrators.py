"""Deterministic steppers: symplectic ones for Hamiltonian systems, and RK4 for anything with a rhs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from sim_engine.models.base import DynamicalSystem, HamiltonianSystem, PhaseSpaceState
from sim_engine.parameters import parameter
from sim_engine.solvers.base import Stepper


class SymplecticEuler(Stepper):
    """First order: p += F(q) dt, then q += v(p) dt using the updated p.

    Notes
    -----
    The simplest symplectic stepper: the energy error oscillates instead of growing,
    provided dt is small compared with the fastest oscillation in the system. Halving
    dt halves the error. VelocityVerlet is preferred for higher accuracy.
    """

    dt: Array = parameter()

    def step(self, model: HamiltonianSystem, state: PhaseSpaceState, t: Array, key: Array) -> PhaseSpaceState:
        p = state.p + self.dt * model.force(state.q)
        q = state.q + self.dt * model.velocity(p)
        return PhaseSpaceState(q, p)


class VelocityVerlet(Stepper):
    """Second order, time-reversible: half kick, full drift, half kick.

    Notes
    -----
    A good default when energy should be conserved: the energy error oscillates instead
    of growing, provided dt is small compared with the fastest oscillation in the
    system. Halving dt cuts the error by about four.
    """

    dt: Array = parameter()

    def step(self, model: HamiltonianSystem, state: PhaseSpaceState, t: Array, key: Array) -> PhaseSpaceState:
        p = state.p + 0.5 * self.dt * model.force(state.q)
        q = state.q + self.dt * model.velocity(p)
        p = p + 0.5 * self.dt * model.force(q)
        return PhaseSpaceState(q, p)


class PositionVerlet(Stepper):
    """Second order, time-reversible: half drift, full kick, half drift.

    Notes
    -----
    Essentially the same as VelocityVerlet, but with only one force call.
    """

    dt: Array = parameter()

    def step(self, model: HamiltonianSystem, state: PhaseSpaceState, t: Array, key: Array) -> PhaseSpaceState:
        q = state.q + 0.5 * self.dt * model.velocity(state.p)
        p = state.p + self.dt * model.force(q)
        q = q + 0.5 * self.dt * model.velocity(p)
        return PhaseSpaceState(q, p)


class DampedDrivenVerlet(Stepper):
    """Second order: dq/dt = p / m, dp/dt = F(q) - gamma p + drive(q, t).

    gamma >= 0 is a rate, in 1/time, and its decay is applied exactly. ``drive(q, t)`` returns a
    force with the shape of q. Equals VelocityVerlet when both are zero.
    """

    dt: Array = parameter()
    gamma: Array = parameter()
    drive: Callable[[Array, Array], Array] = eqx.field(static=True)

    def step(self, model: HamiltonianSystem, state: PhaseSpaceState, t: Array, key: Array) -> PhaseSpaceState:
        p = state.p + 0.5 * self.dt * (model.force(state.q) + self.drive(state.q, t))
        q = state.q + 0.5 * self.dt * model.velocity(p)
        p = p * jnp.exp(-self.gamma * self.dt)
        q = q + 0.5 * self.dt * model.velocity(p)
        p = p + 0.5 * self.dt * (model.force(q) + self.drive(q, t + self.dt))
        return PhaseSpaceState(q, p)


class RK4(Stepper):
    """Classic fourth-order Runge-Kutta.

    Energy drifts over long runs, so prefer VelocityVerlet for oscillators and orbits.
    """

    dt: Array = parameter()

    def step(self, model: DynamicalSystem, state: Any, t: Array, key: Array) -> Any:
        dt = self.dt

        def shifted(k: Any, h: Array) -> Any:
            return jax.tree.map(lambda y, dy: y + h * dy, state, k)

        k1 = model.func(state, t)
        k2 = model.func(shifted(k1, dt / 2), t + dt / 2)
        k3 = model.func(shifted(k2, dt / 2), t + dt / 2)
        k4 = model.func(shifted(k3, dt), t + dt)
        mean = jax.tree.map(lambda a, b, c, d: (a + 2 * b + 2 * c + d) / 6, k1, k2, k3, k4)
        return shifted(mean, dt)
