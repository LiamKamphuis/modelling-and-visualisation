"""Monte Carlo samplers built on the deterministic steppers."""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from sim_engine.models.base import HamiltonianSystem, PhaseSpaceState
from sim_engine.parameters import parameter
from sim_engine.solvers.base import Stepper


class Chain(NamedTuple):
    q: Array
    accepted: Array | bool = True


class HybridMonteCarlo(Stepper):
    """HMC: a Metropolis test wrapped around ``n_inner`` steps of a symplectic stepper.

    Draw p ~ N(0, m T), integrate, then accept with probability min(1, exp(-dH / T)).
    On rejection q must return to its old value. ``stepper`` has to be time-reversible
    for detailed balance to hold: VelocityVerlet is, SymplecticEuler is not.
    """

    stepper: Stepper
    temperature: Array = parameter()
    n_inner: int = eqx.field(static=True)
    dt: Array = parameter(default=1.0, kw_only=True)

    def step(self, model: HamiltonianSystem, state: Chain, t: Array, key: Array) -> Chain:
        momentum_key, accept_key = jax.random.split(key)
        sigma = jnp.sqrt(model.mass * self.temperature)
        old = PhaseSpaceState(state.q, sigma * jax.random.normal(momentum_key, state.q.shape))
        new = jax.lax.fori_loop(0, self.n_inner, lambda _, s: self.stepper.step(model, s, t, key), old)
        dE = model.energy(new) - model.energy(old)
        accepted = jnp.exp(-dE / self.temperature) > jax.random.uniform(accept_key)
        return Chain(jnp.where(accepted, new.q, old.q), accepted)
