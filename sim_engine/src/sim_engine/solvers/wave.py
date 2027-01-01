"""Split-step steppers for the time-dependent Schrodinger equation."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from sim_engine.models.base import QuantumSystem, Wavefunction
from sim_engine.parameters import parameter
from sim_engine.solvers.base import Stepper


def _strang_splitting(model: QuantumSystem, psi: Array, tau: Array) -> Array:
    """Half potential, full kinetic, half potential."""
    grid = model.grid
    half_potential = jnp.exp(-0.5 * model.potential(*grid.points) * tau)
    kinetic = jnp.exp(-0.5 * grid.k_squared * tau / model.mass)
    return half_potential * grid.to_real_space(kinetic * grid.to_k_space(half_potential * psi))


class SplitOperator(Stepper):
    """Strang splitting, second order in dt and unitary.

    psi <- exp(-i V dt / 2) T^-1[ exp(-i k^2 dt / 2 m) T[ exp(-i V dt / 2) psi ] ]

    T and k^2 come from the grid: the FFT on a PeriodicGrid, a sine transform on a RadialGrid.
    """

    dt: Array = parameter()

    def step(self, model: QuantumSystem, state: Wavefunction, t: Array, key: Array) -> Wavefunction:
        return Wavefunction(_strang_splitting(model, state.psi, 1j * self.dt))


class ImaginaryTimeStepper(Stepper):
    """The same splitting with t -> -i tau, renormalising psi after every step.

    Excited states decay fastest, so psi relaxes to the ground state provided the
    starting psi overlaps with it.
    """

    dt: Array = parameter()

    def step(self, model: QuantumSystem, state: Wavefunction, t: Array, key: Array) -> Wavefunction:
        psi = _strang_splitting(model, state.psi, self.dt)
        norm = jnp.sum(jnp.abs(psi) ** 2 * model.grid.cell_volume)
        return Wavefunction(psi / jnp.sqrt(norm))
