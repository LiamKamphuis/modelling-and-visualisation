"""Energies, norms and expectation values: functions of (model, state), or of recorded data."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from sim_engine.models.base import HamiltonianSystem, PhaseSpaceState, QuantumSystem, Wavefunction
from sim_engine.spaces.grid import PeriodicGrid


def total_energy(
    model: HamiltonianSystem | QuantumSystem, state: PhaseSpaceState | Wavefunction
) -> Array:
    return model.energy(state)


def fractional_drift(energies: np.ndarray) -> np.ndarray:
    """Additional energy monitoring, should be bounded for symplectic integrators."""
    if energies[0] == 0:
        raise ValueError("E(0) is zero, fractional drift is undefined.")
    return (energies - energies[0]) / np.abs(energies[0])


def norm(model: QuantumSystem, state: Wavefunction) -> Array:
    """Integral of |psi|^2 over the grid."""
    return jnp.sum(jnp.abs(state.psi) ** 2 * model.grid.cell_volume)


def expectation_x(model: QuantumSystem, state: Wavefunction) -> Array:
    """<x> along each axis, shape (d,)."""
    weight = jnp.abs(state.psi) ** 2 * model.grid.cell_volume
    return jnp.array([jnp.sum(x * weight) for x in model.grid.points])


def expectation_p(model: QuantumSystem, state: Wavefunction) -> Array:
    """<p> along each axis, shape (d,), computed in k space."""
    grid = model.grid
    if not isinstance(grid, PeriodicGrid):
        raise TypeError(f"expectation_p needs plane waves, which a {type(grid).__name__} does not use")
    weight = jnp.abs(grid.to_k_space(state.psi)) ** 2 * grid.cell_volume
    return jnp.array([jnp.sum(p * weight) for p in jnp.meshgrid(*grid.k_axes, indexing="ij", sparse=True)])
