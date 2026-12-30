"""Norm and expectation values of a wavefunction."""

from __future__ import annotations

import numpy as np
from scipy.fft import fftn

from phys_engine.core.protocols import WavefunctionSystem
from phys_engine.core.state import WavefunctionGrid


def norm(state: WavefunctionGrid) -> float:
    """Integral of |psi|^2 over the grid."""
    return float(np.sum(np.abs(state.psi) ** 2) * state.cell_volume)


def expectation_x(state: WavefunctionGrid) -> np.ndarray:
    """<x> along each axis, shape (d,)."""
    density = np.abs(state.psi) ** 2
    positions = np.meshgrid(*state.axes, indexing="ij")
    return np.array([np.sum(x * density) * state.cell_volume for x in positions])


def expectation_p(state: WavefunctionGrid, hbar: float) -> np.ndarray:
    """<p> along each axis, shape (d,), computed in k space."""
    density = np.abs(fftn(state.psi)) ** 2
    momenta = hbar * np.array(np.meshgrid(*state.k_axes, indexing="ij"))
    return np.array([np.sum(p * density) * state.cell_volume / state.psi.size for p in momenta])


def energy_expectation(state: WavefunctionGrid, system: WavefunctionSystem) -> float:
    """<H>, with the kinetic part computed in k space. Pass this to EnergyMonitor."""
    x_density, k_density = np.abs(state.psi) ** 2, np.abs(fftn(state.psi)) ** 2 / state.psi.size
    potential = system.potential(state.axes)
    kinetic = 0.5 * system.hbar ** 2 * state.k_squared / system.mass
    return float(np.sum(potential * x_density + kinetic * k_density) * state.cell_volume)