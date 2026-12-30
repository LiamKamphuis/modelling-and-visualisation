"""Norm and expectation values of a wavefunction."""

from __future__ import annotations

import numpy as np

from phys_engine.core.protocols import WavefunctionSystem
from phys_engine.core.state import RadialGrid, SphereGrid, WavefunctionGrid


def norm(state: WavefunctionGrid) -> float:
    """Integral of |psi|^2 over the grid."""
    return float(np.sum(np.abs(state.psi) ** 2 * state.cell_volume))


def expectation_x(state: WavefunctionGrid) -> np.ndarray:
    """<x> along each axis, shape (d,)."""
    density = np.abs(state.psi) ** 2
    positions = np.meshgrid(*state.axes, indexing="ij")
    return np.array([np.sum(x * density) * state.cell_volume for x in positions])


def expectation_p(state: WavefunctionGrid) -> np.ndarray:
    """<p> along each axis, shape (d,), computed in k space."""
    if isinstance(state, (RadialGrid, SphereGrid)):
        raise TypeError(f"expectation_p needs plane waves, which a {type(state).__name__} does not use")
    density = np.abs(state.to_k_space(state.psi)) ** 2
    momenta = np.array(np.meshgrid(*state.k_axes, indexing="ij"))
    return np.array([np.sum(p * density) * state.cell_volume for p in momenta])


def energy_expectation(state: WavefunctionGrid, system: WavefunctionSystem) -> float:
    """<H>, with the kinetic part computed in k space. Pass this to EnergyMonitor."""
    kinetic = state.to_real_space(0.5 * state.k_squared / system.mass * state.to_k_space(state.psi))
    H_psi = kinetic + system.potential(state.axes) * state.psi
    return float(np.sum((state.psi.conj() * H_psi).real * state.cell_volume))
