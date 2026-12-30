"""Norm and expectation values of a wavefunction."""

from __future__ import annotations

import numpy as np

from phys_engine.core.protocols import WavefunctionSystem
from phys_engine.core.state import WavefunctionGrid


def norm(state: WavefunctionGrid) -> float:
    """Integral of |psi|^2 over the grid."""
    raise NotImplementedError("norm")


def expectation_x(state: WavefunctionGrid) -> np.ndarray:
    """<x> along each axis, shape (d,)."""
    raise NotImplementedError("expectation_x")


def expectation_p(state: WavefunctionGrid, hbar: float) -> np.ndarray:
    """<p> along each axis, shape (d,), computed in k space."""
    raise NotImplementedError("expectation_p")


def energy_expectation(state: WavefunctionGrid, system: WavefunctionSystem) -> float:
    """<H>, with the kinetic part computed in k space. Pass this to EnergyMonitor."""
    raise NotImplementedError("energy_expectation")
