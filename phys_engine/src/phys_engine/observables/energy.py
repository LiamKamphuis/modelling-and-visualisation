"""Energy and pressure of classical states."""

from __future__ import annotations

import numpy as np

from phys_engine.core.protocols import SeparableHamiltonian
from phys_engine.core.state import PhaseSpaceState


def total_energy(state: PhaseSpaceState, system: SeparableHamiltonian) -> float:
    """Passed to EnergyMonitor so we can ensure energy is conserved where appropriate."""
    return system.kinetic_energy(state.p) + system.potential_energy(state.q)


def fractional_drift(energies: np.ndarray) -> np.ndarray:
    """Additional energy monitoring, should be bounded for symplectic integrators."""
    if energies[0] == 0:
        raise ValueError("E(0) is zero, fractional drift is undefined.")
    return (energies - energies[0]) / np.abs(energies[0])


def virial_pressure(kinetic: float, virial: float, volume: float, dim: int) -> float:
    """P = (2 K + W) / (d V), where W = sum_{i<j} r_ij . F_ij."""
    raise NotImplementedError("virial_pressure")
