"""Classical models satisfying SeparableHamiltonian. Masses have shape (N, 1) or (1, 1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HarmonicOscillator:
    """Independent oscillators, with mass and a shared spring constant."""

    mass: np.ndarray
    k: float

    def kinetic_energy(self, p: np.ndarray) -> float:
        return 0.5 * np.sum(p**2 / self.mass)

    def potential_energy(self, q: np.ndarray) -> float:
        return 0.5 * self.k * np.sum(q**2)

    def velocity(self, p: np.ndarray) -> np.ndarray:
        return p / self.mass

    def force(self, q: np.ndarray) -> np.ndarray:
        return -self.k * q


@dataclass(frozen=True)
class NBodyGravity:
    """V = -G sum_{i<j} m_i m_j / sqrt(r_ij^2 + softening^2)."""

    mass: np.ndarray
    G: float
    softening: float

    def kinetic_energy(self, p: np.ndarray) -> float:
        raise NotImplementedError("NBodyGravity.kinetic_energy")

    def potential_energy(self, q: np.ndarray) -> float:
        raise NotImplementedError("NBodyGravity.potential_energy")

    def velocity(self, p: np.ndarray) -> np.ndarray:
        raise NotImplementedError("NBodyGravity.velocity")

    def force(self, q: np.ndarray) -> np.ndarray:
        raise NotImplementedError("NBodyGravity.force")


@dataclass(frozen=True)
class LennardJones:
    """V = sum_{i<j} 4 epsilon [(sigma/r)^12 - (sigma/r)^6] in a periodic cubic box.

    Use the minimum-image separation. There is no cutoff yet; adding one means deciding
    whether to shift the potential, because a bare truncation breaks energy conservation.
    """

    mass: np.ndarray
    epsilon: float
    sigma: float
    box_length: float

    def kinetic_energy(self, p: np.ndarray) -> float:
        raise NotImplementedError("LennardJones.kinetic_energy")

    def potential_energy(self, q: np.ndarray) -> float:
        raise NotImplementedError("LennardJones.potential_energy")

    def velocity(self, p: np.ndarray) -> np.ndarray:
        raise NotImplementedError("LennardJones.velocity")

    def force(self, q: np.ndarray) -> np.ndarray:
        raise NotImplementedError("LennardJones.force")
