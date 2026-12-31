"""Classical models satisfying SeparableHamiltonian. Masses have shape (N, 1) or (1, 1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from phys_engine.core.systems import NewtonianSystem


@dataclass(frozen=True)
class HarmonicOscillator(NewtonianSystem):
    """Independent oscillators, with mass and a shared spring constant."""

    k: float

    def potential_energy(self, q: np.ndarray) -> float:
        return 0.5 * self.k * np.sum(q**2)

    def force(self, q: np.ndarray) -> np.ndarray:
        return -self.k * q


@dataclass(frozen=True)
class NBodyGravity(NewtonianSystem):
    """V = -G sum_{i<j} m_i m_j / sqrt(r_ij^2 + softening^2)."""

    G: float
    softening: float

    def potential_energy(self, q: np.ndarray) -> float:
        raise NotImplementedError("NBodyGravity.potential_energy")

    def force(self, q: np.ndarray) -> np.ndarray:
        raise NotImplementedError("NBodyGravity.force")


@njit
def _lj_potential(q: np.ndarray, epsilon: float, sigma: float, box_length: float):
    n, dim = q.shape
    V = 0.0
    for i in range(n):
        for j in range(i+1, n):
            r2 = 0.0
            for a in range(dim):
                d = q[i, a] - q[j, a]
                d -= box_length * np.rint(d / box_length)
                r2 += d * d
            s6 = (sigma**2 / r2)**3
            V += 4 * epsilon * (s6**2 - s6)
    return V


@njit
def _lj_force(q: np.ndarray, epsilon: float, sigma: float, box_length: float):
    n, dim = q.shape
    F = np.zeros_like(q)
    d = np.empty(dim)
    for i in range(n):
        for j in range(i+1, n):
            r2 = 0.0
            for a in range(dim):
                d[a] = q[i, a] - q[j, a]
                d[a] -= box_length * np.rint(d[a] / box_length)
                r2 += d[a]**2
            s6 = (sigma**2 / r2)**3
            f_over_r = 24 * epsilon * (2 * s6**2 - s6) / r2
            for a in range(dim):
                F[i, a] += f_over_r * d[a]
                F[j, a] -= f_over_r * d[a]
    return F


@dataclass(frozen=True)
class LennardJones(NewtonianSystem):
    """V = sum_{i<j} 4 epsilon [(sigma/r)^12 - (sigma/r)^6] in a periodic cubic box.

    Use the minimum-image separation. There is no cutoff yet; adding one means deciding
    whether to shift the potential, because a bare truncation breaks energy conservation.
    """

    epsilon: float
    sigma: float
    box_length: float

    def potential_energy(self, q: np.ndarray) -> float:
        return _lj_potential(q, self.epsilon, self.sigma, self.box_length)

    def force(self, q: np.ndarray) -> np.ndarray:
        return _lj_force(q, self.epsilon, self.sigma, self.box_length)
