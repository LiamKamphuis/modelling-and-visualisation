"""Quantum models satisfying WavefunctionSystem, and initial wavepackets."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class HarmonicWell:
    """V = m omega^2 |x|^2 / 2 in 1D or 2D. Ground state energy: d hbar omega / 2."""

    mass: float = field(default=1.0, kw_only=True)
    omega: float

    def potential(self, axes: tuple[np.ndarray, ...]) -> np.ndarray:
        r_squared = np.sum(np.square(np.meshgrid(*axes, indexing="ij")), axis=0)
        return 0.5 * self.mass * self.omega**2 * r_squared


@dataclass(frozen=True)
class CentralSystem:
    """V(r) + l(l+1) / (2 m r^2): radial motion at angular momentum l, on a RadialGrid."""

    mass: float = field(default=1.0, kw_only=True)
    l: int
    V: Callable[[np.ndarray], np.ndarray]

    def potential(self, axes: tuple[np.ndarray, ...]) -> np.ndarray:
        r = axes[0]
        return self.V(r) + 0.5 * self.l * (self.l + 1) / (self.mass * r**2)


@dataclass(frozen=True)
class RectangularBarrier:
    """V = height for |x| < width / 2, else 0 (1D). For tunnelling experiments."""

    mass: float = field(default=1.0, kw_only=True)
    height: float
    width: float

    def potential(self, axes: tuple[np.ndarray, ...]) -> np.ndarray:
        return np.where(np.abs(axes[0]) < self.width / 2, self.height, 0.0)


@dataclass(frozen=True)
class QuantumRotor:
    """V = -strength cos(theta) on a SphereGrid: a rigid rotor in a field along z.

    Free levels: l(l+1) / (2 inertia), each shared by the 2l + 1 values of m.
    """

    inertia: float = field(default=1.0, kw_only=True)
    strength: float = 0.0

    @property
    def mass(self) -> float:
        """Moment of inertia, which plays the role of mass when the coordinate is an angle."""
        return self.inertia

    def potential(self, axes: tuple[np.ndarray, ...]) -> np.ndarray:
        theta = axes[0]
        return -self.strength * np.cos(theta)[:, None]


def gaussian_wavepacket(x: np.ndarray, x0: float, k0: float, sigma: float) -> np.ndarray:
    """Normalised 1D packet, complex128, proportional to exp(-(x-x0)^2 / (4 sigma^2) + i k0 x).

    sigma is the standard deviation of |psi|^2, not of psi.
    """
    return (2 * np.pi * sigma**2) ** (-1 / 4) * np.exp(-(x - x0)**2 / (4 * sigma**2) + 1j * k0 * x)
