"""Quantum models satisfying WavefunctionSystem, and initial wavepackets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HarmonicWell:
    """V = m omega^2 |x|^2 / 2 in 1D or 2D. Ground state energy: d hbar omega / 2."""

    hbar: float
    mass: float
    omega: float

    def potential(self, axes: tuple[np.ndarray, ...]) -> np.ndarray:
        r_squared = np.sum(np.square(np.meshgrid(*axes, indexing="ij")), axis=0)
        return 0.5 * self.mass * self.omega**2 * r_squared


@dataclass(frozen=True)
class RectangularBarrier:
    """V = height for |x| < width / 2, else 0 (1D). For tunnelling experiments."""

    hbar: float
    mass: float
    height: float
    width: float

    def potential(self, axes: tuple[np.ndarray, ...]) -> np.ndarray:
        return np.where(np.abs(axes[0]) < self.width / 2, self.height, 0.0)


def gaussian_wavepacket(x: np.ndarray, x0: float, k0: float, sigma: float) -> np.ndarray:
    """Normalised 1D packet, complex128, proportional to exp(-(x-x0)^2 / (4 sigma^2) + i k0 x).

    sigma is the standard deviation of |psi|^2, not of psi.
    """
    return (2 * np.pi * sigma**2) ** (-1 / 4) * np.exp(-(x - x0)**2 / (4 * sigma**2) + 1j * k0 * x)
