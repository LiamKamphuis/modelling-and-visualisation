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
        raise NotImplementedError("HarmonicWell.potential")


@dataclass(frozen=True)
class RectangularBarrier:
    """V = height for |x| < width / 2, else 0 (1D). For tunnelling experiments."""

    hbar: float
    mass: float
    height: float
    width: float

    def potential(self, axes: tuple[np.ndarray, ...]) -> np.ndarray:
        raise NotImplementedError("RectangularBarrier.potential")


def gaussian_wavepacket(x: np.ndarray, x0: float, k0: float, sigma: float) -> np.ndarray:
    """Normalised 1D packet, complex128, proportional to exp(-(x-x0)^2 / (4 sigma^2) + i k0 x).

    sigma is the standard deviation of |psi|^2, not of psi.
    """
    raise NotImplementedError("gaussian_wavepacket")
