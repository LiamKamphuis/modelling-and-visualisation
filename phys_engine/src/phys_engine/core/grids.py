"""Wavefunctions on a grid. Each grid supplies the transform that diagonalises its kinetic energy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.fft import dstn, fftfreq, fftn, idstn, ifftn


@dataclass
class WavefunctionGrid(ABC):
    """psi sampled on a grid, one coordinate axis per dimension.

    A subclass supplies the integration weights and a transform to "k space", where the
    kinetic energy is multiplication by k_squared / (2 m).
    """

    psi: np.ndarray
    axes: tuple[np.ndarray, ...]
    t: float = 0.0

    def __post_init__(self) -> None:
        if self.psi.shape != tuple(len(a) for a in self.axes):
            raise ValueError(f"psi shape {self.psi.shape} does not match the axes")
        if self.psi.dtype != np.complex128:
            raise TypeError("psi must be complex128")

    @property
    @abstractmethod
    def cell_volume(self) -> float | np.ndarray:
        """Weight of each point in an integral, broadcastable against psi."""

    @property
    @abstractmethod
    def k_squared(self) -> np.ndarray:
        """Eigenvalues of minus the Laplacian, broadcastable against to_k_space(psi)."""

    @abstractmethod
    def to_k_space(self, psi: np.ndarray) -> np.ndarray:
        """Transform any array on this grid, not only self.psi."""

    @abstractmethod
    def to_real_space(self, psi_k: np.ndarray) -> np.ndarray:
        """Inverse of to_k_space."""

    def arrays(self) -> dict[str, np.ndarray]:
        return {"psi": self.psi}

    def copy(self) -> WavefunctionGrid:
        return type(self)(self.psi.copy(), self.axes, self.t)


class _UniformGrid(WavefunctionGrid):
    """Evenly spaced axes, with one set of wavenumbers per axis."""

    def __post_init__(self) -> None:
        super().__post_init__()
        for axis in self.axes:
            if not np.allclose(np.diff(axis), axis[1] - axis[0]):
                raise ValueError("axes must be uniformly spaced")

    @property
    def spacing(self) -> tuple[float, ...]:
        return tuple(float(a[1] - a[0]) for a in self.axes)

    @property
    def cell_volume(self) -> float:
        """dx in 1D, dx*dy in 2D."""
        return float(np.prod(self.spacing))

    @property
    @abstractmethod
    def k_axes(self) -> tuple[np.ndarray, ...]:
        """Wavenumbers along each axis, in the order the transform uses."""

    @cached_property
    def k_squared(self) -> np.ndarray:
        """|k|^2, same shape as psi."""
        return np.sum(np.square(np.meshgrid(*self.k_axes, indexing="ij")), axis=0)


class PeriodicGrid(_UniformGrid):
    """psi on a periodic grid, using the FFT.

    Build each axis with ``endpoint=False``: the FFT treats the last point as the
    neighbour of the first, so including both ends would count one point twice.
    """

    @cached_property
    def k_axes(self) -> tuple[np.ndarray, ...]:
        """2 pi j / L, in FFT order: zero and positive j first, then negative."""
        return tuple(2 * np.pi * fftfreq(len(a), dx) for a, dx in zip(self.axes, self.spacing))

    def to_k_space(self, psi: np.ndarray) -> np.ndarray:
        return fftn(psi, norm="ortho")

    def to_real_space(self, psi_k: np.ndarray) -> np.ndarray:
        return ifftn(psi_k, norm="ortho")


class RadialGrid(_UniformGrid):
    """u(r) = r psi(r) on 0 < r < L, with u = 0 at both ends. ``psi`` holds u, not psi.

    Leave the end points out of the axis: ``np.linspace(0, L, n + 2)[1:-1]``.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.axes) != 1 or not np.isclose(self.axes[0][0], self.spacing[0]):
            raise ValueError("RadialGrid needs one axis: dr, 2 dr, ..., n dr")

    @cached_property
    def k_axes(self) -> tuple[np.ndarray, ...]:
        """pi j / L for j = 1 to n: the sine waves that vanish at both ends."""
        n, dr = len(self.axes[0]), self.spacing[0]
        return (np.pi * np.arange(1, n + 1) / ((n + 1) * dr),)

    def to_k_space(self, psi: np.ndarray) -> np.ndarray:
        return dstn(psi, norm="ortho", type=1)

    def to_real_space(self, psi_k: np.ndarray) -> np.ndarray:
        return idstn(psi_k, norm="ortho", type=1)


def sphere_axes(l_max: int) -> tuple[np.ndarray, np.ndarray]:
    """(theta, phi) for a SphereGrid that resolves every Y_lm up to l_max.

    theta: arccos of the l_max + 1 nodes of ``np.polynomial.legendre.leggauss``.
    phi: 2 l_max + 2 even steps over [0, 2 pi), with ``endpoint=False``.
    """
    raise NotImplementedError("sphere_axes")


class SphereGrid(WavefunctionGrid):
    """psi(theta, phi) on the unit sphere, with theta measured from z. Build axes with sphere_axes.

    k space holds the coefficients c[l, m] of Y_lm, shape (l_max + 1, 2 l_max + 1).
    Negative m uses negative indices: c[4, -3] is l = 4, m = -3.
    """

    @cached_property
    def harmonics(self) -> np.ndarray:
        """Y[l, m, i, j] at (theta_i, phi_j), from ``scipy.special.sph_harm_y_all``."""
        raise NotImplementedError("SphereGrid.harmonics")

    @cached_property
    def cell_volume(self) -> np.ndarray:
        """Area of each cell, shape (n_theta, 1): leggauss weight * dphi."""
        raise NotImplementedError("SphereGrid.cell_volume")

    @cached_property
    def k_squared(self) -> np.ndarray:
        """l(l+1), shape (l_max + 1, 1)."""
        raise NotImplementedError("SphereGrid.k_squared")

    def to_k_space(self, psi: np.ndarray) -> np.ndarray:
        """c[l, m] = integral of conj(Y_lm) psi over the sphere."""
        raise NotImplementedError("SphereGrid.to_k_space")

    def to_real_space(self, psi_k: np.ndarray) -> np.ndarray:
        """Sum of c[l, m] Y_lm."""
        raise NotImplementedError("SphereGrid.to_real_space")
