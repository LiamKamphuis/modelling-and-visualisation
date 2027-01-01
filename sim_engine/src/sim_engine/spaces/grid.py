"""Grids. Each grid supplies the transform that diagonalises the kinetic energy of a wavefunction on it."""

from abc import abstractmethod

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.special import sph_harm_y_all


class Grid(eqx.Module):
    """One coordinate axis per dimension.

    A subclass supplies the integration weights and a transform to "k space", where the
    kinetic energy is multiplication by k_squared / (2 m).

    cell_volume: volume elements per point in the grid space, necessary for integration, broadcastable against psi.
    k_squared: eigenvalues of minus the Laplacian, broadcastable against to_k_space(psi).
    """

    axes: eqx.AbstractVar[tuple[Array, ...]]
    cell_volume: eqx.AbstractVar[Array]
    k_squared: eqx.AbstractVar[Array]

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(a) for a in self.axes)

    @property
    def points(self) -> tuple[Array, ...]:
        return tuple(jnp.meshgrid(*self.axes, indexing="ij", sparse=True))

    @abstractmethod
    def to_k_space(self, psi: Array) -> Array: ...

    @abstractmethod
    def to_real_space(self, psi_k: Array) -> Array:
        """Inverse of to_k_space."""


class _UniformGrid(Grid):
    """Evenly spaced axes, with one set of wavenumbers per axis.

    k_axes: wavenumbers along each axis, in the order the transform uses.
    """

    axes: tuple[Array, ...]
    spacing: tuple[float, ...] = eqx.field(static=True)
    cell_volume: Array
    k_axes: tuple[Array, ...]
    k_squared: Array

    def __init__(self, *axes: np.ndarray) -> None:
        for axis in axes:
            if not np.allclose(np.diff(axis), axis[1] - axis[0]):
                raise ValueError("axes must be uniformly spaced")
        self.axes = tuple(jnp.asarray(a) for a in axes)
        self.spacing = tuple(float(a[1] - a[0]) for a in axes)
        self.cell_volume = jnp.asarray(np.prod(self.spacing))
        self.k_axes = tuple(self._wavenumbers(len(a), dx) for a, dx in zip(self.axes, self.spacing))
        self.k_squared = sum(k**2 for k in jnp.meshgrid(*self.k_axes, indexing="ij"))

    @staticmethod
    @abstractmethod
    def _wavenumbers(n: int, dx: float) -> Array: ...


class PeriodicGrid(_UniformGrid):
    """A periodic grid, using the FFT.

    Build each axis with ``endpoint=False``: the FFT treats the last point as the
    neighbour of the first, so including both ends would count one point twice.
    """

    @staticmethod
    def _wavenumbers(n: int, dx: float) -> Array:
        """2 pi j / L, in FFT order: zero and positive j first, then negative."""
        return 2 * jnp.pi * jnp.fft.fftfreq(n, dx)

    def to_k_space(self, psi: Array) -> Array:
        return jnp.fft.fftn(psi, norm="ortho")

    def to_real_space(self, psi_k: Array) -> Array:
        return jnp.fft.ifftn(psi_k, norm="ortho")


def _sine_transform(u: Array) -> Array:
    n = len(u)
    odd = jnp.concatenate([jnp.zeros(1), u, jnp.zeros(1), -u[::-1]])
    return 1j * jnp.fft.fft(odd, norm="ortho")[1 : n + 1]


class RadialGrid(_UniformGrid):
    """0 < r < L, for u(r) = r psi(r) with u = 0 at both ends. ``Wavefunction.psi`` holds u, not psi.

    Leave the end points out of the axis: ``np.linspace(0, L, n + 2)[1:-1]``.
    """

    def __check_init__(self) -> None:
        if len(self.axes) != 1 or not np.isclose(self.axes[0][0], self.spacing[0]):
            raise ValueError("RadialGrid needs one axis: dr, 2 dr, ..., n dr")

    @staticmethod
    def _wavenumbers(n: int, dx: float) -> Array:
        """pi j / L for j = 1 to n: sine waves vanish at both ends."""
        return jnp.pi * jnp.arange(1, n + 1) / ((n + 1) * dx)

    def to_k_space(self, psi: Array) -> Array:
        """Sine transform psi to k-space."""
        return _sine_transform(psi)

    def to_real_space(self, psi_k: Array) -> Array:
        """Inverse sine transform psi_k from k-space."""
        return _sine_transform(psi_k)


def sphere_axes(l_max: int) -> tuple[np.ndarray, np.ndarray]:
    """(theta, phi) for a SphereGrid that resolves every Y_lm up to l_max.

    theta: arccos of the l_max + 1 nodes of ``np.polynomial.legendre.leggauss``.
    phi: 2 l_max + 2 even steps over [0, 2 pi), with ``endpoint=False``.
    """
    nodes, _ = np.polynomial.legendre.leggauss(l_max + 1)
    return np.arccos(nodes), np.linspace(0, 2 * np.pi, 2 * l_max + 2, endpoint=False)


class SphereGrid(Grid):
    """(theta, phi) on the unit sphere, with theta measured from z.

    k space holds the coefficients c[l, m] of Y_lm, shape (l_max + 1, 2 l_max + 1).
    Negative m uses negative indices: c[4, -3] is l = 4, m = -3.

    harmonics: Y[l, m, i, j] at (theta_i, phi_j), from ``scipy.special.sph_harm_y_all``.
    cell_volume: area of each cell, shape (n_theta, 1): leggauss weight * dphi.
    k_squared: l(l+1), shape (l_max + 1, 1).
    """

    axes: tuple[Array, ...]
    harmonics: Array
    cell_volume: Array
    k_squared: Array

    def __init__(self, l_max: int) -> None:
        theta, phi = sphere_axes(l_max)
        _, weights = np.polynomial.legendre.leggauss(l_max + 1)
        l = np.arange(l_max + 1)[:, None]
        self.axes = (jnp.asarray(theta), jnp.asarray(phi))
        self.harmonics = jnp.asarray(sph_harm_y_all(l_max, l_max, theta[:, None], phi[None, :]))
        self.cell_volume = jnp.asarray(weights[:, None] * (phi[1] - phi[0]))
        self.k_squared = jnp.asarray(l * (l + 1), dtype=float)

    def to_k_space(self, psi: Array) -> Array:
        """c[l, m] = integral of conj(Y_lm) psi over the sphere."""
        return jnp.einsum("lmij,ij->lm", self.harmonics.conj(), psi * self.cell_volume)

    def to_real_space(self, psi_k: Array) -> Array:
        """Sum of c[l, m] Y_lm."""
        return jnp.einsum("lmij,lm->ij", self.harmonics, psi_k)
