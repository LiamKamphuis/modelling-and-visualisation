"""State containers as plain, pre-allocated NumPy arrays."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.fft import fftfreq, fftn, ifftn, dstn, idstn


@dataclass
class PhaseSpaceState:
    """Canonical coordinates of N particles in d dimensions, shape (N, d)."""

    q: np.ndarray
    p: np.ndarray
    t: float = 0.0

    def __post_init__(self) -> None:
        if self.q.ndim != 2 or self.q.shape != self.p.shape:
            raise ValueError(f"q and p must share a shape (N, d), got {self.q.shape}, {self.p.shape}")
        if self.q.dtype != np.float64 or self.p.dtype != np.float64:
            raise TypeError("q and p must be float64")

    def arrays(self) -> dict[str, np.ndarray]:
        return {"q": self.q, "p": self.p}

    def copy(self) -> PhaseSpaceState:
        return PhaseSpaceState(self.q.copy(), self.p.copy(), self.t)


@dataclass
class WavefunctionGrid:
    """psi sampled on a uniform periodic grid, one coordinate axis per dimension.

    Build each axis with ``endpoint=False``: the FFT treats the last point as the
    neighbour of the first, so including both ends would count one point twice.
    """

    psi: np.ndarray
    axes: tuple[np.ndarray, ...]
    t: float = 0.0

    def __post_init__(self) -> None:
        if self.psi.shape != tuple(len(a) for a in self.axes):
            raise ValueError(f"psi shape {self.psi.shape} does not match the axes")
        if self.psi.dtype != np.complex128:
            raise TypeError("psi must be complex128")
        for axis in self.axes:
            if not np.allclose(np.diff(axis), axis[1] - axis[0]):
                raise ValueError("axes must be uniformly spaced")

    @property
    def spacing(self) -> tuple[float, ...]:
        return tuple(float(a[1] - a[0]) for a in self.axes)

    @property
    def cell_volume(self) -> float:
        """dx in 1D, dx*dy in 2D: the weight of one point in an integral."""
        return float(np.prod(self.spacing))

    @cached_property
    def k_axes(self) -> tuple[np.ndarray, ...]:
        """Wavenumber along axes in FFT order"""
        return tuple(
            2 * np.pi * fftfreq(len(a), dx) for a, dx in zip(self.axes, self.spacing)
        )

    @cached_property
    def k_squared(self) -> np.ndarray:
        """|k|^2 on grid, same shape as psi, FFT order"""
        return np.sum(np.square(np.meshgrid(*self.k_axes, indexing="ij")), axis=0)

    def to_k_space(self, psi: np.ndarray) -> np.ndarray:
        return fftn(psi, norm="ortho")

    def to_real_space(self, psi_k: np.ndarray) -> np.ndarray:
        return ifftn(psi_k, norm="ortho")

    def arrays(self) -> dict[str, np.ndarray]:
        return {"psi": self.psi}

    def copy(self) -> WavefunctionGrid:
        return type(self)(self.psi.copy(), self.axes, self.t)


@dataclass
class RadialGrid(WavefunctionGrid):
    """u(r) = r psi(r) on 0 < r < L, with u = 0 at both ends. ``psi`` holds u, not psi.

    Leave the end points out of the axis: ``np.linspace(0, L, n + 2)[1:-1]``.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.axes) != 1 or not np.isclose(self.axes[0][0], self.spacing[0]):
            raise ValueError("RadialGrid needs one axis: dr, 2 dr, ..., n dr")

    @cached_property
    def k_axes(self) -> tuple[np.ndarray, ...]:
        """Wavenumbers of the sine waves that vanish at both ends"""
        n, dr = len(self.axes[0]), self.spacing[0]
        return (np.pi * np.arange(1, n+1) / ((n + 1)* dr),)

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

    def __post_init__(self) -> None:
        """Check shape and dtype only: the theta points are not evenly spaced."""
        raise NotImplementedError("SphereGrid.__post_init__")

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


@dataclass
class TrajectoryBuffer:
    """Fixed-size storage for snapshots of either state type.

    ``data[name]`` has shape (n_frames, *array.shape). Use ``frames(name)`` and
    ``times`` to read only the frames that have been written.
    """

    t: np.ndarray
    data: dict[str, np.ndarray]
    n_written: int = field(default=0)

    @classmethod
    def allocate(cls, state: PhaseSpaceState | WavefunctionGrid, n_frames: int) -> TrajectoryBuffer:
        data = {k: np.empty((n_frames, *a.shape), a.dtype) for k, a in state.arrays().items()}
        return cls(t=np.empty(n_frames), data=data)

    def append(self, state: PhaseSpaceState | WavefunctionGrid) -> None:
        if self.n_written == len(self.t):
            raise IndexError(f"TrajectoryBuffer is full ({len(self.t)} frames)")
        self.t[self.n_written] = state.t
        for name, array in state.arrays().items():
            self.data[name][self.n_written] = array
        self.n_written += 1

    @property
    def times(self) -> np.ndarray:
        return self.t[: self.n_written]

    def frames(self, name: str) -> np.ndarray:
        return self.data[name][: self.n_written]
