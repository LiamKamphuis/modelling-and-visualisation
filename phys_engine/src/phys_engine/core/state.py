"""State containers as plain, pre-allocated NumPy arrays."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.fft import fftfreq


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

    def arrays(self) -> dict[str, np.ndarray]:
        return {"psi": self.psi}

    def copy(self) -> WavefunctionGrid:
        return WavefunctionGrid(self.psi.copy(), self.axes, self.t)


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
