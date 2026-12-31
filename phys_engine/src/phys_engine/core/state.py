"""Classical state and trajectory storage, as plain NumPy arrays."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from phys_engine.core.grids import WavefunctionGrid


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
