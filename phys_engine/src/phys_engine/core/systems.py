"""Building blocks for systems: shared classical kinetics, and H acting on a grid."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import LinearOperator

from phys_engine.core.grids import SphereGrid, WavefunctionGrid
from phys_engine.core.protocols import WavefunctionSystem


@dataclass(frozen=True)
class NewtonianSystem:
    """Kinetic side of H = p^2 / (2 m) + V(q). Subclasses add the potential and force.

    mass is keyword-only, with shape (N, 1) or (1, 1). It defaults to 1 for every particle.
    """

    mass: np.ndarray = field(default_factory=lambda: np.array([[1.0]]), kw_only=True)

    def __post_init__(self) -> None:
        if np.ndim(self.mass) != 2 or np.shape(self.mass)[1] != 1:
            raise ValueError(f"mass must have shape (N, 1) or (1, 1), got {np.shape(self.mass)}")

    def kinetic_energy(self, p: np.ndarray) -> float:
        return 0.5 * np.sum(p**2 / self.mass)

    def velocity(self, p: np.ndarray) -> np.ndarray:
        return p / self.mass


@dataclass(frozen=True)
class GridHamiltonian:
    """A WavefunctionSystem tied to a grid, so that H can act on psi.

    Only the axes and wavenumbers of ``grid`` are used, never its psi.
    """

    system: WavefunctionSystem
    grid: WavefunctionGrid

    def apply(self, psi: np.ndarray) -> np.ndarray:
        """H psi = T^-1[k^2 / (2 m) T[psi]] + V psi, where T is the grid's transform."""
        kinetic_k = 0.5 * self.grid.k_squared / self.system.mass * self.grid.to_k_space(psi)
        kinetic = self.grid.to_real_space(kinetic_k)
        return kinetic + self.system.potential(self.grid.axes) * psi

    def as_linear_operator(self) -> LinearOperator:
        """H acting on flattened psi, for eigsh."""
        if isinstance(self.grid, SphereGrid):
            raise TypeError("eigsh needs a symmetric matrix, but the cells of a SphereGrid differ in size")
        shape, size = self.grid.psi.shape, self.grid.psi.size

        def matvec(v: np.ndarray) -> np.ndarray:
            return self.apply(v.reshape(shape)).ravel()

        return LinearOperator((size, size), matvec=matvec, rmatvec=matvec, dtype=np.complex128)
