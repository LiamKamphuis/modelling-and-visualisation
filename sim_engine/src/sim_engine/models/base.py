"""Building blocks for systems: shared classical kinetics, and H acting on a grid."""

from abc import abstractmethod
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.sparse.linalg import LinearOperator

from sim_engine.parameters import parameter
from sim_engine.spaces.grid import Grid, SphereGrid


class PhaseSpaceState(NamedTuple):
    """Canonical coordinates of N particles in d dimensions, shape (N, d)."""

    q: Array
    p: Array


class Wavefunction(NamedTuple):
    psi: Array


class DynamicalSystem(eqx.Module):
    @abstractmethod
    def func(self, state: Any, t: Array) -> Any:
        """Right-hand side function of a differential equation."""
        ...


class HamiltonianSystem(DynamicalSystem):
    """Any system where H(q, p) = T(p) + V(q), with q and p of shape (N, d).

    mass is keyword-only, with shape (N, 1) or (1, 1). It defaults to 1 for every particle.
    """

    mass: Array = parameter(default_factory=lambda: np.ones((1, 1)), kw_only=True)

    def __check_init__(self) -> None:
        if self.mass.ndim != 2 or self.mass.shape[1] != 1:
            raise ValueError(f"mass must have shape (N, 1) or (1, 1), got {self.mass.shape}")

    @abstractmethod
    def potential_energy(self, q: Array) -> Array: ...

    def kinetic_energy(self, p: Array) -> Array:
        return 0.5 * jnp.sum(p**2 / self.mass)

    def velocity(self, p: Array) -> Array:
        """In the form of a differential of the kinetic energy with respect to momentum."""
        return p / self.mass

    def force(self, q: Array) -> Array:
        """In the form of a differential of the potential energy with respect to position."""
        return -jax.grad(self.potential_energy)(q)

    def energy(self, state: PhaseSpaceState) -> Array:
        return self.kinetic_energy(state.p) + self.potential_energy(state.q)

    def func(self, state: PhaseSpaceState, t: Array) -> PhaseSpaceState:
        return PhaseSpaceState(q=self.velocity(state.p), p=self.force(state.q))


class QuantumSystem(eqx.Module):
    """Quantum systems obeying the Schrodinger equation.

    Units: hbar = 1 throughout
    """

    grid: Grid
    mass: eqx.AbstractVar[Array]

    @abstractmethod
    def potential(self, *x: Array) -> Array:
        """V on the grid, broadcastable against psi."""

    def hamiltonian(self, psi: Array) -> Array:
        """H psi = T^-1[k^2 / (2 m) T[psi]] + V psi, where T is the grid's transform."""
        kinetic_k = 0.5 * self.grid.k_squared / self.mass * self.grid.to_k_space(psi)
        return self.grid.to_real_space(kinetic_k) + self.potential(*self.grid.points) * psi

    def energy(self, state: Wavefunction) -> Array:
        """<H>, with the kinetic part computed in k space."""
        return jnp.sum((state.psi.conj() * self.hamiltonian(state.psi)).real * self.grid.cell_volume)

    def as_linear_operator(self) -> LinearOperator:
        """H acting on flattened psi, for eigsh."""
        if isinstance(self.grid, SphereGrid):
            raise TypeError("eigsh needs a symmetric matrix, but the cells of a SphereGrid differ in size")
        shape, size = self.grid.shape, int(np.prod(self.grid.shape))
        hamiltonian = eqx.filter_jit(self.hamiltonian)

        def matvec(v: np.ndarray) -> np.ndarray:
            return np.asarray(hamiltonian(v.reshape(shape))).ravel()

        return LinearOperator((size, size), matvec=matvec, rmatvec=matvec, dtype=np.complex128)
