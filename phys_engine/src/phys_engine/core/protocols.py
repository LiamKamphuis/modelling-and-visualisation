"""Structural contracts. A class satisfies one by having the methods."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class SeparableHamiltonian(Protocol):
    """Any system where H(q, p) = T(p) + V(q), with q and p of shape (N, d)."""

    @property
    def mass(self) -> np.ndarray:
        """Masses, broadcastable against (N, d): shape (N, 1) or (1, 1)."""
        ...

    def kinetic_energy(self, p: np.ndarray) -> float: ...

    def potential_energy(self, q: np.ndarray) -> float: ...

    def velocity(self, p: np.ndarray) -> np.ndarray:
        """In the form of a differential of the kinetic energy with respect to momentum."""
        ...

    def force(self, q: np.ndarray) -> np.ndarray:
        """In the form of a differential of the potential energy with respect to position."""
        ...


class WavefunctionSystem(Protocol):
    """Quantum systems obeying the Schrodinger equation.

    Units: hbar = 1 throughout
    """

    @property
    def mass(self) -> float: ...

    def potential(self, axes: tuple[np.ndarray, ...]) -> np.ndarray:
        """V on the grid, broadcastable against psi."""
        ...


class Integrator(Protocol):
    """Advances ``state`` by ``dt`` in place. The runner (not stepper) sets ``state.t``."""

    def step(self, state: Any, system: Any, dt: float) -> None: ...


class EnergyObservable(Protocol):
    """A function returning the total energy of a state."""

    def __call__(self, state: Any, system: Any) -> float: ...


class Observer(Protocol):
    """Called by the runner every ``every`` steps. Must not modify the state."""

    every: int

    def __call__(self, step: int, state: Any, system: Any) -> None: ...


__all__ = [
    "EnergyObservable",
    "Integrator",
    "Observer",
    "WavefunctionSystem",
    "SeparableHamiltonian",
]
