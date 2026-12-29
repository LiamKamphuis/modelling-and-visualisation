"""Symplectic steppers for separable Hamiltonians."""

from __future__ import annotations

from dataclasses import dataclass

from phys_engine.core.protocols import SeparableHamiltonian
from phys_engine.core.state import PhaseSpaceState


@dataclass(frozen=True)
class SymplecticEuler:
    """First order: p += F(q) dt, then q += v(p) dt using the *updated* p."""

    def step(self, state: PhaseSpaceState, system: SeparableHamiltonian, dt: float) -> None:
        state.p += dt * system.force(state.q)
        state.q += dt * system.velocity(state.p)


@dataclass(frozen=True)
class VelocityVerlet:
    """Second order, time-reversible: half kick, full drift, half kick."""

    def step(self, state: PhaseSpaceState, system: SeparableHamiltonian, dt: float) -> None:
        state.p += 0.5 * dt * system.force(state.q)
        state.q += dt * system.velocity(state.p)
        state.p += 0.5 * dt * system.force(state.q)

