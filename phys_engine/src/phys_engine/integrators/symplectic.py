"""Symplectic steppers for separable Hamiltonians."""

from __future__ import annotations

from dataclasses import dataclass

from phys_engine.core.protocols import SeparableHamiltonian
from phys_engine.core.state import PhaseSpaceState


@dataclass(frozen=True)
class SymplecticEuler:
    """First order: p += F(q) dt, then q += v(p) dt using the updated p.

    Notes
    -----
    The simplest symplectic stepper: the energy error oscillates instead of growing,
    provided dt is small compared with the fastest oscillation in the system. Halving
    dt halves the error. VelocityVerlet is preferred for higher accuracy.
    """

    def step(self, state: PhaseSpaceState, system: SeparableHamiltonian, dt: float) -> None:
        state.p += dt * system.force(state.q)
        state.q += dt * system.velocity(state.p)


@dataclass(frozen=True)
class VelocityVerlet:
    """Second order, time-reversible: half kick, full drift, half kick.

    Notes
    -----
    A good default when energy should be conserved: the energy error oscillates instead
    of growing, provided dt is small compared with the fastest oscillation in the
    system. Halving dt cuts the error by about four.
    """

    def step(self, state: PhaseSpaceState, system: SeparableHamiltonian, dt: float) -> None:
        state.p += 0.5 * dt * system.force(state.q)
        state.q += dt * system.velocity(state.p)
        state.p += 0.5 * dt * system.force(state.q)


@dataclass(frozen=True)
class PositionVerlet:
    """Second order, time-reversible: half drift, full kick, half drift.

    Notes
    -----
    Essentially the same as VelocityVerlet, but with only one force call.
    """

    def step(self, state: PhaseSpaceState, system: SeparableHamiltonian, dt: float) -> None:
        state.q += 0.5 * dt * system.velocity(state.p)
        state.p += dt * system.force(state.q)
        state.q += 0.5 * dt * system.velocity(state.p)

