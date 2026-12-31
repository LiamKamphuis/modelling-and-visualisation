"""Split-step steppers for the time-dependent Schrodinger equation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from phys_engine.core.grids import WavefunctionGrid
from phys_engine.core.protocols import WavefunctionSystem
from phys_engine.observables.quantum import norm


@dataclass(frozen=True)
class _StrangSplitting:
    """Half potential, full kinetic, half potential. Propagators are kept until an input changes."""

    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def _propagators(
        self, state: WavefunctionGrid, system: WavefunctionSystem, tau: complex
    ) -> tuple[np.ndarray, np.ndarray]:
        c = self._cache
        if (
            not c
            or c["system"] is not system
            or c["grid_type"] is not type(state)
            or c["axes"] is not state.axes
            or c["tau"] != tau
        ):
            half_potential = np.exp(-0.5 * system.potential(state.axes) * tau)
            kinetic = np.exp(-0.5 * state.k_squared * tau / system.mass)
            # Store everything at once, so that an error above cannot leave a half-filled cache.
            c.update(
                system=system, grid_type=type(state), axes=state.axes, tau=tau,
                half_potential=half_potential, kinetic=kinetic,
            )
        return c["half_potential"], c["kinetic"]

    def _propagate(self, state: WavefunctionGrid, system: WavefunctionSystem, tau: complex) -> None:
        half_potential, kinetic = self._propagators(state, system, tau)
        state.psi *= half_potential
        state.psi[:] = state.to_real_space(kinetic * state.to_k_space(state.psi))
        state.psi *= half_potential


@dataclass(frozen=True)
class SplitOperator(_StrangSplitting):
    """Strang splitting, second order in dt and unitary.

    psi <- exp(-i V dt / 2 hbar) T^-1[ exp(-i hbar k^2 dt / 2 m) T[ exp(-i V dt / 2 hbar) psi ] ]

    T and k^2 come from the grid: the FFT on a PeriodicGrid, a sine transform on a RadialGrid.
    """

    def step(self, state: WavefunctionGrid, system: WavefunctionSystem, dt: float) -> None:
        self._propagate(state, system, 1j * dt)


@dataclass(frozen=True)
class ImaginaryTimeStepper(_StrangSplitting):
    """The same splitting with t -> -i tau, renormalising psi after every step.

    Excited states decay fastest, so psi relaxes to the ground state provided the
    starting psi overlaps with it.
    """

    def step(self, state: WavefunctionGrid, system: WavefunctionSystem, dt: float) -> None:
        self._propagate(state, system, dt)
        state.psi /= np.sqrt(norm(state))
