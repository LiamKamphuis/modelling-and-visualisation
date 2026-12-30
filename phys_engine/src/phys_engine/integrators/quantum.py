"""Split-step Fourier steppers for the time-dependent Schrodinger equation."""

from __future__ import annotations

from dataclasses import dataclass
from scipy.fft import fftn, ifftn

import numpy as np

from phys_engine.core.protocols import WavefunctionSystem
from phys_engine.core.state import WavefunctionGrid
from phys_engine.observables.quantum import norm


@dataclass(frozen=True)
class SplitOperator:
    """Strang splitting, second order in dt and unitary.

    psi <- exp(-i V dt / 2 hbar) IFFT[ exp(-i hbar k^2 dt / 2 m) FFT[ exp(-i V dt / 2 hbar) psi ] ]

    k comes from 2 pi * numpy.fft.fftfreq(n, dx), in FFT order.
    """

    def step(self, state: WavefunctionGrid, system: WavefunctionSystem, dt: float) -> None:
        V = system.potential(state.axes)
        half_potential_propagator = np.exp(-0.5j * V * dt / system.hbar)
        kinetic_propagator = np.exp(-0.5j * system.hbar * state.k_squared * dt / system.mass)

        state.psi *= half_potential_propagator
        state.psi[:] = ifftn(kinetic_propagator * fftn(state.psi))
        state.psi *= half_potential_propagator


@dataclass(frozen=True)
class ImaginaryTimeStepper:
    """The same splitting with t -> -i tau, renormalising psi after every step.

    Excited states decay fastest, so psi relaxes to the ground state provided the
    starting psi overlaps with it.
    """

    def step(self, state: WavefunctionGrid, system: WavefunctionSystem, dt: float) -> None:
        V = system.potential(state.axes)
        half_potential_propagator = np.exp(-0.5 * V * dt / system.hbar)
        kinetic_propagator = np.exp(-0.5 * system.hbar * state.k_squared * dt / system.mass)

        state.psi *= half_potential_propagator
        state.psi[:] = ifftn(kinetic_propagator * fftn(state.psi))
        state.psi *= half_potential_propagator

        state.psi /= np.sqrt(norm(state))