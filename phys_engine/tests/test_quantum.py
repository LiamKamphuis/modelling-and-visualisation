"""Unitarity and known results for the split-operator steppers."""

import numpy as np
import pytest

from phys_engine.core.state import WavefunctionGrid
from phys_engine.integrators.quantum import ImaginaryTimeStepper, SplitOperator
from phys_engine.observables.quantum import energy_expectation, expectation_p, expectation_x, norm
from phys_engine.runner import run
from phys_engine.systems.quantum import HarmonicWell, RectangularBarrier, gaussian_wavepacket

X = np.linspace(-20, 20, 512, endpoint=False)
WELL = HarmonicWell(hbar=1.0, mass=1.0, omega=1.0)


def test_norm_is_conserved():
    state = WavefunctionGrid(gaussian_wavepacket(X, x0=-5.0, k0=2.0, sigma=1.0), (X,))
    barrier = RectangularBarrier(hbar=1.0, mass=1.0, height=2.5, width=1.0)
    run(state, barrier, SplitOperator(), dt=0.005, n_steps=1000, observers=[])
    assert norm(state) == pytest.approx(1.0, abs=1e-12)


def test_coherent_state_follows_classical_motion():
    """In a harmonic well <x> = x0 cos(t) and <p> = -x0 sin(t)."""
    state = WavefunctionGrid(gaussian_wavepacket(X, x0=3.0, k0=0.0, sigma=np.sqrt(0.5)), (X,))
    run(state, WELL, SplitOperator(), dt=0.001, n_steps=1000, observers=[])
    assert expectation_x(state)[0] == pytest.approx(3 * np.cos(1.0), abs=1e-5)
    assert expectation_p(state, hbar=1.0)[0] == pytest.approx(-3 * np.sin(1.0), abs=1e-5)


def test_imaginary_time_finds_ground_state():
    state = WavefunctionGrid(gaussian_wavepacket(X, x0=1.0, k0=0.0, sigma=2.0), (X,))
    run(state, WELL, ImaginaryTimeStepper(), dt=0.01, n_steps=2000, observers=[])
    assert energy_expectation(state, WELL) == pytest.approx(0.5, abs=1e-4)
