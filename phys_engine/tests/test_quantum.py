"""Unitarity and known results for the split-operator steppers."""

import numpy as np
import pytest

from phys_engine.core.state import WavefunctionGrid
from phys_engine.integrators.quantum import ImaginaryTimeStepper, SplitOperator
from phys_engine.observables.quantum import energy_expectation, expectation_p, expectation_x, norm
from phys_engine.runner import run
from phys_engine.systems.quantum import HarmonicWell, RectangularBarrier, gaussian_wavepacket

X = np.linspace(-20, 20, 512, endpoint=False)
WELL = HarmonicWell(mass=1.0, omega=1.0)


def test_norm_is_conserved():
    state = WavefunctionGrid(gaussian_wavepacket(X, x0=-5.0, k0=2.0, sigma=1.0), (X,))
    barrier = RectangularBarrier(mass=1.0, height=2.5, width=1.0)
    run(state, barrier, SplitOperator(), dt=0.005, n_steps=1000, observers=[])
    assert norm(state) == pytest.approx(1.0, abs=1e-12)


def test_coherent_state_follows_classical_motion():
    """In a harmonic well <x> = x0 cos(t) and <p> = -x0 sin(t)."""
    state = WavefunctionGrid(gaussian_wavepacket(X, x0=3.0, k0=0.0, sigma=np.sqrt(0.5)), (X,))
    run(state, WELL, SplitOperator(), dt=0.001, n_steps=1000, observers=[])
    assert expectation_x(state)[0] == pytest.approx(3 * np.cos(1.0), abs=1e-5)
    assert expectation_p(state)[0] == pytest.approx(-3 * np.sin(1.0), abs=1e-5)


def test_imaginary_time_finds_ground_state():
    state = WavefunctionGrid(gaussian_wavepacket(X, x0=1.0, k0=0.0, sigma=2.0), (X,))
    run(state, WELL, ImaginaryTimeStepper(), dt=0.01, n_steps=2000, observers=[])
    assert energy_expectation(state, WELL) == pytest.approx(0.5, abs=1e-4)


# With m = omega = 1, a missing or misplaced constant goes unnoticed.
ODD_WELL = HarmonicWell(mass=2.0, omega=1.5)
Y = np.linspace(-10, 10, 128, endpoint=False)


def packet_2d(x0, y0, kx, ky, sigma):
    psi = np.outer(gaussian_wavepacket(X, x0, kx, sigma), gaussian_wavepacket(Y, y0, ky, sigma))
    return WavefunctionGrid(psi, (X, Y))


def test_barrier_is_high_inside_and_zero_outside():
    barrier = RectangularBarrier(mass=1.0, height=2.5, width=1.0)
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert barrier.potential((x,)) == pytest.approx([0.0, 0.0, 2.5, 0.0, 0.0])


def test_well_sums_over_axes():
    V = ODD_WELL.potential((X, Y))
    assert V.shape == (len(X), len(Y))
    assert V[10, 20] == pytest.approx(0.5 * 2.0 * 1.5**2 * (X[10] ** 2 + Y[20] ** 2))


def test_wavepacket_has_requested_centre_width_and_momentum():
    state = WavefunctionGrid(gaussian_wavepacket(X, x0=-5.0, k0=2.0, sigma=1.5), (X,))
    variance = np.sum((X + 5.0) ** 2 * np.abs(state.psi) ** 2) * state.cell_volume
    assert norm(state) == pytest.approx(1.0)
    assert expectation_x(state) == pytest.approx([-5.0])
    assert np.sqrt(variance) == pytest.approx(1.5)
    assert expectation_p(state) == pytest.approx([2.0])


def test_expectations_in_2d():
    state = packet_2d(x0=3.0, y0=-2.0, kx=2.0, ky=-1.0, sigma=1.0)
    assert expectation_x(state) == pytest.approx([3.0, -2.0])
    assert expectation_p(state) == pytest.approx([2.0, -1.0])


def test_energy_of_gaussian_in_2d():
    """<x^2> = x0^2 + sigma^2 and <k^2> = k0^2 + 1 / (4 sigma^2) along each axis."""
    state = packet_2d(x0=3.0, y0=-2.0, kx=2.0, ky=-1.0, sigma=1.0)
    kinetic = (2.0**2 + 1.0**2 + 2 * 0.25) / (2 * 2.0)
    potential = 0.5 * 2.0 * 1.5**2 * (3.0**2 + 2.0**2 + 2 * 1.0)
    assert energy_expectation(state, ODD_WELL) == pytest.approx(kinetic + potential)


def test_coherent_state_in_2d_with_non_unit_constants():
    """<x> = x0 cos(omega t) and <p> = -m omega x0 sin(omega t) along each axis."""
    sigma = np.sqrt(1 / (2 * 2.0 * 1.5))
    state = packet_2d(x0=3.0, y0=-2.0, kx=0.0, ky=0.0, sigma=sigma)
    run(state, ODD_WELL, SplitOperator(), dt=0.005, n_steps=200, observers=[])
    start = np.array([3.0, -2.0])
    assert expectation_x(state) == pytest.approx(start * np.cos(1.5), abs=1e-4)
    assert expectation_p(state) == pytest.approx(-2.0 * 1.5 * start * np.sin(1.5), abs=1e-4)


def test_ground_state_energy_with_non_unit_constants():
    state = WavefunctionGrid(gaussian_wavepacket(X, x0=1.0, k0=0.0, sigma=2.0), (X,))
    run(state, ODD_WELL, ImaginaryTimeStepper(), dt=0.01, n_steps=2000, observers=[])
    assert norm(state) == pytest.approx(1.0)
    assert energy_expectation(state, ODD_WELL) == pytest.approx(0.5 * 1.5, abs=1e-4)


def test_split_operator_is_second_order():
    """Halving dt should cut the error in <x> by about four."""

    def error(n_steps):
        state = WavefunctionGrid(gaussian_wavepacket(X, x0=3.0, k0=0.0, sigma=np.sqrt(0.5)), (X,))
        run(state, WELL, SplitOperator(), dt=1.0 / n_steps, n_steps=n_steps, observers=[])
        return abs(expectation_x(state)[0] - 3 * np.cos(1.0))

    assert error(20) / error(40) == pytest.approx(4.0, rel=0.05)


@pytest.mark.parametrize("Stepper", [SplitOperator, ImaginaryTimeStepper])
def test_reused_stepper_matches_a_fresh_one(Stepper):
    """Changing dt, system or grid between steps must not reuse old propagators."""
    reused = Stepper()
    wide = np.linspace(-30, 30, 512, endpoint=False)
    for x, system, dt in [
        (X, WELL, 0.01), (X, WELL, 0.02), (X, ODD_WELL, 0.02), (wide, ODD_WELL, 0.02), (X, WELL, 0.01),
    ]:
        a = WavefunctionGrid(gaussian_wavepacket(x, x0=1.0, k0=1.0, sigma=1.0), (x,))
        b = a.copy()
        reused.step(a, system, dt)
        Stepper().step(b, system, dt)
        assert np.array_equal(a.psi, b.psi)


def test_mass_defaults_to_one():
    assert HarmonicWell(omega=1.0) == WELL
    assert RectangularBarrier(height=2.5, width=1.0).mass == 1.0


def test_stepper_survives_a_failed_step():
    state = WavefunctionGrid(gaussian_wavepacket(X, x0=0.0, k0=0.0, sigma=1.0), (X,))
    stepper = SplitOperator()
    with pytest.raises(TypeError):
        stepper.step(state, RectangularBarrier(height=1.0, width=1.0, mass="heavy"), 0.01)
    stepper.step(state, WELL, 0.01)
    assert norm(state) == pytest.approx(1.0)
