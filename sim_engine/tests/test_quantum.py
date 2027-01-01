"""Unitarity and known results for the split-operator steppers."""

import numpy as np
import pytest

from sim_engine import Simulation
from sim_engine.analysis import expectation_p, expectation_x, norm, total_energy
from sim_engine.models import HarmonicWell, RectangularBarrier, Wavefunction, gaussian_wavepacket
from sim_engine.solvers import ImaginaryTimeStepper, SplitOperator
from sim_engine.spaces import PeriodicGrid

X = np.linspace(-20, 20, 512, endpoint=False)
Y = np.linspace(-10, 10, 128, endpoint=False)
LINE, PLANE = PeriodicGrid(X), PeriodicGrid(X, Y)
WELL = HarmonicWell(LINE, mass=1.0, omega=1.0)
# With m = omega = 1, a missing or misplaced constant goes unnoticed.
ODD_WELL = HarmonicWell(LINE, mass=2.0, omega=1.5)
ODD_WELL_2D = HarmonicWell(PLANE, mass=2.0, omega=1.5)


def packet(x0, k0, sigma):
    return Wavefunction(gaussian_wavepacket(X, x0, k0, sigma))


def packet_2d(x0, y0, kx, ky, sigma):
    return Wavefunction(np.outer(gaussian_wavepacket(X, x0, kx, sigma), gaussian_wavepacket(Y, y0, ky, sigma)))


def evolve(model, stepper, state, n_steps):
    sim = Simulation(model, stepper, state)
    sim.run(n_steps, every=n_steps)
    return sim.state


def test_norm_is_conserved():
    barrier = RectangularBarrier(LINE, mass=1.0, height=2.5, width=1.0)
    state = evolve(barrier, SplitOperator(dt=0.005), packet(x0=-5.0, k0=2.0, sigma=1.0), 1000)
    assert norm(barrier, state) == pytest.approx(1.0, abs=1e-12)


def test_coherent_state_follows_classical_motion():
    """In a harmonic well <x> = x0 cos(t) and <p> = -x0 sin(t)."""
    state = evolve(WELL, SplitOperator(dt=0.001), packet(x0=3.0, k0=0.0, sigma=np.sqrt(0.5)), 1000)
    assert expectation_x(WELL, state)[0] == pytest.approx(3 * np.cos(1.0), abs=1e-5)
    assert expectation_p(WELL, state)[0] == pytest.approx(-3 * np.sin(1.0), abs=1e-5)


def test_imaginary_time_finds_ground_state():
    state = evolve(WELL, ImaginaryTimeStepper(dt=0.01), packet(x0=1.0, k0=0.0, sigma=2.0), 2000)
    assert total_energy(WELL, state) == pytest.approx(0.5, abs=1e-4)


def test_barrier_is_high_inside_and_zero_outside():
    barrier = RectangularBarrier(LINE, mass=1.0, height=2.5, width=1.0)
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert barrier.potential(x) == pytest.approx([0.0, 0.0, 2.5, 0.0, 0.0])


def test_well_sums_over_axes():
    V = ODD_WELL_2D.potential(*PLANE.points)
    assert V.shape == (len(X), len(Y))
    assert V[10, 20] == pytest.approx(0.5 * 2.0 * 1.5**2 * (X[10] ** 2 + Y[20] ** 2))


def test_wavepacket_has_requested_centre_width_and_momentum():
    state = packet(x0=-5.0, k0=2.0, sigma=1.5)
    variance = np.sum((X + 5.0) ** 2 * np.abs(state.psi) ** 2) * LINE.cell_volume
    assert norm(WELL, state) == pytest.approx(1.0)
    assert expectation_x(WELL, state) == pytest.approx([-5.0])
    assert np.sqrt(variance) == pytest.approx(1.5)
    assert expectation_p(WELL, state) == pytest.approx([2.0])


def test_expectations_in_2d():
    state = packet_2d(x0=3.0, y0=-2.0, kx=2.0, ky=-1.0, sigma=1.0)
    assert expectation_x(ODD_WELL_2D, state) == pytest.approx([3.0, -2.0])
    assert expectation_p(ODD_WELL_2D, state) == pytest.approx([2.0, -1.0])


def test_energy_of_gaussian_in_2d():
    """<x^2> = x0^2 + sigma^2 and <k^2> = k0^2 + 1 / (4 sigma^2) along each axis."""
    state = packet_2d(x0=3.0, y0=-2.0, kx=2.0, ky=-1.0, sigma=1.0)
    kinetic = (2.0**2 + 1.0**2 + 2 * 0.25) / (2 * 2.0)
    potential = 0.5 * 2.0 * 1.5**2 * (3.0**2 + 2.0**2 + 2 * 1.0)
    assert total_energy(ODD_WELL_2D, state) == pytest.approx(kinetic + potential)


def test_coherent_state_in_2d_with_non_unit_constants():
    """<x> = x0 cos(omega t) and <p> = -m omega x0 sin(omega t) along each axis."""
    sigma = np.sqrt(1 / (2 * 2.0 * 1.5))
    state = packet_2d(x0=3.0, y0=-2.0, kx=0.0, ky=0.0, sigma=sigma)
    state = evolve(ODD_WELL_2D, SplitOperator(dt=0.005), state, 200)
    start = np.array([3.0, -2.0])
    assert expectation_x(ODD_WELL_2D, state) == pytest.approx(start * np.cos(1.5), abs=1e-4)
    assert expectation_p(ODD_WELL_2D, state) == pytest.approx(-2.0 * 1.5 * start * np.sin(1.5), abs=1e-4)


def test_ground_state_energy_with_non_unit_constants():
    state = evolve(ODD_WELL, ImaginaryTimeStepper(dt=0.01), packet(x0=1.0, k0=0.0, sigma=2.0), 2000)
    assert norm(ODD_WELL, state) == pytest.approx(1.0)
    assert total_energy(ODD_WELL, state) == pytest.approx(0.5 * 1.5, abs=1e-4)


def test_split_operator_is_second_order():
    """Halving dt should cut the error in <x> by about four."""

    def error(n):
        state = evolve(WELL, SplitOperator(dt=1.0 / n), packet(x0=3.0, k0=0.0, sigma=np.sqrt(0.5)), n)
        return abs(expectation_x(WELL, state)[0] - 3 * np.cos(1.0))

    assert error(20) / error(40) == pytest.approx(4.0, rel=0.05)


def test_mass_defaults_to_one():
    assert HarmonicWell(LINE, omega=1.0).mass == 1.0
    assert RectangularBarrier(LINE, height=2.5, width=1.0).mass == 1.0


def test_wavefunction_must_fit_the_grid():
    with pytest.raises((TypeError, ValueError)):
        Simulation(WELL, SplitOperator(dt=0.01), Wavefunction(np.zeros(100, complex)))


def test_wavefunction_must_be_complex():
    with pytest.raises(ValueError):
        Simulation(WELL, SplitOperator(dt=0.01), Wavefunction(np.ones(len(X))))
