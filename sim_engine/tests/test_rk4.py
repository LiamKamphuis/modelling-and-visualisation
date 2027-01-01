"""Order and dtype of the RK4 stepper."""

from typing import NamedTuple

import jax
import numpy as np
import pytest

from sim_engine import Simulation
from sim_engine.models import DynamicalSystem, HarmonicOscillator, PhaseSpaceState
from sim_engine.solvers import RK4, VelocityVerlet


class Scalar(NamedTuple):
    y: jax.Array


class DecayingForced(DynamicalSystem):
    def func(self, state, t):
        return Scalar(-2 * t * state.y)


class Rotating(DynamicalSystem):
    def func(self, state, t):
        return Scalar(-1j * state.y)


def test_rk4_is_fourth_order():
    errors = []
    for n in (20, 40):
        sim = Simulation(DecayingForced(), RK4(dt=1.0 / n), Scalar(np.array([1.0])))
        sim.run(n)
        errors.append(abs(sim.state.y[0] - np.exp(-1.0)))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(4, abs=0.2)


def test_rk4_keeps_complex_values():
    sim = Simulation(Rotating(), RK4(dt=0.01), Scalar(np.array([1.0 + 0.0j])))
    sim.run(100)
    assert sim.state.y[0] == pytest.approx(np.exp(-1j))


def test_real_start_for_a_complex_equation_is_refused():
    with pytest.raises(ValueError):
        Simulation(Rotating(), RK4(dt=0.01), Scalar(np.array([1.0])))


def test_hamiltonian_system_also_runs_under_rk4():
    states = []
    for stepper in (RK4(dt=0.001), VelocityVerlet(dt=0.001)):
        start = PhaseSpaceState(np.array([[1.0]]), np.array([[0.5]]))
        sim = Simulation(HarmonicOscillator(k=3.0, mass=np.array([[2.0]])), stepper, start)
        sim.run(1000, every=1000)
        states.append(sim.state)
    np.testing.assert_allclose(states[0].q, states[1].q, atol=1e-6)
    np.testing.assert_allclose(states[0].p, states[1].p, atol=1e-6)
