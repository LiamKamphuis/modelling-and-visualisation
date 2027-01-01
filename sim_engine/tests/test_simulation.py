"""Clock, recording, state checks and repeatability."""

import jax.numpy as jnp
import numpy as np
import pytest

from sim_engine import Simulation, sweep
from sim_engine.models import HarmonicOscillator, PhaseSpaceState
from sim_engine.solvers import LangevinBAOAB, VelocityVerlet
from sim_engine.spaces import PeriodicGrid

FREE = HarmonicOscillator(k=0.0)


def moving():
    return PhaseSpaceState(np.zeros((1, 1)), np.ones((1, 1)))


def position(model, state):
    return state.q[0, 0]


def thermal(seed=0, temperature=0.7):
    rest = PhaseSpaceState(np.zeros((400, 1)), np.zeros((400, 1)))
    stepper = LangevinBAOAB(dt=0.05, temperature=temperature, gamma=1.0)
    return Simulation(HarmonicOscillator(k=2.0), stepper, rest, {"q_squared": mean_square}, seed=seed)


def mean_square(model, state):
    return jnp.mean(state.q**2)


def test_run_records_initial_state_and_every_nth_step():
    sim = Simulation(FREE, VelocityVerlet(dt=0.1), moving(), {"q": position, "state": lambda model, state: state})
    frames = sim.run(10, every=2)
    np.testing.assert_allclose(frames["t"], [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    np.testing.assert_allclose(frames["q"], frames["t"])
    assert frames["state"].q.shape == (6, 1, 1)


def test_second_run_continues_from_the_first():
    once, twice = thermal(), thermal()
    once.run(200, every=10)
    twice.run(100, every=10)
    frames = twice.run(100, every=10)
    assert frames["t"][0] == pytest.approx(5.0)
    assert float(twice.t) == pytest.approx(10.0)
    np.testing.assert_allclose(twice.state.q, once.state.q, atol=1e-12)


def test_seed_decides_the_noise():
    a, b, c = thermal(seed=1), thermal(seed=1), thermal(seed=2)
    for sim in (a, b, c):
        sim.run(50, every=50)
    assert np.array_equal(a.state.q, b.state.q)
    assert not np.allclose(a.state.q, c.state.q)


def test_steps_must_fill_whole_frames():
    with pytest.raises(ValueError):
        Simulation(FREE, VelocityVerlet(dt=0.1), moving()).run(10, every=3)


@pytest.mark.parametrize(
    "q, p",
    [
        (np.zeros((2, 1), int), np.zeros((2, 1), int)),
        (np.zeros((2, 1)), np.zeros((1, 1))),
        (np.zeros(3), np.zeros(3)),
    ],
    ids=["integers", "different shapes", "not (N, d)"],
)
def test_bad_states_are_refused(q, p):
    with pytest.raises((TypeError, ValueError)):
        Simulation(FREE, VelocityVerlet(dt=0.1), PhaseSpaceState(q, p))


def test_grid_axes_must_be_uniform():
    with pytest.raises(ValueError):
        PeriodicGrid(np.array([0.0, 1.0, 3.0]))


def test_grid_cell_volume_2d():
    x, y = np.linspace(0, 1, 10, endpoint=False), np.linspace(0, 1, 5, endpoint=False)
    assert PeriodicGrid(x, y).cell_volume == pytest.approx(0.1 * 0.2)


def test_sweep_over_temperature_follows_equipartition():
    """<q^2> = T / k at every temperature."""
    temperatures = np.array([0.5, 1.0, 2.0])
    frames = sweep(thermal(), "stepper.temperature", temperatures, n_steps=4000, every=20)
    assert frames["q_squared"].shape == (3, 201)
    np.testing.assert_allclose(frames["q_squared"][:, 50:].mean(axis=1), temperatures / 2.0, rtol=0.04)


def test_sweep_gives_each_value_its_own_noise():
    frames = sweep(thermal(), "stepper.temperature", np.array([1.0, 1.0]), n_steps=100, every=10)
    assert not np.allclose(frames["q_squared"][0, 1:], frames["q_squared"][1, 1:])


def test_sweep_reaches_model_parameters_and_leaves_the_simulation_alone():
    sim = Simulation(HarmonicOscillator(k=1.0), VelocityVerlet(dt=0.01), moving(), {"q": position})
    frames = sweep(sim, "model.k", np.array([1.0, 4.0]), n_steps=100, every=100)
    np.testing.assert_allclose(frames["q"][:, -1], [np.sin(1.0), np.sin(2.0) / 2], atol=1e-4)
    assert float(sim.model.k) == 1.0
    assert float(sim.t) == 0.0
