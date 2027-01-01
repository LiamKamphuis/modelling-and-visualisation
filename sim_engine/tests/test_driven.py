"""Damped and driven motion against the exact linear response."""

import jax.numpy as jnp
import numpy as np
import pytest

from sim_engine import Simulation
from sim_engine.models import HarmonicOscillator, PhaseSpaceState
from sim_engine.solvers import DampedDrivenVerlet, LangevinBAOAB, VelocityVerlet

MASS, K, GAMMA = 2.0, 3.0, 0.3
FORCE, OMEGA = 0.8, 1.1
MODEL = HarmonicOscillator(mass=np.array([[MASS]]), k=K)


def no_drive(q, t):
    return jnp.zeros_like(q)


def cosine_drive(q, t):
    return jnp.full_like(q, FORCE * jnp.cos(OMEGA * t))


def simulate(stepper, n_steps, q=1.0, p=0.0, t=0.0):
    sim = Simulation(MODEL, stepper, PhaseSpaceState(np.array([[q]]), np.array([[p]])), t=t)
    sim.run(n_steps, every=n_steps)
    return sim.state


def steady_state(t):
    response = FORCE / MASS / (K / MASS - OMEGA**2 + 1j * GAMMA * OMEGA) * np.exp(1j * OMEGA * t)
    return response.real, (1j * OMEGA * MASS * response).real


@pytest.mark.parametrize(
    "stepper",
    [
        DampedDrivenVerlet(dt=0.005, gamma=GAMMA, drive=no_drive),
        LangevinBAOAB(dt=0.005, temperature=0.0, gamma=GAMMA),
    ],
    ids=["DampedDrivenVerlet", "LangevinBAOAB at zero temperature"],
)
def test_free_decay_matches_exact_solution(stepper):
    t = 10.0
    state = simulate(stepper, n_steps=2000)
    omega = np.sqrt(K / MASS - GAMMA**2 / 4)
    exact = np.exp(-GAMMA * t / 2) * (np.cos(omega * t) + GAMMA / (2 * omega) * np.sin(omega * t))
    assert state.q[0, 0] == pytest.approx(exact, abs=1e-5)


def test_without_damping_or_drive_it_is_velocity_verlet():
    ours = simulate(DampedDrivenVerlet(dt=0.05, gamma=0.0, drive=no_drive), n_steps=200)
    verlet = simulate(VelocityVerlet(dt=0.05), n_steps=200)
    np.testing.assert_allclose(ours.q, verlet.q, atol=1e-12)
    np.testing.assert_allclose(ours.p, verlet.p, atol=1e-12)


def test_second_order_when_started_on_the_steady_state():
    t0, duration = 0.4, 10.0
    q0, p0 = steady_state(t0)
    errors = []
    for n in (500, 1000):
        stepper = DampedDrivenVerlet(dt=duration / n, gamma=GAMMA, drive=cosine_drive)
        state = simulate(stepper, n_steps=n, q=q0, p=p0, t=t0)
        q, p = steady_state(t0 + duration)
        errors.append(np.hypot(state.q[0, 0] - q, state.p[0, 0] - p))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(2, abs=0.05)


def test_forgets_its_start_and_reaches_the_resonance_amplitude():
    stepper = DampedDrivenVerlet(dt=0.01, gamma=GAMMA, drive=cosine_drive)
    start = PhaseSpaceState(np.array([[5.0]]), np.array([[0.0]]))
    frames = Simulation(MODEL, stepper, start, {"q": lambda model, state: state.q}).run(10_000)
    amplitude = FORCE / MASS / np.hypot(K / MASS - OMEGA**2, GAMMA * OMEGA)
    assert np.abs(frames["q"][-1500:]).max() == pytest.approx(amplitude, rel=1e-3)
