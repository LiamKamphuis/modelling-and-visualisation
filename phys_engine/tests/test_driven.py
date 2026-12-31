"""Damped and driven motion against the exact linear response."""

import numpy as np
import pytest

from phys_engine.core.state import PhaseSpaceState, TrajectoryBuffer
from phys_engine.integrators.driven import DampedDrivenVerlet
from phys_engine.integrators.stochastic import LangevinBAOAB
from phys_engine.integrators.symplectic import VelocityVerlet
from phys_engine.runner import TrajectoryRecorder, run
from phys_engine.systems.classical import HarmonicOscillator

MASS, K, GAMMA = 2.0, 3.0, 0.3
FORCE, OMEGA = 0.8, 1.1
SYSTEM = HarmonicOscillator(mass=np.array([[MASS]]), k=K)


def no_drive(q, t):
    return np.zeros_like(q)


def cosine_drive(q, t):
    return np.full_like(q, FORCE * np.cos(OMEGA * t))


def start(q=1.0, p=0.0, t=0.0):
    return PhaseSpaceState(np.array([[q]]), np.array([[p]]), t)


def steady_state(t):
    response = FORCE / MASS / (K / MASS - OMEGA**2 + 1j * GAMMA * OMEGA) * np.exp(1j * OMEGA * t)
    return response.real, (1j * OMEGA * MASS * response).real


@pytest.mark.parametrize(
    "stepper",
    [DampedDrivenVerlet(GAMMA, no_drive), LangevinBAOAB(kT=0.0, gamma=GAMMA, rng=np.random.default_rng(0))],
    ids=["DampedDrivenVerlet", "LangevinBAOAB at kT=0"],
)
def test_free_decay_matches_exact_solution(stepper):
    t = 10.0
    state = start()
    run(state, SYSTEM, stepper, dt=t / 2000, n_steps=2000, observers=[])
    omega = np.sqrt(K / MASS - GAMMA**2 / 4)
    exact = np.exp(-GAMMA * t / 2) * (np.cos(omega * t) + GAMMA / (2 * omega) * np.sin(omega * t))
    assert state.q[0, 0] == pytest.approx(exact, abs=1e-5)


def test_without_damping_or_drive_it_is_velocity_verlet():
    ours, verlet = start(), start()
    run(ours, SYSTEM, DampedDrivenVerlet(0.0, no_drive), dt=0.05, n_steps=200, observers=[])
    run(verlet, SYSTEM, VelocityVerlet(), dt=0.05, n_steps=200, observers=[])
    np.testing.assert_allclose(ours.q, verlet.q, atol=1e-12)
    np.testing.assert_allclose(ours.p, verlet.p, atol=1e-12)


def test_second_order_when_started_on_the_steady_state():
    t0, duration = 0.4, 10.0
    errors = []
    for n in (500, 1000):
        state = start(*steady_state(t0), t0)
        run(state, SYSTEM, DampedDrivenVerlet(GAMMA, cosine_drive), dt=duration / n, n_steps=n, observers=[])
        q, p = steady_state(t0 + duration)
        errors.append(np.hypot(state.q[0, 0] - q, state.p[0, 0] - p))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(2, abs=0.05)


def test_forgets_its_start_and_reaches_the_resonance_amplitude():
    state = start(q=5.0)
    buffer = TrajectoryBuffer.allocate(state, n_frames=10_001)
    stepper = DampedDrivenVerlet(GAMMA, cosine_drive)
    run(state, SYSTEM, stepper, dt=0.01, n_steps=10_000, observers=[TrajectoryRecorder(buffer, every=1)])
    amplitude = FORCE / MASS / np.hypot(K / MASS - OMEGA**2, GAMMA * OMEGA)
    last_periods = buffer.frames("q")[-1500:]
    assert np.abs(last_periods).max() == pytest.approx(amplitude, rel=1e-3)
