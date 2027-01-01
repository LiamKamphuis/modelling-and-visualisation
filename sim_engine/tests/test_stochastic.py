"""Samplers must reproduce <q^2> = T / k and <p^2> = m T. Seeds are fixed."""

import jax.numpy as jnp
import numpy as np
import pytest

from sim_engine import Simulation
from sim_engine.models import HarmonicOscillator, PhaseSpaceState
from sim_engine.solvers import Chain, HybridMonteCarlo, LangevinBAOAB, VelocityVerlet

T, K, MASS = 0.7, 2.0, 1.5
MODEL = HarmonicOscillator(mass=np.array([[MASS]]), k=K)


def test_langevin_equipartition():
    """20,000 independent oscillators: the statistical error on a variance is 1%."""
    n = 20_000
    state = PhaseSpaceState(np.zeros((n, 1)), np.zeros((n, 1)))
    sim = Simulation(MODEL, LangevinBAOAB(dt=0.05, temperature=T, gamma=1.0), state, seed=1)
    sim.run(1000, every=1000)
    assert np.mean(sim.state.q**2) == pytest.approx(T / K, rel=0.04)
    assert np.mean(sim.state.p**2) == pytest.approx(MASS * T, rel=0.04)


def test_hmc_samples_boltzmann_distribution():
    """Coarse dt, so omitting the accept/reject step would bias <q^2> by about 20%."""
    sampler = HybridMonteCarlo(VelocityVerlet(dt=0.7), temperature=T, n_inner=2)
    track = {"q_squared": lambda model, state: jnp.mean(state.q**2), "accepted": lambda model, state: state.accepted}
    frames = Simulation(MODEL, sampler, Chain(np.zeros((10, 1))), track, seed=2).run(20_000)
    assert 0 < frames["accepted"][1:].sum() < 20_000
    assert np.mean(frames["q_squared"][500:]) == pytest.approx(T / K, rel=0.04)
