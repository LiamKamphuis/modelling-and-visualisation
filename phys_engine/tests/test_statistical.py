"""Samplers must reproduce <q^2> = kT / k and <p^2> = m kT. Seeds are fixed."""

import numpy as np
import pytest

from phys_engine.core.state import PhaseSpaceState
from phys_engine.integrators.stochastic import LangevinBAOAB, HybridMonteCarlo
from phys_engine.integrators.symplectic import VelocityVerlet
from phys_engine.runner import run
from phys_engine.systems.classical import HarmonicOscillator

KT, K, MASS = 0.7, 2.0, 1.5
SYSTEM = HarmonicOscillator(mass=np.array([[MASS]]), k=K)


def test_langevin_equipartition():
    """20,000 independent oscillators: the statistical error on a variance is 1%."""
    n = 20_000
    state = PhaseSpaceState(np.zeros((n, 1)), np.zeros((n, 1)))
    sampler = LangevinBAOAB(kT=KT, gamma=1.0, rng=np.random.default_rng(1))
    run(state, SYSTEM, sampler, dt=0.05, n_steps=1000, observers=[])
    assert np.mean(state.q**2) == pytest.approx(KT / K, rel=0.04)
    assert np.mean(state.p**2) == pytest.approx(MASS * KT, rel=0.04)


def test_hmc_samples_boltzmann_distribution():
    """Coarse dt, so omitting the accept/reject step would bias <q^2> by about 20%."""
    state = PhaseSpaceState(np.zeros((10, 1)), np.zeros((10, 1)))
    sampler = HybridMonteCarlo(kT=KT, n_inner=2, stepper=VelocityVerlet(), rng=np.random.default_rng(2))
    samples, accepted = [], 0
    for _ in range(20_000):
        accepted += sampler.propose(state, SYSTEM, 0.7)
        samples.append(np.mean(state.q**2))
    assert 0 < accepted < 20_000
    assert np.mean(samples[500:]) == pytest.approx(KT / K, rel=0.04)
