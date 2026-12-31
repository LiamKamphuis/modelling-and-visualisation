"""Coupled oscillators against exact forces, energies and normal modes."""

import numpy as np
import pytest

from phys_engine.core.state import PhaseSpaceState
from phys_engine.integrators.symplectic import VelocityVerlet
from phys_engine.runner import run
from phys_engine.systems.classical import HarmonicOscillator
from phys_engine.systems.coupled import CoupledOscillators, chain_stiffness, normal_modes

K = 3.0
MASS = np.array([[2.0]])
MASSES = np.array([[1.0], [2.0], [0.5], [4.0]])
Q = np.array([[0.3, -0.1], [0.7, 0.2], [-0.4, 0.5], [0.1, 0.9]])


def test_diagonal_stiffness_is_uncoupled():
    coupled = CoupledOscillators(mass=MASSES, stiffness=K * np.eye(4))
    single = HarmonicOscillator(mass=MASSES, k=K)
    np.testing.assert_allclose(coupled.force(Q), single.force(Q))
    np.testing.assert_allclose(coupled.velocity(Q), single.velocity(Q))
    assert coupled.potential_energy(Q) == pytest.approx(single.potential_energy(Q))
    assert coupled.kinetic_energy(Q) == pytest.approx(single.kinetic_energy(Q))


def test_chain_potential_is_the_energy_stored_in_its_springs():
    walls = np.vstack([np.zeros((1, 2)), Q, np.zeros((1, 2))])
    ring = np.vstack([Q, Q[:1]])
    for periodic, positions in ((False, walls), (True, ring)):
        system = CoupledOscillators(mass=MASSES, stiffness=chain_stiffness(4, K, periodic))
        springs = 0.5 * K * np.sum(np.diff(positions, axis=0) ** 2)
        assert system.potential_energy(Q) == pytest.approx(springs)


def test_ring_forces_sum_to_zero():
    system = CoupledOscillators(mass=MASSES, stiffness=chain_stiffness(4, K, periodic=True))
    np.testing.assert_allclose(system.force(Q).sum(axis=0), 0.0, atol=1e-12)


def test_two_oscillators_between_walls():
    system = CoupledOscillators(mass=MASS, stiffness=chain_stiffness(2, K, periodic=False))
    frequencies, _ = normal_modes(system)
    np.testing.assert_allclose(frequencies, np.sqrt([K / 2.0, 3 * K / 2.0]))


def test_ring_has_the_phonon_dispersion_relation():
    n = 12
    system = CoupledOscillators(mass=MASS, stiffness=chain_stiffness(n, K, periodic=True))
    frequencies, _ = normal_modes(system)
    wavenumbers = 2 * np.pi * np.arange(n) / n
    expected = np.sort(2 * np.sqrt(K / MASS[0, 0]) * np.abs(np.sin(wavenumbers / 2)))
    np.testing.assert_allclose(frequencies, expected, atol=1e-6)


def test_unstable_system_has_no_normal_modes():
    system = CoupledOscillators(mass=MASS, stiffness=np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        normal_modes(system)


@pytest.mark.parametrize("mode", range(4))
def test_a_normal_mode_keeps_its_shape_and_frequency(mode):
    system = CoupledOscillators(mass=MASSES, stiffness=chain_stiffness(4, K, periodic=False))
    frequencies, shapes = normal_modes(system)
    q0 = shapes[:, [mode]]
    state = PhaseSpaceState(q0.copy(), np.zeros_like(q0))
    run(state, system, VelocityVerlet(), dt=0.001, n_steps=3000, observers=[])
    np.testing.assert_allclose(state.q, q0 * np.cos(frequencies[mode] * 3.0), atol=1e-4)
