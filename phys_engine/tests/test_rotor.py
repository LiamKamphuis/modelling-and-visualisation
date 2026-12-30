"""SphereGrid and the rigid rotor against exact results."""

import numpy as np
import pytest
from scipy.special import sph_harm_y

from phys_engine.core import SphereGrid, sphere_axes
from phys_engine.integrators.quantum import ImaginaryTimeStepper, SplitOperator
from phys_engine.observables.quantum import energy_expectation, expectation_p, norm
from phys_engine.runner import run
from phys_engine.systems.quantum import QuantumRotor

L_MAX = 16
INERTIA = 2.0


def sphere(f):
    axes = sphere_axes(L_MAX)
    theta, phi = np.meshgrid(*axes, indexing="ij")
    return SphereGrid(f(theta, phi).astype(np.complex128), axes)


def packet(theta, phi):
    """A bump centred on the x axis."""
    return np.exp(8 * (np.sin(theta) * np.cos(phi) - 1))


@pytest.mark.parametrize("l, m", [(0, 0), (3, 2), (4, -3), (L_MAX, L_MAX)])
def test_harmonic_has_one_coefficient(l, m):
    state = sphere(lambda theta, phi: sph_harm_y(l, m, theta, phi))
    expected = np.zeros((L_MAX + 1, 2 * L_MAX + 1))
    expected[l, m] = 1
    assert norm(state) == pytest.approx(1.0)
    assert np.abs(state.to_k_space(state.psi) - expected).max() < 1e-12


@pytest.mark.parametrize("m", [-2, 0, 1])
def test_free_levels_do_not_depend_on_m(m):
    state = sphere(lambda theta, phi: sph_harm_y(2, m, theta, phi))
    rotor = QuantumRotor(inertia=INERTIA, strength=0.0)
    assert energy_expectation(state, rotor) == pytest.approx(2 * 3 / (2 * INERTIA))


def test_free_rotor_revives():
    """l(l+1) is even, so every phase l(l+1) t / (2 I) is a multiple of 2 pi at t = 2 pi I."""
    state = sphere(packet)
    state.psi[:] = state.to_real_space(state.to_k_space(state.psi))  # drop anything above l_max
    start = state.copy()
    rotor = QuantumRotor(inertia=INERTIA, strength=0.0)
    run(state, rotor, SplitOperator(), dt=np.pi * INERTIA / 5, n_steps=5, observers=[])
    assert np.abs(state.psi - start.psi).max() > 0.1
    run(state, rotor, SplitOperator(), dt=np.pi * INERTIA / 5, n_steps=5, observers=[])
    assert np.abs(state.psi - start.psi).max() < 1e-10


def test_ground_state_in_a_field():
    """cos(theta) links l to l + 1 by (l + 1) / sqrt((2l + 1)(2l + 3)) at m = 0."""
    strength, l = 3.0, np.arange(L_MAX + 1)
    link = -strength * (l[1:] / np.sqrt((2 * l[1:] - 1) * (2 * l[1:] + 1)))
    H = np.diag(l * (l + 1) / (2 * INERTIA)) + np.diag(link, 1) + np.diag(link, -1)
    rotor = QuantumRotor(inertia=INERTIA, strength=strength)
    state = sphere(lambda theta, phi: np.ones_like(theta))
    run(state, rotor, ImaginaryTimeStepper(), dt=0.01, n_steps=1500, observers=[])
    assert norm(state) == pytest.approx(1.0)
    assert energy_expectation(state, rotor) == pytest.approx(np.linalg.eigvalsh(H)[0], abs=1e-5)


def test_norm_is_conserved_in_a_field():
    state = sphere(packet)
    start = norm(state)
    run(state, QuantumRotor(inertia=INERTIA, strength=3.0), SplitOperator(), dt=0.005, n_steps=400, observers=[])
    assert norm(state) == pytest.approx(start, rel=1e-6)


def test_momentum_is_refused():
    with pytest.raises(TypeError):
        expectation_p(sphere(packet))
