"""SphereGrid and the rigid rotor against exact results."""

import numpy as np
import pytest
from scipy.special import sph_harm_y

from sim_engine import Simulation
from sim_engine.analysis import expectation_p, norm, total_energy
from sim_engine.models import QuantumRotor, Wavefunction
from sim_engine.solvers import ImaginaryTimeStepper, SplitOperator
from sim_engine.spaces import SphereGrid

L_MAX = 16
INERTIA = 2.0
SPHERE = SphereGrid(L_MAX)
FREE = QuantumRotor(SPHERE, strength=0.0, inertia=INERTIA)
TILTED = QuantumRotor(SPHERE, strength=3.0, inertia=INERTIA)


def sphere(f):
    theta, phi = np.meshgrid(*SPHERE.axes, indexing="ij")
    return Wavefunction(f(theta, phi).astype(np.complex128))


def packet(theta, phi):
    """A bump centred on the x axis."""
    return np.exp(8 * (np.sin(theta) * np.cos(phi) - 1))


@pytest.mark.parametrize("l, m", [(0, 0), (3, 2), (4, -3), (L_MAX, L_MAX)])
def test_harmonic_has_one_coefficient(l, m):
    state = sphere(lambda theta, phi: sph_harm_y(l, m, theta, phi))
    expected = np.zeros((L_MAX + 1, 2 * L_MAX + 1))
    expected[l, m] = 1
    assert norm(FREE, state) == pytest.approx(1.0)
    assert np.abs(SPHERE.to_k_space(state.psi) - expected).max() < 1e-12


@pytest.mark.parametrize("m", [-2, 0, 1])
def test_free_levels_do_not_depend_on_m(m):
    state = sphere(lambda theta, phi: sph_harm_y(2, m, theta, phi))
    assert total_energy(FREE, state) == pytest.approx(2 * 3 / (2 * INERTIA))


def test_free_rotor_revives():
    """l(l+1) is even, so every phase l(l+1) t / (2 I) is a multiple of 2 pi at t = 2 pi I."""
    psi = sphere(packet).psi
    start = SPHERE.to_real_space(SPHERE.to_k_space(psi))  # drop anything above l_max
    sim = Simulation(FREE, SplitOperator(dt=np.pi * INERTIA / 5), Wavefunction(start))
    sim.run(5)
    assert np.abs(sim.state.psi - start).max() > 0.1
    sim.run(5)
    assert np.abs(sim.state.psi - start).max() < 1e-10


def test_ground_state_in_a_field():
    """cos(theta) links l to l + 1 by (l + 1) / sqrt((2l + 1)(2l + 3)) at m = 0."""
    strength, l = 3.0, np.arange(L_MAX + 1)
    link = -strength * (l[1:] / np.sqrt((2 * l[1:] - 1) * (2 * l[1:] + 1)))
    H = np.diag(l * (l + 1) / (2 * INERTIA)) + np.diag(link, 1) + np.diag(link, -1)
    sim = Simulation(TILTED, ImaginaryTimeStepper(dt=0.01), sphere(lambda theta, phi: np.ones_like(theta)))
    sim.run(1500, every=1500)
    assert norm(TILTED, sim.state) == pytest.approx(1.0)
    assert total_energy(TILTED, sim.state) == pytest.approx(np.linalg.eigvalsh(H)[0], abs=1e-5)


def test_norm_is_conserved_in_a_field():
    sim = Simulation(TILTED, SplitOperator(dt=0.005), sphere(packet))
    start = float(norm(TILTED, sim.state))
    sim.run(400, every=400)
    assert norm(TILTED, sim.state) == pytest.approx(start, rel=1e-6)


def test_momentum_is_refused():
    with pytest.raises(TypeError):
        expectation_p(FREE, sphere(packet))
