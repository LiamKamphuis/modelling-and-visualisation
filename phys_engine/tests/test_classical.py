"""Energy behaviour of the symplectic steppers, and consistency of the force laws."""

import numpy as np
import pytest

from phys_engine.core.state import PhaseSpaceState
from phys_engine.integrators.symplectic import PositionVerlet, SymplecticEuler, VelocityVerlet
from phys_engine.observables.energy import fractional_drift, total_energy
from phys_engine.runner import EnergyMonitor, run
from phys_engine.systems.classical import HarmonicOscillator, LennardJones, NBodyGravity

M = np.array([[2.0]])  # not 1, so that confusing F with F/m fails
MASSES = np.array([[1.0], [2.0], [0.5]])
SYSTEMS = [
    HarmonicOscillator(mass=MASSES, k=1.7),
    NBodyGravity(mass=MASSES, G=1.0, softening=0.1),
    LennardJones(mass=MASSES, epsilon=1.0, sigma=1.0, box_length=6.0),
]
# The second particle's nearest image is across the periodic boundary for LennardJones.
Q = np.array([[0.2, 0.3, 0.1], [5.1, 0.2, 0.4], [0.5, 1.6, 0.3]])


@pytest.mark.parametrize("stepper", [SymplecticEuler(), VelocityVerlet(), PositionVerlet()])
def test_energy_error_is_bounded(stepper):
    """Over 20,000 steps the error oscillates; it does not grow."""
    state = PhaseSpaceState(np.array([[1.0]]), np.array([[0.0]]))
    monitor = EnergyMonitor(total_energy, every=1)
    run(state, HarmonicOscillator(mass=M, k=1.0), stepper, dt=0.05, n_steps=20_000, observers=[monitor])
    error = np.abs(fractional_drift(np.array(monitor.energies)))
    assert error.max() < 0.05
    assert error[-2000:].max() == pytest.approx(error[:2000].max(), rel=0.01)


@pytest.mark.parametrize("stepper, order", [(SymplecticEuler(), 1), (VelocityVerlet(), 2), (PositionVerlet(), 2)])
def test_convergence_order(stepper, order):
    """Halving dt divides the error against q = cos(omega t) by 2^order."""
    omega = np.sqrt(1.0 / M[0, 0])
    errors = []
    for n in (200, 400):
        state = PhaseSpaceState(np.array([[1.0]]), np.array([[0.0]]))
        run(state, HarmonicOscillator(mass=M, k=1.0), stepper, dt=1.0 / n, n_steps=n, observers=[])
        q_exact, p_exact = np.cos(omega), -M[0, 0] * omega * np.sin(omega)
        errors.append(np.hypot(state.q[0, 0] - q_exact, state.p[0, 0] - p_exact))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.05)


@pytest.mark.parametrize("system", SYSTEMS, ids=lambda s: type(s).__name__)
def test_force_is_minus_gradient_of_potential(system):
    h = 1e-5
    numeric = np.empty_like(Q)
    for index in np.ndindex(Q.shape):
        dq = np.zeros_like(Q)
        dq[index] = h
        numeric[index] = -(system.potential_energy(Q + dq) - system.potential_energy(Q - dq)) / (2 * h)
    np.testing.assert_allclose(system.force(Q), numeric, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("system", SYSTEMS[1:], ids=lambda s: type(s).__name__)
def test_pair_forces_sum_to_zero(system):
    """Newton's third law, so total momentum is conserved."""
    force = system.force(Q)
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-12 * np.abs(force).max())


def test_mass_defaults_to_one_for_every_particle():
    p = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    a, b = HarmonicOscillator(k=1.0), HarmonicOscillator(k=1.0)
    assert np.array_equal(a.velocity(p), p)
    assert a.kinetic_energy(p) == pytest.approx(0.5 * np.sum(p**2))
    assert a.mass is not b.mass


@pytest.mark.parametrize("mass", [2.0, np.ones(3), np.ones((1, 3))])
def test_mass_must_be_a_column(mass):
    """Shape (3,) would otherwise act per dimension instead of per particle."""
    with pytest.raises(ValueError):
        HarmonicOscillator(mass=mass, k=1.0)
