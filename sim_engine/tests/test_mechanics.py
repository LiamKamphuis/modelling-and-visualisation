"""Energy behaviour of the symplectic steppers, and consistency of the force laws."""

import numpy as np
import pytest
from numba import njit

from sim_engine import Simulation
from sim_engine.analysis import fractional_drift, total_energy
from sim_engine.models import HarmonicOscillator, LennardJones, NBodyGravity, PhaseSpaceState
from sim_engine.solvers import PositionVerlet, SymplecticEuler, VelocityVerlet
from sim_engine.spaces import PeriodicBox

M = np.array([[2.0]])  # not 1, so that confusing F with F/m fails
MASSES = np.array([[1.0], [2.0], [0.5]])
MODELS = [
    HarmonicOscillator(mass=MASSES, k=1.7),
    NBodyGravity(mass=MASSES, G=1.0, softening=0.1),
    LennardJones(mass=MASSES, epsilon=1.0, sigma=1.0, box=PeriodicBox(6.0)),
]
# The second particle's nearest image is across the periodic boundary for LennardJones.
Q = np.array([[0.2, 0.3, 0.1], [5.1, 0.2, 0.4], [0.5, 1.6, 0.3]])


@pytest.mark.parametrize("Stepper", [SymplecticEuler, VelocityVerlet, PositionVerlet])
def test_energy_error_is_bounded(Stepper):
    """Over 20,000 steps the error oscillates; it does not grow."""
    state = PhaseSpaceState(np.array([[1.0]]), np.array([[0.0]]))
    sim = Simulation(HarmonicOscillator(mass=M, k=1.0), Stepper(dt=0.05), state, {"energy": total_energy})
    error = np.abs(fractional_drift(sim.run(20_000)["energy"]))
    assert error.max() < 0.05
    assert error[-2000:].max() == pytest.approx(error[:2000].max(), rel=0.01)


@pytest.mark.parametrize("Stepper, order", [(SymplecticEuler, 1), (VelocityVerlet, 2), (PositionVerlet, 2)])
def test_convergence_order(Stepper, order):
    """Halving dt divides the error against q = cos(omega t) by 2^order."""
    omega = np.sqrt(1.0 / M[0, 0])
    errors = []
    for n in (200, 400):
        state = PhaseSpaceState(np.array([[1.0]]), np.array([[0.0]]))
        sim = Simulation(HarmonicOscillator(mass=M, k=1.0), Stepper(dt=1.0 / n), state)
        sim.run(n, every=n)
        q_exact, p_exact = np.cos(omega), -M[0, 0] * omega * np.sin(omega)
        errors.append(np.hypot(sim.state.q[0, 0] - q_exact, sim.state.p[0, 0] - p_exact))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.05)


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
def test_force_is_minus_gradient_of_potential(model):
    h = 1e-5
    numeric = np.empty_like(Q)
    for index in np.ndindex(Q.shape):
        dq = np.zeros_like(Q)
        dq[index] = h
        numeric[index] = -(model.potential_energy(Q + dq) - model.potential_energy(Q - dq)) / (2 * h)
    np.testing.assert_allclose(model.force(Q), numeric, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("model", MODELS[1:], ids=lambda m: type(m).__name__)
def test_pair_forces_sum_to_zero(model):
    """Newton's third law, so total momentum is conserved."""
    force = np.asarray(model.force(Q))
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-12 * np.abs(force).max())


@njit
def _lj_force(q: np.ndarray, epsilon: float, sigma: float, box_length: float):
    n, dim = q.shape
    F = np.zeros_like(q)
    d = np.empty(dim)
    for i in range(n):
        for j in range(i+1, n):
            r2 = 0.0
            for a in range(dim):
                d[a] = q[i, a] - q[j, a]
                d[a] -= box_length * np.rint(d[a] / box_length)
                r2 += d[a]**2
            s6 = (sigma**2 / r2)**3
            f_over_r = 24 * epsilon * (2 * s6**2 - s6) / r2
            for a in range(dim):
                F[i, a] += f_over_r * d[a]
                F[j, a] -= f_over_r * d[a]
    return F


def test_lennard_jones_force_matches_handwritten_loops():
    grid = np.stack(np.meshgrid(*[np.arange(4) * 1.5] * 3), axis=-1).reshape(-1, 3)
    q = grid + np.random.default_rng(0).normal(0, 0.1, grid.shape)
    model = LennardJones(epsilon=0.7, sigma=1.2, box=PeriodicBox(6.0))
    np.testing.assert_allclose(model.force(q), _lj_force(q, 0.7, 1.2, 6.0), rtol=1e-9, atol=1e-9)


def test_mass_defaults_to_one_for_every_particle():
    p = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    model = HarmonicOscillator(k=1.0)
    assert np.array_equal(model.velocity(p), p)
    assert model.kinetic_energy(p) == pytest.approx(0.5 * np.sum(p**2))


@pytest.mark.parametrize("mass", [2.0, np.ones(3), np.ones((1, 3))])
def test_mass_must_be_a_column(mass):
    """Shape (3,) would otherwise act per dimension instead of per particle."""
    with pytest.raises(ValueError):
        HarmonicOscillator(mass=mass, k=1.0)
