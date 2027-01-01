"""RadialGrid and CentralSystem against exact radial solutions."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.fft import dst
from scipy.linalg import eigh

from sim_engine import Simulation
from sim_engine.analysis import expectation_p, norm
from sim_engine.models import CentralSystem, Wavefunction
from sim_engine.solvers import SplitOperator
from sim_engine.spaces import RadialGrid


def radial_grid(length, n):
    return RadialGrid(np.linspace(0, length, n + 2)[1:-1])


def coulomb(r):
    return -1 / r


def lowest_levels(model):
    columns = np.eye(model.grid.shape[0], dtype=np.complex128)
    matrix = np.asarray(eqx.filter_vmap(model.hamiltonian)(columns)).real
    return eigh((matrix + matrix.T) / 2, eigvals_only=True, subset_by_index=[0, 2])


def test_sine_transform_matches_scipy_and_undoes_itself():
    grid = radial_grid(3.0, 50)
    rng = np.random.default_rng(0)
    u = rng.normal(size=50) + 1j * rng.normal(size=50)
    np.testing.assert_allclose(grid.to_k_space(u), dst(u, type=1, norm="ortho"), atol=1e-13)
    np.testing.assert_allclose(grid.to_real_space(grid.to_k_space(u)), u, atol=1e-13)


def test_empty_box():
    """E_j = (pi j / L)^2 / (2 m)."""
    free = CentralSystem(radial_grid(3.0, 50), l=0, V=jnp.zeros_like, mass=2.0)
    exact = (np.pi * np.arange(1, 4) / 3.0) ** 2 / (2 * 2.0)
    assert lowest_levels(free) == pytest.approx(exact, rel=1e-10)


@pytest.mark.parametrize("l, tolerance", [(0, 2e-3), (1, 1e-5)])
def test_hydrogen(l, tolerance):
    """E = -1 / (2 n^2). The 1 / r singularity makes l = 0 converge more slowly."""
    levels = lowest_levels(CentralSystem(radial_grid(60.0, 1000), l=l, V=coulomb))
    assert levels == pytest.approx(-0.5 / np.arange(l + 1, l + 4) ** 2, abs=tolerance)


def test_oscillator_with_non_unit_mass():
    """E = omega (2 k + l + 3/2)."""
    m, omega, l = 2.0, 1.5, 1
    well = CentralSystem(radial_grid(10.0, 300), l=l, V=lambda r: 0.5 * m * omega**2 * r**2, mass=m)
    exact = omega * (2 * np.arange(3) + l + 1.5)
    assert lowest_levels(well) == pytest.approx(exact, abs=1e-3)


def test_eigenstate_only_gains_a_phase():
    """The 2p state has u = r^2 exp(-r / 2) and E = -1/8, so u(t) = u(0) exp(i t / 8)."""
    atom = CentralSystem(radial_grid(40.0, 400), l=1, V=coulomb)
    r = atom.grid.points[0]
    u = (r**2 * jnp.exp(-r / 2)).astype(complex)
    start = u / jnp.sqrt(norm(atom, Wavefunction(u)))
    sim = Simulation(atom, SplitOperator(dt=0.002), Wavefunction(start))
    sim.run(2000, every=2000)
    overlap = np.vdot(start, sim.state.psi) * atom.grid.cell_volume
    assert complex(overlap) == pytest.approx(np.exp(4j / 8), abs=1e-3)


def test_axis_must_leave_out_the_origin():
    with pytest.raises(ValueError):
        RadialGrid(np.linspace(0, 5, 50))


def test_momentum_is_refused():
    atom = CentralSystem(radial_grid(5.0, 20), l=0, V=coulomb)
    with pytest.raises(TypeError):
        expectation_p(atom, Wavefunction(jnp.ones(20, complex)))
