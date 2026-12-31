"""RadialGrid and CentralSystem against exact radial solutions."""

import numpy as np
import pytest
from scipy.linalg import eigh

from phys_engine.core import GridHamiltonian, RadialGrid, WavefunctionGrid
from phys_engine.integrators.quantum import SplitOperator
from phys_engine.observables.quantum import expectation_p, norm
from phys_engine.runner import run
from phys_engine.systems.quantum import CentralSystem


def radial_grid(length, n, u=np.zeros_like):
    r = np.linspace(0, length, n + 2)[1:-1]
    return RadialGrid(u(r).astype(np.complex128), (r,))


def coulomb(r):
    return -1 / r


def lowest_levels(system, grid):
    H = GridHamiltonian(system, grid)
    matrix = np.array([H.apply(column) for column in np.eye(grid.psi.size, dtype=np.complex128)]).real
    return eigh((matrix + matrix.T) / 2, eigvals_only=True, subset_by_index=[0, 2])


def test_empty_box():
    """E_j = (pi j / L)^2 / (2 m)."""
    free = CentralSystem(l=0, V=np.zeros_like, mass=2.0)
    exact = (np.pi * np.arange(1, 4) / 3.0) ** 2 / (2 * 2.0)
    assert lowest_levels(free, radial_grid(3.0, 50)) == pytest.approx(exact, rel=1e-10)


@pytest.mark.parametrize("l, tolerance", [(0, 2e-3), (1, 1e-5)])
def test_hydrogen(l, tolerance):
    """E = -1 / (2 n^2). The 1 / r singularity makes l = 0 converge more slowly."""
    levels = lowest_levels(CentralSystem(l=l, V=coulomb), radial_grid(60.0, 1000))
    assert levels == pytest.approx(-0.5 / np.arange(l + 1, l + 4) ** 2, abs=tolerance)


def test_oscillator_with_non_unit_mass():
    """E = omega (2 k + l + 3/2)."""
    m, omega, l = 2.0, 1.5, 1
    well = CentralSystem(l=l, V=lambda r: 0.5 * m * omega**2 * r**2, mass=m)
    exact = omega * (2 * np.arange(3) + l + 1.5)
    assert lowest_levels(well, radial_grid(10.0, 300)) == pytest.approx(exact, abs=1e-3)


def test_eigenstate_only_gains_a_phase():
    """The 2p state has u = r^2 exp(-r / 2) and E = -1/8, so u(t) = u(0) exp(i t / 8)."""
    state = radial_grid(40.0, 400, lambda r: r**2 * np.exp(-r / 2))
    state.psi /= np.sqrt(norm(state))
    start = state.copy()
    run(state, CentralSystem(l=1, V=coulomb), SplitOperator(), dt=0.002, n_steps=2000, observers=[])
    overlap = np.vdot(start.psi, state.psi) * state.cell_volume
    assert overlap == pytest.approx(np.exp(4j / 8), abs=1e-3)


def test_copy_keeps_the_sine_transform():
    assert type(radial_grid(5.0, 20).copy()) is RadialGrid


def test_axis_must_leave_out_the_origin():
    r = np.linspace(0, 5, 50)
    with pytest.raises(ValueError):
        RadialGrid(np.zeros(50, dtype=np.complex128), (r,))


def test_momentum_is_refused():
    with pytest.raises(TypeError):
        expectation_p(radial_grid(5.0, 20))


def test_reused_stepper_notices_a_change_of_grid_type():
    """The same axis means different wavenumbers on a periodic grid and a radial one."""
    system = CentralSystem(l=0, V=lambda r: 0.5 * r**2)
    radial = radial_grid(20.0, 200, lambda r: r * np.exp(-r))
    fresh = radial.copy()
    reused = SplitOperator()
    reused.step(WavefunctionGrid(radial.psi.copy(), radial.axes), system, 0.1)
    reused.step(radial, system, 0.1)
    SplitOperator().step(fresh, system, 0.1)
    assert np.array_equal(radial.psi, fresh.psi)
