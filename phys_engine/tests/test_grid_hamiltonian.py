"""The grid-bound Hamiltonian against known energies."""

import numpy as np
import pytest
from scipy.sparse.linalg import eigsh

from phys_engine.core import GridHamiltonian, PeriodicGrid, SphereGrid, sphere_axes
from phys_engine.observables.quantum import energy_expectation
from phys_engine.systems.quantum import HarmonicWell, gaussian_wavepacket

WELL = HarmonicWell(mass=2.0, omega=1.5)
X = np.linspace(-6, 6, 64, endpoint=False)
Y = np.linspace(-5, 5, 48, endpoint=False)


def test_expectation_matches_energy_observable_in_2d():
    psi = np.outer(gaussian_wavepacket(X, 1.0, 2.0, 0.6), gaussian_wavepacket(Y, -0.5, 0.0, 0.5))
    state = PeriodicGrid(psi, (X, Y))
    H_psi = GridHamiltonian(WELL, state).apply(psi)
    assert H_psi.shape == psi.shape
    energy = np.vdot(psi, H_psi) * state.cell_volume
    assert energy == pytest.approx(energy_expectation(state, WELL))


def test_eigsh_finds_oscillator_levels():
    """E_n = omega (n + 1/2)."""
    grid = PeriodicGrid(np.zeros(len(X), dtype=np.complex128), (X,))
    H = GridHamiltonian(WELL, grid).as_linear_operator()
    energies = eigsh(H, k=4, which="SA", return_eigenvectors=False)
    assert np.sort(energies) == pytest.approx(1.5 * (np.arange(4) + 0.5), abs=1e-6)


def test_sphere_is_refused_by_the_linear_operator():
    grid = SphereGrid(np.zeros((3, 6), dtype=np.complex128), sphere_axes(2))
    with pytest.raises(TypeError):
        GridHamiltonian(WELL, grid).as_linear_operator()
