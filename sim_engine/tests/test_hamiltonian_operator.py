"""The grid-bound Hamiltonian against known energies."""

import numpy as np
import pytest
from scipy.sparse.linalg import eigsh

from sim_engine.models import HarmonicWell, QuantumRotor, Wavefunction, gaussian_wavepacket
from sim_engine.spaces import PeriodicGrid, SphereGrid

X = np.linspace(-6, 6, 64, endpoint=False)
Y = np.linspace(-5, 5, 48, endpoint=False)


def test_expectation_matches_energy_in_2d():
    psi = np.outer(gaussian_wavepacket(X, 1.0, 2.0, 0.6), gaussian_wavepacket(Y, -0.5, 0.0, 0.5))
    well = HarmonicWell(PeriodicGrid(X, Y), mass=2.0, omega=1.5)
    H_psi = well.hamiltonian(psi)
    assert H_psi.shape == psi.shape
    assert np.vdot(psi, H_psi) * well.grid.cell_volume == pytest.approx(complex(well.energy(Wavefunction(psi))))


def test_eigsh_finds_oscillator_levels():
    """E_n = omega (n + 1/2)."""
    H = HarmonicWell(PeriodicGrid(X), mass=2.0, omega=1.5).as_linear_operator()
    energies = eigsh(H, k=4, which="SA", return_eigenvectors=False)
    assert np.sort(energies) == pytest.approx(1.5 * (np.arange(4) + 0.5), abs=1e-6)


def test_sphere_is_refused_by_the_linear_operator():
    with pytest.raises(TypeError):
        QuantumRotor(SphereGrid(2)).as_linear_operator()
