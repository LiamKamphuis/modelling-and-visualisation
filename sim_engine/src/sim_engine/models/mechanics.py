"""Classical models. Masses have shape (N, 1) or (1, 1)."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.experimental.sparse import BCOO
from scipy import linalg, sparse

from sim_engine.models.base import HamiltonianSystem
from sim_engine.parameters import as_float, parameter
from sim_engine.spaces.box import PeriodicBox


class HarmonicOscillator(HamiltonianSystem):
    """Independent oscillators, with mass and a shared spring constant."""

    k: Array = parameter()

    def potential_energy(self, q: Array) -> Array:
        return 0.5 * self.k * jnp.sum(q**2)


class NBodyGravity(HamiltonianSystem):
    """V = -G sum_{i<j} m_i m_j / sqrt(r_ij^2 + softening^2)."""

    G: Array = parameter()
    softening: Array = parameter()

    def potential_energy(self, q: Array) -> Array:
        raise NotImplementedError("NBodyGravity.potential_energy")


class LennardJones(HamiltonianSystem):
    """V = sum_{i<j} 4 epsilon [(sigma/r)^12 - (sigma/r)^6] in a periodic cubic box.

    Use the minimum-image separation. There is no cutoff yet; adding one means deciding
    whether to shift the potential, because a bare truncation breaks energy conservation.
    """

    box: PeriodicBox
    epsilon: Array = parameter()
    sigma: Array = parameter()

    def potential_energy(self, q: Array) -> Array:
        i, j = np.triu_indices(len(q), k=1)
        r_squared = jnp.sum(self.box.displacement(q[i], q[j]) ** 2, axis=-1)
        s6 = (self.sigma**2 / r_squared) ** 3
        return 4 * self.epsilon * jnp.sum(s6**2 - s6)


def _as_matrix(stiffness: np.ndarray | sparse.sparray) -> Array | BCOO:
    return BCOO.from_scipy_sparse(stiffness) if sparse.issparse(stiffness) else as_float(stiffness)


class CoupledOscillators(HamiltonianSystem):
    """V = q^T K q / 2 with K = stiffness, symmetric (N, N). Each dimension moves independently."""

    stiffness: Array | BCOO = eqx.field(converter=_as_matrix)

    def potential_energy(self, q: Array) -> Array:
        return 0.5 * jnp.sum(q * (self.stiffness @ q))


def chain_stiffness(n: int, k: float, periodic: bool) -> sparse.csr_array:
    """Equal springs k between neighbours: a ring if periodic, else fixed to a wall at both ends."""
    A = sparse.diags_array([-k, 2 * k, -k], offsets=[-1, 0, 1], shape=(n, n), dtype=np.float64).tolil()
    if periodic:
        A[0, -1] -= k
        A[-1, 0] -= k
    return A.tocsr()


def normal_modes(model: CoupledOscillators) -> tuple[np.ndarray, np.ndarray]:
    """Angular frequencies in ascending order, shape (N,), and mode shapes as columns, shape (N, N).

    Shapes are normalised so that v^T M v = 1.
    """
    K = np.asarray(model.stiffness.todense() if isinstance(model.stiffness, BCOO) else model.stiffness)
    M = np.broadcast_to(model.mass[:, 0], (K.shape[0],))
    vals, vecs = linalg.eigh(K, np.diag(M))
    if vals[0] < -1e-10 * np.abs(vals).max():
        raise ValueError(f"system is unstable: lowest squared frequency is {vals[0]:.3g}")
    freqs = np.sqrt(np.clip(vals, 0, None))
    return freqs, vecs
