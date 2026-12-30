from __future__ import annotations

from dataclasses import dataclass
from scipy import linalg, sparse

import numpy as np

from phys_engine.core.systems import NewtonianSystem


@dataclass(frozen=True)
class CoupledOscillators(NewtonianSystem):
    stiffness: np.ndarray | sparse.sparray

    def potential_energy(self, q: np.ndarray) -> float:
        return 0.5 * np.sum(q * (self.stiffness @ q))

    def force(self, q: np.ndarray) -> np.ndarray:
        return -(self.stiffness @ q)


def chain_stiffness(n: int, k: float, periodic: bool) -> sparse.csr_array:
    A = sparse.diags_array([-k, 2 * k, -k], offsets=[-1, 0, 1], shape=(n, n), dtype=np.float64).tolil()
    if periodic:
        A[0, -1] -= k
        A[-1, 0] -= k
    return A.tocsr()


def normal_modes(system: CoupledOscillators) -> tuple[np.ndarray, np.ndarray]:
    K = system.stiffness.toarray() if sparse.issparse(system.stiffness) else system.stiffness
    M = np.broadcast_to(system.mass[:, 0], (K.shape[0],))
    vals, vecs = linalg.eigh(K, np.diag(M))
    if vals[0] < -1e-10 * np.abs(vals).max():
        raise ValueError(f"system is unstable: lowest squared frequency is {vals[0]:.3g}")
    freqs = np.sqrt(np.clip(vals, 0, None))
    return freqs, vecs

