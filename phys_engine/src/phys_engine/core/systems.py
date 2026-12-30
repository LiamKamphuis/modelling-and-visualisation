from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NewtonianSystem:
    mass: np.ndarray

    def kinetic_energy(self, p: np.ndarray) -> float:
        return 0.5 * np.sum(p**2 / self.mass)

    def velocity(self, p: np.ndarray) -> np.ndarray:
        return p / self.mass
