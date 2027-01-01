from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from sim_engine.parameters import parameter


class PeriodicBox(eqx.Module):
    length: Array = parameter()

    def displacement(self, a: Array, b: Array) -> Array:
        d = a - b
        return d - self.length * jnp.round(d / self.length)

    def wrap(self, q: Array) -> Array:
        return q % self.length
