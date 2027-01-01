from abc import abstractmethod
from typing import Any

import equinox as eqx
from jax import Array


class Stepper(eqx.Module):
    dt: eqx.AbstractVar[Array]

    @abstractmethod
    def step(self, model: Any, state: Any, t: Array, key: Array) -> Any: ...
