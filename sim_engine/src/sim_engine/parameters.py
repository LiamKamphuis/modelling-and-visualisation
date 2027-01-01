from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jax import Array


def as_float(value: Any) -> Array:
    return jnp.asarray(value, dtype=float)


def parameter(**kwargs: Any) -> Any:
    return eqx.field(converter=as_float, **kwargs)
