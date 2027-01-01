"""Simulation clock, step loop and recording."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from sim_engine.solvers.base import Stepper

Tracked = Mapping[str, Callable[[Any, Any], Any]]


@eqx.filter_jit
def advance(
    model: Any, stepper: Stepper, state: Any, t0: Array, first_step: Array, key: Array,
    track: Tracked, n_frames: int, every: int,
) -> tuple[Any, dict[str, Any]]:
    def time(i: Array) -> Array:
        return t0 + i * stepper.dt

    def measure(state: Any, i: Array) -> dict[str, Any]:
        return {"t": time(i), **{name: f(model, state) for name, f in track.items()}}

    def step(state: Any, i: Array) -> tuple[Any, None]:
        return stepper.step(model, state, time(i), jax.random.fold_in(key, first_step + i)), None

    def frame(state: Any, steps: Array) -> tuple[Any, dict[str, Any]]:
        state, _ = jax.lax.scan(step, state, steps)
        return state, measure(state, steps[-1] + 1)

    start = measure(state, jnp.asarray(0))
    state, frames = jax.lax.scan(frame, state, jnp.arange(n_frames * every).reshape(n_frames, every))
    return state, jax.tree.map(lambda a, b: jnp.concatenate([jnp.asarray(a)[None], b]), start, frames)


class Simulation:
    def __init__(
        self, model: Any, stepper: Stepper, state: Any, track: Tracked | None = None, *, t: float = 0.0, seed: int = 0
    ) -> None:
        self.model = model
        self.stepper = stepper
        self.state = jax.tree.map(jnp.asarray, state)
        self.track = dict(track or {})
        self.t = jnp.asarray(t, dtype=float)
        self.n_steps = jnp.asarray(0)
        self.key = jax.random.key(seed)
        self._check_state()

    def _check_state(self) -> None:
        new = eqx.filter_eval_shape(self.stepper.step, self.model, self.state, self.t, self.key)
        before = jax.tree.map(lambda a: (a.shape, str(a.dtype)), self.state)
        after = jax.tree.map(lambda a: (a.shape, str(a.dtype)), new)
        if before != after:
            raise ValueError(f"one step would turn the state {before} into {after}")

    def run(self, n_steps: int, every: int = 1) -> dict[str, Any]:
        if n_steps % every:
            raise ValueError(f"n_steps = {n_steps} is not a multiple of every = {every}")
        self.state, frames = advance(
            self.model, self.stepper, self.state, self.t, self.n_steps, self.key, self.track, n_steps // every, every
        )
        self.t = self.t + n_steps * self.stepper.dt
        self.n_steps = self.n_steps + n_steps
        return jax.tree.map(np.asarray, frames)


def sweep(sim: Simulation, path: str, values: np.ndarray, n_steps: int, every: int = 1) -> dict[str, Any]:
    raise NotImplementedError("sweep")
