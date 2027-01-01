"""Simulation clock, step loop and recording."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from operator import attrgetter
from typing import Any, NamedTuple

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


class Setup(NamedTuple):
    model: Any
    stepper: Stepper
    state: Any


def sweep(sim: Simulation, path: str, values: np.ndarray, n_steps: int, every: int = 1) -> dict[str, Any]:
    """
    Sweep a single model or solver parameter in a simulation.

    Parameters
    ----------
    sim: Simulation
        The simulation to sweep.
    path: str
        The path to the parameter to sweep, starting from a
        Simulation object field (i.e. model).
    values: np.ndarray
        The values of the parameter to sweep over.
    n_steps: int
        The number of steps to run the simulation for.
    every: int
        The number of steps between each frame.

    Returns
    -----------
    dict[str, Any]
        A dictionary of trajectories for each parameter value.

    Notes
    -----
    To ensure the input sim object is unchanged, we make "copies" of the Simulation object
    "setup" fields (model, stepper, state), find how to get to the attribute of the field
    specified by the path, and then run the simulation with the given parameter value and seed key.
    Seed keys are generated for each parameter value, thus any parameter requiring "randomness"
    is truly generated with a random process.
    ``vmap`` allows for this sweep to be parallelized, but needs a function to vectorize, so we
    define the function ``run_one`` that does a single step of a normal for loop iterating over
    the values in the input array.
    """
    if n_steps % every:
        raise ValueError(f"n_steps = {n_steps} is not a multiple of every = {every}")
    original = Setup(sim.model, sim.stepper, sim.state)

    def run_one(value: Array, key: Array) -> dict[str, Any]:
        """A single simulation run with a given parameter value and seed key."""
        model, stepper, state = eqx.tree_at(attrgetter(path), original, value)
        _, frames = advance(model, stepper, state, sim.t, sim.n_steps, key, sim.track, n_steps // every, every)
        return frames

    keys = jax.random.split(sim.key, len(values))
    frames = eqx.filter_vmap(run_one)(jnp.asarray(values, dtype=float), keys)
    return jax.tree.map(np.asarray, frames)
