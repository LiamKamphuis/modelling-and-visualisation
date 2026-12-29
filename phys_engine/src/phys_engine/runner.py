"""Simulation clock, step loop and observers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from phys_engine.core.protocols import EnergyObservable, Integrator, Observer
from phys_engine.core.state import TrajectoryBuffer


@dataclass
class TrajectoryRecorder:
    """Copies the state into a buffer. A run needs n_steps // every + 1 frames."""

    buffer: TrajectoryBuffer
    every: int

    def __call__(self, step: int, state: Any, system: Any) -> None:
        self.buffer.append(state)


@dataclass
class EnergyMonitor:
    """Records the total energy, for drift diagnostics."""

    energy: EnergyObservable
    every: int
    times: list[float] = field(default_factory=list)
    energies: list[float] = field(default_factory=list)

    def __call__(self, step: int, state: Any, system: Any) -> None:
        self.times.append(state.t)
        self.energies.append(self.energy(state, system))


def run(
    state: Any,
    system: Any,
    integrator: Integrator,
    dt: float,
    n_steps: int,
    observers: Sequence[Observer],
) -> None:
    """Advance ``state`` in place by ``n_steps`` steps of ``dt``.

    Observers see the initial state as step 0, then every ``every`` steps. The time is
    computed as t0 + step * dt, so rounding error does not build up over long runs.
    """
    t0 = state.t
    for step in range(n_steps + 1):
        if step > 0:
            integrator.step(state, system, dt)
            state.t = t0 + step * dt
        for observer in observers:
            if step % observer.every == 0:
                observer(step, state, system)
