"""Stepper for damped, driven motion."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from phys_engine.core.protocols import SeparableHamiltonian
from phys_engine.core.state import PhaseSpaceState


@dataclass(frozen=True)
class DampedDrivenVerlet:
    """Second order: dq/dt = p / m, dp/dt = F(q) - gamma p + drive(q, t).

    gamma >= 0 is a rate, in 1/time, and its decay is applied exactly. ``drive(q, t)`` returns a
    force with the shape of q. Equals VelocityVerlet when both are zero.

    The drive reads ``state.t``, which ``run`` updates; when calling ``step`` directly, advance it yourself.
    """

    gamma: float
    drive: Callable[[np.ndarray, float], np.ndarray]

    def step(self, state: PhaseSpaceState, system: SeparableHamiltonian, dt: float) -> None:
        state.p += 0.5 * dt * (system.force(state.q) + self.drive(state.q, state.t))
        state.q += 0.5 * dt * system.velocity(state.p)
        state.p *= np.exp(-self.gamma * dt)
        state.q += 0.5 * dt * system.velocity(state.p)
        state.p += 0.5 * dt * (system.force(state.q) + self.drive(state.q, state.t + dt))


