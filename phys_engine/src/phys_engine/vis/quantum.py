"""Wavepacket animations."""

from __future__ import annotations

import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure

from phys_engine.core.state import TrajectoryBuffer


def animate_density(
    fig: Figure, x: np.ndarray, potential: np.ndarray, trajectory: TrajectoryBuffer
) -> FuncAnimation:
    """|psi(x, t)|^2 over V(x). The caller must keep the returned object alive."""
    raise NotImplementedError("animate_density")
