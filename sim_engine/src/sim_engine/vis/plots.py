"""Plots of classical trajectories. Each draws on the Axes it is given."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from sim_engine.models.base import PhaseSpaceState


def plot_phase_portrait(ax: Axes, trajectory: PhaseSpaceState, particle: int, dim: int) -> None:
    """p against q for one coordinate."""
    q = trajectory.q[:, particle, dim]
    p = trajectory.p[:, particle, dim]
    ax.plot(q, p, linestyle="none", marker=".", markersize=3)
    ax.set_xlabel("Position q")
    ax.set_ylabel("Momentum p")


def plot_energy_drift(ax: Axes, times: np.ndarray, drift: np.ndarray) -> None:
    """Fractional energy error against time."""
    ax.axhline(0.0, color="grey", linewidth=0.8)
    ax.plot(times, drift, linewidth=0.8)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    ax.set_xlabel("Time t")
    ax.set_ylabel("Fractional energy error (E − E₀) / |E₀|")
