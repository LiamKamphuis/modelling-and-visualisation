"""Fourteen pendulums, identical except for their energy, released together.

Uses phys_engine's runner, recorder and VelocityVerlet unchanged: the pendulum below is a new
system that fits the SeparableHamiltonian protocol.

    python pendulum_phase_space.py             # play in a window
    python pendulum_phase_space.py out.gif     # save instead (.mp4 also works if ffmpeg is installed)
"""

import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba_array
from scipy.special import ellipk

from phys_engine.core.state import PhaseSpaceState, TrajectoryBuffer
from phys_engine.integrators.symplectic import VelocityVerlet
from phys_engine.runner import TrajectoryRecorder, run


@dataclass(frozen=True)
class Pendulum:
    """q is the angle from hanging straight down, p the angular momentum. m = g = length = 1."""

    mass: np.ndarray

    def kinetic_energy(self, p):
        return float(np.sum(p**2 / (2 * self.mass)))

    def potential_energy(self, q):
        return float(np.sum(1 - np.cos(q)))

    def velocity(self, p):
        return p / self.mass

    def force(self, q):
        return -np.sin(q)


# ---------------------------------------------------------------- simulate
DT = 0.01
N_STEPS = 4000
STEPS_PER_FRAME = 10
TRAIL = 120  # steps
E_TOP = 2.0  # energy needed to balance upside down: the separatrix

energies = np.array([0.1, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 1.7, 1.85, 1.95, 2.1, 2.4, 2.8, 3.3])
state = PhaseSpaceState(q=np.zeros((len(energies), 1)), p=np.sqrt(2 * energies)[:, None])
buffer = TrajectoryBuffer.allocate(state, n_frames=N_STEPS + 1)
run(state, Pendulum(mass=np.array([[1.0]])), VelocityVerlet(), DT, N_STEPS, [TrajectoryRecorder(buffer, every=1)])

angle = buffer.frames("q")[:, :, 0]  # (time, pendulum), keeps growing for the ones that go over
p = buffer.frames("p")[:, :, 0]
q = (angle + np.pi) % (2 * np.pi) - np.pi  # wrapped to [-pi, pi) for drawing


def measured_period(i):
    """Time until pendulum i is back at the bottom, moving the way it started."""
    target = 2 * np.pi if energies[i] > E_TOP else 0.0
    x = angle[:, i] - target
    k = np.flatnonzero((x[1:-1] < 0) & (x[2:] >= 0))[0] + 1
    return buffer.times[k] - x[k] * DT / (x[k + 1] - x[k])


def exact_period(e):
    return np.where(e < E_TOP, 4 * ellipk(np.minimum(e / 2, 1)), 4 * ellipk(np.minimum(2 / e, 1)) / np.sqrt(2 * e))


periods = np.array([measured_period(i) for i in range(len(energies))])

# ---------------------------------------------------------------- draw what stays still
INK, DIM, BACK = "#E8E6F0", "#8F8CA3", "#12101C"
plt.rcParams.update({
    "figure.facecolor": BACK, "axes.facecolor": BACK, "savefig.facecolor": BACK,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": DIM, "ytick.color": DIM,
    "axes.edgecolor": DIM, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "font.size": 10,
})
# The dark end of plasma vanishes on this background, so start part-way up.
cmap = LinearSegmentedColormap.from_list("plasma_top", plt.get_cmap("plasma")(np.linspace(0.25, 1, 256)))
norm = Normalize(0, energies.max())
colors = cmap(norm(energies))

fig = plt.figure(figsize=(10, 5.4), layout="constrained")
grid = fig.add_gridspec(2, 2, width_ratios=[1.7, 1])
phase, real, period = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])

qq, pp = np.meshgrid(np.linspace(-np.pi, np.pi, 300), np.linspace(-3, 3, 300))
hh = pp**2 / 2 + 1 - np.cos(qq)
phase.contour(qq, pp, hh, levels=energies, colors=colors, linewidths=0.7, alpha=0.35)
phase.contour(qq, pp, hh, levels=[E_TOP], colors=INK, linewidths=1.2, linestyles="--")
phase.set(xlabel="Angle", ylabel="Angular momentum", xlim=(-np.pi, np.pi), ylim=(-3, 3))
phase.set_title("Phase space: swinging inside the dashed line, spinning outside")
phase.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ["−π", "−π/2", "0", "π/2", "π"])

real.set(xlim=(-1.25, 1.25), ylim=(-1.2, 1.2), aspect="equal")
real.set_axis_off()
real.set_title("The same pendulums")

e = np.concatenate([np.linspace(0.01, 1.9999, 400), [np.nan], np.linspace(2.0001, 3.5, 400)])
period.plot(e, exact_period(e), color=DIM, lw=1, zorder=1)
period.scatter(energies, periods, c=colors, s=28, zorder=2)
period.axvline(E_TOP, color=INK, lw=1.2, ls="--")
period.set(xlabel="Energy", ylabel="Period", ylim=(0, 17), xlim=(0, 3.5))
period.set_title("Dots: simulated. Line: exact")

# ---------------------------------------------------------------- draw what moves
trails = [phase.add_collection(LineCollection([], linewidths=2.2)) for _ in energies]
dots = phase.scatter(q[0], p[0], c=colors, s=45, edgecolors=BACK, linewidths=0.8, zorder=3)
rods = real.add_collection(LineCollection([], colors=colors, linewidths=1.2, alpha=0.7))
bobs = real.scatter(np.zeros(len(energies)), np.zeros(len(energies)), c=colors, s=60, edgecolors=BACK, zorder=3)
clock = phase.text(0.02, 0.02, "", transform=phase.transAxes, color=DIM)


fig.canvas.draw()
fig.set_layout_engine("none")  # nothing moves the axes now, so don't redo the layout every frame


def draw(frame):
    now = frame * STEPS_PER_FRAME
    start = max(0, now - TRAIL)
    for i, trail in enumerate(trails):
        points = np.column_stack([q[start : now + 1, i], p[start : now + 1, i]])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        same_side = np.abs(np.diff(points[:, 0])) < np.pi  # drop the jump from +pi to -pi
        rgba = np.repeat(to_rgba_array(colors[i]), len(segments), axis=0)
        rgba[:, 3] = np.linspace(0, 1, len(segments)) ** 1.5
        trail.set_segments(segments[same_side])
        trail.set_color(rgba[same_side])
    dots.set_offsets(np.column_stack([q[now], p[now]]))
    tips = np.column_stack([np.sin(q[now]), -np.cos(q[now])])
    rods.set_segments([[(0, 0), tip] for tip in tips])
    bobs.set_offsets(tips)
    clock.set_text(f"t = {buffer.times[now]:.1f}")
    return [*trails, dots, rods, bobs, clock]


if __name__ == "__main__":
    # Keep the reference: matplotlib stops an animation that has been garbage collected.
    animation = FuncAnimation(fig, draw, frames=N_STEPS // STEPS_PER_FRAME, interval=40, blit=len(sys.argv) == 1)
    if len(sys.argv) > 1:
        writer = "pillow" if sys.argv[1].endswith(".gif") else "ffmpeg"
        animation.save(sys.argv[1], writer=writer, fps=25, dpi=120)
    else:
        plt.show()
