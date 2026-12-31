"""A wavepacket meets a barrier taller than its energy, and part of it gets through.

A classical particle with this energy would always bounce back. The transmitted share is
checked against the exact plane-wave formula, averaged over the momenta in the packet.

    python quantum_tunnelling.py             # play in a window
    python quantum_tunnelling.py out.gif     # save instead (.mp4 also works if ffmpeg is installed)
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from phys_engine.core.grids import PeriodicGrid
from phys_engine.core.state import TrajectoryBuffer
from phys_engine.integrators.quantum import SplitOperator
from phys_engine.runner import TrajectoryRecorder, run
from phys_engine.systems.quantum import RectangularBarrier, gaussian_wavepacket

# ---------------------------------------------------------------- simulate
DT = 0.005
N_STEPS = 4000
EVERY = 20  # steps per frame
X0, K0, SIGMA = -20.0, 2.0, 3.0

# Offset by half a cell so that a whole number of cells fits the barrier exactly.
dx = 0.05
x = -50 + dx * (np.arange(2000) + 0.5)
barrier = RectangularBarrier(mass=1.0, height=2.5, width=1.0)
state = PeriodicGrid(gaussian_wavepacket(x, X0, K0, SIGMA), (x,))
buffer = TrajectoryBuffer.allocate(state, n_frames=N_STEPS // EVERY + 1)
run(state, barrier, SplitOperator(), DT, N_STEPS, [TrajectoryRecorder(buffer, EVERY)])

density = np.abs(buffer.frames("psi")) ** 2  # (time, x)
beyond = density[:, x > barrier.width / 2].sum(axis=1) * dx


def exact_transmission(k):
    """Share of a plane wave with wavenumber k that passes the barrier."""
    energy = k**2 / (2 * barrier.mass)
    # Imaginary above the barrier, where sinh turns into sin: the formula covers both cases.
    kappa = np.sqrt(2 * barrier.mass * (barrier.height - energy) + 0j)
    sinh = np.sinh(kappa * barrier.width)
    return 1 / (1 + (barrier.height * sinh) ** 2 / (4 * energy * (barrier.height - energy))).real


# |psi|^2 in k space is a Gaussian of standard deviation 1 / (2 sigma) around K0.
k = np.linspace(K0 - 4 / SIGMA, K0 + 4 / SIGMA, 2000)
weight = np.exp(-2 * SIGMA**2 * (k - K0) ** 2)
exact = np.sum(weight * exact_transmission(k)) / np.sum(weight)

# ---------------------------------------------------------------- draw what stays still
INK, DIM, BACK, WAVE = "#E8E6F0", "#8F8CA3", "#12101C", "#3987E5"
plt.rcParams.update({
    "figure.facecolor": BACK, "axes.facecolor": BACK, "savefig.facecolor": BACK,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": DIM, "ytick.color": DIM,
    "axes.edgecolor": DIM, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "font.size": 10,
})

fig, (space, share) = plt.subplots(2, 1, figsize=(9, 6), height_ratios=[1.7, 1], layout="constrained")

energy = K0**2 / (2 * barrier.mass)
top = 1.1 * density.max()
space.axvspan(-barrier.width / 2, barrier.width / 2, color=DIM, alpha=0.45, lw=0)
space.text(1.2, 0.93 * top, f"Barrier: height {barrier.height:g}, packet energy about {energy:g}", va="top")
space.set(xlabel="Position x", ylabel="Probability density |ψ|²", xlim=(-40, 40), ylim=(0, top))
space.set_title("A wavepacket hits a barrier taller than its energy")

share.axhline(exact, color=INK, lw=1.2, ls="--")
share.text(0.2, exact + 0.015, f"Exact: {exact:.1%}", va="bottom")
share.set(xlabel="Time t", ylabel="Probability", xlim=(0, buffer.times[-1]), ylim=(0, 1.3 * max(exact, beyond.max())))
share.set_title("Chance of finding the particle beyond the barrier")

# ---------------------------------------------------------------- draw what moves
(wave,) = space.plot(x, density[0], color=WAVE, lw=2)
fill = space.fill_between(x, density[0], color=WAVE, alpha=0.25, lw=0)
(history,) = share.plot([], [], color=WAVE, lw=2)
(now,) = share.plot([], [], color=WAVE, marker="o", ms=8, mec=BACK, mew=2, clip_on=False)
clock = space.text(0.02, 0.93, "", transform=space.transAxes, color=DIM, va="top")

fig.canvas.draw()
fig.set_layout_engine("none")  # nothing moves the axes now, so don't redo the layout every frame


def draw(frame):
    wave.set_ydata(density[frame])
    fill.set_data(x, density[frame], 0)
    history.set_data(buffer.times[: frame + 1], beyond[: frame + 1])
    now.set_data([buffer.times[frame]], [beyond[frame]])
    clock.set_text(f"t = {buffer.times[frame]:.1f}")
    return [wave, fill, history, now, clock]


if __name__ == "__main__":
    print(f"Transmitted: {beyond[-1]:.4f} simulated, {exact:.4f} exact")
    # Keep the reference: matplotlib stops an animation that has been garbage collected.
    animation = FuncAnimation(fig, draw, frames=len(density), interval=40, blit=len(sys.argv) == 1)
    if len(sys.argv) > 1:
        writer = "pillow" if sys.argv[1].endswith(".gif") else "ffmpeg"
        animation.save(sys.argv[1], writer=writer, fps=25, dpi=120)
    else:
        plt.show()
