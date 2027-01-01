"""Quick little example of a harmonic oscillator."""

import matplotlib.pyplot as plt
import numpy as np

from sim_engine import Simulation
from sim_engine.analysis import fractional_drift, total_energy
from sim_engine.models import HarmonicOscillator, PhaseSpaceState
from sim_engine.solvers import VelocityVerlet
from sim_engine.vis import plot_energy_drift, plot_phase_portrait

# Reduced units: mass = k = 1, so the period is 2 pi.
sim = Simulation(
    model=HarmonicOscillator(k=1.0),
    stepper=VelocityVerlet(dt=0.05),
    state=PhaseSpaceState(q=np.array([[1.0]]), p=np.array([[0.0]])),
    track={"trajectory": lambda model, state: state, "energy": total_energy},
)
frames = sim.run(10_000, every=10)

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
plot_phase_portrait(left, frames["trajectory"], particle=0, dim=0)
plot_energy_drift(right, frames["t"], fractional_drift(frames["energy"]))
plt.show()
