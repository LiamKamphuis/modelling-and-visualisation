"""Quick little example of a harmonic oscillator."""

import matplotlib.pyplot as plt
import numpy as np

from phys_engine.core.state import PhaseSpaceState, TrajectoryBuffer
from phys_engine.integrators.symplectic import VelocityVerlet
from phys_engine.observables.energy import fractional_drift, total_energy
from phys_engine.runner import EnergyMonitor, TrajectoryRecorder, run
from phys_engine.systems.classical import HarmonicOscillator
from phys_engine.vis.phase_space import plot_energy_drift, plot_phase_portrait

# Reduced units: mass = k = 1, so the period is 2 pi.
DT = 0.05
N_STEPS = 10_000
EVERY = 10

system = HarmonicOscillator(mass=np.array([[1.0]]), k=1.0)
state = PhaseSpaceState(q=np.array([[1.0]]), p=np.array([[0.0]]))
trajectory = TrajectoryBuffer.allocate(state, n_frames=N_STEPS // EVERY + 1)
monitor = EnergyMonitor(total_energy, every=EVERY)

run(state, system, VelocityVerlet(), DT, N_STEPS, [TrajectoryRecorder(trajectory, EVERY), monitor])

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
plot_phase_portrait(left, trajectory, particle=0, dim=0)
plot_energy_drift(right, np.array(monitor.times), fractional_drift(np.array(monitor.energies)))
plt.show()
