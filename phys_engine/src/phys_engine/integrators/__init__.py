"""Steppers: advance a state by dt.

Every stepper is used the same way: pass it to ``runner.run``, or call
``step(state, system, dt)`` directly.

state : PhaseSpaceState or WavefunctionGrid
    Updated in place, so copy it first to keep the old values. ``step`` does not
    change ``state.t``; ``run`` does.
system : SeparableHamiltonian or WavefunctionSystem
    The physics being simulated. Its type must match the state:

    - classical: PhaseSpaceState with a SeparableHamiltonian
    - quantum: WavefunctionGrid with a WavefunctionSystem
dt : float
    Time step, in the time units of the system.

Choosing a classical stepper:

- VelocityVerlet: constant energy. The usual default.
- PositionVerlet: the same accuracy, with one force call per step instead of two.
- SymplecticEuler: first order, mainly for comparison with VelocityVerlet.
- DampedDrivenVerlet: friction and a time-dependent force.
- LangevinBAOAB: constant temperature, as a trajectory in time.
- HybridMonteCarlo: constant temperature, as samples only; successive states are not a trajectory.

Quantum steppers:

- SplitOperator: evolution in real time.
- ImaginaryTimeStepper: relaxes psi to the ground state.
"""

from phys_engine.integrators.driven import DampedDrivenVerlet
from phys_engine.integrators.quantum import ImaginaryTimeStepper, SplitOperator
from phys_engine.integrators.stochastic import HybridMonteCarlo, LangevinBAOAB
from phys_engine.integrators.symplectic import PositionVerlet, SymplecticEuler, VelocityVerlet

__all__ = [
    "DampedDrivenVerlet",
    "HybridMonteCarlo",
    "ImaginaryTimeStepper",
    "LangevinBAOAB",
    "PositionVerlet",
    "SplitOperator",
    "SymplecticEuler",
    "VelocityVerlet",
]
