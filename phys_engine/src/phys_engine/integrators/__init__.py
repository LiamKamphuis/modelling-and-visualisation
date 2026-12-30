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
- LangevinBAOAB: constant temperature.
- SymplecticEuler: first order, mainly for comparison with VelocityVerlet.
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
