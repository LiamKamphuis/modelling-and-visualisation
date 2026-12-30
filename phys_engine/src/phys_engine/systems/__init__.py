"""Physical models: constants plus force/potential evaluators, never coordinates."""

from phys_engine.systems.classical import HarmonicOscillator, LennardJones, NBodyGravity
from phys_engine.systems.coupled import CoupledOscillators, chain_stiffness, normal_modes
from phys_engine.systems.quantum import (
    CentralSystem,
    HarmonicWell,
    QuantumRotor,
    RectangularBarrier,
    gaussian_wavepacket,
)

__all__ = [
    "CentralSystem",
    "CoupledOscillators",
    "HarmonicOscillator",
    "HarmonicWell",
    "LennardJones",
    "NBodyGravity",
    "QuantumRotor",
    "RectangularBarrier",
    "chain_stiffness",
    "gaussian_wavepacket",
    "normal_modes",
]
