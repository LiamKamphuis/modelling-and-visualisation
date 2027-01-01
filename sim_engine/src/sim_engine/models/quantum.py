"""Quantum models, and initial wavepackets."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from sim_engine.models.base import QuantumSystem
from sim_engine.parameters import parameter


class HarmonicWell(QuantumSystem):
    """V = m omega^2 |x|^2 / 2 in 1D or 2D. Ground state energy: d omega / 2."""

    omega: Array = parameter()
    mass: Array = parameter(default=1.0, kw_only=True)

    def potential(self, *x: Array) -> Array:
        return 0.5 * self.mass * self.omega**2 * sum(xi**2 for xi in x)


class CentralSystem(QuantumSystem):
    """V(r) + l(l+1) / (2 m r^2): radial motion at angular momentum l, on a RadialGrid."""

    l: int = eqx.field(static=True)
    V: Callable[[Array], Array] = eqx.field(static=True)
    mass: Array = parameter(default=1.0, kw_only=True)

    def potential(self, r: Array) -> Array:
        return self.V(r) + 0.5 * self.l * (self.l + 1) / (self.mass * r**2)


class RectangularBarrier(QuantumSystem):
    """V = height for |x| < width / 2, else 0 (1D). For tunnelling experiments."""

    height: Array = parameter()
    width: Array = parameter()
    mass: Array = parameter(default=1.0, kw_only=True)

    def potential(self, x: Array) -> Array:
        return jnp.where(jnp.abs(x) < self.width / 2, self.height, 0.0)


class QuantumRotor(QuantumSystem):
    """V = -strength cos(theta) on a SphereGrid: a rigid rotor in a field along z.

    Free levels: l(l+1) / (2 inertia), each shared by the 2l + 1 values of m.
    """

    strength: Array = parameter(default=0.0)
    inertia: Array = parameter(default=1.0, kw_only=True)

    @property
    def mass(self) -> Array:
        """Moment of inertia, which plays the role of mass when the coordinate is an angle."""
        return self.inertia

    def potential(self, theta: Array, phi: Array) -> Array:
        return -self.strength * jnp.cos(theta)


def gaussian_wavepacket(x: Array, x0: float, k0: float, sigma: float) -> Array:
    """Normalised 1D packet, complex128, proportional to exp(-(x-x0)^2 / (4 sigma^2) + i k0 x).

    sigma is the standard deviation of |psi|^2, not of psi.
    """
    return (2 * jnp.pi * sigma**2) ** (-1 / 4) * jnp.exp(-((x - x0) ** 2) / (4 * sigma**2) + 1j * k0 * x)
