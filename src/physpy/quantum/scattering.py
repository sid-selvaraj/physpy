"""
physpy.quantum.scattering
=========================
1D stationary scattering: transmission and reflection probabilities.

:func:`transmission_coefficient` uses the transfer-matrix method. The
potential is treated as piecewise constant on ``num_slices`` slices of
``[x_min, x_max]``, with constant "leads" ``V(x_min)`` and ``V(x_max)``
outside. Within one slice of width ``d`` and wavenumber
``k = sqrt(2m(E - V))/ħ`` (complex when ``E < V``), the state vector
``(ψ, ψ')`` advances by::

    [ cos kd      sin(kd)/k ]
    [ -k sin kd   cos kd    ]

Continuity of ψ and ψ' is automatic, so the product of slice matrices maps
the left lead onto the right lead. For a potential that *is* piecewise
constant on the slices (e.g. a rectangular barrier whose edges fall on
slice boundaries) the result is exact to rounding error.
"""

from __future__ import annotations

import numpy as np

from physpy.constants import hbar, m_electron
from physpy.quantum.schrodinger_1d import Potential


class RectangularBarrier(Potential):
    """
    ``V = V0`` for ``|x - center| ≤ width/2``, else 0. (``V0 < 0`` is a well.)

    Exact transmission (``κ = sqrt(2m(V0-E))/ħ``)::

        E < V0:  T = [1 + V0² sinh²(κa) / (4E(V0-E))]⁻¹
        E > V0:  T = [1 + V0² sin²(ka)  / (4E(E-V0))]⁻¹
    """

    def __init__(self, V0: float, width: float, center: float = 0.0):
        self.V0, self.width, self.center = V0, width, center

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return np.where(np.abs(np.asarray(x) - self.center) <= self.width / 2, self.V0, 0.0)

    def name(self) -> str:
        return f"Rectangular barrier (V0={self.V0:.2e} J, a={self.width:.2e} m)"

    def transmission_analytic(self, E, mass: float = m_electron):
        """Exact textbook transmission ``T(E)``, including E < V0 (tunneling), E = V0 and E > V0."""
        E = np.asarray(E, dtype=float)
        V0, a = self.V0, self.width
        q = np.sqrt(2 * mass * (E - V0).astype(complex)) / hbar  # imaginary below barrier
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.abs(np.sin(q * a)) ** 2   # = sinh²(κa) when q = iκ
            T = 1.0 / (1.0 + V0**2 * s / (4 * E * np.abs(E - V0)))
        at_top = np.isclose(E, V0, rtol=1e-12, atol=0)
        T = np.where(at_top, 1.0 / (1.0 + mass * a**2 * V0 / (2 * hbar**2)), T)
        return T


class StepPotential(Potential):
    """``V = V0`` for ``x > position``, else 0. ``T = 4k₁k₂/(k₁+k₂)²`` above the step."""

    def __init__(self, V0: float, position: float = 0.0):
        self.V0, self.position = V0, position

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return np.where(np.asarray(x) > self.position, self.V0, 0.0)

    def name(self) -> str:
        return f"Step (V0={self.V0:.2e} J)"

    def transmission_analytic(self, E, mass: float = m_electron):
        """Exact step transmission ``4 k1 k2 / (k1 + k2)^2`` for E > V0, and 0 below the step."""
        E = np.asarray(E, dtype=float)
        k1 = np.sqrt(2 * mass * E) / hbar
        k2 = np.sqrt(2 * mass * np.clip(E - self.V0, 0, None)) / hbar
        return np.where(E > self.V0, 4 * k1 * k2 / (k1 + k2) ** 2, 0.0)


def transmission_coefficient(potential: Potential, energies, x_min: float, x_max: float,
                             num_slices: int = 2000, mass: float = m_electron,
                             return_reflection: bool = False):
    """
    Transmission probability ``T(E)`` through ``potential`` on ``[x_min, x_max]``.

    Parameters
    ----------
    potential : Potential
        Any 1D potential; must be constant outside ``[x_min, x_max]``.
    energies : float or array
        Incident energies (J); must exceed the left-lead potential.
    num_slices : int
        Number of constant-potential slices.
    return_reflection : bool
        Also return ``R(E)``. ``T + R = 1`` (probability current conservation).
    """
    E = np.atleast_1d(np.asarray(energies, dtype=float))
    edges = np.linspace(x_min, x_max, num_slices + 1)
    d = edges[1] - edges[0]
    V_mid = np.asarray(potential.evaluate(0.5 * (edges[1:] + edges[:-1])), dtype=float)
    V_L = float(potential.evaluate(np.array([x_min - d]))[0])
    V_R = float(potential.evaluate(np.array([x_max + d]))[0])
    if np.any(E <= V_L):
        raise ValueError("Incident energy must exceed the left-lead potential")

    def wavenumber(V):
        return np.sqrt(2 * mass * (E - V).astype(complex)) / hbar

    # Accumulate M = M_N ... M_1, vectorized over energies.
    m11 = np.ones_like(E, dtype=complex)
    m12 = np.zeros_like(E, dtype=complex)
    m21 = np.zeros_like(E, dtype=complex)
    m22 = np.ones_like(E, dtype=complex)
    for V in V_mid:
        k = wavenumber(V)
        c = np.cos(k * d)
        s_over_k = d * np.sinc(k * d / np.pi)   # sin(kd)/k, finite at k = 0
        ks = -k * np.sin(k * d)
        m11, m12, m21, m22 = (c * m11 + s_over_k * m21, c * m12 + s_over_k * m22,
                              ks * m11 + c * m21, ks * m12 + c * m22)

    kL, kR = wavenumber(V_L), wavenumber(V_R)
    # (ψ, ψ')_left = M⁻¹ (1, i kR) · t ;  det M = 1
    u0 = m22 - m12 * 1j * kR
    u1 = -m21 + m11 * 1j * kR
    t = 2.0 / (u0 + u1 / (1j * kL))
    r = t * u0 - 1.0
    propagating = np.real(kR) > 0
    T = np.where(propagating, np.real(kR) / np.real(kL) * np.abs(t) ** 2, 0.0)
    R = np.abs(r) ** 2
    if np.ndim(energies) == 0:
        T, R = T[0], R[0]
    return (T, R) if return_reflection else T
