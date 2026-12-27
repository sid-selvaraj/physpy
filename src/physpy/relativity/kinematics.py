"""Relativistic energy, momentum, decays, thresholds and scattering.

Four-momenta are stored as ``(E/c, px, py, pz)`` in kg m/s (units of momentum), so the invariant
mass follows from ``M c = sqrt(P . P)`` with the Minkowski product of :mod:`physpy.relativity.lorentz`.
"""

from __future__ import annotations

import numpy as np

from physpy.constants import c_light, h_planck
from physpy.relativity.lorentz import _as_velocity, boost, gamma, minkowski_dot


def rest_energy(mass: float) -> float:
    """``m c^2`` in joules."""
    return float(mass * c_light**2)


def total_energy(mass: float, speed):
    """``gamma m c^2`` in joules."""
    return gamma(speed) * mass * c_light**2


def kinetic_energy(mass: float, speed):
    """``(gamma - 1) m c^2``, evaluated without cancellation at low speed."""
    speed = np.asarray(speed, dtype=float)
    g = gamma(speed)
    b2 = (speed / c_light) ** 2
    # (gamma - 1) = gamma b^2 / (1 + 1/gamma) ... written as b^2 g^2 / (1 + g) to avoid 1 - 1
    return mass * c_light**2 * (g**2 * b2) / (1.0 + g)


def momentum(mass: float, speed):
    """Magnitude of relativistic momentum ``gamma m v``."""
    return gamma(speed) * mass * np.abs(np.asarray(speed, dtype=float))


def speed_from_kinetic_energy(mass: float, kinetic: float):
    """Speed (m/s) of a particle of rest mass ``mass`` with kinetic energy ``kinetic`` (J).

    With ``k = K / (m c^2) = gamma - 1`` the speed is ``c sqrt(k (k + 2)) / (k + 1)``; forming
    ``gamma = 1 + k`` first would discard ``k`` entirely whenever it is below about 1e-16.
    """
    kinetic = np.asarray(kinetic, dtype=float)
    if np.any(kinetic < 0):
        raise ValueError("kinetic energy must be non-negative")
    k = kinetic / (mass * c_light**2)
    return c_light * np.sqrt(k * (k + 2.0)) / (k + 1.0)


def four_momentum(mass: float, velocity) -> np.ndarray:
    """``(E/c, p)`` of a particle with the given velocity."""
    v = _as_velocity(velocity)
    g = float(gamma(np.linalg.norm(v)))
    return g * mass * np.concatenate([[c_light], v])


def invariant_mass(*four_momenta) -> float:
    """Invariant mass of the system with total four-momentum ``sum(p_i)`` (kg)."""
    if not four_momenta:
        raise ValueError("need at least one four-momentum")
    P = np.sum(np.asarray(four_momenta, dtype=float), axis=0)
    s = float(minkowski_dot(P, P))
    return float(np.sqrt(max(s, 0.0)) / c_light)


def mandelstam_s(p_a, p_b) -> float:
    """Invariant ``(p_a + p_b) . (p_a + p_b)``, in (kg m/s)^2.

    It equals ``(M c)^2`` for the pair's invariant mass ``M``, so the centre-of-mass energy is
    ``c * sqrt(s)`` joules.
    """
    P = np.asarray(p_a, dtype=float) + np.asarray(p_b, dtype=float)
    return float(minkowski_dot(P, P))


def two_body_decay_momentum(M: float, m1: float, m2: float) -> float:
    """Momentum (kg m/s) of each product of ``M -> m1 + m2`` in the parent's rest frame.

    ``p* = c sqrt((M^2 - (m1 + m2)^2)(M^2 - (m1 - m2)^2)) / (2M)``.
    """
    if M < m1 + m2:
        raise ValueError("decay is kinematically forbidden: M < m1 + m2")
    return float(c_light * np.sqrt((M**2 - (m1 + m2) ** 2) * (M**2 - (m1 - m2) ** 2)) / (2.0 * M))


def decay_products(M: float, m1: float, m2: float, direction=(0.0, 0.0, 1.0)):
    """Four-momenta ``(p1, p2)`` of ``M -> m1 + m2`` in the rest frame, back to back along ``direction``."""
    d = np.asarray(direction, dtype=float)
    n = np.linalg.norm(d)
    if n == 0:
        raise ValueError("direction must be non-zero")
    d = d / n
    p = two_body_decay_momentum(M, m1, m2)
    E1 = np.sqrt((p * c_light) ** 2 + (m1 * c_light**2) ** 2) / c_light
    E2 = np.sqrt((p * c_light) ** 2 + (m2 * c_light**2) ** 2) / c_light
    return np.concatenate([[E1], p * d]), np.concatenate([[E2], -p * d])


def lab_four_momentum(p_rest, parent_velocity) -> np.ndarray:
    """Lab-frame four-momentum of a decay product, given its four-momentum in the parent's rest frame.

    The parent moves with ``parent_velocity`` in the lab, so the lab moves with the *opposite* velocity as
    seen from the parent's frame; the components are therefore boosted with ``-parent_velocity``.
    """
    return boost(p_rest, -_as_velocity(parent_velocity))


def threshold_beam_energy(m_beam: float, m_target: float, product_masses) -> float:
    """Minimum total beam energy (J) for a beam on a *fixed* target to produce ``product_masses``.

    From ``s = m_b^2 + m_t^2 + 2 E_b m_t >= (sum m_f)^2`` (all in kg, with c factors restored):
    ``E_th = c^2 ((sum m_f)^2 - m_b^2 - m_t^2) / (2 m_t)``.
    """
    M = float(np.sum(product_masses))
    if M < m_beam + m_target:
        raise ValueError("final state lighter than the initial masses")
    return float(c_light**2 * (M**2 - m_beam**2 - m_target**2) / (2.0 * m_target))


def compton_wavelength_shift(angle, mass: float):
    """Wavelength change ``h (1 - cos(angle)) / (m c)`` of a photon scattered by ``angle`` off a free mass at rest."""
    return h_planck / (mass * c_light) * (1.0 - np.cos(np.asarray(angle, dtype=float)))


def photon_rocket_mass_ratio(speed):
    """Initial/final mass for a photon rocket accelerating from rest to ``speed``: ``sqrt((1+b)/(1-b))``."""
    b = np.asarray(speed, dtype=float) / c_light
    if np.any(np.abs(b) >= 1.0):
        raise ValueError("speed must be below the speed of light")
    return np.sqrt((1.0 + b) / (1.0 - b))
