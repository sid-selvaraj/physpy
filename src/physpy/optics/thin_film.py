"""
physpy.optics.thin_film
=======================
Reflection and transmission of plane waves at planar interfaces and
multilayer stacks (characteristic-matrix / transfer-matrix method).

Refractive indices may be complex, ``n + iκ`` with ``κ ≥ 0`` for absorbing
media (physics convention, fields ``∝ exp(i(kz - ωt))``). Internally the
classic characteristic matrix (written for ``N = n - iκ``) is applied to the
conjugate index and the amplitudes are conjugated back. Angles are
in degrees, measured from the normal in the incident medium. For
``polarization='s'`` (TE) the tilted admittance of layer ``j`` is
``η_j = n_j cos θ_j``; for ``'p'`` (TM) it is ``η_j = n_j / cos θ_j``.
Each layer of thickness ``d_j`` contributes the matrix::

    [ cos δ_j         i sin δ_j / η_j ]        δ_j = 2π n_j d_j cos θ_j / λ
    [ i η_j sin δ_j   cos δ_j         ]

and with ``[B, C]ᵀ = M [1, η_s]ᵀ`` the amplitude reflection coefficient is
``r = (η_0 B - C)/(η_0 B + C)``.
"""

from __future__ import annotations

import numpy as np


def _cos_theta(N, N0, theta0_rad):
    """
    cos θ in a medium of (Macleod-convention) index N via Snell's law.
    The branch with Im(N cos θ) ≤ 0 is the forward-decaying one.
    """
    N = np.asarray(N, dtype=complex)
    s = N0 * np.sin(theta0_rad) / N
    c = np.sqrt(1 - s**2 + 0j)
    return np.where(np.imag(N * c) > 0, -c, c)


def _admittance(n, cos_t, polarization):
    n = np.asarray(n, dtype=complex)
    if polarization == "s":
        return n * cos_t
    if polarization == "p":
        return n / cos_t
    raise ValueError("polarization must be 's' or 'p'")


def fresnel_coefficients(n1, n2, angle_deg=0.0, polarization="s") -> dict:
    """
    Fresnel amplitude coefficients ``r``, ``t`` and power fractions ``R``,
    ``T`` for a single interface from medium ``n1`` into ``n2``.

    Beyond the critical angle ``T = 0`` and ``|r| = 1`` (total internal
    reflection). At Brewster's angle ``r_p = 0``.

    Convention: ``r`` uses admittances, so ``r_p = r_s`` at normal
    incidence (some texts define ``r_p`` with the opposite sign).
    """
    th = np.radians(angle_deg)
    n1, n2 = np.conj(complex(n1)), np.conj(complex(n2))
    c1 = _cos_theta(n1, n1, th)
    c2 = _cos_theta(n2, n1, th)
    e1 = _admittance(n1, c1, polarization)
    e2 = _admittance(n2, c2, polarization)
    r = (e1 - e2) / (e1 + e2)
    # 2η1/(η1+η2) is the ratio of *tangential* E; for p convert to full E.
    t = 2 * e1 / (e1 + e2)
    if polarization == "p":
        t = t * c1 / c2
    T = 4 * np.real(e1) * np.real(e2) / np.abs(e1 + e2) ** 2
    return {"r": np.conj(r), "t": np.conj(t), "R": np.abs(r) ** 2, "T": T}


def brewster_angle(n1: float, n2: float) -> float:
    """Brewster's angle (degrees): ``tan θ_B = n2/n1``."""
    return float(np.degrees(np.arctan2(n2, n1)))


def critical_angle(n1: float, n2: float) -> float:
    """Critical angle (degrees) for total internal reflection (needs ``n1 > n2``)."""
    if n2 >= n1:
        raise ValueError("Total internal reflection needs n1 > n2")
    return float(np.degrees(np.arcsin(n2 / n1)))


def multilayer_response(indices, thicknesses, wavelength, n_incident=1.0, n_substrate=1.0,
                        angle_deg=0.0, polarization="s") -> dict:
    """
    Reflectance and transmittance of a stack of thin films.

    Parameters
    ----------
    indices, thicknesses : sequences
        Refractive index and physical thickness (m) of each layer, in order
        from the incident side. Empty sequences give a bare interface.
    wavelength : float or array
        Vacuum wavelength(s) (m).
    n_incident, n_substrate : complex
        Semi-infinite media before and after the stack.

    Returns
    -------
    dict with complex ``r`` and ``t`` (amplitude, for E in s and for the
    admittance-scaled field in p) and power fractions ``R``, ``T``, ``A``
    (absorbed = 1 - R - T).
    """
    lam = np.atleast_1d(np.asarray(wavelength, dtype=float))
    th0 = np.radians(angle_deg)
    n0 = np.conj(complex(n_incident))
    ns = np.conj(complex(n_substrate))
    c0 = _cos_theta(n0, n0, th0)
    eta0 = _admittance(n0, c0, polarization)
    cs = _cos_theta(ns, n0, th0)
    eta_s = _admittance(ns, cs, polarization)

    m11 = np.ones_like(lam, dtype=complex)
    m12 = np.zeros_like(lam, dtype=complex)
    m21 = np.zeros_like(lam, dtype=complex)
    m22 = np.ones_like(lam, dtype=complex)
    for n, d in zip(indices, thicknesses):
        n = np.conj(complex(n))
        cj = _cos_theta(n, n0, th0)
        eta = _admittance(n, cj, polarization)
        delta = 2 * np.pi * n * d * cj / lam
        a, b = np.cos(delta), 1j * np.sin(delta) / eta
        c, e = 1j * eta * np.sin(delta), np.cos(delta)
        m11, m12, m21, m22 = m11 * a + m12 * c, m11 * b + m12 * e, m21 * a + m22 * c, m21 * b + m22 * e

    B = m11 + m12 * eta_s
    C = m21 + m22 * eta_s
    denom = eta0 * B + C
    r = (eta0 * B - C) / denom
    t = 2 * eta0 / denom
    R = np.abs(r) ** 2
    T = 4 * np.real(eta0) * np.real(eta_s) / np.abs(denom) ** 2
    out = {"r": np.conj(r), "t": np.conj(t), "R": R, "T": T, "A": 1 - R - T}
    if np.ndim(wavelength) == 0 and np.ndim(angle_deg) == 0:
        out = {k: v.reshape(-1)[0] for k, v in out.items()}
    return out


def quarter_wave_coating(n_substrate: float, design_wavelength: float, n_incident: float = 1.0):
    """
    Ideal single-layer anti-reflection coating: index ``sqrt(n0 n_s)`` and
    thickness ``λ/(4 n_c)``. Returns ``(n_coating, thickness)``.
    """
    n_c = np.sqrt(n_incident * n_substrate)
    return float(n_c), float(design_wavelength / (4 * n_c))


def bragg_mirror(n_high: float, n_low: float, pairs: int, design_wavelength: float):
    """
    Layer list for a quarter-wave Bragg mirror ``(H L)^pairs``.
    Returns ``(indices, thicknesses)``.
    """
    idx, th = [], []
    for _ in range(pairs):
        idx += [n_high, n_low]
        th += [design_wavelength / (4 * n_high), design_wavelength / (4 * n_low)]
    return idx, th


def bragg_peak_reflectance(n_high: float, n_low: float, pairs: int,
                           n_incident: float = 1.0, n_substrate: float = 1.0) -> float:
    """
    Exact reflectance of ``(H L)^N`` (H on the incident side) at its design
    wavelength. Each quarter-wave layer maps the admittance ``Y → n²/Y``, so
    the stack presents ``Y = n_s (n_H/n_L)^{2N}``.
    """
    Y = n_substrate * (n_high / n_low) ** (2 * pairs)
    return float(((n_incident - Y) / (n_incident + Y)) ** 2)
