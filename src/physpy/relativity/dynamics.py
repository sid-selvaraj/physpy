"""Relativistic motion of a charged particle in electromagnetic fields.

The particle obeys ``dp/dt = q (E + v x B)`` with ``p = gamma m v``. It is advanced with the
**Boris** scheme in terms of ``u = p/m = gamma v``:

1. half an electric kick, ``u- = u + (q dt / 2m) E``;
2. a rotation about ``B`` by the angle ``2 atan(q B dt / (2 gamma- m))``, which preserves ``|u|`` *exactly*;
3. the second half electric kick.

Positions live at integer steps and ``u`` at half steps (leapfrog). The scheme is second order, time
reversible, and in a pure magnetic field it conserves kinetic energy to rounding error for any step size.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from physpy.constants import c_light

Field = np.ndarray | Callable[[float, np.ndarray], np.ndarray] | None


def _field_function(field: Field, name: str) -> Callable[[float, np.ndarray], np.ndarray]:
    if field is None:
        return lambda t, x: np.zeros(3)
    if callable(field):
        return field
    arr = np.asarray(field, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"{name} must be a 3-vector, a callable f(t, x) or None")
    return lambda t, x: arr


class ChargedParticle:
    """A particle of ``mass`` kg and ``charge`` C in prescribed (not self-consistent) fields.

    Examples
    --------
    >>> from physpy.constants import e_charge, m_electron
    >>> electron = ChargedParticle(mass=m_electron, charge=-e_charge)
    >>> round(float(electron.cyclotron_frequency(B=1.0, speed=0.0) / 1e11), 4)   # 1.7588e11 rad/s in 1 T
    1.7588
    """

    def __init__(self, mass: float, charge: float):
        if mass <= 0:
            raise ValueError("mass must be positive")
        self.mass = float(mass)
        self.charge = float(charge)

    # -- analytic results used for validation --------------------------------------------

    def cyclotron_frequency(self, B: float, speed: float = 0.0) -> float:
        """Angular gyrofrequency ``|q| B / (gamma m)``."""
        g = 1.0 / np.sqrt(1.0 - (speed / c_light) ** 2)
        return float(abs(self.charge) * B / (g * self.mass))

    def gyroradius(self, B: float, speed: float) -> float:
        """Larmor radius ``gamma m v_perp / (|q| B)`` for velocity perpendicular to ``B``."""
        g = 1.0 / np.sqrt(1.0 - (speed / c_light) ** 2)
        return float(g * self.mass * speed / (abs(self.charge) * B))

    def hyperbolic_motion(self, t, E: float, speed0: float = 0.0):
        """Exact motion along a constant electric field ``E`` starting at x = 0 with ``speed0`` along E.

        Returns ``(x, v)``. With ``a = q E / m`` and ``u0 = gamma0 v0``:
        ``u(t) = u0 + a t``, ``v = u / sqrt(1 + u^2/c^2)`` and
        ``x = (c^2 / a) (sqrt(1 + (u/c)^2) - sqrt(1 + (u0/c)^2))``.
        """
        a = self.charge * E / self.mass
        if a == 0:
            raise ValueError("charge * E must be non-zero")
        t = np.asarray(t, dtype=float)
        g0 = 1.0 / np.sqrt(1.0 - (speed0 / c_light) ** 2)
        u0 = g0 * speed0
        u = u0 + a * t
        root = np.sqrt(1.0 + (u / c_light) ** 2)
        return (c_light**2 / a) * (root - np.sqrt(1.0 + (u0 / c_light) ** 2)), u / root

    @staticmethod
    def exb_drift(E, B) -> np.ndarray:
        """Drift velocity ``E x B / B^2`` (exact, relativistically, when ``|E| < c |B|``)."""
        E, B = np.asarray(E, dtype=float), np.asarray(B, dtype=float)
        if np.linalg.norm(E) >= c_light * np.linalg.norm(B):
            raise ValueError("no drift frame exists unless |E| < c|B|")
        return np.cross(E, B) / float(B @ B)

    # -- numerical integration --------------------------------------------------------------

    def integrate(self, x0, v0, t_max: float, num_steps: int, E: Field = None, B: Field = None) -> dict:
        """Advance the particle for ``t_max`` seconds in ``num_steps`` Boris steps.

        ``E`` and ``B`` are 3-vectors (uniform, static fields), callables ``f(t, x) -> 3-vector``, or None.

        Returns a dict with ``t`` (N+1,), ``x`` (N+1, 3) at integer steps and ``u``, ``v``, ``gamma`` at the
        half steps ``t + dt/2`` (entry ``n`` is the state half a step *after* ``t[n]``), plus
        ``kinetic_energy`` (J) evaluated from the half-step momenta.
        """
        if num_steps < 1 or t_max <= 0:
            raise ValueError("num_steps must be >= 1 and t_max positive")
        x = np.asarray(x0, dtype=float).copy()
        v0 = np.asarray(v0, dtype=float)
        if x.shape != (3,) or v0.shape != (3,):
            raise ValueError("x0 and v0 must be 3-vectors")
        if np.linalg.norm(v0) >= c_light:
            raise ValueError("initial speed must be below c")
        Ef, Bf = _field_function(E, "E"), _field_function(B, "B")
        dt = t_max / num_steps
        qm = self.charge / self.mass
        c2 = c_light**2

        def push(u, t, pos, h):
            """Boris update of u over a step of length h, with fields evaluated at (t, pos)."""
            e = Ef(t, pos)
            b = Bf(t, pos)
            u_minus = u + 0.5 * h * qm * e
            g_minus = np.sqrt(1.0 + (u_minus @ u_minus) / c2)
            tvec = 0.5 * h * qm * b / g_minus
            u_prime = u_minus + np.cross(u_minus, tvec)
            u_plus = u_minus + np.cross(u_prime, 2.0 * tvec / (1.0 + tvec @ tvec))
            return u_plus + 0.5 * h * qm * e

        g0 = 1.0 / np.sqrt(1.0 - (v0 @ v0) / c2)
        u = push(g0 * v0, 0.0, x, 0.5 * dt)             # u at t = dt/2
        X = np.empty((num_steps + 1, 3))
        U = np.empty((num_steps + 1, 3))
        X[0], U[0] = x, u
        for n in range(1, num_steps + 1):
            g = np.sqrt(1.0 + (u @ u) / c2)
            x = x + dt * u / g                          # x_n from u_{n-1/2}
            u = push(u, n * dt, x, dt)                  # u_{n+1/2} from u_{n-1/2}
            X[n], U[n] = x, u
        G = np.sqrt(1.0 + np.sum(U**2, axis=1) / c2)
        return {
            "t": dt * np.arange(num_steps + 1),
            "x": X,
            "u": U,
            "v": U / G[:, None],
            "gamma": G,
            "kinetic_energy": (G - 1.0) * self.mass * c2,
        }
