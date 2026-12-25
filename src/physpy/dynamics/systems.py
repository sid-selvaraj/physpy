"""Continuous dynamical systems with analytic Jacobians.

Every system exposes ``rhs(t, y)`` and ``jacobian(t, y)`` so that the
variational equations needed for Lyapunov spectra can be integrated
exactly, instead of estimated by finite differences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ellipk


class DynamicalSystem:
    """Base class: subclasses define ``dim``, ``rhs`` and ``jacobian``."""

    dim: int = 0

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def jacobian(self, t: float, y: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def integrate(self, y0, t_max: float, num_points: int = 1001, rtol: float = 1e-10,
                  atol: float = 1e-12, t0: float = 0.0):
        """Integrate with DOP853 and return ``(t, y)`` with ``y`` of shape (dim, num_points)."""
        y0 = np.asarray(y0, dtype=float)
        if y0.shape != (self.dim,):
            raise ValueError(f"y0 must have shape ({self.dim},), got {y0.shape}")
        if t_max <= t0:
            raise ValueError("t_max must exceed t0")
        t_eval = np.linspace(t0, t_max, num_points)
        sol = solve_ivp(self.rhs, (t0, t_max), y0, method="DOP853", t_eval=t_eval,
                        rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.t, sol.y


@dataclass
class DrivenPendulum(DynamicalSystem):
    """theta'' + gamma*theta' + (g/L) sin(theta) = A cos(omega_d t).

    State is ``(theta, omega)``. Units are free: ``omega0_sq`` is g/L.
    With ``gamma = A = 0`` this is the exact nonlinear pendulum.
    """

    omega0_sq: float = 1.0
    gamma: float = 0.0
    drive_amplitude: float = 0.0
    drive_frequency: float = 1.0
    dim: int = 2

    def rhs(self, t, y):
        theta, omega = y
        return np.array([
            omega,
            -self.gamma * omega - self.omega0_sq * np.sin(theta)
            + self.drive_amplitude * np.cos(self.drive_frequency * t),
        ])

    def jacobian(self, t, y):
        return np.array([[0.0, 1.0], [-self.omega0_sq * np.cos(y[0]), -self.gamma]])

    def energy(self, y) -> np.ndarray:
        """Undriven energy per unit (m L^2): omega^2/2 + omega0^2 (1 - cos theta)."""
        y = np.asarray(y, dtype=float)
        return 0.5 * y[1] ** 2 + self.omega0_sq * (1.0 - np.cos(y[0]))

    def period(self, amplitude: float) -> float:
        """Exact period of the undamped, undriven pendulum released from rest.

        T = 4 K(k^2) / omega0 with k = sin(amplitude/2); K is the complete
        elliptic integral of the first kind (parameter convention m = k^2).
        """
        if not 0.0 <= abs(amplitude) < np.pi:
            raise ValueError("amplitude must satisfy |amplitude| < pi")
        m = np.sin(amplitude / 2.0) ** 2
        return 4.0 * ellipk(m) / np.sqrt(self.omega0_sq)

    def poincare_section(self, y0, n_periods: int = 200, n_transient: int = 50,
                         rtol: float = 1e-10, atol: float = 1e-12):
        """Stroboscopic samples ``(theta wrapped to [-pi, pi), omega)`` once per drive period."""
        if self.drive_frequency <= 0:
            raise ValueError("drive_frequency must be positive")
        if n_periods < 1 or n_transient < 0:
            raise ValueError("n_periods must be >= 1 and n_transient >= 0")
        T = 2.0 * np.pi / self.drive_frequency
        total = n_transient + n_periods
        sol = solve_ivp(self.rhs, (0.0, total * T), np.asarray(y0, float), method="DOP853",
                        t_eval=T * np.arange(n_transient, total + 1), rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        theta = (sol.y[0] + np.pi) % (2 * np.pi) - np.pi
        return theta, sol.y[1]


@dataclass
class Lorenz(DynamicalSystem):
    """Lorenz (1963): x' = s(y-x), y' = x(r-z) - y, z' = xy - bz."""

    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0
    dim: int = 3

    def rhs(self, t, y):
        x, yy, z = y
        return np.array([self.sigma * (yy - x), x * (self.rho - z) - yy, x * yy - self.beta * z])

    def jacobian(self, t, y):
        x, yy, z = y
        return np.array([
            [-self.sigma, self.sigma, 0.0],
            [self.rho - z, -1.0, -x],
            [yy, x, -self.beta],
        ])

    @property
    def divergence(self) -> float:
        """Constant phase-space contraction rate; equals the sum of Lyapunov exponents."""
        return -(self.sigma + 1.0 + self.beta)

    def fixed_points(self) -> np.ndarray:
        """Equilibria as rows: the origin, plus the two convective points if rho > 1."""
        pts = [np.zeros(3)]
        if self.rho > 1.0:
            c = np.sqrt(self.beta * (self.rho - 1.0))
            pts += [np.array([c, c, self.rho - 1.0]), np.array([-c, -c, self.rho - 1.0])]
        return np.array(pts)
