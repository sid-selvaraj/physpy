"""Lyapunov spectra by the QR method (Benettin et al. 1980).

The tangent-space equations ``Phi' = J(t, y) Phi`` are integrated alongside
the trajectory; ``Phi`` is re-orthonormalised by QR every ``dt_renorm`` and
the logarithms of the diagonal of R accumulate into the exponents.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from physpy.dynamics.systems import DynamicalSystem


def lyapunov_spectrum(system: DynamicalSystem, y0, t_max: float, dt_renorm: float = 0.5,
                      t_transient: float = 0.0, n_exponents: int | None = None,
                      rtol: float = 1e-9, atol: float = 1e-11, return_history: bool = False):
    """Lyapunov exponents (descending) of ``system`` along the orbit from ``y0``.

    Parameters
    ----------
    t_max : averaging time after the transient.
    t_transient : time to settle onto the attractor before measuring.
    n_exponents : number of leading exponents (default: all ``system.dim``).
    return_history : also return the running estimates after each renormalisation,
        shape (steps, n_exponents), to judge convergence.
    """
    n = system.dim
    k = n if n_exponents is None else int(n_exponents)
    if not 1 <= k <= n:
        raise ValueError(f"n_exponents must be in [1, {n}]")
    if dt_renorm <= 0 or t_max <= 0 or t_transient < 0:
        raise ValueError("dt_renorm and t_max must be positive and t_transient non-negative")
    y = np.asarray(y0, dtype=float)
    if y.shape != (n,):
        raise ValueError(f"y0 must have shape ({n},)")

    t = 0.0
    if t_transient > 0:
        sol = solve_ivp(system.rhs, (0.0, t_transient), y, method="DOP853", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        y = sol.y[:, -1]
        t = t_transient

    Q = np.eye(n)[:, :k]

    def aug(tt, s):
        yy = s[:n]
        Phi = s[n:].reshape(n, k)
        return np.concatenate([system.rhs(tt, yy), (system.jacobian(tt, yy) @ Phi).ravel()])

    steps = max(1, int(round(t_max / dt_renorm)))
    dt = t_max / steps
    sums = np.zeros(k)
    history = np.empty((steps, k))
    for i in range(steps):
        s0 = np.concatenate([y, Q.ravel()])
        sol = solve_ivp(aug, (t, t + dt), s0, method="DOP853", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        y = sol.y[:n, -1]
        Q, R = np.linalg.qr(sol.y[n:, -1].reshape(n, k))
        sums += np.log(np.abs(np.diag(R)))
        t += dt
        history[i] = sums / ((i + 1) * dt)
    spectrum = sums / (steps * dt)
    return (spectrum, history) if return_history else spectrum


def kaplan_yorke_dimension(spectrum) -> float:
    """Kaplan-Yorke (Lyapunov) dimension D = j + (sum of first j exponents)/|lambda_{j+1}|."""
    lam = np.sort(np.asarray(spectrum, dtype=float))[::-1]
    cum = np.cumsum(lam)
    if cum[0] < 0:
        return 0.0
    j = int(np.max(np.nonzero(cum >= 0)[0])) + 1
    if j >= len(lam):
        return float(len(lam))
    return float(j + cum[j - 1] / abs(lam[j]))
