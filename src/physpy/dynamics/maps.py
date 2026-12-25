"""One-dimensional iterated maps, bifurcation data and their Lyapunov exponents."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def logistic(r: float) -> Callable[[np.ndarray], np.ndarray]:
    """x -> r x (1 - x)."""
    return lambda x: r * x * (1.0 - x)


def logistic_derivative(r: float) -> Callable[[np.ndarray], np.ndarray]:
    """Derivative ``r (1 - 2x)`` of the logistic map, for :func:`map_lyapunov`."""
    return lambda x: r * (1.0 - 2.0 * x)


def iterate_map(f: Callable, x0, n: int):
    """Return the orbit ``[x0, f(x0), ..., f^n(x0)]``; ``x0`` may be an array."""
    if n < 0:
        raise ValueError("n must be non-negative")
    x = np.asarray(x0, dtype=float)
    out = np.empty((n + 1,) + x.shape)
    out[0] = x
    for i in range(n):
        x = f(x)
        out[i + 1] = x
    return out


def map_lyapunov(f: Callable, df: Callable, x0: float, n: int = 100_000, n_transient: int = 1000) -> float:
    """Lyapunov exponent: the orbit average of ln|f'(x)| after discarding a transient."""
    if n < 1:
        raise ValueError("n must be >= 1")
    x = float(x0)
    for _ in range(n_transient):
        x = f(x)
    total = 0.0
    for _ in range(n):
        d = abs(df(x))
        total += np.log(d) if d > 0 else -np.inf
        x = f(x)
    return float(total / n)


def bifurcation_diagram(r_values, x0: float = 0.5, n_transient: int = 500, n_keep: int = 100):
    """Attractor samples of the logistic map, vectorised over ``r_values``.

    Returns ``(r, x)`` flattened, ready for a scatter plot.
    """
    r = np.asarray(r_values, dtype=float)
    if n_keep < 1:
        raise ValueError("n_keep must be >= 1")
    x = np.full_like(r, x0)
    for _ in range(n_transient):
        x = r * x * (1.0 - x)
    xs = np.empty((n_keep,) + r.shape)
    for i in range(n_keep):
        x = r * x * (1.0 - x)
        xs[i] = x
    return np.tile(r, n_keep), xs.ravel()


def period_of_orbit(f: Callable, x0: float, n_transient: int = 2000, max_period: int = 64,
                    tol: float = 1e-9):
    """Smallest p <= max_period with |f^p(x) - x| < tol on the attractor, else ``None``."""
    x = float(x0)
    for _ in range(n_transient):
        x = f(x)
    y = x
    for p in range(1, max_period + 1):
        y = f(y)
        if abs(y - x) < tol:
            return p
    return None
