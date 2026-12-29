"""The 1D wave equation ``u_tt = c^2 u_xx`` (a string) by the explicit leapfrog scheme.

    u^{n+1} = 2 u^n - u^{n-1} + S^2 delta^2 u^n,        S = c dt / h  (Courant number, stable for S <= 1)

Properties used for validation:

* at ``S = 1`` the scheme reproduces d'Alembert's solution *exactly* on the grid;
* the discrete energy ``E = 1/2 sum w_i ((u^{n+1}_i - u^n_i)/dt)^2 + 1/2 c^2 h sum_edges D u^{n+1} D u^n``
  is conserved to rounding error (fixed, free and periodic ends alike);
* numerical dispersion obeys ``sin(w dt / 2) = S sin(k h / 2)``.

Ends: ``"fixed"`` (``u = 0``), ``"free"`` (``u_x = 0``, via a ghost node) or ``"periodic"`` for both.
"""

from __future__ import annotations

import numpy as np

KINDS = ("fixed", "free", "periodic")


class WaveSolver1D:
    """String of length ``x_max - x_min`` with ``num_points`` grid points and wave speed ``speed``.

    Examples
    --------
    >>> import numpy as np
    >>> s = WaveSolver1D(0.0, 1.0, 201, speed=1.0, cfl=1.0)
    >>> out = s.solve(np.sin(np.pi * s.x), np.zeros(201), t_max=2.0)   # two transit times: back to the start
    >>> bool(np.max(np.abs(out["u"][-1] - np.sin(np.pi * s.x))) < 1e-12)
    True
    """

    def __init__(self, x_min: float, x_max: float, num_points: int, speed: float, cfl: float = 0.99,
                 boundary: str | tuple[str, str] = "fixed"):
        if x_max <= x_min:
            raise ValueError("x_max must exceed x_min")
        if num_points < 4:
            raise ValueError("num_points must be at least 4")
        if speed <= 0:
            raise ValueError("speed must be positive")
        if not 0 < cfl <= 1:
            raise ValueError("cfl must lie in (0, 1] for stability")
        left, right = (boundary, boundary) if isinstance(boundary, str) else boundary
        if left not in KINDS or right not in KINDS or (left == "periodic") != (right == "periodic"):
            raise ValueError("boundary kinds must be 'fixed', 'free', or 'periodic' for both ends")
        self.left, self.right = left, right
        self.periodic = left == "periodic"
        self.n, self.c, self.cfl = int(num_points), float(speed), float(cfl)
        if self.periodic:
            self.h = (x_max - x_min) / self.n
            self.x = x_min + self.h * np.arange(self.n)
        else:
            self.x = np.linspace(x_min, x_max, self.n)
            self.h = float(self.x[1] - self.x[0])
        self.dt = self.cfl * self.h / self.c
        w = np.full(self.n, self.h)
        if not self.periodic:
            w[0] *= 0.5 if left == "free" else 1.0
            w[-1] *= 0.5 if right == "free" else 1.0
        self._w = w

    def _second_difference(self, u: np.ndarray) -> np.ndarray:
        """``u_{i+1} - 2 u_i + u_{i-1}`` with the end conditions applied."""
        if self.periodic:
            return np.roll(u, -1) - 2.0 * u + np.roll(u, 1)
        d = np.zeros_like(u)
        d[1:-1] = u[2:] - 2.0 * u[1:-1] + u[:-2]
        if self.left == "free":
            d[0] = 2.0 * (u[1] - u[0])
        if self.right == "free":
            d[-1] = 2.0 * (u[-2] - u[-1])
        return d                                              # fixed ends stay 0 and are re-zeroed by the caller

    def _pin(self, u: np.ndarray) -> np.ndarray:
        if not self.periodic:
            if self.left == "fixed":
                u[0] = 0.0
            if self.right == "fixed":
                u[-1] = 0.0
        return u

    def _edge_gradient(self, u: np.ndarray) -> np.ndarray:
        d = np.roll(u, -1) - u if self.periodic else u[1:] - u[:-1]
        return d / self.h

    def energy(self, u_new: np.ndarray, u_old: np.ndarray) -> float:
        """Discrete energy at the half step between two consecutive time levels."""
        kinetic = 0.5 * np.sum(self._w * ((u_new - u_old) / self.dt) ** 2)
        potential = 0.5 * self.c**2 * self.h * np.sum(self._edge_gradient(u_new) * self._edge_gradient(u_old))
        return float(kinetic + potential)

    def numerical_phase_velocity(self, k: float) -> float:
        """Phase velocity of a plane wave of wavenumber ``k`` on this grid: ``w / k`` with ``sin(w dt/2) = S sin(k h/2)``."""
        w = 2.0 / self.dt * np.arcsin(self.cfl * np.sin(0.5 * k * self.h))
        return float(w / k)

    def solve(self, u0, v0, t_max: float, save_every: int = 1) -> dict:
        """Evolve initial displacement ``u0`` and velocity ``v0`` for ``t_max`` (rounded to a whole number of steps).

        Returns ``t`` and ``u`` (saved frames x nodes), plus ``energy`` and ``t_energy`` (the conserved discrete
        energy at each half step).
        """
        u0 = np.asarray(u0, dtype=float).copy()
        v0 = np.asarray(v0, dtype=float)
        if u0.shape != (self.n,) or v0.shape != (self.n,):
            raise ValueError(f"u0 and v0 must have shape ({self.n},)")
        if t_max <= 0 or save_every < 1:
            raise ValueError("t_max must be positive and save_every >= 1")
        if not self.periodic:
            ends = [u0[0] if self.left == "fixed" else 0.0, u0[-1] if self.right == "fixed" else 0.0]
            if max(abs(e) for e in ends) > 1e-12 * max(1.0, float(np.max(np.abs(u0)))):
                raise ValueError("u0 violates a fixed-end condition")
        steps = max(1, int(round(t_max / self.dt)))
        S2 = self.cfl**2
        u_old = self._pin(u0)
        u = self._pin(u_old + self.dt * v0 + 0.5 * S2 * self._second_difference(u_old))
        times, frames = [0.0], [u_old.copy()]
        energies, t_energy = [self.energy(u, u_old)], [0.5 * self.dt]
        if 1 % save_every == 0:
            times.append(self.dt)
            frames.append(u.copy())
        for n in range(2, steps + 1):
            u_new = self._pin(2.0 * u - u_old + S2 * self._second_difference(u))
            u_old, u = u, u_new
            energies.append(self.energy(u, u_old))
            t_energy.append((n - 0.5) * self.dt)
            if n % save_every == 0 or n == steps:
                times.append(n * self.dt)
                frames.append(u.copy())
        return {"t": np.array(times), "u": np.array(frames), "energy": np.array(energies),
                "t_energy": np.array(t_energy)}

    def plot(self, result: dict, ax=None, show: bool = True, num_curves: int = 6):
        """Snapshots of the string."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4))
        picks = np.unique(np.linspace(0, len(result["t"]) - 1, num_curves).astype(int))
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(picks)))
        for i, col in zip(picks, colors):
            ax.plot(self.x, result["u"][i], color=col, label=f"t = {result['t'][i]:.3g}")
        ax.set_xlabel("x")
        ax.set_ylabel("u")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        if show:
            plt.show()
        return ax
