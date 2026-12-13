"""
physpy.electromagnetism.waves_em
================================
1D electromagnetic wave propagation with the Yee FDTD scheme.

Fields ``E_z(x, t)`` and ``B_y(x, t)`` obey Maxwell's equations in a linear
medium with permittivity ``ε0 εr(x)``, permeability ``μ0 μr(x)`` and
conductivity ``σ(x)``::

    ∂B/∂t = ∂E/∂x
    ε ∂E/∂t = ∂(B/μ)/∂x - σ E

Yee's staggered grid places ``E`` on the integer nodes ``x_i`` and ``B``
at the half nodes ``x_{i+1/2}``; leapfrogging them in time gives a
second-order, explicit scheme that is stable for Courant number
``S = c dt/dx ≤ 1``. With ``S = 1`` in vacuum (the "magic time step")
propagation is exact: pulses travel without any numerical dispersion.

Sign convention: a wave moving toward ``+x`` has ``B = -E/v``.

Boundaries
----------
``'mur'``      first-order Mur absorbing boundary (exact at normal incidence
               for ``S = 1``; reflections ~1e-3 otherwise)
``'pec'``      perfect electric conductor, ``E = 0`` (reflection ``r = -1``)
``'periodic'`` ring geometry
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence, Union

import numpy as np

from physpy.constants import c_light, epsilon_0, mu_0

Profile = Union[float, np.ndarray, Callable[[np.ndarray], np.ndarray]]


def _profile(value: Profile, x: np.ndarray) -> np.ndarray:
    if callable(value):
        return np.asarray(value(x), dtype=float) * np.ones_like(x)
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full_like(x, float(arr))
    if arr.shape != x.shape:
        raise ValueError(f"Material array has shape {arr.shape}, expected {x.shape}")
    return arr


def gaussian_pulse(t0: float, width: float) -> Callable[[float], float]:
    """Source waveform ``exp(-((t - t0)/width)²)``."""
    return lambda t: np.exp(-(((t - t0) / width) ** 2))


def ricker_wavelet(f_peak: float, t0: float | None = None) -> Callable[[float], float]:
    """Zero-mean "Mexican hat" pulse with spectral peak at ``f_peak`` (Hz)."""
    t0 = 1.5 / f_peak if t0 is None else t0

    def w(t):
        a = (np.pi * f_peak * (t - t0)) ** 2
        return (1 - 2 * a) * np.exp(-a)

    return w


@dataclass
class FDTDSolver1D:
    """
    1D Yee FDTD solver.

    Parameters
    ----------
    x_min, x_max : float
        Domain (m).
    num_points : int
        Number of E nodes (B has ``num_points - 1`` half nodes, or
        ``num_points`` when periodic).
    cfl : float
        Courant number ``S = c dt/dx`` (vacuum). Must be in ``(0, 1]``.
    eps_r, mu_r, conductivity : float, array or callable of x
        Relative permittivity, relative permeability and conductivity (S/m).
        ``mu_r`` is sampled at the B half nodes; the others at E nodes.
    boundary : {'mur', 'pec', 'periodic'}

    Examples
    --------
    >>> s = FDTDSolver1D(x_min=0, x_max=1.0, num_points=401, cfl=1.0)
    >>> out = s.solve(t_max=0.5 / 3e8, source_pos_idx=100)
    >>> out['E'].shape[1]
    401
    """

    x_min: float = 0.0
    x_max: float = 1.0
    num_points: int = 256
    cfl: float = 0.99
    eps_r: Profile = 1.0
    mu_r: Profile = 1.0
    conductivity: Profile = 0.0
    boundary: str = "mur"
    t: float = field(default=0.0, init=False)

    def __post_init__(self):
        if not 0 < self.cfl <= 1:
            raise ValueError("Courant number cfl must be in (0, 1] for stability")
        if self.boundary not in ("mur", "pec", "periodic"):
            raise ValueError("boundary must be 'mur', 'pec' or 'periodic'")
        N = self.num_points
        if self.boundary == "periodic":
            self.dx = (self.x_max - self.x_min) / N
            self.x = self.x_min + self.dx * np.arange(N)
            self.x_B = self.x + 0.5 * self.dx
        else:
            self.x = np.linspace(self.x_min, self.x_max, N)
            self.dx = self.x[1] - self.x[0]
            self.x_B = 0.5 * (self.x[1:] + self.x[:-1])
        self.dt = self.cfl * self.dx / c_light

        self.eps = epsilon_0 * _profile(self.eps_r, self.x)
        self.mu = mu_0 * _profile(self.mu_r, self.x_B)
        self.sigma = _profile(self.conductivity, self.x)
        if np.any(self.eps <= 0) or np.any(self.mu <= 0) or np.any(self.sigma < 0):
            raise ValueError("Need eps_r > 0, mu_r > 0, conductivity >= 0")

        loss = self.sigma * self.dt / (2 * self.eps)
        self._ca = (1 - loss) / (1 + loss)
        self._cb = (self.dt / self.eps) / (1 + loss)
        self.reset()

    # -- state ----------------------------------------------------------------

    def reset(self):
        """Zero the fields and the clock."""
        self.E = np.zeros(self.num_points)
        self.E_prev = np.zeros(self.num_points)
        self.B = np.zeros(len(self.x_B))
        self.t = 0.0

    def wave_speed(self, index: int | None = None) -> float:
        """Phase velocity ``1/sqrt(με)`` (vacuum ``c`` if ``index`` is None)."""
        if index is None:
            return c_light
        mu = self.mu[min(index, len(self.mu) - 1)]
        return 1 / np.sqrt(mu * self.eps[index])

    # -- time stepping ---------------------------------------------------------

    def evolve_step(self, source: float = 0.0, source_idx: int | None = None,
                    hard: bool = False):
        """Advance one time step ``dt`` (B by a half step, then E)."""
        E, B = self.E, self.B
        self.E_prev[:] = E
        if self.boundary == "periodic":
            B += self.dt / self.dx * (np.roll(E, -1) - E)
            H = B / self.mu
            E[:] = self._ca * E + self._cb * (H - np.roll(H, 1)) / self.dx
        else:
            B += self.dt / self.dx * (E[1:] - E[:-1])
            H = B / self.mu
            e0, e1, en1, en2 = E[0], E[1], E[-1], E[-2]
            E[1:-1] = self._ca[1:-1] * E[1:-1] + self._cb[1:-1] * (H[1:] - H[:-1]) / self.dx
            if self.boundary == "pec":
                E[0] = E[-1] = 0.0
            else:  # Mur first-order ABC using the local wave speed
                vl, vr = self.wave_speed(0), self.wave_speed(self.num_points - 1)
                kl = (vl * self.dt - self.dx) / (vl * self.dt + self.dx)
                kr = (vr * self.dt - self.dx) / (vr * self.dt + self.dx)
                E[0] = e1 + kl * (E[1] - e0)
                E[-1] = en2 + kr * (E[-2] - en1)
        if source_idx is not None:
            if hard:
                E[source_idx] = source
            else:
                E[source_idx] += source
        self.t += self.dt

    def solve(self, t_max: float, source_func: Callable[[float], float] | None = None,
              source_pos_idx: int = -1, save_every: int = 1, probes: Sequence[int] = (),
              hard_source: bool = False, reset: bool = True) -> dict:
        """
        Run until ``t_max`` (s).

        Parameters
        ----------
        source_func : callable ``s(t)``, optional
            Added to E at ``source_pos_idx`` each step (soft source). Default:
            a Gaussian pulse ~10 cells wide. Pass ``lambda t: 0`` for free
            evolution of the current fields (with ``reset=False``).
        source_pos_idx : int
            Source node; ``-1`` means the domain centre.
        save_every : int
            Store a frame every this many steps.
        probes : sequence of int
            E-node indices recorded at *every* step (for spectra).
        hard_source : bool
            Overwrite E at the source node instead of adding to it.
        reset : bool
            Start from zero fields (default) or continue from the current state.

        Returns
        -------
        dict with ``t`` (frame times), ``E`` (frames × num_points), ``B``,
        ``x``, ``x_B``, and, if requested, ``t_probe`` and ``probes``
        ({index: E(t) array}).
        """
        if reset:
            self.reset()
        if source_pos_idx == -1:
            source_pos_idx = self.num_points // 2
        if source_func is None:
            width = 4 * self.dx / c_light
            source_func = gaussian_pulse(t0=5 * width, width=width)

        num_steps = int(round(t_max / self.dt))
        n_frames = num_steps // save_every + 1
        E_hist = np.zeros((n_frames, self.num_points))
        B_hist = np.zeros((n_frames, len(self.B)))
        t_hist = np.zeros(n_frames)
        probes = list(probes)
        probe_hist = np.zeros((num_steps + 1, len(probes)))

        E_hist[0], B_hist[0], t_hist[0] = self.E, self.B, self.t
        if probes:
            probe_hist[0] = self.E[probes]
        f = 1
        for n in range(1, num_steps + 1):
            # Source sampled at the time E is advanced to
            self.evolve_step(source_func(self.t + self.dt), source_pos_idx, hard_source)
            if probes:
                probe_hist[n] = self.E[probes]
            if n % save_every == 0:
                E_hist[f], B_hist[f], t_hist[f] = self.E, self.B, self.t
                f += 1

        out = {"t": t_hist, "E": E_hist, "B": B_hist, "x": self.x, "x_B": self.x_B}
        if probes:
            out["t_probe"] = t_hist[0] + self.dt * np.arange(num_steps + 1)
            out["probes"] = {p: probe_hist[:, i] for i, p in enumerate(probes)}
        return out

    # -- diagnostics --------------------------------------------------------------

    def energy_density(self, E: np.ndarray, B: np.ndarray) -> np.ndarray:
        """``u = ½(ε0 E² + B²/μ0)`` (vacuum), for co-located E and B arrays."""
        return 0.5 * (epsilon_0 * E**2 + B**2 / mu_0)

    def poynting_vector(self, E: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Power flux along +x for E_z, B_y: ``S_x = -E B/μ0``."""
        return -E * B / mu_0

    def total_energy(self, E: np.ndarray | None = None, B: np.ndarray | None = None) -> float:
        """
        Electromagnetic energy per unit area (J/m²).

        With arrays, returns ``∫ (εE²/2 + B²/2μ) dx`` (fields at slightly
        different times on the Yee grid, so it wobbles at O(dt)). Without
        arguments it returns the scheme's *discrete* energy for the current
        state, ``½ε Eⁿ·Eⁿ⁺¹ + ½ (Bⁿ⁺¹ᐟ²)²/μ``, which a lossless closed
        (PEC or periodic) cavity conserves exactly.
        """
        if E is None and B is None:
            ee = np.sum(0.5 * self.eps * self.E_prev * self.E) * self.dx
            return float(ee + np.sum(0.5 * self.B**2 / self.mu) * self.dx)
        E = self.E if E is None else E
        B = self.B if B is None else B
        return float(np.sum(0.5 * self.eps * E**2) * self.dx
                     + np.sum(0.5 * B**2 / self.mu) * self.dx)

    def numerical_phase_velocity(self, frequency: float, index: int = 0) -> float:
        """
        Phase velocity of the Yee scheme from its dispersion relation
        ``sin(ωΔt/2)/(vΔt) = sin(kΔx/2)/Δx`` — slightly below the true
        speed unless ``S = 1`` in a homogeneous medium.
        """
        v = self.wave_speed(index)
        w = 2 * np.pi * frequency
        k = 2 / self.dx * np.arcsin(self.dx / (v * self.dt) * np.sin(w * self.dt / 2))
        return w / k

    def plot(self, result: dict, frames: Sequence[int] | None = None, ax=None, show: bool = True):
        """Snapshots of E(x) from a :meth:`solve` result."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 4))
        n = len(result["t"])
        frames = frames if frames is not None else np.linspace(0, n - 1, 5).astype(int)
        colors = plt.cm.plasma(np.linspace(0, 0.85, len(frames)))
        for i, c in zip(frames, colors):
            ax.plot(self.x, result["E"][i], color=c, label=f"t = {result['t'][i] * 1e9:.2f} ns")
        eps_r = self.eps / epsilon_0
        if np.ptp(eps_r) > 0:
            ax2 = ax.twinx()
            ax2.fill_between(self.x, 1, eps_r, color="0.85", alpha=0.6, step="mid")
            ax2.set_ylabel("εr")
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("E (V/m)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        if show:
            plt.show()
        return ax
