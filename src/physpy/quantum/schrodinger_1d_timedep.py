"""
physpy.quantum.schrodinger_1d_timedep
=====================================
1D time-dependent Schrödinger equation, ``iħ ∂ψ/∂t = [-ħ²/(2m) ∂²/∂x² + V(x, t)] ψ``.

Integrator: Strang-split Fourier method (split-step Fourier)::

    ψ(t+dt) = e^{-iV dt/2ħ} · F⁻¹ e^{-iħk² dt/2m} F · e^{-iV dt/2ħ} ψ(t)

Each factor is an exact unitary, so the norm is conserved to rounding
error **without any renormalization**, the scheme is unconditionally
stable, time-reversible and second-order accurate in ``dt``. Kinetic
evolution is exact in Fourier space, so there is no spatial dispersion
error for resolved wavenumbers.

The domain ``[x_min, x_max)`` is periodic (that is what the FFT implies).
To simulate open systems, enable ``absorbing_width``: a complex absorbing
potential ``-iW(x)`` in layers at both edges removes outgoing waves instead
of letting them wrap around; the norm then decreases by exactly the
probability that left the domain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable

import numpy as np
from scipy.fft import fft, fftfreq, ifft

from physpy.constants import hbar, m_electron
from physpy.quantum.schrodinger_1d import Potential


def gaussian_wavepacket(x: np.ndarray, x0: float, sigma: float, k0: float = 0.0) -> np.ndarray:
    """
    Normalized Gaussian wavepacket
    ``ψ = (2πσ²)^{-1/4} exp(-(x-x0)²/(4σ²) + i k0 x)``.

    ``sigma`` is the position standard deviation; the momentum spread is
    ``ħ/(2σ)`` (minimum uncertainty) and the mean momentum is ``ħ k0``.
    """
    return (2 * np.pi * sigma**2) ** -0.25 * np.exp(-((x - x0) ** 2) / (4 * sigma**2) + 1j * k0 * x)


def free_gaussian_width(sigma0: float, t, mass: float = m_electron):
    """Width of a free Gaussian packet: ``σ(t) = σ0 sqrt(1 + (ħt/(2mσ0²))²)``."""
    return sigma0 * np.sqrt(1 + (hbar * np.asarray(t) / (2 * mass * sigma0**2)) ** 2)


@dataclass
class SchrodingerSolverTimeDep1D:
    """
    Split-step Fourier solver for the 1D time-dependent Schrödinger equation.

    Parameters
    ----------
    potential : Potential
        Static potential ``V(x)``.
    x_min, x_max : float
        Periodic domain ``[x_min, x_max)``.
    num_points : int
        Grid points (any size works; powers of two are fastest). Default 256.
    mass : float
        Particle mass (kg). Default: electron.
    psi_initial : callable, optional
        ``psi_initial(x) -> ψ``. Default: a Gaussian at the domain centre with
        ``σ = (x_max - x_min)/20`` and zero mean momentum.
    time_dependent_potential : callable, optional
        Extra term ``V_t(x, t)`` added to ``V(x)`` (evaluated at mid-step).
    absorbing_width : float
        Thickness (m) of the absorbing layer at each edge. 0 disables it.
    absorbing_strength : float, optional
        Peak absorbing potential (J). Default: a value suited to the grid's
        kinetic-energy scale.

    Examples
    --------
    >>> from physpy.quantum.schrodinger_1d import QuantumHarmonicOscillator
    >>> qho = QuantumHarmonicOscillator(omega=1e15)
    >>> s = SchrodingerSolverTimeDep1D(qho, -5e-9, 5e-9, num_points=512)
    >>> t, psi = s.evolve(t_max=1e-15, num_steps=100)
    >>> bool(abs(s.norm_check(psi[-1]) - 1) < 1e-12)
    True
    """

    potential: Potential
    x_min: float
    x_max: float
    num_points: int = 256
    mass: float = m_electron
    psi_initial: Callable[[np.ndarray], np.ndarray] | None = None
    time_dependent_potential: Callable[[np.ndarray, float], np.ndarray] | None = None
    absorbing_width: float = 0.0
    absorbing_strength: float | None = None
    _W: np.ndarray = field(init=False, repr=False, default=None)

    def __post_init__(self):
        if self.x_max <= self.x_min:
            raise ValueError("x_max must exceed x_min")
        N = self.num_points
        self.L = self.x_max - self.x_min
        self.dx = self.L / N
        self.x = self.x_min + self.dx * np.arange(N)
        self.k = 2 * np.pi * fftfreq(N, self.dx)
        self._KE_op = hbar**2 * self.k**2 / (2 * self.mass)
        self.V = np.asarray(self.potential.evaluate(self.x), dtype=float)
        if not np.all(np.isfinite(self.V)):
            raise ValueError("Potential must be finite on the grid for time evolution")

        self._W = np.zeros(N)
        if self.absorbing_width > 0:
            w = self.absorbing_width
            if self.absorbing_strength is None:
                # A few times the kinetic energy of the mid-band wavenumber
                k_mid = 0.25 * np.pi / self.dx
                self.absorbing_strength = 5 * hbar**2 * k_mid**2 / (2 * self.mass)
            d_left = (self.x_min + w - self.x) / w
            d_right = (self.x - (self.x_max - self.dx - w)) / w
            ramp = np.clip(np.maximum(d_left, d_right), 0, 1)
            self._W = self.absorbing_strength * ramp**2

        if self.psi_initial is None:
            centre = 0.5 * (self.x_min + self.x_max)
            sigma = self.L / 20
            self.psi_initial_func = lambda x: gaussian_wavepacket(x, centre, sigma)
        else:
            self.psi_initial_func = self.psi_initial

    # -- helpers ------------------------------------------------------------

    def _normalize(self, psi: np.ndarray) -> np.ndarray:
        norm = np.sqrt(np.sum(np.abs(psi) ** 2) * self.dx)
        return psi / norm if norm > 0 else psi

    def _potential_at(self, t: float) -> np.ndarray:
        if self.time_dependent_potential is None:
            return self.V
        return self.V + np.asarray(self.time_dependent_potential(self.x, t), dtype=float)

    # -- evolution ----------------------------------------------------------

    def evolve(self, t_max: float, num_steps: int, initial_psi: np.ndarray | None = None,
               num_frames: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Evolve from ``t = 0`` to ``t_max`` in ``num_steps`` steps of ``t_max/num_steps``.

        The initial state is normalized once; after that the propagation is
        purely unitary (apart from deliberate absorption at the edges).

        Returns
        -------
        t : ndarray (num_frames,)
        psi : ndarray (num_frames, num_points), complex
            Snapshots evenly spaced in time, including ``t = 0`` and ``t_max``.
            Default ``num_frames = num_steps + 1`` (every step).
        """
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        dt = t_max / num_steps
        if num_frames is None:
            num_frames = num_steps + 1
        save_steps = np.unique(np.round(np.linspace(0, num_steps, num_frames)).astype(int))

        psi = self.psi_initial_func(self.x) if initial_psi is None else np.array(initial_psi)
        psi = self._normalize(psi.astype(complex))

        expT = np.exp(-1j * self._KE_op * dt / hbar)
        absorb = np.exp(-self._W * dt / (2 * hbar))
        static = self.time_dependent_potential is None
        if static:
            half_V = np.exp(-1j * self.V * dt / (2 * hbar)) * absorb

        frames = np.empty((len(save_steps), self.num_points), dtype=complex)
        times = save_steps * dt
        f = 0
        if save_steps[0] == 0:
            frames[0] = psi
            f = 1
        for n in range(1, num_steps + 1):
            if not static:
                Vm = self._potential_at((n - 0.5) * dt)
                half_V = np.exp(-1j * Vm * dt / (2 * hbar)) * absorb
            psi = half_V * psi
            psi = ifft(expT * fft(psi))
            psi = half_V * psi
            if f < len(save_steps) and n == save_steps[f]:
                frames[f] = psi
                f += 1
        return times, frames

    def ground_state(self, dt: float | None = None, tol: float = 1e-12,
                     max_steps: int = 200_000) -> tuple[float, np.ndarray]:
        """
        Ground state by imaginary-time propagation (``t → -iτ``).

        Every excited component decays as ``exp(-(E_n - E_0)τ/ħ)``, leaving
        the ground state. Returns ``(E0, ψ0)``. The result carries an
        O(dt²) splitting error; the default ``dt = 0.01 ħ/⟨H - V_min⟩₀`` (from the
        initial state) keeps it near 1e-5 relative.
        """
        psi = self._normalize(self.psi_initial_func(self.x).astype(complex))
        if dt is None:
            E_scale = self.energy_expectation(psi) - self.V.min()
            dt = 0.01 * hbar / max(E_scale, 1e-300)
        expT = np.exp(-self._KE_op * dt / hbar)
        half_V = np.exp(-(self.V - self.V.min()) * dt / (2 * hbar))
        E_old = np.inf
        for step in range(max_steps):
            psi = half_V * ifft(expT * fft(half_V * psi))
            psi = self._normalize(psi)
            if step % 20 == 0:
                E = self.energy_expectation(psi)
                if abs(E - E_old) <= tol * abs(E):
                    break
                E_old = E
        return self.energy_expectation(psi), psi

    # -- observables --------------------------------------------------------

    def norm_check(self, psi: np.ndarray) -> float:
        """``∫|ψ|² dx``."""
        return float(np.sum(np.abs(psi) ** 2) * self.dx)

    def probability_density(self, psi: np.ndarray) -> np.ndarray:
        """``|psi|^2`` on the grid."""
        return np.abs(psi) ** 2

    def probability_in_region(self, psi: np.ndarray, a: float, b: float) -> float:
        """``∫_a^b |ψ|² dx``."""
        m = (self.x >= a) & (self.x < b)
        return float(np.sum(np.abs(psi[m]) ** 2) * self.dx)

    def expectation_x(self, psi: np.ndarray) -> float:
        """Mean position of ``psi``, in metres (normalised internally)."""
        return float(np.sum(self.x * np.abs(psi) ** 2) * self.dx / self.norm_check(psi))

    def width(self, psi: np.ndarray) -> float:
        """Position standard deviation Δx."""
        n = self.norm_check(psi)
        mx = np.sum(self.x * np.abs(psi) ** 2) * self.dx / n
        mx2 = np.sum(self.x**2 * np.abs(psi) ** 2) * self.dx / n
        return float(np.sqrt(max(mx2 - mx**2, 0.0)))

    def _momentum_weights(self, psi):
        pk = np.abs(fft(psi)) ** 2
        return pk / pk.sum()

    def expectation_p(self, psi: np.ndarray) -> float:
        """``⟨p⟩`` computed spectrally (exact for the grid)."""
        return float(np.sum(hbar * self.k * self._momentum_weights(psi)))

    def momentum_distribution(self, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Momenta ``ħk`` (sorted) and normalized probabilities."""
        order = np.argsort(self.k)
        return hbar * self.k[order], self._momentum_weights(psi)[order]

    def energy_expectation(self, psi: np.ndarray, t: float = 0.0) -> float:
        """``⟨H⟩ = ⟨T⟩ + ⟨V⟩``, kinetic part evaluated spectrally."""
        T = np.sum(self._KE_op * self._momentum_weights(psi))
        rho = np.abs(psi) ** 2
        Vt = self._potential_at(t)
        return float(T + np.sum(Vt * rho) / np.sum(rho))

    # -- plotting -----------------------------------------------------------

    def plot_evolution(self, t: np.ndarray, psi_evolution: np.ndarray, ax=None,
                       show: bool = True):
        """Space-time map of ``|ψ(x,t)|²`` plus snapshots."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        else:
            ax1, ax2 = ax if isinstance(ax, tuple) else (ax, None)
        rho = np.abs(psi_evolution) ** 2
        im = ax1.pcolormesh(self.x * 1e9, t * 1e15, rho, shading="auto", cmap="viridis")
        ax1.set_xlabel("x (nm)")
        ax1.set_ylabel("t (fs)")
        ax1.set_title("|ψ(x,t)|²")
        plt.colorbar(im, ax=ax1)
        if ax2 is not None:
            picks = np.linspace(0, len(t) - 1, 5).astype(int)
            colors = plt.cm.viridis(np.linspace(0, 0.9, len(picks)))
            Vmax = np.max(np.abs(self.V)) or 1.0
            ax2.fill_between(self.x * 1e9, 0, self.V / Vmax * rho.max() * 0.8,
                             color="0.85", label="V(x) (scaled)")
            for i, c in zip(picks, colors):
                ax2.plot(self.x * 1e9, rho[i], color=c, label=f"t = {t[i] * 1e15:.2f} fs")
            ax2.set_xlabel("x (nm)")
            ax2.set_ylabel("|ψ|²")
            ax2.legend(fontsize=8)
            ax2.grid(alpha=0.3)
        if show:
            plt.tight_layout()
            plt.show()
        return (ax1, ax2) if ax2 is not None else ax1
