"""
physpy.quantum.schrodinger_1d
=============================
1D time-independent Schrödinger equation solver.

Solves ``-ħ²/(2m) ψ'' + V(x) ψ = E ψ`` on ``[x_min, x_max]`` by finite
differences. The domain edges are hard walls (ψ = 0), imposed *exactly* by
solving only for the interior grid points — so a ``ParticleInABox(L)`` on
``[0, L]`` really is a box of width ``L``.

The discretized Hamiltonian is real-symmetric and banded, so the lowest
``k`` states are found with LAPACK's banded/tridiagonal symmetric
eigensolvers — exact, deterministic and fast (no iterative ARPACK).

Accuracy: ``order=2`` (3-point stencil) has O(h²) error; the default
``order=4`` (5-point stencil, antisymmetric wall closure) has O(h⁴) error
for smooth potentials.

Points where ``V(x)`` is ``+inf`` are excluded from the domain (hard walls
anywhere, e.g. a half-space for the quantum bouncer).

Potentials with closed-form spectra are provided for validation:
``ParticleInABox``, ``QuantumHarmonicOscillator``, ``FiniteSquareWell``
(transcendental roots), ``MorsePotential``, ``LinearPotential`` (Airy
zeros) and ``CoulombRadial`` (hydrogen-like radial equation).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from collections.abc import Callable

import numpy as np
from scipy.linalg import eig_banded, eigh_tridiagonal
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
from scipy.optimize import brentq
from scipy.special import ai_zeros

from physpy.constants import e_charge, epsilon_0, hbar, m_electron

# ---------------------------------------------------------------------------
# Potentials
# ---------------------------------------------------------------------------


class Potential(ABC):
    """Base class for 1D potentials ``V(x)`` (Joules)."""

    @abstractmethod
    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the potential at positions ``x`` (m)."""

    @abstractmethod
    def name(self) -> str:
        """Human-readable label."""

    def energy_analytic(self, n: int, mass: float = m_electron) -> float:
        """Exact energy of state ``n`` if known, else NaN."""
        return np.nan


class ParticleInABox(Potential):
    """
    Infinite square well on ``[0, L]``. Solve it on ``x_min=0, x_max=L``;
    the solver's hard-wall edges provide the infinite walls.

    ``E_n = n²π²ħ²/(2mL²)``, ``n = 1, 2, ...``
    """

    def __init__(self, L: float):
        if L <= 0:
            raise ValueError("Box width L must be positive")
        self.L = L

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return np.zeros_like(np.asarray(x), dtype=float)

    def name(self) -> str:
        return f"Particle in a Box (L={self.L} m)"

    def energy_analytic(self, n: int, mass: float = m_electron) -> float:
        """Exact level ``n^2 pi^2 hbar^2 / (2 m L^2)``; ``n`` starts at 1."""
        if n < 1:
            raise ValueError("Box quantum number n starts at 1")
        return (n**2 * np.pi**2 * hbar**2) / (2 * mass * self.L**2)


class QuantumHarmonicOscillator(Potential):
    """``V = ½ m ω² x²``; ``E_n = ħω(n + ½)``, ``n = 0, 1, ...``"""

    def __init__(self, omega: float, mass: float = m_electron):
        self.omega = omega
        self.mass = mass

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * self.mass * self.omega**2 * np.asarray(x) ** 2

    def name(self) -> str:
        return f"Quantum Harmonic Oscillator (ω={self.omega:.2e} rad/s)"

    def energy_analytic(self, n: int, mass: float = m_electron) -> float:
        """Exact level ``hbar omega (n + 1/2)``; ``n`` starts at 0."""
        if n < 0:
            raise ValueError("Oscillator quantum number n starts at 0")
        return hbar * self.omega * (n + 0.5)

    def length_scale(self) -> float:
        """Oscillator length ``sqrt(ħ/(mω))``."""
        return np.sqrt(hbar / (self.mass * self.omega))


class FiniteSquareWell(Potential):
    """
    ``V = 0`` for ``|x| ≤ L/2`` and ``V0`` outside.

    Bound-state energies follow from the transcendental equations
    ``z tan z = sqrt(z0² - z²)`` (even) and ``-z cot z = sqrt(z0² - z²)``
    (odd), with ``z0 = (L/2)·sqrt(2 m V0)/ħ``.
    """

    def __init__(self, L: float, V0: float):
        self.L = L
        self.V0 = V0

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return np.where(np.abs(x) <= self.L / 2, 0.0, self.V0)

    def name(self) -> str:
        return f"Finite Square Well (L={self.L} m, V0={self.V0:.2e} J)"

    def z0(self, mass: float = m_electron) -> float:
        """Dimensionless well strength ``(L/2) sqrt(2 m V0) / hbar``; there are ``ceil(2 z0 / pi)`` bound states."""
        return (self.L / 2) * np.sqrt(2 * mass * self.V0) / hbar

    def bound_state_energies(self, mass: float = m_electron) -> np.ndarray:
        """All bound-state energies (J), ascending."""
        z0 = self.z0(mass)
        a = self.L / 2

        def even(z):
            return z * np.sin(z) - np.sqrt(max(z0**2 - z**2, 0.0)) * np.cos(z)

        def odd(z):
            return z * np.cos(z) + np.sqrt(max(z0**2 - z**2, 0.0)) * np.sin(z)

        roots = []
        n = 0
        eps = 1e-12
        while n * np.pi / 2 < z0:
            lo = n * np.pi / 2 + eps
            hi = min((n + 1) * np.pi / 2 - eps, z0)
            f = even if n % 2 == 0 else odd
            if hi > lo and f(lo) * f(hi) < 0:
                roots.append(brentq(f, lo, hi, xtol=1e-15, rtol=1e-15))
            n += 1
        z = np.array(roots)
        return hbar**2 * z**2 / (2 * mass * a**2)

    def num_bound_states(self, mass: float = m_electron) -> int:
        """Number of bound states, ``ceil(2 z0 / pi)`` (always at least one)."""
        return int(np.ceil(2 * self.z0(mass) / np.pi))

    def energy_analytic(self, n: int, mass: float = m_electron) -> float:
        """Exact bound-state energy for ``n = 1, 2, ...`` (ground state is 1); NaN if there is no such state."""
        E = self.bound_state_energies(mass)
        return E[n - 1] if 1 <= n <= len(E) else np.nan


class MorsePotential(Potential):
    """
    Morse potential ``V = De (1 - exp(-a(x - x0)))²`` — a model of a
    vibrating diatomic bond. Exact levels:
    ``E_n = ħω0(n+½) - [ħω0(n+½)]²/(4De)`` with ``ω0 = a·sqrt(2De/m)``.
    """

    def __init__(self, De: float, a: float, x0: float = 0.0):
        self.De, self.a, self.x0 = De, a, x0

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return self.De * (1 - np.exp(-self.a * (np.asarray(x) - self.x0))) ** 2

    def name(self) -> str:
        return f"Morse (De={self.De:.2e} J, a={self.a:.2e} 1/m)"

    def omega0(self, mass: float = m_electron) -> float:
        """Small-oscillation angular frequency ``a sqrt(2 De / m)``."""
        return self.a * np.sqrt(2 * self.De / mass)

    def num_bound_states(self, mass: float = m_electron) -> int:
        """Number of bound levels, ``floor(lambda - 1/2) + 1`` with ``lambda = sqrt(2 m De) / (a hbar)``."""
        lam = np.sqrt(2 * mass * self.De) / (self.a * hbar)
        return int(np.floor(lam - 0.5)) + 1

    def energy_analytic(self, n: int, mass: float = m_electron) -> float:
        """Exact level ``hw(n + 1/2) - [hw(n + 1/2)]^2 / (4 De)`` relative to the well bottom; ``n`` starts at 0, NaN beyond the last bound level."""
        if n < 0:
            raise ValueError("Morse quantum number n starts at 0")
        if n >= self.num_bound_states(mass):
            return np.nan
        hw = hbar * self.omega0(mass)
        return hw * (n + 0.5) - (hw * (n + 0.5)) ** 2 / (4 * self.De)


class LinearPotential(Potential):
    """
    "Quantum bouncer": ``V = m g x`` for ``x ≥ 0`` and a hard floor at
    ``x < 0``. Exact levels ``E_n = -a_n (m g² ħ²/2)^{1/3}`` where ``a_n``
    are the zeros of the Airy function Ai (``n = 1, 2, ...``).

    ``force`` is the constant force magnitude ``m g`` in newtons.
    """

    def __init__(self, force: float):
        self.force = force

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.where(x < 0, np.inf, self.force * x)

    def name(self) -> str:
        return f"Linear potential (F={self.force:.2e} N)"

    def energy_analytic(self, n: int, mass: float = m_electron) -> float:
        """Exact level ``-a_n (F^2 hbar^2 / 2m)^(1/3)`` from the n-th Airy zero; ``n`` starts at 1."""
        if n < 1:
            raise ValueError("Airy level index n starts at 1")
        a_n = ai_zeros(n)[0][-1]
        return -a_n * (self.force**2 * hbar**2 / (2 * mass)) ** (1 / 3)


class CoulombRadial(Potential):
    """
    Radial equation of a hydrogen-like atom for ``u(r) = r R(r)``:
    ``V_eff = -Z e²/(4πε0 r) + l(l+1)ħ²/(2 m r²)`` on ``r > 0``.

    Solve on ``x_min=0`` (``u(0) = 0`` is the wall) to a few tens of Bohr
    radii. Exact levels ``E = -Z² Ry / n²`` with ``n = n_r + l + 1``.
    ``energy_analytic(k)`` returns the ``k``-th radial level (k = 1, 2, ...).
    """

    def __init__(self, Z: int = 1, l: int = 0, mass: float = m_electron):
        self.Z, self.l, self.mass = Z, l, mass

    def evaluate(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            V = (-self.Z * e_charge**2 / (4 * np.pi * epsilon_0 * r)
                 + self.l * (self.l + 1) * hbar**2 / (2 * self.mass * r**2))
        return np.where(r <= 0, np.inf, V)

    def name(self) -> str:
        return f"Coulomb radial (Z={self.Z}, l={self.l})"

    def energy_analytic(self, k: int, mass: float | None = None) -> float:
        """Exact hydrogenic energy ``-Z^2 Ry / n^2`` with principal quantum number ``n = k + l``; the radial index ``k`` starts at 1."""
        if k < 1:
            raise ValueError("Radial index k starts at 1 (n = k + l)")
        mass = self.mass if mass is None else mass
        rydberg = mass * e_charge**4 / (2 * (4 * np.pi * epsilon_0 * hbar) ** 2)
        n = k + self.l
        return -self.Z**2 * rydberg / n**2


class CustomPotential(Potential):
    """User-defined potential ``func(x) -> V``."""

    def __init__(self, func: Callable[[np.ndarray], np.ndarray], name_str: str = "Custom"):
        self._func = func
        self._name = name_str

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return self._func(x)

    def name(self) -> str:
        return self._name


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


@dataclass
class SchrodingerSolver1D:
    """
    Lowest eigenstates of the 1D time-independent Schrödinger equation.

    Parameters
    ----------
    potential : Potential
    x_min, x_max : float
        Domain; both edges are hard walls (ψ = 0).
    num_points : int
        Grid points including the two walls. Default 500.
    mass : float
        Particle mass (kg). Default: electron mass.
    num_states : int
        How many of the lowest states to compute. Default 5.
    order : {2, 4}
        Finite-difference accuracy order. Default 4.
    subsample : int
        If > 1, use the cell-averaged potential (``subsample`` samples per
        cell). This removes the O(h) error from a *discontinuous* V (e.g. a
        finite square well) but adds O(h²) error for smooth V, so leave it
        at 1 for smooth potentials.

    Examples
    --------
    >>> box = ParticleInABox(L=1e-9)
    >>> solver = SchrodingerSolver1D(box, x_min=0, x_max=1e-9)
    >>> energies, psi = solver.solve()
    >>> bool(abs(energies[0] / box.energy_analytic(1) - 1) < 1e-6)
    True
    """

    potential: Potential
    x_min: float
    x_max: float
    num_points: int = 500
    mass: float = m_electron
    num_states: int = 5
    order: int = 4
    subsample: int = 1
    _cache: tuple | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.x_max <= self.x_min:
            raise ValueError("x_max must exceed x_min")
        if self.num_points < 5:
            raise ValueError("num_points must be at least 5")
        if self.order not in (2, 4):
            raise ValueError("order must be 2 or 4")
        self.x = np.linspace(self.x_min, self.x_max, self.num_points)
        self.dx = self.x[1] - self.x[0]

    # -- core ---------------------------------------------------------------

    def _interior(self):
        """Mask of unknowns: interior points where V is finite."""
        with np.errstate(all="ignore"):
            V = np.asarray(self.potential.evaluate(self.x), dtype=float)
            if self.subsample > 1:
                offs = (np.arange(self.subsample) + 0.5) / self.subsample - 0.5
                Vs = np.asarray(self.potential.evaluate(
                    self.x[:, None] + offs[None, :] * self.dx), dtype=float)
                V = np.where(np.isfinite(V), Vs.mean(axis=1), V)
        mask = np.isfinite(V)
        mask[0] = mask[-1] = False
        return V, mask

    def solve(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        energies : ndarray (k,)
            Ascending eigen-energies (J).
        wavefunctions : ndarray (num_points, k)
            Real, normalized (∫|ψ|²dx = 1) eigenfunctions; zero on walls.
            Sign convention: the first significant lobe is positive.
        """
        V, mask = self._interior()
        idx = np.flatnonzero(mask)
        if len(idx) < 3:
            raise ValueError("Too few interior grid points")
        # Contiguous runs only: a hard wall inside the domain splits it.
        breaks = np.flatnonzero(np.diff(idx) != 1)
        t = hbar**2 / (2 * self.mass * self.dx**2)
        k = min(self.num_states, len(idx) - 1)

        if self.order == 2:
            d = 2 * t + V[idx]
            e = np.full(len(idx) - 1, -t)
            e[breaks] = 0.0
            energies, vecs = eigh_tridiagonal(d, e, select="i", select_range=(0, k - 1))
        else:
            energies, vecs = self._solve_order4(V[idx], breaks, t, k)
        psi = np.zeros((self.num_points, k))
        psi[idx] = vecs
        psi /= np.sqrt(np.sum(psi**2, axis=0) * self.dx)
        for j in range(k):
            col = psi[:, j]
            first_big = np.flatnonzero(np.abs(col) > 0.1 * np.max(np.abs(col)))[0]
            if col[first_big] < 0:
                psi[:, j] = -col
        self._cache = (energies, psi)
        return energies, psi

    @staticmethod
    def _solve_order4(V, breaks, t, k):
        """Lowest k eigenpairs of the 5-point (O(h⁴)) Hamiltonian."""
        n = len(V)
        c0, c1, c2 = 30 / 12, -16 / 12, 1 / 12  # (-d²/dx²)·h² stencil
        band = np.zeros((3, n))  # lower banded storage: band[i-j, j] = H[i, j]
        band[0] = c0 * t + V
        band[1, :-1] = c1 * t
        band[2, :-2] = c2 * t
        band[1, breaks] = 0.0
        for b in breaks:  # sever second-neighbour couplings across internal walls
            if b >= 1:
                band[2, b - 1] = 0.0
            if b < n - 2:
                band[2, b] = 0.0
        # Antisymmetric continuation ψ(wall - h) = -ψ(wall + h) at every wall
        first = np.r_[0, breaks + 1]
        last = np.r_[breaks, n - 1]
        band[0, first] -= c2 * t
        band[0, last] -= c2 * t

        if n <= 1500:  # dense banded LAPACK: exact and fast at this size
            return eig_banded(band, lower=True, select="i", select_range=(0, k - 1))

        # Large grids: shift-invert Lanczos, shifted just below the spectrum
        # estimated from the (cheap, exact) second-order tridiagonal problem.
        e2 = np.full(n - 1, -t)
        e2[breaks] = 0.0
        est = eigh_tridiagonal(2 * t + V, e2, select="i", select_range=(0, k - 1),
                               eigvals_only=True)
        spread = max(est[-1] - est[0], 1e-3 * abs(est[0]), 1e-300)
        sigma = est[0] - 0.5 * spread
        H = diags([band[2, :-2], band[1, :-1], band[0], band[1, :-1], band[2, :-2]],
                  [-2, -1, 0, 1, 2], format="csc")
        kk = min(k + 2, n - 2)
        # A fixed starting vector makes the result reproducible: with ``v0=None`` ARPACK draws one from an
        # internal generator whose state carries over between calls, so repeated solves differed at noise level.
        v0 = np.random.default_rng(0).standard_normal(H.shape[0])
        vals, vecs = eigsh(H, k=kk, sigma=sigma, which="LM", v0=v0)
        order = np.argsort(vals)[:k]
        return vals[order], vecs[:, order]

    def _solution(self):
        return self._cache if self._cache is not None else self.solve()

    # -- analysis -----------------------------------------------------------

    def energy_analytic(self, n: int) -> float:
        """Exact energy from the potential (using this solver's mass), else NaN."""
        return self.potential.energy_analytic(n, mass=self.mass)

    def probability_density(self, wavefunction: np.ndarray) -> np.ndarray:
        """``|psi|^2`` on the grid."""
        return np.abs(wavefunction) ** 2

    def expectation(self, values: np.ndarray, wavefunction: np.ndarray) -> float:
        """``⟨ψ|f(x)|ψ⟩`` for a function sampled on the grid."""
        return float(np.sum(np.abs(wavefunction) ** 2 * values) * self.dx)

    def position_uncertainty(self, wavefunction: np.ndarray) -> float:
        """Standard deviation of position, in metres, for a grid wavefunction."""
        mx = self.expectation(self.x, wavefunction)
        return float(np.sqrt(max(self.expectation(self.x**2, wavefunction) - mx**2, 0.0)))

    def momentum_uncertainty(self, wavefunction: np.ndarray) -> float:
        """Δp for a real bound state (⟨p⟩ = 0): ``ħ sqrt(∫|ψ'|²dx)``."""
        dpsi = np.gradient(wavefunction, self.dx)
        return float(hbar * np.sqrt(np.sum(np.abs(dpsi) ** 2) * self.dx))

    # -- plotting -----------------------------------------------------------

    def plot(self, ax=None, show: bool = True, num_states: int = 3):
        """Plot potential and the lowest wavefunctions offset by their energies."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 6))
        energies, psi = self._solution()
        num_states = min(num_states, psi.shape[1])
        E_top = energies[num_states - 1]
        E_span = max(E_top - energies[0], abs(E_top)) or 1.0
        scale = 0.4 * E_span / max(np.max(np.abs(psi[:, :num_states])), 1e-300)

        V = np.asarray(self.potential.evaluate(self.x), dtype=float)
        V_plot = np.where(np.isfinite(V), V, np.nan)
        ax.plot(self.x, np.clip(V_plot, None, E_top + E_span), color="0.4", lw=1.5,
                label="V(x)")
        colors = plt.cm.viridis(np.linspace(0, 0.85, num_states))
        for i in range(num_states):
            ax.axhline(energies[i], color=colors[i], ls="--", lw=0.8, alpha=0.5)
            ax.plot(self.x, energies[i] + scale * psi[:, i], color=colors[i], lw=2,
                    label=f"n={i}: E={energies[i]:.3e} J")
        ax.set_xlabel("Position x (m)")
        ax.set_ylabel("Energy (J)  /  ψ (offset, scaled)")
        ax.set_title(f"1D Schrödinger: {self.potential.name()}")
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(alpha=0.3)
        if show:
            plt.show()
        return ax
