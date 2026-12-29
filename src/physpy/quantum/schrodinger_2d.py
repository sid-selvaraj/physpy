"""
physpy.quantum.schrodinger_2d
=============================
2D time-independent Schrödinger equation, ``-ħ²/(2m) ∇²ψ + V(x, y) ψ = E ψ``.

Finite differences on a rectangular grid whose outer edge is a hard wall
(ψ = 0, imposed exactly via interior unknowns). Grid points where ``V`` is
``+inf`` are removed too, so arbitrary hard-wall shapes (circles, stadiums,
...) are supported. The sparse Hamiltonian is real-symmetric, and the
lowest states are found with shift-invert Lanczos (``eigsh``) — robust and
fast compared with ARPACK's ``which='SM'`` mode.

Arrays follow NumPy's image convention: ``V`` and each wavefunction have
shape ``(Ny, Nx)``, row index = y, column index = x.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable

import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh
from scipy.special import jn_zeros

from physpy.constants import hbar, m_electron


class Potential2D:
    """Base class for 2D potentials. ``evaluate`` returns shape ``(len(y), len(x))``."""

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def name(self) -> str:
        raise NotImplementedError

    def is_separable(self) -> bool:
        """True if V(x, y) = Vx(x) + Vy(y), so levels are sums of 1D levels."""
        return False

    def energy_analytic(self, nx: int, ny: int, mass: float = m_electron) -> float:
        """Exact level for quantum numbers ``(nx, ny)`` where known; NaN otherwise."""
        return np.nan


class ParticleInBox2D(Potential2D):
    """Rectangular infinite well ``[0, Lx] × [0, Ly]`` (solve on exactly that domain).

    ``E = π²ħ²/(2m) (nx²/Lx² + ny²/Ly²)``, ``nx, ny ≥ 1``.
    """

    def __init__(self, Lx: float, Ly: float):
        self.Lx, self.Ly = Lx, Ly

    def evaluate(self, x, y):
        return np.zeros((len(y), len(x)))

    def name(self) -> str:
        return f"2D Particle in a Box ({self.Lx * 1e9:.2f} nm × {self.Ly * 1e9:.2f} nm)"

    def is_separable(self) -> bool:
        """Always True: the box potential is separable."""
        return True

    def energy_analytic(self, nx: int, ny: int, mass: float = m_electron) -> float:
        """Exact level ``(pi^2 hbar^2 / 2m)(nx^2/Lx^2 + ny^2/Ly^2)``; ``nx, ny`` start at 1."""
        return (np.pi**2 * hbar**2 / (2 * mass)) * (nx**2 / self.Lx**2 + ny**2 / self.Ly**2)

    def spectrum(self, count: int, mass: float = m_electron) -> np.ndarray:
        """The lowest ``count`` exact levels (with degeneracies)."""
        n = int(np.ceil(np.sqrt(count))) + 3
        E = sorted(self.energy_analytic(i, j, mass) for i in range(1, n + 1) for j in range(1, n + 1))
        return np.array(E[:count])


class HarmonicOscillator2D(Potential2D):
    """Isotropic oscillator ``½mω²(x² + y²)``; ``E = ħω(nx + ny + 1)``."""

    def __init__(self, omega: float, mass: float = m_electron):
        self.omega, self.mass = omega, mass

    def evaluate(self, x, y):
        X, Y = np.meshgrid(x, y)
        return 0.5 * self.mass * self.omega**2 * (X**2 + Y**2)

    def name(self) -> str:
        return f"2D Harmonic Oscillator (ω={self.omega:.2e} rad/s)"

    def is_separable(self) -> bool:
        """Always True: the isotropic oscillator is separable."""
        return True

    def energy_analytic(self, nx: int, ny: int, mass: float = m_electron) -> float:
        """Exact level ``hbar omega (nx + ny + 1)``; ``nx, ny`` start at 0."""
        return hbar * self.omega * (nx + ny + 1)

    def spectrum(self, count: int, mass: float = m_electron) -> np.ndarray:
        """Lowest ``count`` levels with degeneracies: ``hbar omega (N + 1)`` appears ``N + 1`` times."""
        E = []
        level = 0
        while len(E) < count:
            E += [hbar * self.omega * (level + 1)] * (level + 1)
            level += 1
        return np.array(E[:count])


class CircularWell2D(Potential2D):
    """
    Circular infinite well of radius ``R`` centred at ``(x0, y0)``.

    Not separable in Cartesian coordinates, so it exercises the general
    solver. Exact levels: ``E = ħ² j_{m,n}² / (2 m R²)`` with ``j_{m,n}`` the
    n-th zero of the Bessel function ``J_m``; states with ``m ≠ 0`` are
    doubly degenerate.
    """

    def __init__(self, R: float, x0: float = 0.0, y0: float = 0.0):
        self.R, self.x0, self.y0 = R, x0, y0

    def evaluate(self, x, y):
        X, Y = np.meshgrid(x, y)
        return np.where((X - self.x0) ** 2 + (Y - self.y0) ** 2 < self.R**2, 0.0, np.inf)

    def name(self) -> str:
        return f"Circular well (R={self.R * 1e9:.2f} nm)"

    def spectrum(self, count: int, mass: float = m_electron) -> np.ndarray:
        """Lowest ``count`` levels ``hbar^2 j_{m,k}^2 / (2 m R^2)`` from Bessel zeros; m > 0 levels are doubly degenerate."""
        levels = []
        for m in range(0, count + 1):
            for z in jn_zeros(m, count):
                E = hbar**2 * z**2 / (2 * mass * self.R**2)
                levels += [E] if m == 0 else [E, E]
        return np.sort(levels)[:count]


class CustomPotential2D(Potential2D):
    """User-defined ``func(x, y) -> V`` with output shape ``(len(y), len(x))``."""

    def __init__(self, func: Callable[[np.ndarray, np.ndarray], np.ndarray], name_str: str = "Custom2D"):
        self._func = func
        self._name = name_str

    def evaluate(self, x, y):
        return self._func(x, y)

    def name(self) -> str:
        return self._name


def _second_difference(n: int, h: float, order: int):
    """Sparse (-d²/dx²) on n interior points between hard walls."""
    if order == 2:
        return diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]) / h**2
    c0, c1, c2 = 30 / 12, -16 / 12, 1 / 12
    main = np.full(n, c0)
    main[[0, -1]] -= c2  # antisymmetric continuation through the wall
    return diags([np.full(n - 2, c2), np.full(n - 1, c1), main, np.full(n - 1, c1),
                  np.full(n - 2, c2)], [-2, -1, 0, 1, 2]) / h**2


@dataclass
class SchrodingerSolver2D:
    """
    Lowest eigenstates of the 2D time-independent Schrödinger equation.

    Parameters
    ----------
    potential : Potential2D
    x_range, y_range : (float, float)
        Rectangular domain; its boundary is a hard wall.
    num_points_x, num_points_y : int
        Grid points per axis, including the walls. Default 100.
    mass : float
        Particle mass (kg). Default: electron.
    num_states : int
        Number of lowest states. Default 5.
    order : {2, 4}
        Finite-difference order. Default 2. Order 4 pays off for smooth
        potentials on rectangles; curved hard walls are O(h) either way.

    Examples
    --------
    >>> box = ParticleInBox2D(Lx=1e-9, Ly=1e-9)
    >>> s = SchrodingerSolver2D(box, (0, 1e-9), (0, 1e-9), 60, 60, order=4)
    >>> E, psi = s.solve()
    >>> bool(abs(E[0] / box.energy_analytic(1, 1) - 1) < 1e-5)
    True
    """

    potential: Potential2D
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    num_points_x: int = 100
    num_points_y: int = 100
    mass: float = m_electron
    num_states: int = 5
    order: int = 2
    _cache: tuple | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.order not in (2, 4):
            raise ValueError("order must be 2 or 4")
        self.x = np.linspace(*self.x_range, self.num_points_x)
        self.y = np.linspace(*self.y_range, self.num_points_y)
        self.dx = self.x[1] - self.x[0]
        self.dy = self.y[1] - self.y[0]
        self.X, self.Y = np.meshgrid(self.x, self.y)
        with np.errstate(all="ignore"):
            self.V = np.asarray(self.potential.evaluate(self.x, self.y), dtype=float)
        if self.V.shape != (self.num_points_y, self.num_points_x):
            raise ValueError(f"potential.evaluate returned shape {self.V.shape}, expected "
                             f"{(self.num_points_y, self.num_points_x)} = (len(y), len(x))")

    def hamiltonian(self):
        """Sparse Hamiltonian on the allowed interior points, and their mask."""
        nx, ny = self.num_points_x - 2, self.num_points_y - 2
        c = hbar**2 / (2 * self.mass)
        Dx = _second_difference(nx, self.dx, self.order)
        Dy = _second_difference(ny, self.dy, self.order)
        # Flattened row-major (y slow, x fast): index = iy * nx + ix
        T = c * (kron(eye(ny), Dx) + kron(Dy, eye(nx)))
        V_in = self.V[1:-1, 1:-1]
        allowed = np.isfinite(V_in)
        keep = np.flatnonzero(allowed.ravel())
        H = (T + diags(np.where(allowed, V_in, 0.0).ravel())).tocsr()[keep][:, keep]
        mask = np.zeros_like(self.V, dtype=bool)
        mask[1:-1, 1:-1] = allowed
        return H.tocsc(), mask

    def solve(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        energies : ndarray (k,)
        wavefunctions : ndarray (Ny, Nx, k)
            Real, normalized so that ``Σ|ψ|² dx dy = 1``. Sign convention: the point of largest
            ``|ψ|`` is positive (degenerate states are arbitrary mixtures, so only the sign is fixed).
        """
        H, mask = self.hamiltonian()
        n = H.shape[0]
        k = min(self.num_states, n - 2)
        V_allowed = self.V[mask]
        # T is positive semi-definite, so min(V) is a strict lower bound for E.
        scale = max(np.ptp(V_allowed), hbar**2 / (2 * self.mass) * (1 / self.dx**2 + 1 / self.dy**2) * 1e-3)
        sigma = V_allowed.min() - 1e-3 * scale
        # Fixed starting vector: ARPACK's own random start depends on how many calls came before (reproducibility).
        v0 = np.random.default_rng(0).standard_normal(n)
        vals, vecs = eigsh(H, k=k, sigma=sigma, which="LM", v0=v0)
        order = np.argsort(vals)
        vals, vecs = vals[order], vecs[:, order]
        psi = np.zeros((self.num_points_y, self.num_points_x, k))
        psi[mask] = vecs
        psi /= np.sqrt(np.sum(psi**2, axis=(0, 1)) * self.dx * self.dy)
        for j in range(k):                                   # sign convention: the largest-|psi| point is positive
            flat = psi[:, :, j].ravel()
            if flat[np.argmax(np.abs(flat))] < 0:
                psi[:, :, j] = -psi[:, :, j]
        self._cache = (vals, psi)
        return vals, psi

    def _solution(self):
        return self._cache if self._cache is not None else self.solve()

    def energy_analytic(self, nx: int, ny: int) -> float:
        """Exact level of the attached potential for ``(nx, ny)``, using this solver's mass."""
        return self.potential.energy_analytic(nx, ny, mass=self.mass)

    def probability_density(self, wavefunction_2d: np.ndarray) -> np.ndarray:
        """``|psi|^2`` on the (y, x) grid."""
        return np.abs(wavefunction_2d) ** 2

    def plot(self, ax=None, show: bool = True, state_idx: int = 0):
        """Probability density of one eigenstate (2D map + 3D surface)."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig = plt.figure(figsize=(14, 5))
            ax1 = fig.add_subplot(121)
            ax2 = fig.add_subplot(122, projection="3d")
        else:
            ax1, ax2 = ax if isinstance(ax, tuple) else (ax, None)
        energies, psi = self._solution()
        rho = self.probability_density(psi[:, :, state_idx])
        cf = ax1.contourf(self.X * 1e9, self.Y * 1e9, rho, levels=20, cmap="viridis")
        plt.colorbar(cf, ax=ax1, label="|ψ|²")
        ax1.set_xlabel("x (nm)")
        ax1.set_ylabel("y (nm)")
        ax1.set_title(f"State {state_idx}: E = {energies[state_idx]:.3e} J")
        ax1.set_aspect("equal")
        if ax2 is not None:
            ax2.plot_surface(self.X * 1e9, self.Y * 1e9, rho, cmap="viridis", linewidth=0)
            ax2.set_xlabel("x (nm)")
            ax2.set_ylabel("y (nm)")
            ax2.set_zlabel("|ψ|²")
        if show:
            plt.tight_layout()
            plt.show()
        return (ax1, ax2) if ax2 is not None else ax1
