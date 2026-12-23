"""
physpy.electromagnetism.laplace
===============================
2D electrostatic boundary-value problems: ``∇·(ε0 εr ∇V) = -ρ``.

The domain is a rectangle discretized with nodes on its edges. Each side
is either held at a fixed potential (Dirichlet) or insulating (zero
normal field, Neumann). Conductors of any shape can be held at fixed
potentials inside the domain, the permittivity may vary in space, and a
free charge density ``ρ`` may be given (Poisson's equation).

Discretization: finite volumes on the node-centred grid. Fluxes through
cell faces use the harmonic mean of the neighbouring permittivities, so
``D = εE`` is continuous across dielectric interfaces. The resulting
matrix is symmetric positive definite and is solved directly
(``scipy.sparse.linalg.spsolve``). Accuracy is O(h²) for smooth problems;
curved conductor surfaces are represented by grid "staircases" (O(h)).

Because the scheme conserves flux exactly, Gauss's law applied to the
nodes of a conductor gives its charge per unit length (the problem is
2D, i.e. invariant along z), and hence capacitances per unit length.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Union

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from physpy.constants import epsilon_0

Field2D = Union[float, np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]

_SIDES = ("left", "right", "bottom", "top")


@dataclass
class LaplaceSolver2D:
    """
    Electrostatic potential in a rectangle with conductors and dielectrics.

    Parameters
    ----------
    x_range, y_range : (float, float)
        Domain (m).
    nx, ny : int
        Nodes along x and y (including edges).
    boundary : dict
        Per side (``'left'``, ``'right'``, ``'bottom'``, ``'top'``): a number
        (fixed potential, V), a function of the edge coordinate returning V,
        or ``'neumann'`` (insulating edge, zero normal field). Sides not
        given are grounded (0 V).
    eps_r : float, array (ny, nx) or callable(X, Y)
        Relative permittivity at the nodes.
    rho : float, array (ny, nx) or callable(X, Y)
        Free charge density (C/m³).

    Examples
    --------
    >>> s = LaplaceSolver2D((0, 1), (0, 1), 41, 41,
    ...                     boundary={"top": 10.0, "left": "neumann", "right": "neumann"})
    >>> V = s.solve()
    >>> round(float(V[20, 7]), 9)   # halfway up: 5 V
    5.0
    """

    x_range: tuple[float, float]
    y_range: tuple[float, float]
    nx: int = 101
    ny: int = 101
    boundary: dict = field(default_factory=dict)
    eps_r: Field2D = 1.0
    rho: Field2D = 0.0

    def __post_init__(self):
        if self.nx < 3 or self.ny < 3:
            raise ValueError("Need at least 3 nodes per axis")
        unknown = set(self.boundary) - set(_SIDES)
        if unknown:
            raise ValueError(f"Unknown boundary side(s) {unknown}; use {_SIDES}")
        self.x = np.linspace(*self.x_range, self.nx)
        self.y = np.linspace(*self.y_range, self.ny)
        self.dx = self.x[1] - self.x[0]
        self.dy = self.y[1] - self.y[0]
        self.X, self.Y = np.meshgrid(self.x, self.y)
        self._eps = self._sample(self.eps_r)
        if np.any(self._eps <= 0):
            raise ValueError("eps_r must be positive")
        self._rho = self._sample(self.rho)
        self._fixed = np.zeros((self.ny, self.nx), dtype=bool)
        self._value = np.zeros((self.ny, self.nx))
        self._labels = -np.ones((self.ny, self.nx), dtype=int)  # conductor id per node
        self.conductors: list[dict] = []
        self.V: np.ndarray | None = None
        self._apply_edges()

    # -- setup ------------------------------------------------------------------

    def _sample(self, value: Field2D) -> np.ndarray:
        if callable(value):
            out = np.asarray(value(self.X, self.Y), dtype=float)
        else:
            out = np.asarray(value, dtype=float)
        return np.broadcast_to(out, self.X.shape).astype(float)

    def _apply_edges(self):
        edges = {
            "left": (np.s_[:, 0], self.y),
            "right": (np.s_[:, -1], self.y),
            "bottom": (np.s_[0, :], self.x),
            "top": (np.s_[-1, :], self.x),
        }
        # Neumann sides first, so Dirichlet sides win at shared corners
        for side in sorted(_SIDES, key=lambda s: self.boundary.get(s, 0.0) != "neumann"):
            spec = self.boundary.get(side, 0.0)
            if isinstance(spec, str):
                if spec != "neumann":
                    raise ValueError(f"Boundary spec {spec!r} not understood")
                continue
            sl, coord = edges[side]
            self._fixed[sl] = True
            self._value[sl] = spec(coord) if callable(spec) else float(spec)

    def add_conductor(self, region: Callable[[np.ndarray, np.ndarray], np.ndarray] | np.ndarray,
                      potential: float, name: str | None = None) -> int:
        """
        Hold the nodes inside ``region`` (boolean mask or function of
        ``(X, Y)``) at ``potential`` volts. Returns the conductor's index.
        """
        mask = np.asarray(region(self.X, self.Y) if callable(region) else region, dtype=bool)
        if mask.shape != self.X.shape or not mask.any():
            raise ValueError("Conductor region must be a non-empty (ny, nx) mask")
        k = len(self.conductors)
        self._fixed[mask] = True
        self._value[mask] = potential
        self._labels[mask] = k
        self.conductors.append({"name": name or f"conductor {k}", "potential": float(potential),
                                "mask": mask})
        self.V = None
        return k

    # -- assembly and solution --------------------------------------------------------

    def _faces(self):
        """Face conductances G (ε0 εr_face · face length / spacing) for x and y faces."""
        e = self._eps
        wy = np.full(self.ny, self.dy)
        wy[[0, -1]] *= 0.5
        wx = np.full(self.nx, self.dx)
        wx[[0, -1]] *= 0.5
        ex = 2 * e[:, :-1] * e[:, 1:] / (e[:, :-1] + e[:, 1:])     # harmonic mean
        ey = 2 * e[:-1, :] * e[1:, :] / (e[:-1, :] + e[1:, :])
        Gx = epsilon_0 * ex * wy[:, None] / self.dx    # between (j, i) and (j, i+1)
        Gy = epsilon_0 * ey * wx[None, :] / self.dy    # between (j, i) and (j+1, i)
        area = wy[:, None] * wx[None, :]
        return Gx, Gy, area

    def _operator(self):
        """Symmetric matrix L with (L V)_P = Σ_f G_f (V_P - V_nb) on all nodes."""
        ny, nx = self.ny, self.nx
        idx = np.arange(nx * ny).reshape(ny, nx)
        Gx, Gy, area = self._faces()
        rows, cols, vals = [], [], []
        for a, b, g in ((idx[:, :-1], idx[:, 1:], Gx), (idx[:-1, :], idx[1:, :], Gy)):
            a, b, g = a.ravel(), b.ravel(), g.ravel()
            rows += [a, b, a, b]
            cols += [a, b, b, a]
            vals += [g, g, -g, -g]
        L = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(nx * ny, nx * ny)).tocsr()
        return L, area

    def solve(self) -> np.ndarray:
        """Solve for the potential; returns ``V`` with shape ``(ny, nx)``."""
        L, area = self._operator()
        fixed = self._fixed.ravel()
        if not fixed.any():
            raise ValueError("Problem is singular: no fixed potential anywhere "
                             "(all sides Neumann and no conductors)")
        free = ~fixed
        b = (self._rho * area).ravel()
        Vf = self._value.ravel()
        rhs = b[free] - L[free][:, fixed] @ Vf[fixed]
        V = Vf.copy()
        V[free] = spsolve(L[free][:, free].tocsc(), rhs)
        self.V = V.reshape(self.ny, self.nx)
        self._L, self._area = L, area
        return self.V

    def _solution(self):
        return self.V if self.V is not None else self.solve()

    # -- derived quantities --------------------------------------------------------

    def electric_field(self) -> tuple[np.ndarray, np.ndarray]:
        """``E = -∇V`` (V/m) on the nodes (second-order differences)."""
        V = self._solution()
        dVdy, dVdx = np.gradient(V, self.dy, self.dx)
        return -dVdx, -dVdy

    def node_charges(self) -> np.ndarray:
        """
        Free charge per unit length (C/m) attributed to each node by the
        discrete Gauss's law, ``Q_P = Σ_f G_f (V_P - V_nb)``. On free nodes
        this equals the imposed ``ρ·area``; on fixed nodes it is the induced
        surface charge.
        """
        V = self._solution()
        return (self._L @ V.ravel()).reshape(self.ny, self.nx)

    def conductor_charge(self, k: int) -> float:
        """Charge per unit length (C/m) on conductor ``k``."""
        return float(self.node_charges()[self.conductors[k]["mask"]].sum())

    def capacitance(self, k: int, reference: float = 0.0) -> float:
        """
        Capacitance per unit length (F/m) of conductor ``k`` relative to
        everything held at ``reference`` volts, ``C' = Q / (V_k - V_ref)``.
        """
        dV = self.conductors[k]["potential"] - reference
        if dV == 0:
            raise ValueError("Conductor is at the reference potential")
        return self.conductor_charge(k) / dV

    def energy(self) -> float:
        """Electrostatic energy per unit length, ``½ Vᵀ L V`` (J/m)."""
        V = self._solution().ravel()
        return float(0.5 * np.sum(V * (self._L @ V)))

    # -- plotting ---------------------------------------------------------------------

    def plot(self, ax=None, show: bool = True, levels: int = 25, streamlines: bool = True):
        """Equipotentials, field lines and conductor outlines."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 6))
        V = self._solution()
        cf = ax.contourf(self.X, self.Y, V, levels=levels, cmap="RdBu_r")
        ax.contour(self.X, self.Y, V, levels=levels, colors="k", linewidths=0.3, alpha=0.5)
        plt.colorbar(cf, ax=ax, label="V (volts)")
        if streamlines:
            Ex, Ey = self.electric_field()
            ax.streamplot(self.x, self.y, Ex, Ey, color="0.2", density=1.2, linewidth=0.6,
                          arrowsize=0.7)
        for c in self.conductors:
            ax.contour(self.X, self.Y, c["mask"].astype(float), levels=[0.5], colors="k",
                       linewidths=1.5)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        if show:
            plt.show()
        return ax
