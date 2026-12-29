"""The heat (diffusion) equation ``u_t = alpha (u_xx [+ u_yy]) + s`` by the theta method.

Space is discretised with the second-order centred stencil; time with the theta scheme

    (I - theta dt alpha L) u^{n+1} = (I + (1 - theta) dt alpha L) u^n + dt (theta s^{n+1} + (1 - theta) s^n)

``theta = 1/2`` is Crank-Nicolson (second order, unconditionally stable, but it rings on rough data);
``theta = 1`` is backward Euler (first order, unconditionally stable and monotone). The matrix on the left is
constant, so it is LU-factorised once and reused every step.

Boundaries (1D: ``left`` and ``right``; 2D: ``left``, ``right``, ``bottom``, ``top``):

* ``("dirichlet", value)`` fixes ``u``; ``value`` may be a number or a function of time.
* ``("neumann", flux)`` fixes ``du/dx`` (outward-pointing positive derivative convention is *not* used: it
  is the plain derivative in the +x direction); a ghost node makes the stencil second order. In 2D only the
  insulated case ``("neumann", 0.0)`` is supported.

With insulated ends the total heat (trapezoidal weights, i.e. half weight on boundary nodes) is conserved
to rounding error.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

Value = float | Callable[[float], float]
Boundary = tuple[str, Value]


def _value(v: Value, t: float) -> float:
    return float(v(t)) if callable(v) else float(v)


def _check_boundary(b: Boundary, name: str) -> tuple[str, Value]:
    if not (isinstance(b, tuple) and len(b) == 2 and b[0] in ("dirichlet", "neumann")):
        raise ValueError(f"{name} must be ('dirichlet', value) or ('neumann', flux)")
    return b


class HeatSolver1D:
    """Heat equation on ``[x_min, x_max]`` with ``num_points`` nodes.

    Examples
    --------
    >>> import numpy as np
    >>> s = HeatSolver1D(0.0, 1.0, 101, diffusivity=0.1)
    >>> out = s.solve(np.sin(np.pi * s.x), t_max=1.0, num_steps=100)
    >>> bool(abs(out["u"][-1, 50] - np.exp(-0.1 * np.pi**2)) < 1e-4)
    True
    """

    def __init__(self, x_min: float, x_max: float, num_points: int, diffusivity: float,
                 left: Boundary = ("dirichlet", 0.0), right: Boundary = ("dirichlet", 0.0)):
        if x_max <= x_min:
            raise ValueError("x_max must exceed x_min")
        if num_points < 3:
            raise ValueError("num_points must be at least 3")
        if diffusivity <= 0:
            raise ValueError("diffusivity must be positive")
        self.x_min, self.x_max, self.n = float(x_min), float(x_max), int(num_points)
        self.alpha = float(diffusivity)
        self.left = _check_boundary(left, "left")
        self.right = _check_boundary(right, "right")
        self.x = np.linspace(x_min, x_max, self.n)
        self.h = float(self.x[1] - self.x[0])
        self._L = self._laplacian()
        w = np.full(self.n, self.h)
        w[[0, -1]] *= 0.5
        self.weights = w                                    # trapezoid weights for integrals

    def _laplacian(self) -> sparse.csr_matrix:
        n, h = self.n, self.h
        L = sparse.diags([np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="lil") / h**2
        if self.left[0] == "neumann":                        # ghost node: u_{-1} = u_1 - 2 h g
            L[0, 1] = 2.0 / h**2
        if self.right[0] == "neumann":                       # ghost node: u_{N} = u_{N-2} + 2 h g
            L[n - 1, n - 2] = 2.0 / h**2
        return L.tocsr()

    def _boundary_source(self, t: float) -> np.ndarray:
        """Constant part of ``u_xx`` at the Neumann ends (from the ghost-node fluxes)."""
        b = np.zeros(self.n)
        if self.left[0] == "neumann":
            b[0] = -2.0 * _value(self.left[1], t) / self.h
        if self.right[0] == "neumann":
            b[-1] = 2.0 * _value(self.right[1], t) / self.h
        return b

    def total_heat(self, u) -> float:
        """``integral u dx`` by the trapezoid rule."""
        return float(np.sum(self.weights * np.asarray(u, dtype=float)))

    def steady_state(self, source=None) -> np.ndarray:
        """Solve ``alpha u_xx + s = 0`` with the boundary conditions (time-dependent values taken at t = 0).

        Needs at least one Dirichlet end (a pure-Neumann problem has no unique steady state).
        """
        if self.left[0] == "neumann" and self.right[0] == "neumann":
            raise ValueError("steady state is not unique with two Neumann ends")
        s = np.zeros(self.n) if source is None else np.broadcast_to(np.asarray(source, float), (self.n,)).copy()
        A = (self.alpha * self._L).tolil()
        rhs = -(s + self.alpha * self._boundary_source(0.0))
        for i, (kind, val) in ((0, self.left), (self.n - 1, self.right)):
            if kind == "dirichlet":
                A[i, :] = 0.0
                A[i, i] = 1.0
                rhs[i] = _value(val, 0.0)
        return splu(A.tocsc()).solve(rhs)

    def solve(self, u0, t_max: float, num_steps: int, source=None, theta: float = 0.5,
              save_every: int = 1) -> dict:
        """Advance ``u0`` to ``t_max`` in ``num_steps`` steps.

        ``source`` is None, an array ``s(x)``, or a function ``s(x, t)``. Returns ``t`` and ``u`` (frames x nodes);
        frames are saved every ``save_every`` steps and always include the first and last.
        """
        u = np.asarray(u0, dtype=float).copy()
        if u.shape != (self.n,):
            raise ValueError(f"u0 must have shape ({self.n},)")
        if t_max <= 0 or num_steps < 1 or save_every < 1:
            raise ValueError("t_max > 0, num_steps >= 1 and save_every >= 1 required")
        if not 0.5 <= theta <= 1.0:
            raise ValueError("theta must lie in [1/2, 1] (unconditionally stable range)")
        dt = t_max / num_steps
        n, a = self.n, self.alpha
        I = sparse.identity(n, format="csr")
        A = (I - theta * dt * a * self._L).tolil()
        B = (I + (1 - theta) * dt * a * self._L).tolil()
        dirichlet = [(i, val) for i, (kind, val) in ((0, self.left), (n - 1, self.right)) if kind == "dirichlet"]
        for i, _ in dirichlet:
            A[i, :] = 0.0
            A[i, i] = 1.0
            B[i, :] = 0.0
        lu = splu(A.tocsc())
        B = B.tocsr()

        def src(t):
            if source is None:
                return 0.0
            return source(self.x, t) if callable(source) else np.asarray(source, dtype=float)

        for i, val in dirichlet:                             # honour the boundary value at t = 0
            u[i] = _value(val, 0.0)
        frames, times = [u.copy()], [0.0]
        for step in range(1, num_steps + 1):
            t0, t1 = (step - 1) * dt, step * dt
            rhs = B @ u + dt * (theta * (src(t1) + a * self._boundary_source(t1))
                                + (1 - theta) * (src(t0) + a * self._boundary_source(t0)))
            for i, val in dirichlet:
                rhs[i] = _value(val, t1)
            u = lu.solve(rhs)
            if step % save_every == 0 or step == num_steps:
                frames.append(u.copy())
                times.append(t1)
        return {"t": np.array(times), "u": np.array(frames)}

    def plot(self, result: dict, ax=None, show: bool = True, num_curves: int = 6):
        """Profiles ``u(x)`` at evenly spaced saved times."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))
        picks = np.unique(np.linspace(0, len(result["t"]) - 1, num_curves).astype(int))
        colors = plt.cm.plasma(np.linspace(0, 0.85, len(picks)))
        for i, c in zip(picks, colors):
            ax.plot(self.x, result["u"][i], color=c, label=f"t = {result['t'][i]:.3g}")
        ax.set_xlabel("x")
        ax.set_ylabel("u")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        if show:
            plt.show()
        return ax


class HeatSolver2D:
    """Heat equation on a rectangle with ``nx`` by ``ny`` nodes; fields have shape ``(ny, nx)``.

    Sides are ``left``/``right`` (x = const) and ``bottom``/``top`` (y = const). Where two Dirichlet sides meet,
    the corner takes the value of the later side in the order left, right, bottom, top.
    """

    SIDES = ("left", "right", "bottom", "top")

    def __init__(self, x_range, y_range, nx: int, ny: int, diffusivity: float, left: Boundary = ("dirichlet", 0.0),
                 right: Boundary = ("dirichlet", 0.0), bottom: Boundary = ("dirichlet", 0.0),
                 top: Boundary = ("dirichlet", 0.0)):
        if nx < 3 or ny < 3:
            raise ValueError("need at least 3 nodes per axis")
        if diffusivity <= 0:
            raise ValueError("diffusivity must be positive")
        (x0, x1), (y0, y1) = x_range, y_range
        if x1 <= x0 or y1 <= y0:
            raise ValueError("ranges must be increasing")
        self.nx, self.ny, self.alpha = int(nx), int(ny), float(diffusivity)
        self.bc = {}
        for name, b in zip(self.SIDES, (left, right, bottom, top)):
            kind, val = _check_boundary(b, name)
            if kind == "neumann" and (callable(val) or val != 0.0):
                raise ValueError("2D supports only insulated Neumann sides: ('neumann', 0.0)")
            self.bc[name] = (kind, val)
        self.x, self.y = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
        self.hx, self.hy = float(self.x[1] - self.x[0]), float(self.y[1] - self.y[0])
        self.X, self.Y = np.meshgrid(self.x, self.y)
        wx = np.full(nx, self.hx)
        wx[[0, -1]] *= 0.5
        wy = np.full(ny, self.hy)
        wy[[0, -1]] *= 0.5
        self.weights = np.outer(wy, wx)
        self._L = self._laplacian()

    @staticmethod
    def _d2(n: int, h: float, neumann_lo: bool, neumann_hi: bool) -> sparse.csr_matrix:
        D = sparse.diags([np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="lil") / h**2
        if neumann_lo:
            D[0, 1] = 2.0 / h**2
        if neumann_hi:
            D[n - 1, n - 2] = 2.0 / h**2
        return D.tocsr()

    def _laplacian(self) -> sparse.csr_matrix:
        Dx = self._d2(self.nx, self.hx, self.bc["left"][0] == "neumann", self.bc["right"][0] == "neumann")
        Dy = self._d2(self.ny, self.hy, self.bc["bottom"][0] == "neumann", self.bc["top"][0] == "neumann")
        return (sparse.kron(sparse.identity(self.ny), Dx) + sparse.kron(Dy, sparse.identity(self.nx))).tocsr()

    def _dirichlet_nodes(self):
        """List of ``(flat_indices, side)``; later sides override earlier ones at corners."""
        nx, ny = self.nx, self.ny
        grid = np.arange(nx * ny).reshape(ny, nx)
        parts = {"left": grid[:, 0], "right": grid[:, -1], "bottom": grid[0, :], "top": grid[-1, :]}
        return [(parts[s], s) for s in self.SIDES if self.bc[s][0] == "dirichlet"]

    def total_heat(self, u) -> float:
        """``integral u dA`` by the 2D trapezoid rule."""
        return float(np.sum(self.weights * np.asarray(u, dtype=float)))

    def solve(self, u0, t_max: float, num_steps: int, source=None, theta: float = 0.5, save_every: int = 1) -> dict:
        """Advance ``u0`` (shape ``(ny, nx)``); ``source`` is None, an array, or ``s(X, Y, t)``. Returns ``t``, ``u`` (frames, ny, nx)."""
        u = np.asarray(u0, dtype=float).copy()
        if u.shape != (self.ny, self.nx):
            raise ValueError(f"u0 must have shape ({self.ny}, {self.nx})")
        if t_max <= 0 or num_steps < 1 or save_every < 1:
            raise ValueError("t_max > 0, num_steps >= 1 and save_every >= 1 required")
        if not 0.5 <= theta <= 1.0:
            raise ValueError("theta must lie in [1/2, 1] (unconditionally stable range)")
        dt, a, N = t_max / num_steps, self.alpha, self.nx * self.ny
        I = sparse.identity(N, format="csr")
        A = (I - theta * dt * a * self._L).tolil()
        B = (I + (1 - theta) * dt * a * self._L).tolil()
        fixed = self._dirichlet_nodes()
        for idx, _ in fixed:
            for i in idx:
                A[i, :] = 0.0
                A[i, i] = 1.0
                B[i, :] = 0.0
        lu, B = splu(A.tocsc()), B.tocsr()

        def src(t):
            if source is None:
                return np.zeros(N)
            s = source(self.X, self.Y, t) if callable(source) else source
            return np.broadcast_to(np.asarray(s, dtype=float), (self.ny, self.nx)).ravel()

        def apply_dirichlet(vec, t):
            for idx, side in fixed:
                vec[idx] = _value(self.bc[side][1], t)

        flat = u.ravel().copy()
        apply_dirichlet(flat, 0.0)
        frames, times = [flat.reshape(self.ny, self.nx).copy()], [0.0]
        for step in range(1, num_steps + 1):
            t0, t1 = (step - 1) * dt, step * dt
            rhs = B @ flat + dt * (theta * src(t1) + (1 - theta) * src(t0))
            apply_dirichlet(rhs, t1)
            flat = lu.solve(rhs)
            if step % save_every == 0 or step == num_steps:
                frames.append(flat.reshape(self.ny, self.nx).copy())
                times.append(t1)
        return {"t": np.array(times), "u": np.array(frames)}

    def plot(self, result: dict, frame: int = -1, ax=None, show: bool = True):
        """Filled contour of one saved frame."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 5))
        cf = ax.contourf(self.X, self.Y, result["u"][frame], levels=20, cmap="inferno")
        plt.colorbar(cf, ax=ax, label="u")
        ax.set_title(f"t = {result['t'][frame]:.3g}")
        ax.set_aspect("equal")
        if show:
            plt.show()
        return ax
