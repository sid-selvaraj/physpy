"""
physpy.mechanics.nbody
======================
Gravitational N-body dynamics.

Accelerations are computed for all pairs at once with NumPy broadcasting
(O(N²) work, no Python loops)::

    a_i = G Σ_j m_j (r_j - r_i) / (|r_j - r_i|² + ε²)^{3/2}

where ``ε`` is an optional Plummer softening length. Three integrators:

``'dop853'``     adaptive 8th-order Runge-Kutta (SciPy). Very accurate per
                 orbit, but not symplectic: energy errors slowly accumulate.
``'leapfrog'``   kick-drift-kick (velocity Verlet). 2nd order, symplectic and
                 time-reversible: the energy error stays *bounded* forever.
``'yoshida4'``   4th-order symplectic composition of three leapfrog steps.

For long integrations (many orbits) prefer a symplectic method.

Validation helpers build exact initial conditions: :func:`two_body_orbit`
(a Kepler ellipse), :func:`lagrange_triangle` (equilateral rotating
solution) and :func:`figure_eight` (the Chenciner–Montgomery choreography).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from physpy.constants import G_grav


@dataclass
class Body:
    """A point mass with position (m) and velocity (m/s), 3-vectors."""

    mass: float
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    name: str = ""

    def __post_init__(self):
        self.position = np.array(self.position, dtype=float).reshape(3)
        self.velocity = np.array(self.velocity, dtype=float).reshape(3)
        if self.mass <= 0:
            raise ValueError("Body mass must be positive")


class NBodySolver:
    """
    Integrates Newtonian gravity for a list of :class:`Body` objects.

    Parameters
    ----------
    bodies : list[Body]
    softening : float
        Plummer softening length ε (m). 0 gives exact Newtonian gravity.
    G : float
        Gravitational constant. Default: SI value; pass ``G=1`` for
        dimensionless problems.

    Examples
    --------
    >>> sun = Body(1.989e30)
    >>> earth = Body(5.972e24, [1.496e11, 0, 0], [0, 29780, 0])
    >>> s = NBodySolver([sun, earth])
    >>> sol = s.solve(t_max=3.156e7, num_steps=2000, method="yoshida4")
    >>> bool(abs(sol["energy"][-1] / sol["energy"][0] - 1) < 1e-9)
    True
    """

    METHODS = ("dop853", "leapfrog", "yoshida4")

    def __init__(self, bodies: list[Body], softening: float = 0.0, G: float = G_grav):
        if not bodies:
            raise ValueError("Need at least one body")
        self.bodies = bodies
        self.softening = float(softening)
        self.G = float(G)
        self.N = len(bodies)
        self.masses = np.array([b.mass for b in bodies])

    # -- physics ----------------------------------------------------------------

    def accelerations(self, positions: np.ndarray) -> np.ndarray:
        """Gravitational accelerations, shape (N, 3), for positions (N, 3)."""
        dr = positions[None, :, :] - positions[:, None, :]       # r_j - r_i
        r2 = np.einsum("ijk,ijk->ij", dr, dr) + self.softening**2
        np.fill_diagonal(r2, np.inf)
        inv_r3 = r2**-1.5
        return self.G * np.einsum("ij,j,ijk->ik", inv_r3, self.masses, dr)

    def kinetic_energy(self, velocities: np.ndarray) -> float:
        """Total kinetic energy ``sum(m v^2 / 2)`` for the given (N, 3) velocities."""
        return float(0.5 * np.sum(self.masses * np.sum(velocities**2, axis=1)))

    def potential_energy(self, positions: np.ndarray) -> float:
        """``-Σ_{i<j} G m_i m_j / sqrt(r_ij² + ε²)`` (consistent with the forces)."""
        i, j = np.triu_indices(self.N, k=1)
        r = np.sqrt(np.sum((positions[j] - positions[i]) ** 2, axis=1) + self.softening**2)
        return float(-self.G * np.sum(self.masses[i] * self.masses[j] / r))

    def total_energy(self, positions: np.ndarray, velocities: np.ndarray) -> float:
        """Kinetic plus (softened) potential energy, J."""
        return self.kinetic_energy(velocities) + self.potential_energy(positions)

    def total_momentum(self, velocities: np.ndarray) -> np.ndarray:
        """``Σ m_i v_i``."""
        return self.masses @ velocities

    def angular_momentum(self, positions: np.ndarray, velocities: np.ndarray) -> np.ndarray:
        """``Σ m_i r_i × v_i`` about the origin."""
        return np.sum(self.masses[:, None] * np.cross(positions, velocities), axis=0)

    def center_of_mass(self, positions: np.ndarray) -> np.ndarray:
        """Mass-weighted centre of the given (N, 3) positions."""
        return self.masses @ positions / self.masses.sum()

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        """``(positions, velocities)`` arrays of shape (N, 3) built from the bodies."""
        return (np.array([b.position for b in self.bodies]),
                np.array([b.velocity for b in self.bodies]))

    # -- integration --------------------------------------------------------------

    def _rhs(self, t, y):
        pos = y[: 3 * self.N].reshape(self.N, 3)
        vel = y[3 * self.N:]
        return np.concatenate([vel, self.accelerations(pos).ravel()])

    def _symplectic(self, pos, vel, dt, steps, coefficients):
        P = np.empty((steps + 1, self.N, 3))
        V = np.empty((steps + 1, self.N, 3))
        P[0], V[0] = pos, vel
        acc = self.accelerations(pos)
        for n in range(1, steps + 1):
            for w in coefficients:  # each w: one kick-drift-kick of size w·dt
                h = w * dt
                vel = vel + 0.5 * h * acc
                pos = pos + h * vel
                acc = self.accelerations(pos)
                vel = vel + 0.5 * h * acc
            P[n], V[n] = pos, vel
        return P, V

    def solve(self, t_max: float, num_steps: int = 100, method: str = "dop853",
              rtol: float = 1e-10) -> dict:
        """
        Integrate from ``t = 0`` to ``t_max`` (s).

        Parameters
        ----------
        num_steps : int
            Output intervals. For the symplectic methods this is also the
            number of fixed integration steps (``dt = t_max/num_steps``).
        method : {'dop853', 'leapfrog', 'yoshida4'}
        rtol : float
            Relative tolerance for ``'dop853'``.

        Returns
        -------
        dict with ``t`` (num_steps + 1), ``positions`` and ``velocities``
        (num_steps + 1, N, 3), and ``energy`` (num_steps + 1).
        """
        if method not in self.METHODS:
            raise ValueError(f"method must be one of {self.METHODS}")
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        pos0, vel0 = self.initial_state()
        t = np.linspace(0.0, t_max, num_steps + 1)

        if method == "dop853":
            scale = max(np.max(np.abs(pos0)), 1.0)
            vscale = max(np.max(np.abs(vel0)), 1e-30)
            atol = np.concatenate([np.full(3 * self.N, rtol * scale),
                                   np.full(3 * self.N, rtol * vscale)])
            res = solve_ivp(self._rhs, (0.0, t_max), np.concatenate([pos0.ravel(), vel0.ravel()]),
                            method="DOP853", t_eval=t, rtol=rtol, atol=atol)
            if not res.success:
                raise RuntimeError(f"Integration failed: {res.message}")
            P = res.y[: 3 * self.N].T.reshape(-1, self.N, 3)
            V = res.y[3 * self.N:].T.reshape(-1, self.N, 3)
        else:
            dt = t_max / num_steps
            if method == "leapfrog":
                coeffs = (1.0,)
            else:  # Yoshida (1990) 4th-order composition
                cbrt2 = 2 ** (1 / 3)
                w1 = 1 / (2 - cbrt2)
                w0 = -cbrt2 / (2 - cbrt2)
                coeffs = (w1, w0, w1)
            P, V = self._symplectic(pos0, vel0, dt, num_steps, coeffs)

        energy = np.array([self.total_energy(p, v) for p, v in zip(P, V)])
        return {"t": t, "positions": P, "velocities": V, "energy": energy}

    # -- plotting -----------------------------------------------------------------

    def plot(self, solution: dict, ax=None, show: bool = True):
        """Trajectories projected on the x-y plane."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 7))
        P = solution["positions"]
        for k, b in enumerate(self.bodies):
            line, = ax.plot(P[:, k, 0], P[:, k, 1], lw=1.2, label=b.name or f"body {k}")
            ax.plot(P[-1, k, 0], P[-1, k, 1], "o", color=line.get_color())
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        if show:
            plt.show()
        return ax


# ---------------------------------------------------------------------------
# Orbital mechanics helpers
# ---------------------------------------------------------------------------


def orbital_elements(r_rel: np.ndarray, v_rel: np.ndarray, mu: float) -> dict:
    """
    Keplerian elements of a relative orbit with ``mu = G (m1 + m2)``.

    Returns semi-major axis ``a`` (negative for unbound orbits), eccentricity
    ``e``, specific energy, specific angular momentum ``h`` and, for bound
    orbits, the ``period``.
    """
    r_rel, v_rel = np.asarray(r_rel, float), np.asarray(v_rel, float)
    r = np.linalg.norm(r_rel)
    eps = 0.5 * v_rel @ v_rel - mu / r
    h = np.cross(r_rel, v_rel)
    e_vec = np.cross(v_rel, h) / mu - r_rel / r
    a = -mu / (2 * eps)
    out = {"a": a, "e": float(np.linalg.norm(e_vec)), "energy": eps,
           "h": float(np.linalg.norm(h))}
    if eps < 0:
        out["period"] = 2 * np.pi * np.sqrt(a**3 / mu)
    return out


def two_body_orbit(m1: float, m2: float, a: float, e: float = 0.0,
                   G: float = G_grav) -> list[Body]:
    """
    Two bodies on a Kepler ellipse (semi-major axis ``a`` of the relative
    orbit, eccentricity ``e``), starting at periapsis, in the centre-of-mass
    frame with orbital angular momentum along +z.
    """
    if not 0 <= e < 1:
        raise ValueError("Eccentricity must be in [0, 1) for a bound orbit")
    mu = G * (m1 + m2)
    r_p = a * (1 - e)
    v_p = np.sqrt(mu * (1 + e) / (a * (1 - e)))
    M = m1 + m2
    return [
        Body(m1, [-m2 / M * r_p, 0, 0], [0, -m2 / M * v_p, 0]),
        Body(m2, [m1 / M * r_p, 0, 0], [0, m1 / M * v_p, 0]),
    ]


def lagrange_triangle(masses, side: float, G: float = G_grav) -> list[Body]:
    """
    Lagrange's equilateral solution: three masses at the corners of a
    triangle of side ``side`` rotating rigidly about their centre of mass
    with ``ω² = G (m1 + m2 + m3) / side³``.
    """
    m = np.asarray(masses, float)
    corners = side / np.sqrt(3) * np.array(
        [[np.cos(a), np.sin(a), 0.0] for a in (np.pi / 2, np.pi / 2 + 2 * np.pi / 3,
                                               np.pi / 2 + 4 * np.pi / 3)])
    com = m @ corners / m.sum()
    corners -= com
    omega = np.sqrt(G * m.sum() / side**3)
    vel = omega * np.cross([0, 0, 1.0], corners)
    return [Body(mi, p, v) for mi, p, v in zip(m, corners, vel)]


def figure_eight() -> tuple[list[Body], float]:
    """
    The Chenciner–Montgomery figure-eight choreography (G = 1, unit masses).
    Returns ``(bodies, period)``; use ``NBodySolver(bodies, G=1)``.
    """
    x1 = np.array([0.97000436, -0.24308753, 0.0])
    v3 = np.array([-0.93240737, -0.86473146, 0.0])
    bodies = [Body(1.0, x1, -v3 / 2), Body(1.0, -x1, -v3 / 2), Body(1.0, [0, 0, 0], v3)]
    return bodies, 6.32591398
