"""
physpy.mechanics.kinematics
============================
Tools for kinematic simulation of moving bodies.

Currently implements 2D projectile motion from an optional launch height,
solved two ways:

- **Analytically**: the closed-form solution from introductory kinematics,
  valid only when air resistance is neglected.
- **Numerically**: by integrating the equations of motion with an
  8th-order Dormand-Prince scheme (``rtol=1e-10``). This supports quadratic
  air drag, and is structured so more forces (wind, the Magnus effect on a
  spinning ball, etc.) can be added later without changing the public
  interface. A purely vertical drop with drag has an exact solution
  (``v = v_t tanh(g t / v_t)``) that the test-suite compares against.

Design note
-----------
There is one class, ``Projectile``, whose behavior (drag on or off) is
controlled by a parameter rather than split across two classes. Physically,
drag is just another term in F = ma, not a different kind of object — the
code should mirror that.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.integrate import solve_ivp

from physpy.constants import g_earth


@dataclass
class Projectile:
    """
    A projectile launched in a uniform gravitational field, with optional
    quadratic air resistance. The ground is the plane ``y = 0``.

    Parameters
    ----------
    v0 : float
        Launch speed, m/s (non-negative).
    angle_deg : float
        Launch angle above the horizontal, degrees, in [-90, 90].
    mass : float, optional
        Mass of the projectile, kg. Only relevant when drag is enabled.
        Default 1.0 kg.
    drag_coefficient : float, optional
        Dimensionless drag coefficient C_d. Default 0.0 (no drag).
    cross_section_area : float, optional
        Cross-sectional area facing the direction of motion, m^2.
        Default 0.01 m^2 (roughly the frontal area of a baseball).
    air_density : float, optional
        Air density, kg/m^3. Default 1.225 (sea level, 15 C).
    gravity : float, optional
        Gravitational acceleration, m/s^2. Default Earth's g.
    height : float, optional
        Launch height above the ground, m. Default 0.

    Examples
    --------
    >>> p = Projectile(v0=20, angle_deg=45)
    >>> round(float(p.range_analytic()), 2)
    40.79
    """

    v0: float
    angle_deg: float
    mass: float = 1.0
    drag_coefficient: float = 0.0
    cross_section_area: float = 0.01
    air_density: float = 1.225
    gravity: float = g_earth
    height: float = 0.0

    _solution: dict | None = field(default=None, init=False, repr=False)
    _solution_key: tuple | None = field(default=None, init=False, repr=False)
    _apex_height: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self):
        if not self.v0 >= 0:
            raise ValueError("v0 must be non-negative")
        if not -90.0 <= self.angle_deg <= 90.0:
            raise ValueError("angle_deg must lie in [-90, 90]")
        for name in ("mass", "gravity"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        for name in ("drag_coefficient", "cross_section_area", "air_density", "height"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be non-negative")

    @property
    def angle_rad(self) -> float:
        """Launch angle in radians."""
        return np.radians(self.angle_deg)

    @property
    def vx0(self) -> float:
        """Initial horizontal velocity ``v0 cos(angle)``, m/s."""
        return self.v0 * np.cos(self.angle_rad)

    @property
    def vy0(self) -> float:
        """Initial vertical velocity ``v0 sin(angle)``, m/s."""
        return self.v0 * np.sin(self.angle_rad)

    @property
    def drag_constant(self) -> float:
        """k = rho C_d A / (2 m), so that the drag acceleration is ``-k |v| v``."""
        return 0.5 * self.air_density * self.drag_coefficient * self.cross_section_area / self.mass

    def terminal_velocity(self) -> float:
        """Speed at which drag balances weight, ``sqrt(g / k)``; ``inf`` without drag."""
        k = self.drag_constant
        return float("inf") if k == 0 else float(np.sqrt(self.gravity / k))

    # ---------------------------------------------------------------
    # Analytic (no-drag) solution — this is our "ground truth" check
    # ---------------------------------------------------------------

    def time_of_flight_analytic(self) -> float:
        """Total flight time, assuming no air resistance (positive root of y(t) = 0)."""
        g, vy, h = self.gravity, self.vy0, self.height
        return float((vy + np.sqrt(vy ** 2 + 2 * g * h)) / g)

    def range_analytic(self) -> float:
        """Horizontal range, assuming no air resistance."""
        return float(self.vx0 * self.time_of_flight_analytic())

    def max_height_analytic(self) -> float:
        """Maximum height above the ground, assuming no air resistance."""
        return float(self.height + max(self.vy0, 0.0) ** 2 / (2 * self.gravity))

    def impact_speed_analytic(self) -> float:
        """Speed at landing, assuming no air resistance (energy conservation)."""
        return float(np.sqrt(self.v0 ** 2 + 2 * self.gravity * self.height))

    def optimal_angle_analytic(self) -> float:
        """Launch angle (degrees) that maximises range without drag: ``atan(v0 / sqrt(v0^2 + 2 g h))``."""
        return float(np.degrees(np.arctan2(self.v0, np.sqrt(self.v0 ** 2 + 2 * self.gravity * self.height))))

    # ---------------------------------------------------------------
    # Numerical solution — supports drag
    # ---------------------------------------------------------------

    def _equations_of_motion(self, t, state):
        """
        state = [x, y, vx, vy]. Returns d(state)/dt.

        Quadratic drag opposes velocity:
            F_drag = -0.5 * rho * C_d * A * |v| * v
        """
        _, _, vx, vy = state
        drag_factor = self.drag_constant * np.hypot(vx, vy)
        return [vx, vy, -drag_factor * vx, -drag_factor * vy - self.gravity]

    @staticmethod
    def _hit_ground(t, state):
        return state[1]  # y = 0

    @staticmethod
    def _apex(t, state):
        return state[3]  # vy = 0

    def _key(self, t_max, max_step):
        return (self.v0, self.angle_deg, self.mass, self.drag_coefficient, self.cross_section_area,
                self.air_density, self.gravity, self.height, t_max, max_step)

    def solve(self, t_max: float = 100.0, max_step: float = 0.01) -> dict:
        """
        Numerically integrate the trajectory from launch until the
        projectile reaches y = 0 (or t_max is reached). The landing point is
        located exactly by event detection. Results are cached and recomputed
        automatically if any parameter changes.

        Returns
        -------
        dict with keys 't', 'x', 'y', 'vx', 'vy', each a numpy array.
        """
        if t_max <= 0 or max_step <= 0:
            raise ValueError("t_max and max_step must be positive")
        key = self._key(t_max, max_step)
        if self._solution is not None and self._solution_key == key:
            return self._solution

        state0 = [0.0, self.height, self.vx0, self.vy0]
        if self.height == 0.0 and self.vy0 <= 0.0:
            # launched at or below ground level: nothing to integrate
            t, x, y, vx, vy = (np.array([0.0]), np.array([0.0]), np.array([0.0]),
                               np.array([self.vx0]), np.array([self.vy0]))
            apex = self.height
        else:
            hit_ground = self._hit_ground
            hit_ground.terminal = True
            hit_ground.direction = -1
            apex_event = self._apex
            apex_event.terminal = False
            apex_event.direction = -1
            result = solve_ivp(
                self._equations_of_motion,
                t_span=(0, t_max),
                y0=state0,
                method="DOP853",
                rtol=1e-10,
                atol=1e-12,
                max_step=max_step,
                events=[hit_ground, apex_event],
            )
            t, x, y, vx, vy = result.t, *result.y
            apex_states = result.y_events[1]
            apex = float(apex_states[0][1]) if len(apex_states) else float(np.max(y))
        self._solution = {"t": t, "x": x, "y": y, "vx": vx, "vy": vy}
        self._solution_key = key
        self._apex_height = float(max(apex, self.height))
        return self._solution

    def summary(self) -> dict:
        """Landing figures from the numerical solution (``solve`` is called if needed).

        Keys: ``range`` (m), ``time_of_flight`` (s), ``max_height`` (m),
        ``impact_speed`` (m/s) and ``impact_angle_deg`` (below horizontal).
        """
        sol = self.solve()
        vx, vy = sol["vx"][-1], sol["vy"][-1]
        return {
            "range": float(sol["x"][-1]),
            "time_of_flight": float(sol["t"][-1]),
            "max_height": self._apex_height,
            "impact_speed": float(np.hypot(vx, vy)),
            "impact_angle_deg": float(np.degrees(np.arctan2(-vy, abs(vx)))),
        }

    def optimal_angle(self, bounds: tuple[float, float] = (0.0, 90.0)) -> float:
        """Launch angle (degrees) within ``bounds`` that maximises the numerical range.

        With drag this is below 45 degrees; without drag it reproduces
        :meth:`optimal_angle_analytic`.
        """
        from scipy.optimize import minimize_scalar

        def neg_range(angle):
            trial = replace(self, angle_deg=float(angle))
            return -trial.solve(max_step=0.05)["x"][-1]

        res = minimize_scalar(neg_range, bounds=bounds, method="bounded", options={"xatol": 1e-6})
        return float(res.x)

    def plot(self, ax=None, compare_analytic: bool = True, show: bool = True):
        """
        Plot the trajectory. If drag is enabled and ``compare_analytic``
        is True, also overlay the no-drag analytic parabola — this makes
        the *cost* of air resistance visible at a glance.
        """
        import matplotlib.pyplot as plt

        sol = self.solve()

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.5))

        label = "Numerical (with drag)" if self.drag_coefficient > 0 else "Trajectory"
        ax.plot(sol["x"], sol["y"], label=label)

        if compare_analytic and self.drag_coefficient > 0:
            t_a = np.linspace(0, self.time_of_flight_analytic(), 200)
            x_a = self.vx0 * t_a
            y_a = self.height + self.vy0 * t_a - 0.5 * self.gravity * t_a ** 2
            ax.plot(x_a, y_a, "--", alpha=0.7, label="Analytic (no drag)")

        ax.set_xlabel("Horizontal distance (m)")
        ax.set_ylabel("Height (m)")
        ax.set_title(f"Projectile motion: v0={self.v0} m/s, angle={self.angle_deg}°")
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)

        if show:
            plt.show()

        return ax
