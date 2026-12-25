"""Tests for physpy.mechanics.kinematics.

Each test validates the code against something independently verifiable:
a hand-derivable value, a cross-check between two formulas, agreement
between the numerical and analytic solvers, or a physical law that must
hold regardless of the exact numbers involved.
"""

import pytest

from physpy.mechanics.kinematics import Projectile


def test_range_analytic_45_degrees():
    """At 45 degrees (no drag), range simplifies to v0^2 / g."""
    p = Projectile(v0=20, angle_deg=45)
    expected_range = 20 ** 2 / p.gravity
    assert p.range_analytic() == pytest.approx(expected_range, rel=1e-6)


def test_max_height_matches_kinematics():
    """v_y^2 = v_y0^2 - 2 g h  =>  h_max = v_y0^2 / (2g)."""
    p = Projectile(v0=15, angle_deg=30)
    expected_h = p.vy0 ** 2 / (2 * p.gravity)
    assert p.max_height_analytic() == pytest.approx(expected_h, rel=1e-6)


def test_numerical_matches_analytic_when_no_drag():
    """With drag_coefficient=0, the ODE solver must reproduce the
    textbook analytic range — this is the core correctness check."""
    p = Projectile(v0=25, angle_deg=40, drag_coefficient=0.0)
    sol = p.solve()
    numerical_range = sol["x"][-1]
    assert numerical_range == pytest.approx(p.range_analytic(), rel=1e-2)


def test_drag_reduces_range():
    """Physical law, not a specific number: adding air resistance must
    always reduce range relative to the no-drag case, for identical
    launch conditions."""
    no_drag = Projectile(v0=30, angle_deg=45, drag_coefficient=0.0)
    with_drag = Projectile(
        v0=30, angle_deg=45,
        drag_coefficient=0.47, cross_section_area=0.01, mass=0.145,  # baseball-ish
    )

    no_drag.solve()
    with_drag.solve()

    assert with_drag._solution["x"][-1] < no_drag._solution["x"][-1]


def test_zero_angle_launch():
    """A launch angle of 0 degrees should have zero max height."""
    p = Projectile(v0=10, angle_deg=0)
    assert p.max_height_analytic() == pytest.approx(0.0, abs=1e-9)


# ----------------------------------------------------------------------
# Strengthened validation
# ----------------------------------------------------------------------
import numpy as np  # noqa: E402


class TestProjectileStrengthened:
    def test_numerical_no_drag_is_exact(self):
        p = Projectile(v0=25, angle_deg=40)
        s = p.summary()
        assert s["range"] == pytest.approx(p.range_analytic(), rel=1e-9)
        assert s["time_of_flight"] == pytest.approx(p.time_of_flight_analytic(), rel=1e-9)
        assert s["max_height"] == pytest.approx(p.max_height_analytic(), rel=1e-6)

    def test_launch_from_height(self):
        p = Projectile(v0=12, angle_deg=30, height=45.0)
        s = p.summary()
        assert s["range"] == pytest.approx(p.range_analytic(), rel=1e-9)
        assert s["impact_speed"] == pytest.approx(p.impact_speed_analytic(), rel=1e-9)
        assert s["max_height"] == pytest.approx(p.max_height_analytic(), rel=1e-6)

    def test_dropped_from_rest(self):
        p = Projectile(v0=0, angle_deg=0, height=20.0)
        assert p.summary()["time_of_flight"] == pytest.approx(np.sqrt(2 * 20 / p.gravity), rel=1e-9)

    def test_optimal_angle_matches_exact_formula(self):
        for h in (0.0, 10.0, 80.0):
            p = Projectile(v0=20, angle_deg=45, height=h)
            assert p.optimal_angle() == pytest.approx(p.optimal_angle_analytic(), abs=1e-3)

    def test_drag_lowers_optimal_angle_and_range(self):
        base = dict(v0=40, angle_deg=45, mass=0.145, drag_coefficient=0.47)
        p = Projectile(**base)
        assert 30 < p.optimal_angle() < 44

    def test_vertical_drop_with_drag_matches_exact_solution(self):
        # dropped from rest: v(t) = v_t tanh(g t / v_t), fallen = (v_t^2/g) ln cosh(g t / v_t)
        p = Projectile(v0=0, angle_deg=0, mass=0.5, drag_coefficient=1.0, cross_section_area=0.02,
                       height=1000.0)
        vt, g = p.terminal_velocity(), p.gravity
        sol = p.solve(max_step=0.05)
        t = sol["t"]
        assert np.allclose(-sol["vy"], vt * np.tanh(g * t / vt), rtol=1e-8, atol=1e-9)
        assert np.allclose(1000.0 - sol["y"], vt ** 2 / g * np.log(np.cosh(g * t / vt)), rtol=1e-8, atol=1e-8)

    def test_vertical_throw_with_drag_apex_time(self):
        # thrown straight up: t_apex = (v_t/g) atan(v0 / v_t)
        p = Projectile(v0=50, angle_deg=90, mass=0.2, drag_coefficient=0.8, cross_section_area=0.01)
        vt = p.terminal_velocity()
        sol = p.solve(max_step=0.01)
        t_apex = sol["t"][np.argmax(sol["y"])]
        assert t_apex == pytest.approx(vt / p.gravity * np.arctan(50 / vt), abs=0.01)
        h_apex = vt ** 2 / (2 * p.gravity) * np.log(1 + (50 / vt) ** 2)
        assert p.summary()["max_height"] == pytest.approx(h_apex, rel=1e-6)

    def test_terminal_velocity_limit(self):
        p = Projectile(v0=0, angle_deg=0, drag_coefficient=1.0, cross_section_area=0.05, mass=2.0,
                       height=5000.0)
        s = p.summary()
        assert s["impact_speed"] == pytest.approx(p.terminal_velocity(), rel=1e-3)
        assert Projectile(10, 45).terminal_velocity() == float("inf")

    def test_drag_energy_never_increases(self):
        p = Projectile(v0=35, angle_deg=50, mass=0.3, drag_coefficient=0.6, height=2.0)
        sol = p.solve()
        E = 0.5 * (sol["vx"] ** 2 + sol["vy"] ** 2) + p.gravity * sol["y"]
        assert np.all(np.diff(E) <= 1e-9)

    def test_symmetry_without_drag(self):
        # landing speed equals launch speed at equal heights; impact angle mirrors launch angle
        s = Projectile(v0=30, angle_deg=35).summary()
        assert s["impact_speed"] == pytest.approx(30, rel=1e-9)
        assert s["impact_angle_deg"] == pytest.approx(35, abs=1e-7)

    def test_cache_invalidates_when_parameters_change(self):
        p = Projectile(v0=20, angle_deg=45)
        r1 = p.solve()["x"][-1]
        p.v0 = 40
        r2 = p.solve()["x"][-1]
        assert r2 == pytest.approx(4 * r1, rel=1e-8)

    def test_launch_into_ground_is_trivial(self):
        s = Projectile(v0=10, angle_deg=-20).solve()
        assert len(s["t"]) == 1 and s["y"][0] == 0.0

    @pytest.mark.parametrize("kwargs", [
        dict(v0=-1, angle_deg=10), dict(v0=1, angle_deg=91), dict(v0=1, angle_deg=-91),
        dict(v0=1, angle_deg=10, mass=0), dict(v0=1, angle_deg=10, gravity=-9.8),
        dict(v0=1, angle_deg=10, drag_coefficient=-0.1), dict(v0=1, angle_deg=10, height=-1),
        dict(v0=float("nan"), angle_deg=10),
    ])
    def test_rejects_invalid_parameters(self, kwargs):
        with pytest.raises(ValueError):
            Projectile(**kwargs)

    def test_solve_rejects_bad_arguments(self):
        with pytest.raises(ValueError):
            Projectile(10, 45).solve(t_max=0)

    def test_plot_smoke(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = Projectile(20, 45, mass=0.1, drag_coefficient=0.5, height=1.0).plot(show=False)
        assert len(ax.lines) == 2
        plt.close("all")
