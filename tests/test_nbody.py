"""Validation of the N-body solver against exact gravitational dynamics."""

import numpy as np
import pytest

from physpy.constants import G_grav
from physpy.mechanics.nbody import (
    Body,
    NBodySolver,
    figure_eight,
    lagrange_triangle,
    orbital_elements,
    two_body_orbit,
)

M_SUN, M_EARTH, AU = 1.989e30, 5.972e24, 1.496e11


def kepler_period(m1, m2, a):
    return 2 * np.pi * np.sqrt(a**3 / (G_grav * (m1 + m2)))


@pytest.fixture
def eccentric():
    m1, m2, a, e = 1e30, 1e28, 1e11, 0.6
    return NBodySolver(two_body_orbit(m1, m2, a, e)), kepler_period(m1, m2, a), a


class TestKepler:
    @pytest.mark.parametrize("method,steps,tol", [
        ("dop853", 200, 1e-7), ("yoshida4", 4000, 1e-7), ("leapfrog", 20000, 2e-5)])
    def test_closed_ellipse_returns_after_one_period(self, eccentric, method, steps, tol):
        s, T, a = eccentric
        P = s.solve(T, steps, method=method)["positions"]
        assert np.linalg.norm(P[-1] - P[0]) / a < tol

    def test_initial_conditions_have_requested_elements(self):
        m1, m2, a, e = 2e30, 3e29, 2e11, 0.35
        b1, b2 = two_body_orbit(m1, m2, a, e)
        el = orbital_elements(b2.position - b1.position, b2.velocity - b1.velocity,
                              G_grav * (m1 + m2))
        assert el["a"] == pytest.approx(a, rel=1e-12)
        assert el["e"] == pytest.approx(e, rel=1e-12)
        assert el["period"] == pytest.approx(kepler_period(m1, m2, a), rel=1e-12)
        s = NBodySolver([b1, b2])
        p, v = s.initial_state()
        assert np.allclose(s.center_of_mass(p), 0, atol=1e-3)
        assert np.allclose(s.total_momentum(v), 0, atol=1e-6 * m1 * 1e3)

    def test_keplers_second_law(self, eccentric):
        """Equal areas in equal times: |r × v| of the relative orbit is constant."""
        s, T, _ = eccentric
        sol = s.solve(T, 400, method="dop853")
        r = sol["positions"][:, 1] - sol["positions"][:, 0]
        v = sol["velocities"][:, 1] - sol["velocities"][:, 0]
        h = np.linalg.norm(np.cross(r, v), axis=1)
        assert np.ptp(h) / h.mean() < 1e-8   # at integrator tolerance rtol = 1e-10

    def test_keplers_third_law(self):
        """Measured period scales as a^{3/2}."""
        periods = []
        for a in (0.5 * AU, 1 * AU, 2 * AU):
            T = kepler_period(M_SUN, M_EARTH, a)
            s = NBodySolver(two_body_orbit(M_SUN, M_EARTH, a, 0.2))
            sol = s.solve(1.3 * T, 2600, method="dop853")
            y = sol["positions"][:, 1, 1] - sol["positions"][:, 0, 1]
            up = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))[0]   # periapsis crossing
            t0, t1 = sol["t"][up], sol["t"][up + 1]
            periods.append(t0 + (t1 - t0) * (-y[up]) / (y[up + 1] - y[up]))
        periods = np.array(periods)
        assert np.allclose(periods / np.array([0.5, 1, 2]) ** 1.5, periods[1], rtol=1e-4)

    def test_earth_year(self):
        s = NBodySolver(two_body_orbit(M_SUN, M_EARTH, AU, 0.0167))
        el = orbital_elements(*(np.subtract(*s.initial_state()[k][::-1]) for k in (0, 1)),
                              G_grav * (M_SUN + M_EARTH))
        assert el["period"] / 86400 == pytest.approx(365.25, rel=2e-3)


class TestIntegrators:
    @pytest.mark.parametrize("method,order", [("leapfrog", 2), ("yoshida4", 4)])
    def test_convergence_order(self, eccentric, method, order):
        s, T, a = eccentric
        err = [np.linalg.norm(np.diff(s.solve(T, n, method=method)["positions"][[0, -1]], axis=0)) / a
               for n in (1000, 2000)]
        assert err[0] / err[1] == pytest.approx(2**order, rel=0.05)

    def test_symplectic_energy_error_is_bounded(self, eccentric):
        """Over 30 orbits the leapfrog energy error does not grow; DOP853's does."""
        s, T, _ = eccentric
        sol = s.solve(30 * T, 30 * 600, method="leapfrog")
        dE = np.abs(sol["energy"] / sol["energy"][0] - 1)
        first, last = dE[: len(dE) // 10].max(), dE[-len(dE) // 10:].max()
        assert last < 1.2 * first

        loose = s.solve(30 * T, 1200, method="dop853", rtol=1e-6)["energy"]
        drift = np.abs(loose / loose[0] - 1)
        assert drift[-1] > 3 * drift[len(drift) // 10]

    def test_time_reversibility(self, eccentric):
        s, T, a = eccentric
        fwd = s.solve(0.37 * T, 3000, method="yoshida4")
        back = NBodySolver([Body(b.mass, p, -v) for b, p, v in
                            zip(s.bodies, fwd["positions"][-1], fwd["velocities"][-1])])
        P = back.solve(0.37 * T, 3000, method="yoshida4")["positions"]
        assert np.max(np.abs(P[-1] - fwd["positions"][0])) / a < 1e-12

    def test_conservation_laws_three_body(self):
        """Momentum and angular momentum are conserved to rounding by the
        symplectic integrator; energy to its (step-size) accuracy."""
        bodies = [Body(3e30, [0, 0, 0], [0, -2e3, 0]),
                  Body(1e30, [1e11, 0, 1e10], [0, 3e4, 1e3]),
                  Body(5e29, [-7e10, 5e10, 0], [-1.5e4, -1e4, 0])]
        s = NBodySolver(bodies)
        sol = s.solve(3e7, 6000, method="yoshida4")
        P, V = sol["positions"], sol["velocities"]
        p_scale = np.sum(s.masses * np.linalg.norm(V[0], axis=1))
        L0 = s.angular_momentum(P[0], V[0])
        for k in (0, len(P) // 2, -1):
            assert np.allclose(s.total_momentum(V[k]), s.total_momentum(V[0]), atol=1e-12 * p_scale)
            assert np.allclose(s.angular_momentum(P[k], V[k]), L0, atol=1e-10 * np.linalg.norm(L0))
        assert np.max(np.abs(sol["energy"] / sol["energy"][0] - 1)) < 1e-4


class TestSpecialSolutions:
    def test_figure_eight_choreography_is_periodic(self):
        bodies, T = figure_eight()
        s = NBodySolver(bodies, G=1.0)
        sol = s.solve(T, 4000, method="yoshida4")
        assert np.max(np.abs(sol["positions"][-1] - sol["positions"][0])) < 1e-6
        # Choreography: each body retraces the next one's path a third of a period later
        k = 4000 // 3
        P = sol["positions"]
        for later, now in ((0, 2), (1, 0), (2, 1)):
            d = np.linalg.norm(P[k:4000, later] - P[: 4000 - k, now], axis=1)
            assert d.max() < 2e-3

    def test_lagrange_triangle_rotates_rigidly(self):
        masses, side = [1e30, 2e30, 1.5e30], 1e11
        s = NBodySolver(lagrange_triangle(masses, side))
        omega = np.sqrt(G_grav * sum(masses) / side**3)
        T = 2 * np.pi / omega
        sol = s.solve(0.5 * T, 2000, method="dop853", rtol=1e-12)
        P = sol["positions"]
        for k in (500, 1000, 2000):
            sides = [np.linalg.norm(P[k, i] - P[k, j]) for i, j in ((0, 1), (1, 2), (2, 0))]
            assert np.allclose(sides, side, rtol=1e-6)
            angle = omega * sol["t"][k]
            Rz = np.array([[np.cos(angle), -np.sin(angle), 0],
                           [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
            assert np.allclose(P[k], P[0] @ Rz.T, atol=1e-5 * side)

    def test_free_body_coasts(self):
        s = NBodySolver([Body(1e30, [0, 0, 0], [1e4, -2e3, 5e2])])
        sol = s.solve(1e7, 10, method="leapfrog")
        assert np.allclose(sol["positions"][-1], [1e11, -2e10, 5e9])
        assert np.allclose(sol["velocities"], [1e4, -2e3, 5e2])


class TestSofteningAndAPI:
    def test_softened_energy_is_conserved(self):
        """With softening, energy uses the softened potential and is conserved through a close pass."""
        b = [Body(1e30, [0, 0, 0], [0, 0, 0]), Body(1e30, [1e10, 1e8, 0], [-1e5, 0, 0])]
        s = NBodySolver(b, softening=1e9)
        sol = s.solve(4e5, 8000, method="yoshida4")
        assert np.all(np.isfinite(sol["positions"]))
        dE = np.abs(sol["energy"] / sol["energy"][0] - 1)
        assert dE.max() < 1e-6       # transient error during the close pass...
        assert dE[-1] < 1e-11        # ...returns afterwards (symplectic: no secular drift)

    def test_force_is_newtonian(self):
        s = NBodySolver([Body(1e30), Body(2e30, [3e11, 4e11, 0])])
        a = s.accelerations(np.array([[0, 0, 0], [3e11, 4e11, 0.0]]))
        r = 5e11
        assert np.allclose(a[0], G_grav * 2e30 / r**2 * np.array([0.6, 0.8, 0]))
        assert np.allclose(1e30 * a[0], -2e30 * a[1])   # Newton's third law

    def test_output_shapes_and_validation(self):
        s = NBodySolver([Body(1e30), Body(1e30, [1e11, 0, 0], [0, 1e4, 0]),
                         Body(1e30, [0, 1e11, 0], [-1e4, 0, 0])])
        assert s.N == 3
        sol = s.solve(1e6, 50)
        assert sol["positions"].shape == (51, 3, 3) and sol["energy"].shape == (51,)
        with pytest.raises(ValueError):
            s.solve(1e6, 50, method="euler")
        with pytest.raises(ValueError):
            Body(-1.0)
        with pytest.raises(ValueError):
            two_body_orbit(1, 1, 1, e=1.2)
