"""Nonlinear dynamics validated against exact results."""

import numpy as np
import pytest

from physpy.dynamics import (
    DrivenPendulum, Lorenz, bifurcation_diagram, iterate_map, kaplan_yorke_dimension,
    logistic, logistic_derivative, lyapunov_spectrum, map_lyapunov, period_of_orbit,
)


def measured_period(t, theta):
    """Period from successive upward zero crossings (linear interpolation)."""
    idx = np.nonzero((theta[:-1] < 0) & (theta[1:] >= 0))[0]
    tc = t[idx] - theta[idx] * (t[idx + 1] - t[idx]) / (theta[idx + 1] - theta[idx])
    return np.mean(np.diff(tc))


class TestPendulum:
    def test_small_angle_period(self):
        p = DrivenPendulum(omega0_sq=4.0)
        assert p.period(1e-4) == pytest.approx(2 * np.pi / 2.0, rel=1e-8)

    def test_exact_period_matches_integration(self):
        p = DrivenPendulum(omega0_sq=1.0)
        for amp in (0.5, 1.5, 2.8):
            t, y = p.integrate([amp, 0.0], 60.0, num_points=60001)
            # released from rest at +amp: crossings of zero going down->up are one period apart
            assert measured_period(t, y[0]) == pytest.approx(p.period(amp), rel=1e-6)

    def test_period_grows_with_amplitude(self):
        p = DrivenPendulum()
        assert p.period(0.5) < p.period(1.5) < p.period(3.0)

    def test_energy_conserved_undamped(self):
        p = DrivenPendulum()
        _, y = p.integrate([2.0, 0.0], 100.0)
        e = p.energy(y)
        assert np.max(np.abs(e - e[0])) < 1e-8

    def test_damping_decays_energy_monotonically(self):
        p = DrivenPendulum(gamma=0.3)
        _, y = p.integrate([1.0, 0.0], 30.0)
        assert np.all(np.diff(p.energy(y)) <= 1e-9)

    def test_damped_envelope_rate(self):
        # small angle: amplitude ~ exp(-gamma t / 2)
        g = 0.2
        p = DrivenPendulum(gamma=g)
        t, y = p.integrate([1e-3, 0.0], 40.0, num_points=40001)
        peaks = np.nonzero((y[0][1:-1] > y[0][:-2]) & (y[0][1:-1] > y[0][2:]))[0] + 1
        rate = -np.polyfit(t[peaks], np.log(y[0][peaks]), 1)[0]
        assert rate == pytest.approx(g / 2, rel=2e-3)

    def test_rejects_bad_input(self):
        p = DrivenPendulum()
        with pytest.raises(ValueError):
            p.period(np.pi)
        with pytest.raises(ValueError):
            p.integrate([1.0], 10.0)
        with pytest.raises(ValueError):
            p.integrate([1.0, 0.0], -1.0)

    def test_jacobian_matches_finite_difference(self):
        p = DrivenPendulum(gamma=0.2, drive_amplitude=1.0, drive_frequency=0.7)
        y = np.array([0.4, -0.3])
        J = p.jacobian(0.5, y)
        h = 1e-6
        fd = np.column_stack([(p.rhs(0.5, y + h * e) - p.rhs(0.5, y - h * e)) / (2 * h)
                             for e in np.eye(2)])
        assert np.allclose(J, fd, atol=1e-8)

    def test_poincare_section_periodic_response(self):
        # weak drive, damped: stroboscopic points collapse to a single fixed point
        p = DrivenPendulum(omega0_sq=1.0, gamma=0.5, drive_amplitude=0.1, drive_frequency=0.8)
        th, om = p.poincare_section([0.0, 0.0], n_periods=20, n_transient=100)
        assert np.ptp(th) < 1e-6 and np.ptp(om) < 1e-6

    def test_chaotic_pendulum_has_positive_exponent(self):
        # classic chaotic regime: gamma=0.5, A=1.2, drive frequency 2/3, omega0=1
        p = DrivenPendulum(omega0_sq=1.0, gamma=0.5, drive_amplitude=1.2, drive_frequency=2 / 3)
        lam = lyapunov_spectrum(p, [0.2, 0.0], t_max=1500, t_transient=200, dt_renorm=1.0)
        assert lam[0] > 0.05
        # a non-autonomous 2D flow contracts at rate gamma
        assert lam.sum() == pytest.approx(-0.5, abs=5e-3)


class TestLorenz:
    def test_fixed_points(self):
        L = Lorenz()
        for fp in L.fixed_points():
            assert np.allclose(L.rhs(0.0, fp), 0.0, atol=1e-12)
        assert len(Lorenz(rho=0.5).fixed_points()) == 1

    def test_jacobian_matches_finite_difference(self):
        L = Lorenz()
        y = np.array([1.0, -2.0, 15.0])
        h = 1e-6
        fd = np.column_stack([(L.rhs(0, y + h * e) - L.rhs(0, y - h * e)) / (2 * h) for e in np.eye(3)])
        assert np.allclose(L.jacobian(0, y), fd, atol=1e-6)

    def test_bounded_attractor(self):
        _, y = Lorenz().integrate([1.0, 1.0, 1.0], 100.0, num_points=5001)
        assert np.all(np.abs(y[0]) < 30) and np.all(y[2] > -1) and np.all(y[2] < 60)

    def test_sensitive_dependence(self):
        L = Lorenz()
        _, a = L.integrate([1.0, 1.0, 1.0], 40.0, num_points=4001)
        _, b = L.integrate([1.0 + 1e-9, 1.0, 1.0], 40.0, num_points=4001)
        sep = np.linalg.norm(a - b, axis=0)
        assert sep[0] < 1e-8 and sep[-1] > 1.0

    def test_spectrum_known_values(self):
        L = Lorenz()
        lam = lyapunov_spectrum(L, [1.0, 1.0, 1.0], t_max=400, t_transient=50, dt_renorm=0.5)
        assert lam[0] == pytest.approx(0.9056, abs=0.03)
        assert lam[1] == pytest.approx(0.0, abs=0.03)
        assert lam[2] == pytest.approx(-14.5723, abs=0.1)

    def test_exponent_sum_equals_divergence(self):
        # exact: sum of exponents = trace of Jacobian = -(sigma + 1 + beta)
        L = Lorenz()
        lam = lyapunov_spectrum(L, [1.0, 1.0, 1.0], t_max=60, t_transient=20)
        assert lam.sum() == pytest.approx(L.divergence, rel=1e-6)

    def test_kaplan_yorke(self):
        assert kaplan_yorke_dimension([0.9056, 0.0, -14.5723]) == pytest.approx(2.0621, abs=1e-3)

    def test_stable_fixed_point_exponents_are_eigenvalues(self):
        # rho < 1: origin is stable; exponents are Jacobian eigenvalues there.
        # The Jacobian is non-normal, so convergence is O(1/T): 0.07 at T=60, 0.008 at T=500.
        L = Lorenz(rho=0.5)
        lam = lyapunov_spectrum(L, [0.1, 0.1, 0.1], t_max=500, dt_renorm=2.0)
        ev = np.sort(np.linalg.eigvals(L.jacobian(0, np.zeros(3))).real)[::-1]
        assert np.allclose(lam, ev, atol=0.02)

    def test_partial_spectrum_and_history(self):
        lam, hist = lyapunov_spectrum(Lorenz(), [1, 1, 1.0], t_max=50, t_transient=20,
                                      n_exponents=1, return_history=True)
        assert lam.shape == (1,) and hist.shape[1] == 1 and hist[-1, 0] == pytest.approx(lam[0])

    def test_input_validation(self):
        L = Lorenz()
        with pytest.raises(ValueError):
            lyapunov_spectrum(L, [1, 1, 1], t_max=10, n_exponents=4)
        with pytest.raises(ValueError):
            lyapunov_spectrum(L, [1, 1], t_max=10)
        with pytest.raises(ValueError):
            lyapunov_spectrum(L, [1, 1, 1], t_max=-1)


class TestMaps:
    def test_logistic_r4_exponent_is_ln2(self):
        f, df = logistic(4.0), logistic_derivative(4.0)
        assert map_lyapunov(f, df, 0.3123, n=200_000) == pytest.approx(np.log(2), abs=0.01)

    def test_logistic_stable_fixed_point(self):
        # r=2.5: x* = 1 - 1/r, exponent = ln|2 - r| = ln 0.5
        r = 2.5
        lam = map_lyapunov(logistic(r), logistic_derivative(r), 0.2, n=2000)
        assert lam == pytest.approx(np.log(abs(2 - r)), abs=1e-6)

    def test_period_doubling_sequence(self):
        for r, p in [(2.8, 1), (3.2, 2), (3.5, 4), (3.55, 8)]:
            assert period_of_orbit(logistic(r), 0.3) == p
        assert period_of_orbit(logistic(3.9), 0.3) is None

    def test_period_three_window(self):
        assert period_of_orbit(logistic(3.835), 0.5, n_transient=5000) == 3

    def test_feigenbaum_ratio(self):
        # superstable r_n of 2^n cycles: x=1/2 returns after 2^n steps
        from scipy.optimize import brentq
        f = lambda r, n: iterate_map(logistic(r), 0.5, 2 ** n)[-1] - 0.5  # noqa: E731
        r = [2.0, brentq(f, 3.1, 3.3, args=(1,)), brentq(f, 3.49, 3.51, args=(2,)),
             brentq(f, 3.550, 3.560, args=(3,)), brentq(f, 3.5660, 3.5675, args=(4,))]
        delta = (r[3] - r[2]) / (r[4] - r[3])
        assert delta == pytest.approx(4.669, abs=0.1)

    def test_bifurcation_diagram_shapes_and_range(self):
        rs = np.linspace(2.5, 4.0, 50)
        r, x = bifurcation_diagram(rs, n_transient=200, n_keep=20)
        assert r.shape == x.shape == (50 * 20,)
        assert np.all((x >= 0) & (x <= 1))

    def test_iterate_map_array_and_validation(self):
        orbit = iterate_map(logistic(2.0), np.array([0.1, 0.2]), 5)
        assert orbit.shape == (6, 2)
        with pytest.raises(ValueError):
            iterate_map(logistic(2.0), 0.1, -1)
        with pytest.raises(ValueError):
            map_lyapunov(logistic(2.0), logistic_derivative(2.0), 0.1, n=0)
