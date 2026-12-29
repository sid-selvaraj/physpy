"""Heat and wave solvers validated against exact and manufactured solutions."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from physpy.pde import HeatSolver1D, HeatSolver2D, WaveSolver1D  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


class TestHeat1D:
    alpha = 0.1

    def test_dirichlet_fourier_mode(self):
        s = HeatSolver1D(0, 1, 201, self.alpha)
        out = s.solve(np.sin(np.pi * s.x), 2.0, 400)
        exact = np.sin(np.pi * s.x) * np.exp(-self.alpha * np.pi**2 * 2.0)
        assert np.max(np.abs(out["u"][-1] - exact)) < 1e-5

    def test_second_order_in_space_and_time(self):
        errs = []
        for n in (26, 51, 101):
            s = HeatSolver1D(0, 1, n, self.alpha)
            steps = 4 * (n - 1)
            out = s.solve(np.sin(np.pi * s.x), 1.0, steps)
            errs.append(np.max(np.abs(out["u"][-1] - np.sin(np.pi * s.x) * np.exp(-self.alpha * np.pi**2))))
        assert errs[0] / errs[1] == pytest.approx(4, rel=0.15) and errs[1] / errs[2] == pytest.approx(4, rel=0.15)

    def test_neumann_cosine_mode_and_exact_heat_conservation(self):
        s = HeatSolver1D(0, 1, 201, self.alpha, left=("neumann", 0.0), right=("neumann", 0.0))
        u0 = 1.0 + 0.5 * np.cos(np.pi * s.x) + 0.2 * np.cos(3 * np.pi * s.x)
        out = s.solve(u0, 1.5, 300)
        exact = 1.0 + 0.5 * np.cos(np.pi * s.x) * np.exp(-self.alpha * np.pi**2 * 1.5) \
            + 0.2 * np.cos(3 * np.pi * s.x) * np.exp(-self.alpha * 9 * np.pi**2 * 1.5)
        assert np.max(np.abs(out["u"][-1] - exact)) < 1e-4
        heat = np.array([s.total_heat(u) for u in out["u"]])
        assert np.ptp(heat) < 1e-13 * heat[0]                                   # insulated: exactly conserved
        assert out["u"][-1].std() < out["u"][0].std()                           # flattening toward the mean

    def test_mixed_boundaries(self):
        """u(0) = 0, u_x(1) = 0: modes sin((n + 1/2) pi x), decay rate alpha ((n + 1/2) pi)^2."""
        s = HeatSolver1D(0, 1, 301, self.alpha, right=("neumann", 0.0))
        out = s.solve(np.sin(0.5 * np.pi * s.x), 3.0, 600)
        exact = np.sin(0.5 * np.pi * s.x) * np.exp(-self.alpha * (0.5 * np.pi) ** 2 * 3.0)
        assert np.max(np.abs(out["u"][-1] - exact)) < 1e-5

    def test_free_space_gaussian_spreading(self):
        """On a domain much wider than the pulse the exact solution is a spreading Gaussian; error is O(h^2)."""
        sigma0, t, a = 1.0, 4.0, 0.5
        var = sigma0**2 + 2 * a * t
        errs = []
        for n in (801, 1601):
            s = HeatSolver1D(-20, 20, n, a)
            out = s.solve(np.exp(-s.x**2 / (2 * sigma0**2)), t, 400)
            exact = sigma0 / np.sqrt(var) * np.exp(-s.x**2 / (2 * var))
            errs.append(np.max(np.abs(out["u"][-1] - exact)))
        assert errs[1] < 1e-5
        assert errs[0] / errs[1] == pytest.approx(4, rel=0.1)

    def test_steady_states_are_exact_for_polynomials(self):
        s = HeatSolver1D(0, 2, 41, self.alpha, left=("dirichlet", 1.0), right=("dirichlet", 5.0))
        assert np.allclose(s.steady_state(), 1.0 + 2.0 * s.x, atol=1e-12)
        s = HeatSolver1D(0, 1, 41, self.alpha)
        q = 3.0
        assert np.allclose(s.steady_state(source=q), q * s.x * (1 - s.x) / (2 * self.alpha), atol=1e-12)
        s = HeatSolver1D(0, 1, 41, self.alpha, right=("neumann", 2.5))
        assert np.allclose(s.steady_state(), 2.5 * s.x, atol=1e-12)
        with pytest.raises(ValueError):
            HeatSolver1D(0, 1, 41, 1.0, left=("neumann", 0.0), right=("neumann", 0.0)).steady_state()

    def test_long_time_solution_reaches_the_steady_state(self):
        s = HeatSolver1D(0, 1, 101, 1.0, left=("dirichlet", 0.0), right=("dirichlet", 1.0))
        out = s.solve(np.zeros(101), 3.0, 300, theta=1.0)          # backward Euler damps the start-up jump (see below)
        assert np.max(np.abs(out["u"][-1] - s.x)) < 1e-6

    def test_time_dependent_dirichlet_manufactured_quadratic(self):
        """u = x^2 + 2 alpha t solves u_t = alpha u_xx; second-order schemes reproduce it to rounding."""
        a = 0.3
        s = HeatSolver1D(0, 1, 21, a, left=("dirichlet", lambda t: 2 * a * t),
                         right=("dirichlet", lambda t: 1.0 + 2 * a * t))
        out = s.solve(s.x**2, 1.0, 10)
        assert np.max(np.abs(out["u"][-1] - (s.x**2 + 2 * a))) < 1e-12

    def test_source_term_manufactured_solution_converges_at_second_order(self):
        a = 0.2
        exact = lambda x, t: np.sin(np.pi * x) * np.cos(t)                                       # noqa: E731
        src = lambda x, t: np.sin(np.pi * x) * (-np.sin(t) + a * np.pi**2 * np.cos(t))           # noqa: E731
        errs = []
        for n in (21, 41, 81):
            s = HeatSolver1D(0, 1, n, a)
            out = s.solve(exact(s.x, 0.0), 2.0, 4 * (n - 1), source=src)
            errs.append(np.max(np.abs(out["u"][-1] - exact(s.x, 2.0))))
        assert errs[0] / errs[1] == pytest.approx(4, rel=0.2) and errs[1] / errs[2] == pytest.approx(4, rel=0.2)

    def test_flux_balance_with_neumann_fluxes_and_source(self):
        """d/dt integral(u) = alpha (u_x(R) - u_x(L)) + integral(s), exactly."""
        a, gL, gR, q = 0.4, -0.7, 1.3, 0.25
        s = HeatSolver1D(0, 2, 81, a, left=("neumann", gL), right=("neumann", gR))
        u0 = np.cos(s.x)
        out = s.solve(u0, 1.2, 60, source=q)
        expected = s.total_heat(u0) + 1.2 * (a * (gR - gL) + q * 2.0)
        assert s.total_heat(out["u"][-1]) == pytest.approx(expected, rel=1e-12)

    def test_backward_euler_is_monotone_and_both_are_stable_far_beyond_the_explicit_limit(self):
        s = HeatSolver1D(0, 1, 101, 1.0)
        dt = 100 * s.h**2 / 2.0                                              # 100x the explicit stability limit
        u0 = ((s.x > 0.3) & (s.x < 0.6)).astype(float)
        be = s.solve(u0, 50 * dt, 50, theta=1.0)
        assert np.all(be["u"] >= -1e-12) and np.all(be["u"] <= 1 + 1e-12)       # backward Euler never over/undershoots
        assert np.all(np.diff(be["u"].max(axis=1)) <= 1e-12)                    # the peak only decays
        cn = s.solve(u0, 50 * dt, 50)
        assert np.all(np.isfinite(cn["u"])) and np.max(np.abs(cn["u"])) < 1.5   # Crank-Nicolson is stable too

    def test_crank_nicolson_does_not_damp_stiff_modes_but_backward_euler_does(self):
        """Mode 90 of 101 nodes: CN factor (1 - z)/(1 + z) ~ -1 (rings), BE factor 1/(1 + 2z) ~ 0 (damped)."""
        s = HeatSolver1D(0, 1, 101, 1.0)
        dt = 100 * s.h**2 / 2.0
        mode = np.sin(90 * np.pi * s.x)
        z = 1.0 * dt / s.h**2 * (1 - np.cos(90 * np.pi * s.h))                    # alpha dt |lambda| / 2, |lambda| = 2 (1 - cos kh) / h^2
        cn = s.solve(mode, dt, 1)["u"][-1]
        be = s.solve(mode, dt, 1, theta=1.0)["u"][-1]
        factor_cn = np.dot(cn, mode) / np.dot(mode, mode)
        factor_be = np.dot(be, mode) / np.dot(mode, mode)
        assert factor_cn == pytest.approx((1 - z) / (1 + z), rel=1e-6) and factor_cn < -0.9
        assert factor_be == pytest.approx(1 / (1 + 2 * z), rel=1e-6) and abs(factor_be) < 0.05

    def test_inconsistent_initial_and_boundary_data_make_crank_nicolson_undershoot(self):
        """u0 = 0.5 at the ends but u = 0 is imposed there: CN goes negative, backward Euler cannot."""
        s = HeatSolver1D(0, 1, 101, 0.3)
        u0 = 0.5 + 0.4 * np.sin(2 * np.pi * s.x) * s.x
        assert s.solve(u0, 0.5, 200)["u"].min() < -0.05
        assert s.solve(u0, 0.5, 200, theta=1.0)["u"].min() >= -1e-12

    def test_maximum_principle_for_smooth_consistent_data(self):
        s = HeatSolver1D(0, 1, 101, 0.3)
        u0 = np.sin(np.pi * s.x) * (0.5 + 0.4 * np.sin(2 * np.pi * s.x))       # vanishes at the ends, as the boundary demands
        for theta in (0.5, 1.0):
            out = s.solve(u0, 0.5, 200, theta=theta)
            assert out["u"].max() <= u0.max() + 1e-9 and out["u"].min() >= u0.min() - 1e-9

    def test_save_every_and_symmetry(self):
        s = HeatSolver1D(-1, 1, 101, 0.2, left=("neumann", 0.0), right=("neumann", 0.0))
        out = s.solve(np.exp(-20 * s.x**2), 0.5, 100, save_every=10)
        assert len(out["t"]) == 11 and out["t"][-1] == pytest.approx(0.5)
        assert np.allclose(out["u"][-1], out["u"][-1][::-1], atol=1e-14)

    def test_validation_and_plot(self):
        with pytest.raises(ValueError):
            HeatSolver1D(1, 0, 10, 1.0)
        with pytest.raises(ValueError):
            HeatSolver1D(0, 1, 2, 1.0)
        with pytest.raises(ValueError):
            HeatSolver1D(0, 1, 10, -1.0)
        with pytest.raises(ValueError):
            HeatSolver1D(0, 1, 10, 1.0, left=("robin", 1.0))
        s = HeatSolver1D(0, 1, 11, 1.0)
        with pytest.raises(ValueError):
            s.solve(np.zeros(5), 1.0, 10)
        with pytest.raises(ValueError):
            s.solve(np.zeros(11), 1.0, 10, theta=0.2)
        with pytest.raises(ValueError):
            s.solve(np.zeros(11), -1.0, 10)
        out = s.solve(np.sin(np.pi * s.x), 0.2, 10, source=lambda x, t: 0 * x)
        assert s.plot(out, show=False) is not None


class TestHeat2D:
    def test_dirichlet_mode_on_a_rectangle(self):
        a, Lx, Ly = 0.15, 2.0, 1.0
        s = HeatSolver2D((0, Lx), (0, Ly), 81, 41, a)
        u0 = np.sin(np.pi * s.X / Lx) * np.sin(2 * np.pi * s.Y / Ly)
        t = 0.8
        out = s.solve(u0, t, 160)
        rate = a * np.pi**2 * (1 / Lx**2 + 4 / Ly**2)
        assert np.max(np.abs(out["u"][-1] - u0 * np.exp(-rate * t))) < 1e-4

    def test_second_order_convergence(self):
        errs = []
        for n in (11, 21, 41):
            s = HeatSolver2D((0, 1), (0, 1), n, n, 0.1)
            u0 = np.sin(np.pi * s.X) * np.sin(np.pi * s.Y)
            out = s.solve(u0, 0.5, 2 * (n - 1))
            errs.append(np.max(np.abs(out["u"][-1] - u0 * np.exp(-0.1 * 2 * np.pi**2 * 0.5))))
        assert errs[0] / errs[1] == pytest.approx(4, rel=0.2) and errs[1] / errs[2] == pytest.approx(4, rel=0.2)

    def test_insulated_box_conserves_heat_and_cosine_mode(self):
        ins = ("neumann", 0.0)
        s = HeatSolver2D((0, 1), (0, 2), 41, 61, 0.2, left=ins, right=ins, bottom=ins, top=ins)
        u0 = 1.0 + np.cos(np.pi * s.X) * np.cos(np.pi * s.Y / 2)
        out = s.solve(u0, 1.0, 100)
        heat = np.array([s.total_heat(u) for u in out["u"]])
        assert np.ptp(heat) < 1e-12 * heat[0]
        rate = 0.2 * np.pi**2 * (1 + 0.25)
        assert np.max(np.abs(out["u"][-1] - (1.0 + np.exp(-rate) * (u0 - 1.0)))) < 1e-4

    def test_source_driven_mode_has_exact_time_dependence(self):
        """s = lambda * mode  =>  u(t) = (1 - e^{-lambda t}) mode, with lambda = 2 alpha pi^2."""
        a = 0.25
        s = HeatSolver2D((0, 1), (0, 1), 41, 41, a)
        mode = np.sin(np.pi * s.X) * np.sin(np.pi * s.Y)
        lam = 2 * a * np.pi**2
        out = s.solve(np.zeros_like(mode), 0.6, 60, source=lam * mode)
        assert np.max(np.abs(out["u"][-1] - (1 - np.exp(-lam * 0.6)) * mode)) < 1e-3

    def test_free_space_gaussian(self):
        a, t, s0 = 0.3, 2.0, 0.8
        var = s0**2 + 2 * a * t
        errs = []
        for n in (81, 161):
            s = HeatSolver2D((-6, 6), (-6, 6), n, n, a)
            u0 = np.exp(-(s.X**2 + s.Y**2) / (2 * s0**2))
            out = s.solve(u0, t, 80)
            exact = (s0**2 / var) * np.exp(-(s.X**2 + s.Y**2) / (2 * var))
            errs.append(np.max(np.abs(out["u"][-1] - exact)))
        assert errs[1] < 2.5e-4
        assert errs[0] / errs[1] == pytest.approx(4, rel=0.15)                   # second order in h

    def test_time_dependent_uniform_dirichlet_and_corner_rule(self):
        s = HeatSolver2D((0, 1), (0, 1), 21, 21, 0.2, left=("dirichlet", 1.0), right=("dirichlet", 2.0),
                         bottom=("dirichlet", lambda t: 3.0 + t), top=("dirichlet", 4.0))
        out = s.solve(np.zeros((21, 21)), 0.5, 10)
        u = out["u"][-1]
        assert np.allclose(u[:, 0][1:-1], 1.0) and np.allclose(u[:, -1][1:-1], 2.0)
        assert np.allclose(u[0, :], 3.5) and np.allclose(u[-1, :], 4.0)       # later sides own the corners

    def test_symmetry_is_preserved(self):
        s = HeatSolver2D((-1, 1), (-1, 1), 51, 51, 0.1, left=("neumann", 0.0), right=("neumann", 0.0))
        u0 = np.exp(-30 * (s.X**2 + s.Y**2))
        u = s.solve(u0, 0.3, 30)["u"][-1]
        assert np.allclose(u, u[:, ::-1], atol=1e-13) and np.allclose(u, u[::-1, :], atol=1e-13)

    def test_validation_and_plot(self):
        with pytest.raises(ValueError):
            HeatSolver2D((0, 1), (0, 1), 2, 10, 1.0)
        with pytest.raises(ValueError):
            HeatSolver2D((0, 1), (1, 0), 10, 10, 1.0)
        with pytest.raises(ValueError):
            HeatSolver2D((0, 1), (0, 1), 10, 10, 0.0)
        with pytest.raises(ValueError, match="insulated"):
            HeatSolver2D((0, 1), (0, 1), 10, 10, 1.0, left=("neumann", 1.0))
        s = HeatSolver2D((0, 1), (0, 1), 11, 11, 1.0)
        with pytest.raises(ValueError):
            s.solve(np.zeros((3, 3)), 1.0, 5)
        with pytest.raises(ValueError):
            s.solve(np.zeros((11, 11)), 1.0, 5, theta=0.1)
        out = s.solve(np.sin(np.pi * s.X), 0.1, 5, source=lambda X, Y, t: 0 * X, save_every=2)
        assert s.plot(out, show=False) is not None


class TestWave1D:
    def test_cfl_one_standing_wave_is_exact(self):
        """At S = 1 there is no grid dispersion, so the standing wave is reproduced to rounding error."""
        c, n = 2.0, 3
        s = WaveSolver1D(0, 1, 201, c, cfl=1.0)
        out = s.solve(np.sin(n * np.pi * s.x), np.zeros(201), 1.3)
        t = out["t"][-1]
        assert np.max(np.abs(out["u"][-1] - np.sin(n * np.pi * s.x) * np.cos(n * np.pi * c * t))) < 1e-12

    def test_dalembert_pulse_by_exact_grid_shifts(self):
        s = WaveSolver1D(0, 1, 400, 1.0, cfl=1.0, boundary="periodic")
        u0 = np.exp(-((s.x - 0.5) / 0.05) ** 2)
        m = 120                                                             # steps = shift in grid points
        out = s.solve(u0, np.zeros(400), m * s.dt)
        expected = 0.5 * (np.roll(u0, m) + np.roll(u0, -m))
        assert np.max(np.abs(out["u"][-1] - expected)) < 1e-13

    def test_fixed_ends_invert_the_pulse_free_ends_do_not(self):
        N = 301
        for kind, sign in (("fixed", -1.0), ("free", +1.0)):
            s = WaveSolver1D(0, 1, N, 1.0, cfl=1.0, boundary=kind)
            u0 = np.exp(-((s.x - 0.5) / 0.04) ** 2)
            u0[0] = u0[-1] = 0.0 if kind == "fixed" else u0[0]
            period = N - 1
            ext = np.concatenate([u0, sign * u0[-2:0:-1]])                   # odd / even extension about the end nodes
            for m in (50, 220, 400):
                out = s.solve(u0, np.zeros(N), m * s.dt)
                j = np.arange(N)
                expected = 0.5 * (ext[(j - m) % (2 * period)] + ext[(j + m) % (2 * period)])
                assert np.max(np.abs(out["u"][-1] - expected)) < 1e-12, (kind, m)

    @pytest.mark.parametrize("boundary", ["fixed", "free", "periodic", ("fixed", "free"), ("free", "fixed")])
    def test_discrete_energy_is_conserved_exactly(self, boundary):
        """Random (rough) initial data, every combination of ends: E is constant to rounding error."""
        rng = np.random.default_rng(0)
        s = WaveSolver1D(0, 1, 120, 1.0, cfl=0.8, boundary=boundary)
        u0, v0 = rng.normal(size=120), rng.normal(size=120)
        for field in (u0, v0):                                              # a fixed end holds neither displacement nor velocity
            if s.left == "fixed":
                field[0] = 0.0
            if s.right == "fixed":
                field[-1] = 0.0
        out = s.solve(u0, v0, 6.0)
        E = out["energy"]
        assert np.ptp(E) < 1e-12 * E[0]

    def test_second_order_convergence(self):
        errs = []
        for n in (51, 101, 201):
            s = WaveSolver1D(0, 1, n, 1.0, cfl=0.5)
            out = s.solve(np.sin(np.pi * s.x) ** 3, np.zeros(n), 0.7)       # a generic time: at t = L/c the lowest modes sit at a
            t = out["t"][-1]                                                  # stationary phase and converge at h^4, hiding the order
            ref = WaveSolver1D(0, 1, 6401, 1.0, cfl=1.0)
            exact = self.odd_extension(np.sin(np.pi * ref.x) ** 3, t, ref, s.x, 1.0)
            errs.append(np.max(np.abs(out["u"][-1] - exact)))
        assert errs[0] / errs[1] == pytest.approx(4, rel=0.25) and errs[1] / errs[2] == pytest.approx(4, rel=0.25)

    @staticmethod
    def odd_extension(u_fine, t, ref, x_eval, c):
        """d'Alembert (u0 only): 1/2 [u~(x - ct) + u~(x + ct)] with the odd 2L-periodic extension u~, at ``x_eval``."""
        L = ref.x[-1] - ref.x[0]
        base = lambda x: np.interp(np.mod(x, 2 * L), np.concatenate([ref.x, ref.x[1:] + L]),        # noqa: E731
                                   np.concatenate([u_fine, -u_fine[-2::-1]]))
        return 0.5 * (base(x_eval - c * t) + base(x_eval + c * t))

    def test_discrete_dispersion_relation_is_exact_for_a_grid_mode(self):
        """sin(k x) is an eigenvector of the discrete operator, so u(t) = sin(kx) cos(w_num t) exactly."""
        s = WaveSolver1D(0, 1, 101, 3.0, cfl=0.7)
        k = 7 * np.pi
        out = s.solve(np.sin(k * s.x), np.zeros(101), 0.4)
        w_num = k * s.numerical_phase_velocity(k)
        assert np.max(np.abs(out["u"][-1] - np.sin(k * s.x) * np.cos(w_num * out["t"][-1]))) < 1e-12
        assert s.numerical_phase_velocity(k) < s.c                           # grid dispersion makes waves too slow
        assert WaveSolver1D(0, 1, 101, 3.0, cfl=1.0).numerical_phase_velocity(k) == pytest.approx(3.0, rel=1e-12)

    def test_initial_velocity(self):
        """u0 = 0, v0 = sin(pi x): u = sin(pi x) sin(pi c t) / (pi c)."""
        s = WaveSolver1D(0, 1, 401, 1.5, cfl=0.9)
        out = s.solve(np.zeros(401), np.sin(np.pi * s.x), 0.7)
        t = out["t"][-1]
        assert np.max(np.abs(out["u"][-1] - np.sin(np.pi * s.x) * np.sin(np.pi * 1.5 * t) / (np.pi * 1.5))) < 1e-4

    def test_snapshots_and_plot(self):
        s = WaveSolver1D(0, 1, 101, 1.0)
        out = s.solve(np.sin(np.pi * s.x), np.zeros(101), 1.0, save_every=10)
        assert out["u"].shape[1] == 101 and len(out["t"]) == len(out["u"])
        assert out["t"][0] == 0.0 and len(out["energy"]) == len(out["t_energy"])
        assert s.plot(out, show=False) is not None

    def test_validation(self):
        with pytest.raises(ValueError):
            WaveSolver1D(1, 0, 50, 1.0)
        with pytest.raises(ValueError):
            WaveSolver1D(0, 1, 3, 1.0)
        with pytest.raises(ValueError):
            WaveSolver1D(0, 1, 50, 0.0)
        with pytest.raises(ValueError):
            WaveSolver1D(0, 1, 50, 1.0, cfl=1.01)
        with pytest.raises(ValueError):
            WaveSolver1D(0, 1, 50, 1.0, boundary="clamped")
        with pytest.raises(ValueError):
            WaveSolver1D(0, 1, 50, 1.0, boundary=("periodic", "fixed"))
        s = WaveSolver1D(0, 1, 50, 1.0)
        with pytest.raises(ValueError):
            s.solve(np.ones(50), np.zeros(50), 1.0)                          # violates u = 0 at fixed ends
        with pytest.raises(ValueError):
            s.solve(np.zeros(10), np.zeros(50), 1.0)
        with pytest.raises(ValueError):
            s.solve(np.zeros(50), np.zeros(50), -1.0)
