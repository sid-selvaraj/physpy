"""Input validation, naming and less-travelled branches across the toolkit."""

import numpy as np
import pytest

from physpy.constants import hbar, m_electron
from physpy.dynamics import (
    DrivenPendulum, bifurcation_diagram, kaplan_yorke_dimension, logistic, lyapunov_spectrum,
)
from physpy.electromagnetism.laplace import LaplaceSolver2D
from physpy.electromagnetism.waves_em import FDTDSolver1D
from physpy.mechanics.nbody import NBodySolver
from physpy.optics import fresnel_coefficients
from physpy.quantum import (
    CoulombRadial, CustomPotential, CustomPotential2D, FiniteSquareWell, HarmonicOscillator2D,
    LinearPotential, MorsePotential, ParticleInBox2D, ParticleInABox, QuantumHarmonicOscillator,
    RectangularBarrier, SchrodingerSolver1D, SchrodingerSolver2D, SchrodingerSolverTimeDep1D,
    StepPotential, transmission_coefficient,
)


class TestPotentialObjects:
    def test_all_potentials_have_names_and_evaluate(self):
        x = np.linspace(1e-10, 1e-9, 5)
        pots = [ParticleInABox(1e-9), QuantumHarmonicOscillator(1e15), FiniteSquareWell(1e-9, 1e-19),
                MorsePotential(1e-19, 1e10, 1e-10), LinearPotential(1e-10),
                CoulombRadial(), CustomPotential(lambda x: 0 * x, "flat"),
                RectangularBarrier(1e-19, 1e-9), StepPotential(1e-19)]
        for p in pots:
            assert isinstance(p.name(), str) and p.name()
            assert np.shape(p.evaluate(x)) == x.shape
        assert CustomPotential(lambda x: 0 * x, "flat").name() == "flat"

    def test_finite_well_analytic_out_of_range_is_nan(self):
        w = FiniteSquareWell(L=1e-9, V0=1e-19)
        n = w.num_bound_states(m_electron)
        assert np.isfinite(w.energy_analytic(1, m_electron))
        assert np.isnan(w.energy_analytic(n + 1, m_electron))
        assert np.isnan(w.energy_analytic(0, m_electron))

    def test_morse_analytic_beyond_bound_states_is_nan(self):
        m = MorsePotential(De=1e-19, a=1e9, x0=1e-10)
        n = m.num_bound_states(m_electron)
        assert n == 4
        assert np.isfinite(m.energy_analytic(n - 1, m_electron))
        assert np.isnan(m.energy_analytic(n, m_electron))


class TestQuantumNumberConventions:
    """Each analytic-level method documents where its quantum number starts and enforces it."""

    def test_box_starts_at_1(self):
        with pytest.raises(ValueError):
            ParticleInABox(1e-9).energy_analytic(0)

    def test_oscillator_starts_at_0(self):
        q = QuantumHarmonicOscillator(1e15)
        assert q.energy_analytic(0) == pytest.approx(0.5 * hbar * 1e15)
        with pytest.raises(ValueError):
            q.energy_analytic(-1)

    def test_morse_starts_at_0(self):
        with pytest.raises(ValueError):
            MorsePotential(1e-19, 1e9, 1e-10).energy_analytic(-1)

    def test_airy_levels_start_at_1(self):
        lin = LinearPotential(1e-10)
        assert lin.energy_analytic(1) < lin.energy_analytic(2)
        with pytest.raises(ValueError):
            lin.energy_analytic(0)

    def test_coulomb_radial_index_starts_at_1(self):
        h = CoulombRadial(Z=1, l=0)
        assert h.energy_analytic(1) == pytest.approx(-13.6057 * 1.602176634e-19, rel=1e-4)
        with pytest.raises(ValueError):
            h.energy_analytic(0)


class TestSolver1DValidation:
    def test_bad_domain_and_grid(self):
        box = ParticleInABox(1e-9)
        with pytest.raises(ValueError):
            SchrodingerSolver1D(box, 1e-9, 0.0)
        with pytest.raises(ValueError):
            SchrodingerSolver1D(box, 0.0, 1e-9, num_points=3)

    def test_no_interior_points_when_everything_is_wall(self):
        wall = CustomPotential(lambda x: np.full_like(x, np.inf), "all wall")
        with pytest.raises(ValueError):
            SchrodingerSolver1D(wall, 0.0, 1e-9, num_points=50).solve()

    @pytest.mark.parametrize("order", [2, 4])
    def test_internal_hard_wall_splits_the_spectrum(self, order):
        """A +inf wall in the middle of a box gives two independent boxes: exact union of levels."""
        L, f = 1e-9, 0.3                      # wall at x = f L, so boxes of width fL and (1-f)L
        N = 1001
        x = np.linspace(0, L, N)
        i_wall = int(round(f * (N - 1)))      # wall exactly on a grid node
        left, right = x[i_wall], L - x[i_wall]

        def V(xx):
            v = np.zeros_like(xx)
            v[i_wall] = np.inf
            return v

        s = SchrodingerSolver1D(CustomPotential(V, "split"), 0.0, L, num_points=N, num_states=6,
                                order=order)
        E, _ = s.solve()
        box = lambda w, n: (n * np.pi * hbar / w) ** 2 / (2 * m_electron)  # noqa: E731
        exact = np.sort([box(left, n) for n in range(1, 5)] + [box(right, n) for n in range(1, 5)])[:6]
        assert np.allclose(E, exact, rtol=2e-4 if order == 2 else 1e-6)


class TestTimeDepValidation:
    def test_bad_domain_and_steps(self):
        q = QuantumHarmonicOscillator(1e15)
        with pytest.raises(ValueError):
            SchrodingerSolverTimeDep1D(q, 1.0, -1.0)
        s = SchrodingerSolverTimeDep1D(q, -1e-8, 1e-8, num_points=64)
        with pytest.raises(ValueError):
            s.evolve(t_max=1e-15, num_steps=0, initial_psi=np.ones(64, complex))

    def test_probability_and_momentum_distributions_normalised(self):
        q = QuantumHarmonicOscillator(1e15)
        ell = q.length_scale()
        s = SchrodingerSolverTimeDep1D(q, -10 * ell, 10 * ell, num_points=256)
        psi = np.exp(-(s.x / ell) ** 2 / 2).astype(complex)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * s.dx)
        assert np.sum(s.probability_density(psi)) * s.dx == pytest.approx(1.0)
        p, prob = s.momentum_distribution(psi)
        assert np.all(np.diff(p) > 0)
        assert np.sum(prob) == pytest.approx(1.0, rel=1e-9)     # discrete probabilities


class TestSolver2DValidation:
    def test_potential_names_and_separability(self):
        box, ho = ParticleInBox2D(1e-9, 2e-9), HarmonicOscillator2D(1e15)
        assert box.is_separable() and ho.is_separable()
        assert "2D" in box.name() and "Harmonic" in ho.name()
        cp = CustomPotential2D(lambda x, y: np.zeros((len(y), len(x))), "flat2d")
        assert cp.name() == "flat2d" and not cp.is_separable()

    def test_order_must_be_2_or_4(self):
        box = ParticleInBox2D(1e-9, 1e-9)
        with pytest.raises(ValueError):
            SchrodingerSolver2D(box, (0, 1e-9), (0, 1e-9), 20, 20, order=3)


class TestScatteringValidation:
    def test_energy_below_left_lead_rejected(self):
        high = CustomPotential(lambda x: np.full_like(x, 1e-19), "high")
        with pytest.raises(ValueError):
            transmission_coefficient(high, np.array([1e-20]), -1e-9, 1e-9)


class TestFDTDValidation:
    def test_vacuum_phase_velocity_default(self):
        s = FDTDSolver1D(0, 1, 101)
        assert s.numerical_phase_velocity(1e8) == pytest.approx(2.99792458e8, rel=2e-3)

    def test_wave_speed_and_explicit_field_energy(self):
        from physpy.constants import c_light
        s = FDTDSolver1D(0, 1, 201, eps_r=4.0)
        assert s.wave_speed() == c_light
        assert s.wave_speed(10) == pytest.approx(c_light / 2, rel=1e-12)       # c / sqrt(eps_r)
        E = np.zeros(201)
        E[50:150] = 2.0
        # energy of a uniform field in a medium: (1/2) eps E^2 times its length (grid sum)
        expected = 0.5 * s.eps[60] * 4.0 * 100 * s.dx
        assert s.total_energy(E=E) == pytest.approx(expected, rel=1e-12)
        B = np.full(200, 1e-8)
        assert s.total_energy(B=B) == pytest.approx(np.sum(0.5 * B**2 / s.mu) * s.dx)

    def test_discrete_energy_inside_a_run_is_positive(self):
        s = FDTDSolver1D(0, 1, 201)
        s.E[100] = s.E_prev[100] = 1.0
        assert s.total_energy() > 0


class TestLaplaceValidation:
    def test_grid_and_permittivity_checks(self):
        with pytest.raises(ValueError):
            LaplaceSolver2D((0, 1), (0, 1), 2, 10)
        with pytest.raises(ValueError):
            LaplaceSolver2D((0, 1), (0, 1), 10, 10, eps_r=-1.0)

    def test_capacitance_requires_potential_difference(self):
        s = LaplaceSolver2D((-1, 1), (-1, 1), 31, 31,
                            boundary={"left": 0, "right": 0, "bottom": 0, "top": 0})
        k = s.add_conductor(lambda X, Y: X**2 + Y**2 < 0.05, potential=0.0)
        with pytest.raises(ValueError):
            s.capacitance(k)


class TestNBodyValidation:
    def test_requires_bodies_and_steps(self):
        with pytest.raises(ValueError):
            NBodySolver([])


class TestOpticsValidation:
    def test_bad_polarization(self):
        with pytest.raises(ValueError):
            fresnel_coefficients(1.0, 1.5, 30.0, "x")


class TestDynamicsValidation:
    def test_poincare_validation(self):
        with pytest.raises(ValueError):
            DrivenPendulum(drive_frequency=0.0).poincare_section([0, 0])
        with pytest.raises(ValueError):
            DrivenPendulum().poincare_section([0, 0], n_periods=0)

    def test_kaplan_yorke_edge_cases(self):
        assert kaplan_yorke_dimension([-1.0, -2.0]) == 0.0                 # a sink: dimension 0
        assert kaplan_yorke_dimension([0.5, 0.2]) == 2.0                   # expanding in all directions
        assert kaplan_yorke_dimension([1.0, 0.0, -1.0]) == 3.0             # conservative: fills the space
        assert kaplan_yorke_dimension([1.0, -0.5, -4.0]) == pytest.approx(2 + 0.5 / 4.0)
        # the Hénon-like textbook case: lambda = (0.42, -1.62): D = 1 + 0.42/1.62
        assert kaplan_yorke_dimension([0.42, -1.62]) == pytest.approx(1 + 0.42 / 1.62)

    def test_bifurcation_validation(self):
        with pytest.raises(ValueError):
            bifurcation_diagram([3.5], n_keep=0)

    def test_failed_integration_is_reported(self):
        class Blowup(DrivenPendulum):
            def rhs(self, t, y):
                return np.array([y[1] ** 2, y[0] ** 2 + y[1] ** 2])   # finite-time blow-up
        with pytest.raises(RuntimeError):
            Blowup().integrate([1.0, 1.0], 50.0)
        with pytest.raises(RuntimeError):
            lyapunov_spectrum(Blowup(), [1.0, 1.0], t_max=50.0, t_transient=50.0)

    def test_logistic_closure(self):
        assert logistic(2.0)(0.5) == 0.5
