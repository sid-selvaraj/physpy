"""Statistical mechanics validated against exact results and brute-force enumeration."""

import numpy as np
import pytest
from scipy import integrate, stats

from physpy.constants import hbar, k_boltzmann, sigma_stefan_boltzmann
from physpy.quantum import QuantumHarmonicOscillator, SchrodingerSolver1D
from physpy.thermo import (
    Canonical, Ising2D, MaxwellBoltzmann, blackbody_exitance, blocking_error, einstein_heat_capacity,
    enumerate_ising2d, ising1d_energy_per_spin, onsager_critical_temperature, onsager_energy,
    onsager_magnetization, onsager_specific_heat, planck_spectral_radiance, two_level_heat_capacity,
    wien_peak_wavelength,
)

kB = k_boltzmann


class TestCanonical:
    def test_two_level_matches_schottky(self):
        gap = 2e-21
        c = Canonical([0.0, gap])
        T = np.linspace(0.05, 5, 60) * gap / kB
        assert np.allclose(c.heat_capacity(T), two_level_heat_capacity(T, gap), rtol=1e-10)

    def test_two_level_energy_closed_form(self):
        gap, T = 1e-21, 100.0
        x = gap / (kB * T)
        assert Canonical([0.0, gap]).internal_energy(T) == pytest.approx(gap / (np.exp(x) + 1), rel=1e-12)

    def test_entropy_definitions_agree(self):
        c = Canonical([0.0, 1e-21, 3e-21, 3e-21], [1, 2, 1, 4])
        T = np.array([5.0, 50.0, 500.0])
        assert np.allclose(c.entropy(T), c.entropy_gibbs(T), rtol=1e-9)
        assert np.allclose(c.free_energy(T), c.internal_energy(T) - T * c.entropy(T), rtol=1e-9)

    def test_heat_capacity_is_dU_dT(self):
        c = Canonical(np.arange(6) * 1e-21)
        T, h = 120.0, 1e-3
        dU = (c.internal_energy(T + h) - c.internal_energy(T - h)) / (2 * h)
        assert c.heat_capacity(T) == pytest.approx(dU, rel=1e-7)

    def test_third_law_and_high_temperature_limit(self):
        c = Canonical([0.0, 1e-21, 2e-21], [3, 1, 1])
        assert c.entropy(1e-3) == pytest.approx(kB * np.log(3), rel=1e-9)          # S -> k ln g0
        assert c.entropy(1e9) == pytest.approx(kB * np.log(5), rel=1e-6)           # S -> k ln(total states)
        assert c.heat_capacity(1e-3) == pytest.approx(0.0, abs=1e-40)

    def test_probabilities_sum_to_one_and_respect_degeneracy(self):
        c = Canonical([0.0, 0.0], [1, 3])
        assert np.allclose(c.probabilities(300.0), [0.25, 0.75])

    def test_numerically_stable_with_huge_energy_offsets(self):
        # an offset of -1e-15 J (about 1e8 kT at 1 K) would overflow a naive exp(-E/kT)
        c = Canonical(np.array([0.0, 1e-23]) - 1e-15)
        assert np.isfinite(c.internal_energy(1.0)) and np.isfinite(c.entropy(1.0))
        assert c.partition_function(1e11) > 0

    def test_einstein_solid_from_oscillator_levels(self):
        w = 3e13
        c = Canonical(hbar * w * (np.arange(400) + 0.5))
        T = np.array([50.0, 200.0, 800.0])
        assert np.allclose(c.heat_capacity(T), einstein_heat_capacity(T, w), rtol=1e-9)
        # high-T equipartition: C -> k
        assert c.heat_capacity(1e5) == pytest.approx(kB, rel=1e-3)

    def test_heat_capacity_from_numerical_quantum_spectrum(self):
        """Hamiltonian -> levels (finite differences) -> thermodynamics, against the exact oscillator."""
        w = 1e15
        q = QuantumHarmonicOscillator(omega=w)
        ell = q.length_scale()
        E, _ = SchrodingerSolver1D(q, -12 * ell, 12 * ell, num_points=1200, num_states=30).solve()
        T = hbar * w / kB * np.array([0.3, 0.7, 1.5])
        assert np.allclose(Canonical(E).heat_capacity(T), einstein_heat_capacity(T, w), rtol=1e-4)

    def test_validation(self):
        with pytest.raises(ValueError):
            Canonical([])
        with pytest.raises(ValueError):
            Canonical([0.0, np.nan])
        with pytest.raises(ValueError):
            Canonical([0.0, 1.0], [1])
        with pytest.raises(ValueError):
            Canonical([0.0, 1.0], [1, 0])
        with pytest.raises(ValueError):
            Canonical([0.0]).internal_energy(0.0)


class TestMaxwellBoltzmann:
    gas = MaxwellBoltzmann(mass=4.65e-26, temperature=300.0)   # N2

    def test_known_value(self):
        assert self.gas.mean_speed == pytest.approx(476.7, abs=0.5)

    def test_normalisation_and_moments_by_quadrature(self):
        g = self.gas
        f = g.pdf
        norm = integrate.quad(f, 0, 20 * g.a)[0]
        mean = integrate.quad(lambda v: v * f(v), 0, 20 * g.a)[0]
        v2 = integrate.quad(lambda v: v**2 * f(v), 0, 20 * g.a)[0]
        assert norm == pytest.approx(1.0, rel=1e-9)
        assert mean == pytest.approx(g.mean_speed, rel=1e-9)
        assert np.sqrt(v2) == pytest.approx(g.rms_speed, rel=1e-9)

    def test_peak_at_most_probable_speed_and_speed_ordering(self):
        g = self.gas
        v = np.linspace(1, 3 * g.a * 3, 200001)
        assert v[np.argmax(g.pdf(v))] == pytest.approx(g.most_probable_speed, rel=1e-4)
        assert g.most_probable_speed < g.mean_speed < g.rms_speed
        assert g.mean_speed / g.most_probable_speed == pytest.approx(2 / np.sqrt(np.pi), rel=1e-12)

    def test_cdf_is_integral_of_pdf(self):
        g = self.gas
        for v in (200.0, 500.0, 900.0):
            assert g.cdf(v) == pytest.approx(integrate.quad(g.pdf, 0, v)[0], rel=1e-9)
        assert g.cdf(0.0) == 0.0 and g.cdf(1e5) == pytest.approx(1.0)
        assert g.fraction_above(g.rms_speed) == pytest.approx(1 - g.cdf(g.rms_speed))

    def test_sampling_passes_kolmogorov_smirnov_and_equipartition(self):
        g = self.gas
        rng = np.random.default_rng(7)
        speeds = g.sample_speeds(100_000, rng)
        assert stats.kstest(speeds, g.cdf).pvalue > 0.01
        v = g.sample_velocities(200_000, rng)
        ke = 0.5 * g.mass * np.mean(np.sum(v**2, axis=1))
        assert ke == pytest.approx(1.5 * kB * g.temperature, rel=0.01)
        assert np.allclose(np.mean(v, axis=0), 0, atol=5 * g.a / np.sqrt(len(v)))

    def test_light_gas_is_faster_and_has_more_escapees(self):
        h2 = MaxwellBoltzmann(mass=3.34e-27, temperature=300.0)
        assert h2.mean_speed > self.gas.mean_speed
        v_esc = 11186.0
        assert 0 < self.gas.fraction_above(v_esc) < h2.fraction_above(v_esc) < 1e-10

    def test_tail_keeps_relative_precision(self):
        """Far in the tail, 1 - cdf rounds to zero; the survival function must not."""
        g = self.gas
        v = 6 * g.a * np.sqrt(2)                     # ~8.5 sigma-ish: tail ~ 1e-15 and below
        sf = g.fraction_above(v)
        assert sf > 0 and sf < 1e-12
        # compare with high-precision quadrature of the pdf tail
        tail = integrate.quad(g.pdf, v, np.inf, epsabs=0, epsrel=1e-10)[0]
        assert sf == pytest.approx(tail, rel=1e-8)
        assert g.fraction_above(0.0) == pytest.approx(1.0)

    def test_validation(self):
        with pytest.raises(ValueError):
            MaxwellBoltzmann(0, 300)
        with pytest.raises(ValueError):
            MaxwellBoltzmann(1e-26, -1)
        with pytest.raises(ValueError):
            self.gas.sample_velocities(0)


class TestBlackbody:
    def test_wien_displacement_constant(self):
        assert wien_peak_wavelength(1.0) == pytest.approx(2.897771955e-3, rel=1e-8)
        assert wien_peak_wavelength(5772.0) == pytest.approx(502e-9, rel=2e-3)     # the Sun

    def test_peak_found_by_brute_force_matches(self):
        T = 3000.0
        lam = np.linspace(0.2e-6, 4e-6, 400001)
        assert lam[np.argmax(planck_spectral_radiance(lam, T))] == pytest.approx(wien_peak_wavelength(T), rel=1e-5)

    def test_stefan_boltzmann_from_numerical_integration(self):
        for T in (300.0, 5772.0):
            assert blackbody_exitance(T) == pytest.approx(sigma_stefan_boltzmann * T**4, rel=1e-8)

    def test_rayleigh_jeans_and_wien_limits(self):
        T = 1000.0
        lam = 1.0                                              # 1 m: far in the classical regime
        rj = 2 * 2.99792458e8 * kB * T / lam**4
        assert planck_spectral_radiance(lam, T) == pytest.approx(rj, rel=1e-5)
        lam = 50e-9                                            # deep ultraviolet: Wien tail
        h, c = 6.62607015e-34, 2.99792458e8
        wien = 2 * h * c**2 / lam**5 * np.exp(-h * c / (lam * kB * T))
        assert planck_spectral_radiance(lam, T) == pytest.approx(wien, rel=1e-9)

    def test_radiance_increases_with_temperature_everywhere(self):
        lam = np.linspace(0.1e-6, 20e-6, 500)
        assert np.all(planck_spectral_radiance(lam, 1500.0) > planck_spectral_radiance(lam, 1000.0))

    def test_validation(self):
        with pytest.raises(ValueError):
            planck_spectral_radiance(-1.0, 300.0)
        with pytest.raises(ValueError):
            wien_peak_wavelength(0.0)
        with pytest.raises(ValueError):
            blackbody_exitance(-5.0)


class TestIsingExact:
    def test_critical_temperature(self):
        assert onsager_critical_temperature() == pytest.approx(2.269185314213022, rel=1e-14)
        assert onsager_critical_temperature(2.0) == pytest.approx(2 * 2.269185314213022)

    def test_magnetization_limits_and_known_value(self):
        assert onsager_magnetization(1e-3) == pytest.approx(1.0)
        assert onsager_magnetization(1.5) == pytest.approx(0.986499602621, abs=1e-9)
        assert onsager_magnetization(onsager_critical_temperature()) == 0.0
        assert onsager_magnetization(3.0) == 0.0
        # critical exponent beta = 1/8
        Tc = onsager_critical_temperature()
        t = np.array([1e-4, 1e-6])
        m = onsager_magnetization(Tc * (1 - t))
        assert np.log(m[0] / m[1]) / np.log(t[0] / t[1]) == pytest.approx(0.125, abs=2e-3)

    def test_energy_limits(self):
        Tc = onsager_critical_temperature()
        assert onsager_energy(0.01) == pytest.approx(-2.0, abs=1e-9)
        assert onsager_energy(Tc) == pytest.approx(-np.sqrt(2.0), rel=1e-12)
        assert onsager_energy(Tc * (1 + 1e-9)) == pytest.approx(-np.sqrt(2.0), abs=1e-4)
        assert onsager_energy(Tc * (1 - 1e-9)) == pytest.approx(-np.sqrt(2.0), abs=1e-4)
        # high temperature: u ~ -2 J^2/T (leading order of the high-T series)
        assert onsager_energy(500.0) == pytest.approx(-2.0 / 500.0, rel=1e-2)

    def test_energy_is_monotone_and_specific_heat_peaks_at_tc(self):
        T = np.linspace(0.5, 6.0, 400)
        u = onsager_energy(T)
        assert np.all(np.diff(u) > 0)
        C = onsager_specific_heat(T, h=1e-3)
        Tc = onsager_critical_temperature()
        assert abs(T[np.argmax(C)] - Tc) < 0.1
        assert onsager_specific_heat(Tc + 0.02) > onsager_specific_heat(Tc + 0.5)

    def test_ising1d_formula_against_brute_force(self):
        N, J = 10, 1.3
        bits = (np.arange(2**N)[:, None] >> np.arange(N)) & 1
        s = 2 * bits - 1
        E = -J * np.sum(s * np.roll(s, 1, axis=1), axis=1)
        for T in (0.5, 1.0, 3.0):
            w = np.exp(-(E - E.min()) / T)
            exact = np.sum(w * E) / np.sum(w) / N
            assert ising1d_energy_per_spin(T, J, N) == pytest.approx(exact, rel=1e-10)
        assert ising1d_energy_per_spin(1.0, 1.0) == pytest.approx(-np.tanh(1.0))
        assert ising1d_energy_per_spin(1.0, 1.0, 5000) == pytest.approx(-np.tanh(1.0), rel=1e-9)

    @pytest.mark.parametrize("L", [2, 3, 4])
    def test_enumeration_energy_is_minus_dlnZ_dbeta(self, L):
        T, db = 2.7, 1e-5
        lnZ = lambda beta: enumerate_ising2d(L, 1.0 / beta)["ln_Z"]  # noqa: E731
        u = enumerate_ising2d(L, T)["energy"]
        assert u == pytest.approx(-(lnZ(1 / T + db) - lnZ(1 / T - db)) / (2 * db) / L**2, rel=1e-6)

    def test_enumeration_limits(self):
        hot = enumerate_ising2d(3, 1e6)
        assert hot["energy"] == pytest.approx(0.0, abs=1e-4)
        assert hot["magnetization_sq"] == pytest.approx(1 / 9, rel=1e-4)       # independent spins: <M^2> = N
        cold = enumerate_ising2d(4, 0.05)
        assert cold["energy"] == pytest.approx(-2.0, abs=1e-6)
        assert cold["abs_magnetization"] == pytest.approx(1.0, abs=1e-6)

    def test_enumeration_validation(self):
        with pytest.raises(ValueError):
            enumerate_ising2d(5, 1.0)
        with pytest.raises(ValueError):
            enumerate_ising2d(3, 0.0)


class TestIsingMonteCarlo:
    @pytest.mark.parametrize("L,alg,seed", [(2, "metropolis", 1), (3, "metropolis", 2), (4, "metropolis", 3),
                                            (3, "wolff", 4), (4, "wolff", 5)])
    def test_sampler_reproduces_exact_enumeration(self, L, alg, seed):
        """The samplers' equilibrium averages must equal the exact finite-lattice sums within error bars."""
        T = 2.5
        ex = enumerate_ising2d(L, T)
        n = 40000 if alg == "metropolis" else 30000
        out = Ising2D(L, T, seed=seed).run(500, n, algorithm=alg)
        e, m = out["energy"], np.abs(out["magnetization"])
        assert abs(e.mean() - ex["energy"]) < 5 * blocking_error(e)
        assert abs(m.mean() - ex["abs_magnetization"]) < 5 * blocking_error(m)

    def test_energy_distribution_not_just_its_mean(self):
        """The whole P(E), against the exact density of states, for the vectorised (4x4) and sequential (3x3, 2x2) paths."""
        T = 2.2
        for L, seed in [(2, 21), (3, 22), (4, 23)]:
            n = L * L
            bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
            s = (2 * bits - 1).reshape(-1, L, L)
            E = -(s * np.roll(s, 1, 1)).sum((1, 2)) - (s * np.roll(s, 1, 2)).sum((1, 2))
            levels, inv = np.unique(E, return_inverse=True)
            w = np.exp(-(E - E.min()) / T)
            p_exact = np.bincount(inv, weights=w) / w.sum()
            sim = Ising2D(L, T, seed=seed)
            sim.metropolis_sweep(200)
            counts = np.zeros(len(levels))
            for _ in range(30000):
                sim.metropolis_sweep()
                counts[np.searchsorted(levels, sim.energy())] += 1
            assert np.max(np.abs(counts / counts.sum() - p_exact)) < 0.012, L

    def test_metropolis_with_field_matches_enumeration(self):
        T, h = 3.0, 0.4
        ex = enumerate_ising2d(4, T, h=h)
        e = Ising2D(4, T, h=h, seed=11).run(500, 40000)["energy"]
        assert abs(e.mean() - ex["energy"]) < 5 * blocking_error(e)

    def test_energy_matches_explicit_loops(self):
        s = Ising2D(6, 2.0, J=1.4, h=0.2, seed=5)
        spins, L, E = s.spins, 6, 0.0
        for i in range(L):
            for j in range(L):
                E -= 1.4 * spins[i, j] * (spins[(i + 1) % L, j] + spins[i, (j + 1) % L])
                E -= 0.2 * spins[i, j]
        assert s.energy() == pytest.approx(E)

    def test_magnetization_against_onsager_below_tc(self):
        T = 1.8
        out = Ising2D(24, T, seed=2, start="up").run(300, 3000, algorithm="wolff")
        m = np.abs(out["magnetization"])
        assert abs(m.mean() - onsager_magnetization(T)) < max(5 * blocking_error(m), 0.005)

    def test_energy_against_onsager_large_lattice(self):
        for T in (1.8, 3.5):
            e = Ising2D(24, T, seed=8).run(400, 3000, algorithm="wolff")["energy"]
            assert abs(e.mean() - onsager_energy(T)) < max(5 * blocking_error(e), 2e-3)

    def test_finite_size_scaling_exponent_at_tc(self):
        """At T_c, <|m|> ~ L^(-beta/nu) = L^(-1/8)."""
        Tc = onsager_critical_temperature()
        ms = {}
        for L in (8, 32):
            out = Ising2D(L, Tc, seed=L).run(500, 4000, algorithm="wolff")
            ms[L] = np.abs(out["magnetization"]).mean()
        slope = np.log(ms[32] / ms[8]) / np.log(4)
        assert slope == pytest.approx(-0.125, abs=0.04)

    def test_wolff_cluster_sizes_track_temperature(self):
        cold = Ising2D(16, 0.5, seed=1, start="up")
        hot = Ising2D(16, 20.0, seed=1)
        assert cold.wolff_step() > 0.9 * 256
        assert np.mean([hot.wolff_step() for _ in range(200)]) < 3

    def test_ground_state_and_seed_reproducibility(self):
        assert Ising2D(8, 1.0, start="up").energy_per_site() == -2.0
        a = Ising2D(10, 2.3, seed=42).run(50, 100)["energy"]
        b = Ising2D(10, 2.3, seed=42).run(50, 100)["energy"]
        assert np.array_equal(a, b)

    def test_summary_fields_and_binder_limits(self):
        cold = Ising2D(8, 0.8, seed=1, start="up").run(50, 400)["summary"]
        assert set(cold) == {"energy", "abs_magnetization", "specific_heat", "susceptibility", "binder"}
        assert cold["binder"] == pytest.approx(2 / 3, abs=0.02)             # ordered phase: U -> 2/3
        hot = Ising2D(16, 50.0, seed=1).run(50, 4000)["summary"]
        assert abs(hot["binder"]) < 0.1                                      # disordered: U -> 0

    def test_validation(self):
        with pytest.raises(ValueError):
            Ising2D(1, 1.0)
        with pytest.raises(ValueError):
            Ising2D(4, 0.0)
        with pytest.raises(ValueError):
            Ising2D(4, 1.0, start="down")
        with pytest.raises(ValueError):
            Ising2D(4, 1.0, h=0.1).wolff_step()
        with pytest.raises(ValueError):
            Ising2D(4, 1.0).run(1, 1, algorithm="heat-bath")
        with pytest.raises(ValueError):
            Ising2D(4, 1.0).run(1, 0)


class TestBlockingError:
    def test_iid_noise(self):
        x = np.random.default_rng(0).normal(size=20000)
        assert blocking_error(x) == pytest.approx(1 / np.sqrt(20000), rel=0.35)

    def test_correlated_series_has_larger_error(self):
        rng = np.random.default_rng(1)
        rho, n = 0.95, 200000
        x = np.empty(n)
        x[0] = 0.0
        eps = rng.normal(size=n)
        for i in range(1, n):
            x[i] = rho * x[i - 1] + eps[i]
        naive = x.std(ddof=1) / np.sqrt(n)
        assert blocking_error(x) > 3 * naive              # theory: sqrt((1+rho)/(1-rho)) ~ 6.2

    def test_needs_enough_samples(self):
        with pytest.raises(ValueError):
            blocking_error(np.ones(10))

