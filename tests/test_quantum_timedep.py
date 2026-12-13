"""Tests for the split-step Fourier TDSE solver and 1D scattering.

The old solver discarded the imaginary part of ψ every step and then
renormalized, which hid the damage from weak tests. Every test here checks
unitary dynamics *without* renormalization against an exact result:
free-packet spreading, group velocity, coherent-state oscillation,
Ehrenfest's theorem, time reversibility, and tunneling probabilities.
"""

import numpy as np
import pytest

from physpy.constants import e_charge, hbar, m_electron
from physpy.quantum.scattering import RectangularBarrier, StepPotential, transmission_coefficient
from physpy.quantum.schrodinger_1d import (
    CustomPotential,
    ParticleInABox,
    QuantumHarmonicOscillator,
)
from physpy.quantum.schrodinger_1d_timedep import (
    SchrodingerSolverTimeDep1D,
    free_gaussian_width,
    gaussian_wavepacket,
)

EV = e_charge
FREE = CustomPotential(lambda x: 0 * x, "free")


@pytest.fixture
def qho_setup():
    w = 1e15
    q = QuantumHarmonicOscillator(omega=w)
    ell = q.length_scale()
    s = SchrodingerSolverTimeDep1D(q, -15 * ell, 15 * ell, num_points=512)
    return s, w, ell


class TestUnitarity:
    def test_norm_conserved_without_renormalization(self, qho_setup):
        s, w, ell = qho_setup
        psi0 = gaussian_wavepacket(s.x, 2 * ell, 0.5 * ell, k0=1 / ell)
        _, psi = s.evolve(t_max=20 * 2 * np.pi / w, num_steps=4000, initial_psi=psi0,
                          num_frames=50)
        norms = np.array([s.norm_check(p) for p in psi])
        assert np.max(np.abs(norms - 1)) < 1e-11

    def test_state_stays_complex(self):
        """A moving packet must carry a phase gradient (regression for the .real bug)."""
        s = SchrodingerSolverTimeDep1D(FREE, -50e-9, 50e-9, num_points=1024)
        psi0 = gaussian_wavepacket(s.x, 0.0, 3e-9, k0=1e9)
        _, psi = s.evolve(t_max=20e-15, num_steps=50, initial_psi=psi0)
        assert np.max(np.abs(psi[-1].imag)) > 0.1 * np.max(np.abs(psi[-1]))
        assert np.isclose(s.expectation_p(psi[-1]), hbar * 1e9, rtol=1e-10)

    def test_time_reversibility(self, qho_setup):
        s, w, ell = qho_setup
        psi0 = gaussian_wavepacket(s.x, 1.5 * ell, 0.8 * ell, k0=0.5 / ell)
        T = 2 * np.pi / w
        _, fwd = s.evolve(t_max=3.3 * T, num_steps=700, initial_psi=psi0, num_frames=2)
        _, back = s.evolve(t_max=-3.3 * T, num_steps=700, initial_psi=fwd[-1], num_frames=2)
        assert np.max(np.abs(back[-1] - psi0)) < 1e-10 * np.max(np.abs(psi0))

    def test_energy_conserved(self, qho_setup):
        s, w, ell = qho_setup
        psi0 = gaussian_wavepacket(s.x, 3 * ell, 0.6 * ell)
        _, psi = s.evolve(t_max=10 * 2 * np.pi / w, num_steps=5000, initial_psi=psi0,
                          num_frames=40)
        E = np.array([s.energy_expectation(p) for p in psi])
        # Split-step conserves a nearby "modified energy": ⟨H⟩ oscillates at
        # O(dt²) but never drifts.
        assert np.ptp(E) / E[0] < 1e-4
        assert abs(np.mean(E[-10:]) - np.mean(E[:10])) / E[0] < 1e-6


class TestExactDynamics:
    def test_free_packet_spreading_and_group_velocity(self):
        s = SchrodingerSolverTimeDep1D(FREE, -100e-9, 100e-9, num_points=4096)
        sigma0, k0, x0 = 2e-9, 2e9, -20e-9
        psi0 = gaussian_wavepacket(s.x, x0, sigma0, k0)
        t, psi = s.evolve(t_max=200e-15, num_steps=400, initial_psi=psi0, num_frames=6)
        for ti, p in zip(t, psi):
            assert np.isclose(s.width(p), free_gaussian_width(sigma0, ti), rtol=1e-10)
            assert np.isclose(s.expectation_x(p), x0 + hbar * k0 * ti / m_electron,
                              atol=1e-10 * sigma0)
        assert free_gaussian_width(sigma0, t[-1]) > 1.5 * sigma0  # it really spread

    def test_coherent_state_oscillates_rigidly(self, qho_setup):
        """Displaced ground state: ⟨x⟩ = x0 cos ωt and constant width ℓ/√2."""
        s, w, ell = qho_setup
        x0 = 3 * ell
        psi0 = gaussian_wavepacket(s.x, x0, ell / np.sqrt(2))
        T = 2 * np.pi / w
        t, psi = s.evolve(t_max=2 * T, num_steps=2000, initial_psi=psi0, num_frames=41)
        for ti, p in zip(t, psi):
            assert abs(s.expectation_x(p) - x0 * np.cos(w * ti)) < 1e-4 * ell
            assert np.isclose(s.width(p), ell / np.sqrt(2), rtol=1e-4)
        # E = ħω(½ + |α|²) with |α|² = x0²/(2ℓ²)
        assert np.isclose(s.energy_expectation(psi[0]), hbar * w * (0.5 + 4.5), rtol=1e-6)

    def test_squeezed_state_breathes_at_twice_omega(self, qho_setup):
        s, w, ell = qho_setup
        sigma0 = 0.3 * ell  # narrower than the ground state
        psi0 = gaussian_wavepacket(s.x, 0.0, sigma0)
        T = 2 * np.pi / w
        t, psi = s.evolve(t_max=T, num_steps=2000, initial_psi=psi0, num_frames=201)
        widths = np.array([s.width(p) for p in psi])
        # Exact: σ²(t) = σ0² cos² ωt + (ℓ²/(2σ0))² sin² ωt
        exact = np.sqrt(sigma0**2 * np.cos(w * t) ** 2
                        + (ell**2 / (2 * sigma0)) ** 2 * np.sin(w * t) ** 2)
        assert np.allclose(widths, exact, rtol=1e-4)

    def test_stationary_state_is_stationary(self, qho_setup):
        s, w, ell = qho_setup
        psi0 = gaussian_wavepacket(s.x, 0.0, ell / np.sqrt(2))  # exact ground state
        _, psi = s.evolve(t_max=3 * 2 * np.pi / w, num_steps=600, initial_psi=psi0, num_frames=4)
        for p in psi:
            assert np.allclose(np.abs(p) ** 2, np.abs(psi0) ** 2, atol=1e-6 * np.abs(psi0).max() ** 2)

    def test_ehrenfest_theorem_anharmonic(self):
        """d⟨x⟩/dt = ⟨p⟩/m and d⟨p⟩/dt = -⟨V'(x)⟩ in a quartic potential."""
        a = 1e-19 / (1e-9) ** 4
        pot = CustomPotential(lambda x: a * x**4)
        s = SchrodingerSolverTimeDep1D(pot, -6e-9, 6e-9, num_points=1024)
        psi0 = gaussian_wavepacket(s.x, 1.5e-9, 0.5e-9)
        dt_frame = 0.05e-15
        t, psi = s.evolve(t_max=40 * dt_frame, num_steps=4000, initial_psi=psi0, num_frames=41)
        X = np.array([s.expectation_x(p) for p in psi])
        P = np.array([s.expectation_p(p) for p in psi])
        F = np.array([-np.sum(4 * a * s.x**3 * np.abs(p) ** 2) * s.dx for p in psi])
        dXdt = np.gradient(X, t)
        dPdt = np.gradient(P, t)
        inner = slice(2, -2)
        assert np.allclose(dXdt[inner], P[inner] / m_electron, rtol=2e-3, atol=1e-3 * np.abs(P).max() / m_electron)
        assert np.allclose(dPdt[inner], F[inner], rtol=2e-3, atol=1e-3 * np.abs(F).max())

    def test_second_order_in_time(self, qho_setup):
        s, w, ell = qho_setup
        psi0 = gaussian_wavepacket(s.x, 2 * ell, 0.4 * ell)
        t_end = 0.7 * 2 * np.pi / w
        _, ref = s.evolve(t_end, 6400, initial_psi=psi0, num_frames=2)

        def err(n):
            _, p = s.evolve(t_end, n, initial_psi=psi0, num_frames=2)
            return np.sqrt(np.sum(np.abs(p[-1] - ref[-1]) ** 2) * s.dx)

        assert 3.5 < err(100) / err(200) < 4.5

    def test_time_dependent_force_ehrenfest(self, qho_setup):
        """Uniform force F switched on: ⟨x⟩ follows the classical driven oscillator."""
        s0, w, ell = qho_setup
        F = 1e-12
        q = s0.potential
        s = SchrodingerSolverTimeDep1D(q, s0.x_min, s0.x_max, num_points=512,
                                       time_dependent_potential=lambda x, t: -F * x)
        psi0 = gaussian_wavepacket(s.x, 0.0, ell / np.sqrt(2))
        t, psi = s.evolve(t_max=2 * np.pi / w, num_steps=2000, initial_psi=psi0, num_frames=21)
        x_eq = F / (m_electron * w**2)
        X = np.array([s.expectation_x(p) for p in psi])
        assert np.allclose(X, x_eq * (1 - np.cos(w * t)), atol=1e-4 * x_eq + 1e-6 * ell)


class TestImaginaryTime:
    def test_qho_ground_state(self, qho_setup):
        s, w, ell = qho_setup
        E0, psi = s.ground_state()
        assert np.isclose(E0, 0.5 * hbar * w, rtol=1e-6)
        assert np.isclose(s.width(psi), ell / np.sqrt(2), rtol=1e-4)

    def test_quartic_ground_state_matches_eigensolver(self):
        from physpy.quantum.schrodinger_1d import SchrodingerSolver1D
        a = 1e-19 / (1e-9) ** 4
        pot = CustomPotential(lambda x: a * x**4)
        E_ref, _ = SchrodingerSolver1D(pot, -4e-9, 4e-9, num_points=1500, num_states=1).solve()
        s = SchrodingerSolverTimeDep1D(pot, -4e-9, 4e-9, num_points=512,
                                       psi_initial=lambda x: gaussian_wavepacket(x, 0.3e-9, 1e-9))
        E0, _ = s.ground_state()
        assert np.isclose(E0, E_ref[0], rtol=1e-5)


class TestScattering:
    def test_transfer_matrix_matches_barrier_formula(self):
        b = RectangularBarrier(V0=1 * EV, width=0.5e-9)
        E = np.linspace(0.05, 3.0, 60) * EV
        T, R = transmission_coefficient(b, E, -1e-9, 1e-9, num_slices=2000, return_reflection=True)
        assert np.allclose(T, b.transmission_analytic(E), atol=1e-11)
        assert np.allclose(T + R, 1.0, atol=1e-11)

    def test_barrier_top_and_resonances(self):
        b = RectangularBarrier(V0=1 * EV, width=1e-9)
        assert np.isclose(transmission_coefficient(b, 1 * EV, -1e-9, 1e-9),
                          b.transmission_analytic(1 * EV), rtol=1e-9)
        # Over-barrier resonances: T = 1 when k a = nπ
        n = 2
        E_res = 1 * EV + (n * np.pi * hbar / 1e-9) ** 2 / (2 * m_electron)
        assert np.isclose(transmission_coefficient(b, E_res, -1e-9, 1e-9), 1.0, atol=1e-10)

    def test_step_potential(self):
        st = StepPotential(V0=1 * EV)
        E = np.linspace(1.05, 4, 20) * EV
        assert np.allclose(transmission_coefficient(st, E, -1e-9, 1e-9, num_slices=100),
                           st.transmission_analytic(E), atol=1e-12)
        assert transmission_coefficient(st, 0.5 * EV, -1e-9, 1e-9) == 0.0

    def test_double_barrier_resonant_tunneling(self):
        """A symmetric double barrier is fully transparent at its quasi-bound energies."""
        b1 = RectangularBarrier(0.5 * EV, 0.5e-9, center=-1.25e-9)
        b2 = RectangularBarrier(0.5 * EV, 0.5e-9, center=1.25e-9)
        pot = CustomPotential(lambda x: b1.evaluate(x) + b2.evaluate(x))
        E = np.linspace(0.01, 0.45, 4000) * EV
        T = transmission_coefficient(pot, E, -2e-9, 2e-9, num_slices=800)
        single = b1.transmission_analytic(E)
        i_res = np.argmax(T)
        assert T[i_res] > 0.999            # two barriers transmit perfectly...
        assert single[i_res] < 0.3         # ...where one alone mostly reflects
        assert np.min(T[:i_res]) < 0.1 * np.min(single[:i_res]) + 1e-3  # off-resonance suppression

    def test_wavepacket_tunneling_matches_stationary_theory(self):
        """A packet's transmitted probability equals T(E) averaged over its momenta."""
        V0, a = 1 * EV, 0.5e-9
        barrier = RectangularBarrier(V0, a)
        E0 = 0.8 * EV
        k0 = np.sqrt(2 * m_electron * E0) / hbar
        sigma = 5e-9
        s = SchrodingerSolverTimeDep1D(barrier, -200e-9, 200e-9, num_points=16384)
        # On the grid the barrier is n cells of width dx; compare with that barrier.
        reference = RectangularBarrier(V0, np.count_nonzero(s.V > 0) * s.dx)
        assert abs(reference.width / a - 1) < 0.05
        psi0 = gaussian_wavepacket(s.x, -40e-9, sigma, k0)
        v = hbar * k0 / m_electron
        _, psi = s.evolve(t_max=80e-9 / v, num_steps=3000, initial_psi=psi0, num_frames=2)
        P_trans = s.probability_in_region(psi[-1], a, s.x_max)

        sk = 1 / (2 * sigma)
        k = np.linspace(k0 - 8 * sk, k0 + 8 * sk, 4001)
        weight = np.exp(-((k - k0) ** 2) / (2 * sk**2))
        Ek = (hbar * k) ** 2 / (2 * m_electron)
        T_avg = np.sum(weight * reference.transmission_analytic(Ek)) / np.sum(weight)
        assert 0.05 < T_avg < 0.95
        assert np.isclose(P_trans, T_avg, rtol=5e-3)

    def test_absorbing_boundary_removes_outgoing_packet(self):
        s = SchrodingerSolverTimeDep1D(FREE, -60e-9, 60e-9, num_points=2048,
                                       absorbing_width=20e-9)
        k0 = 3e9
        psi0 = gaussian_wavepacket(s.x, 0.0, 3e-9, k0)
        v = hbar * k0 / m_electron
        _, psi = s.evolve(t_max=90e-9 / v, num_steps=3000, initial_psi=psi0, num_frames=2)
        assert s.norm_check(psi[-1]) < 1e-3  # absorbed, not wrapped around


class TestAPI:
    def test_frames_and_times(self):
        s = SchrodingerSolverTimeDep1D(ParticleInABox(1e-8), 0, 1e-8, num_points=256)
        t, psi = s.evolve(t_max=1e-15, num_steps=50)
        assert psi.shape == (51, 256) and np.isclose(t[-1], 1e-15) and t[0] == 0
        t, psi = s.evolve(t_max=1e-15, num_steps=50, num_frames=6)
        assert psi.shape == (6, 256) and np.allclose(np.diff(t), 2e-16)

    def test_periodic_grid(self):
        s = SchrodingerSolverTimeDep1D(FREE, 0, 1e-8, num_points=100)
        assert len(s.x) == 100 and np.isclose(s.x[-1] + s.dx, 1e-8)

    def test_custom_initial_state_is_normalized(self):
        s = SchrodingerSolverTimeDep1D(FREE, -1e-8, 1e-8, num_points=256,
                                       psi_initial=lambda x: 5 * np.exp(-(x / 1e-9) ** 2))
        _, psi = s.evolve(1e-16, 2)
        assert np.isclose(s.norm_check(psi[0]), 1.0)

    def test_infinite_potential_rejected(self):
        pot = CustomPotential(lambda x: np.where(x < 0, np.inf, 0.0))
        with pytest.raises(ValueError):
            SchrodingerSolverTimeDep1D(pot, -1e-9, 1e-9)
