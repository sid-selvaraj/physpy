"""High-precision validation of the 1D eigen-solver against exact spectra."""

import numpy as np
import pytest

from physpy.constants import e_charge, hbar, m_electron, m_proton
from physpy.quantum.schrodinger_1d import (
    CoulombRadial,
    CustomPotential,
    FiniteSquareWell,
    LinearPotential,
    MorsePotential,
    ParticleInABox,
    QuantumHarmonicOscillator,
    SchrodingerSolver1D,
)

BOHR = 5.29177210903e-11
EV = e_charge


def rel_err(a, b):
    return np.abs(np.asarray(a) / np.asarray(b) - 1)


class TestExactSpectra:
    def test_box_fourth_order_precision(self):
        box = ParticleInABox(L=1e-9)
        E, _ = SchrodingerSolver1D(box, 0, 1e-9, num_points=500).solve()
        exact = [box.energy_analytic(n) for n in range(1, 6)]
        assert np.all(rel_err(E, exact) < 1e-7)

    def test_box_respects_mass(self):
        box = ParticleInABox(L=1e-12)
        s = SchrodingerSolver1D(box, 0, 1e-12, mass=m_proton, num_states=3)
        E, _ = s.solve()
        assert np.allclose(E, [s.energy_analytic(n) for n in (1, 2, 3)], rtol=1e-8)
        assert np.isclose(s.energy_analytic(1), box.energy_analytic(1, mass=m_proton))

    def test_qho_ladder(self):
        q = QuantumHarmonicOscillator(omega=1e15)
        E, _ = SchrodingerSolver1D(q, -3e-9, 3e-9, num_points=1000, num_states=8).solve()
        assert np.all(rel_err(E, [q.energy_analytic(n) for n in range(8)]) < 1e-7)

    def test_finite_square_well_transcendental(self):
        well = FiniteSquareWell(L=1e-9, V0=2 * EV)
        exact = well.bound_state_energies()
        assert len(exact) == well.num_bound_states() == 3
        assert np.all(exact < well.V0)
        s = SchrodingerSolver1D(well, -3e-9, 3e-9, num_points=3001,
                                num_states=len(exact), subsample=16)
        E, _ = s.solve()
        assert np.all(rel_err(E, exact) < 2e-5)

    def test_subsampling_restores_convergence_for_discontinuous_V(self):
        well = FiniteSquareWell(L=1e-9, V0=1 * EV)
        exact = well.bound_state_energies()[0]

        def err(n, sub):
            E, _ = SchrodingerSolver1D(well, -3e-9, 3e-9, num_points=n,
                                       num_states=1, subsample=sub).solve()
            return abs(E[0] / exact - 1)

        # Point sampling: O(h). Cell averaging: O(h²).
        assert 1.7 < err(1501, 1) / err(3001, 1) < 2.3
        assert err(1501, 16) / err(3001, 16) > 3.5

    def test_morse_anharmonic_ladder(self):
        m = MorsePotential(De=1 * EV, a=1e9)
        nb = m.num_bound_states()
        assert nb == 5
        E, _ = SchrodingerSolver1D(m, -1.5e-9, 15e-9, num_points=4000, num_states=nb).solve()
        assert np.all(rel_err(E, [m.energy_analytic(n) for n in range(nb)]) < 1e-6)
        # Level spacing shrinks linearly (anharmonicity)
        assert np.all(np.diff(np.diff(E)) < 0)

    def test_quantum_bouncer_airy_zeros(self):
        lp = LinearPotential(force=1e-10)
        E, _ = SchrodingerSolver1D(lp, 0, 10e-9, num_points=2000).solve()
        assert np.all(rel_err(E, [lp.energy_analytic(n) for n in range(1, 6)]) < 1e-7)

    def test_hard_wall_from_infinite_potential(self):
        """A +inf region acts as a wall: box [0, L] embedded in a larger grid."""
        L = 1e-9
        tol = 1e-6 * L  # grid points at 0 and L (up to rounding) are walls
        pot = CustomPotential(lambda x: np.where((x > tol) & (x < L - tol), 0.0, np.inf))
        box = ParticleInABox(L)
        # Grid aligned so the walls fall on grid points 0 and L
        s = SchrodingerSolver1D(pot, -0.5e-9, 1.5e-9, num_points=2001, num_states=3)
        E, psi = s.solve()
        assert np.all(rel_err(E, [box.energy_analytic(n) for n in (1, 2, 3)]) < 1e-6)
        assert np.all(psi[s.x <= 0] == 0) and np.all(psi[s.x >= L] == 0)

    @pytest.mark.parametrize("l", [0, 1, 2])
    def test_hydrogen_radial(self, l):
        """Hydrogen levels -13.6 eV/n², with the l-degeneracy n = n_r + l + 1."""
        c = CoulombRadial(Z=1, l=l)
        s = SchrodingerSolver1D(c, 0, 80 * BOHR, num_points=8000, num_states=3)
        E, _ = s.solve()
        exact = [c.energy_analytic(k) for k in (1, 2, 3)]
        assert np.all(rel_err(E[:2], exact[:2]) < 1e-4)
        assert np.isclose(c.energy_analytic(1) / EV, -13.6057 / (1 + l) ** 2, rtol=1e-4)

    def test_hydrogen_ground_state_radius(self):
        """⟨r⟩ = 3/2 a0 for the 1s state."""
        s = SchrodingerSolver1D(CoulombRadial(), 0, 40 * BOHR, num_points=8000, num_states=1)
        _, u = s.solve()
        assert np.isclose(s.expectation(s.x, u[:, 0]) / BOHR, 1.5, rtol=1e-3)


class TestConvergenceAndStructure:
    @pytest.mark.parametrize("order,expected_rate", [(2, 4.0), (4, 16.0)])
    def test_convergence_order(self, order, expected_rate):
        q = QuantumHarmonicOscillator(omega=1e15)
        exact = q.energy_analytic(2)

        def err(n):
            E, _ = SchrodingerSolver1D(q, -3e-9, 3e-9, num_points=n, order=order,
                                       num_states=3).solve()
            return abs(E[2] - exact)

        rate = err(201) / err(401)
        assert 0.8 * expected_rate < rate < 1.25 * expected_rate

    def test_orthonormality(self):
        q = QuantumHarmonicOscillator(omega=1e15)
        s = SchrodingerSolver1D(q, -3e-9, 3e-9, num_points=800, num_states=6)
        _, psi = s.solve()
        overlap = psi.T @ psi * s.dx
        assert np.allclose(overlap, np.eye(6), atol=1e-10)

    def test_node_theorem(self):
        """The n-th state (0-indexed) has exactly n interior nodes."""
        well = FiniteSquareWell(L=2e-9, V0=5 * EV)
        s = SchrodingerSolver1D(well, -4e-9, 4e-9, num_points=2000, num_states=5)
        _, psi = s.solve()
        for n in range(5):
            p = psi[1:-1, n]
            p = p[np.abs(p) > 1e-6 * np.max(np.abs(p))]
            assert np.count_nonzero(np.diff(np.sign(p))) == n

    def test_parity_of_symmetric_potential(self):
        q = QuantumHarmonicOscillator(omega=1e15)
        s = SchrodingerSolver1D(q, -3e-9, 3e-9, num_points=801, num_states=4)
        _, psi = s.solve()
        for n in range(4):
            scale = np.max(np.abs(psi[:, n]))
            assert np.allclose(psi[::-1, n], (-1) ** n * psi[:, n], atol=1e-8 * scale)

    def test_qho_minimum_uncertainty(self):
        """QHO ground state saturates Heisenberg: Δx·Δp = ħ/2."""
        q = QuantumHarmonicOscillator(omega=1e15)
        s = SchrodingerSolver1D(q, -3e-9, 3e-9, num_points=3000, num_states=2)
        _, psi = s.solve()
        dx, dp = s.position_uncertainty(psi[:, 0]), s.momentum_uncertainty(psi[:, 0])
        assert np.isclose(dx * dp, hbar / 2, rtol=1e-4)
        dx1, dp1 = s.position_uncertainty(psi[:, 1]), s.momentum_uncertainty(psi[:, 1])
        assert np.isclose(dx1 * dp1, 1.5 * hbar, rtol=1e-4)

    def test_virial_theorem_qho(self):
        """⟨V⟩ = E/2 for every harmonic-oscillator eigenstate."""
        q = QuantumHarmonicOscillator(omega=1e15)
        s = SchrodingerSolver1D(q, -3e-9, 3e-9, num_points=1500, num_states=4)
        E, psi = s.solve()
        V = q.evaluate(s.x)
        for n in range(4):
            assert np.isclose(s.expectation(V, psi[:, n]), E[n] / 2, rtol=1e-6)

    def test_large_grid_uses_fast_path(self):
        """Large grids (shift-invert path) agree with the exact banded path."""
        q = QuantumHarmonicOscillator(omega=1e15)
        E_small, _ = SchrodingerSolver1D(q, -3e-9, 3e-9, num_points=1400).solve()
        E_big, _ = SchrodingerSolver1D(q, -3e-9, 3e-9, num_points=6000).solve()
        assert np.allclose(E_small, E_big, rtol=1e-7)

    def test_input_validation(self):
        box = ParticleInABox(1e-9)
        with pytest.raises(ValueError):
            SchrodingerSolver1D(box, 1e-9, 0)
        with pytest.raises(ValueError):
            SchrodingerSolver1D(box, 0, 1e-9, order=3)
        with pytest.raises(ValueError):
            ParticleInABox(-1.0)
        with pytest.raises(ValueError):
            box.energy_analytic(0)
        assert np.isnan(SchrodingerSolver1D(CustomPotential(lambda x: 0 * x), 0, 1e-9)
                        .energy_analytic(1))
