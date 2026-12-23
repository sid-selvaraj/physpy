"""Electrostatic boundary-value solver vs exact solutions and theorems."""

import numpy as np
import pytest

from physpy.constants import epsilon_0
from physpy.electromagnetism.laplace import LaplaceSolver2D
from physpy.electromagnetism.statics import ElectricField, PointCharge

INSULATED_SIDES = {"left": "neumann", "right": "neumann"}


def coax(n, a=0.2, b=0.8):
    s = LaplaceSolver2D((-1, 1), (-1, 1), n, n)
    k = s.add_conductor(lambda X, Y: np.hypot(X, Y) <= a, 1.0, "inner")
    s.add_conductor(lambda X, Y: np.hypot(X, Y) >= b, 0.0, "outer")
    s.solve()
    return s, k


class TestExactSolutions:
    def test_parallel_plates_linear_potential(self):
        s = LaplaceSolver2D((0, 1), (0, 1), 41, 41, boundary={"top": 10.0, **INSULATED_SIDES})
        assert np.allclose(s.solve(), 10.0 * s.Y, atol=1e-11)
        Ex, Ey = s.electric_field()
        assert np.allclose(Ey, -10.0) and np.allclose(Ex, 0, atol=1e-10)

    def test_fourier_mode_second_order(self):
        """Top edge V = sin(πx): V = sin(πx) sinh(πy)/sinh(π)."""
        def err(n):
            s = LaplaceSolver2D((0, 1), (0, 1), n, n, boundary={"top": lambda x: np.sin(np.pi * x)})
            V = s.solve()
            return np.max(np.abs(V - np.sin(np.pi * s.X) * np.sinh(np.pi * s.Y) / np.sinh(np.pi)))

        e1, e2 = err(21), err(41)
        assert e2 < 2e-4
        assert e1 / e2 == pytest.approx(4.0, rel=0.05)

    def test_poisson_manufactured_solution(self):
        """ρ = 2π²ε0 sin(πx) sin(πy) with grounded edges gives V = sin(πx) sin(πy)."""
        def err(n):
            s = LaplaceSolver2D((0, 1), (0, 1), n, n,
                                rho=lambda X, Y: 2 * np.pi**2 * epsilon_0
                                * np.sin(np.pi * X) * np.sin(np.pi * Y))
            return np.max(np.abs(s.solve() - np.sin(np.pi * s.X) * np.sin(np.pi * s.Y)))

        assert err(21) / err(41) == pytest.approx(4.0, rel=0.05)

    def test_coaxial_capacitance(self):
        """C' = 2πε0 / ln(b/a); staircased circles converge at O(h)."""
        exact = 2 * np.pi * epsilon_0 / np.log(0.8 / 0.2)
        e = []
        for n in (101, 201):
            s, k = coax(n)
            e.append(s.capacitance(k) / exact - 1)
        assert abs(e[1]) < 0.02
        assert 1.5 < e[0] / e[1] < 2.5
        r = np.hypot(s.X, s.Y)
        m = (r > 0.25) & (r < 0.75)
        assert np.max(np.abs(s.V[m] - np.log(0.8 / r[m]) / np.log(4))) < 0.015

    def test_dielectric_series_capacitor(self):
        """Interface on a cell face: D continuous, so E_lower/E_upper = ε_upper/ε_lower."""
        n = 40   # y = 0.5 falls exactly on a face between nodes
        s = LaplaceSolver2D((0, 1), (0, 1), n, n, boundary={"top": 1.0, **INSULATED_SIDES},
                            eps_r=lambda X, Y: np.where(Y > 0.5, 4.0, 1.0))
        V = s.solve()
        # Series capacitor: V(interface) = 1 · (d/ε1) / (d/ε1 + d/ε2) = 0.8
        lower = s.y < 0.5
        assert np.allclose(V[lower, 5], 0.8 * s.y[lower] / 0.5, atol=1e-12)
        Ex, Ey = s.electric_field()
        assert Ey[5, 5] / Ey[-5, 5] == pytest.approx(4.0, rel=1e-10)
        # Capacitance per unit area via the top plate charge
        C_per_area = s.node_charges()[-1, :].sum() / 1.0
        assert C_per_area == pytest.approx(epsilon_0 / (0.5 / 1 + 0.5 / 4), rel=1e-10)


class TestTheorems:
    def test_gauss_law_charges_balance(self):
        """Grounded enclosure: induced charges cancel the inner conductor's exactly."""
        s, k = coax(101)
        assert s.conductor_charge(0) + s.conductor_charge(1) == pytest.approx(0, abs=1e-9 * s.conductor_charge(0))
        q = s.node_charges()
        free = ~(s.conductors[0]["mask"] | s.conductors[1]["mask"])
        assert np.max(np.abs(q[free])) < 1e-9 * s.conductor_charge(0)

    def test_energy_equals_half_CV_squared(self):
        s, k = coax(101)
        assert s.energy() == pytest.approx(0.5 * s.capacitance(k) * 1.0**2, rel=1e-12)

    def test_maximum_principle_and_superposition(self):
        def solve(top, bottom):
            s = LaplaceSolver2D((0, 2), (0, 1), 61, 31, boundary={"top": top, "bottom": bottom,
                                                                  "left": 0.0, "right": 0.0})
            return s.solve()

        V = solve(3.0, -1.0)
        assert V.max() <= 3.0 + 1e-12 and V.min() >= -1.0 - 1e-12
        assert np.allclose(V, solve(3.0, 0.0) + solve(0.0, -1.0), atol=1e-12)

    def test_symmetry(self):
        s = LaplaceSolver2D((-1, 1), (-1, 1), 51, 51, boundary={"left": 1.0, "right": 1.0})
        V = s.solve()
        assert np.allclose(V, V[:, ::-1]) and np.allclose(V, V[::-1, :])


class TestPointChargeConsistency:
    def test_point_charge_field_is_minus_gradient_of_potential(self):
        """The point-charge module's E and V agree: E = -∇V away from the charges."""
        field = ElectricField(charges=[PointCharge(1e-9, -0.05, 0), PointCharge(-2e-9, 0.04, 0.03)])
        x = np.linspace(-0.2, 0.2, 401)
        X, Y = np.meshgrid(x, x)
        V = field.potential(X, Y)
        Ex, Ey = field.electric_field(X, Y)
        dVdy, dVdx = np.gradient(V, x, x)
        far = np.hypot(X + 0.05, Y) > 0.05
        far &= np.hypot(X - 0.04, Y - 0.03) > 0.05
        assert np.allclose(Ex[far], -dVdx[far], rtol=2e-3, atol=1e-3 * np.abs(Ex[far]).max())
        assert np.allclose(Ey[far], -dVdy[far], rtol=2e-3, atol=1e-3 * np.abs(Ey[far]).max())


class TestValidation:
    def test_errors(self):
        with pytest.raises(ValueError):
            LaplaceSolver2D((0, 1), (0, 1), 10, 10, boundary={"north": 1.0})
        with pytest.raises(ValueError):
            LaplaceSolver2D((0, 1), (0, 1), 10, 10, boundary={"top": "open"})
        all_neumann = {s: "neumann" for s in ("left", "right", "top", "bottom")}
        with pytest.raises(ValueError, match="singular"):
            LaplaceSolver2D((0, 1), (0, 1), 10, 10, boundary=all_neumann).solve()
        s = LaplaceSolver2D((0, 1), (0, 1), 10, 10)
        with pytest.raises(ValueError):
            s.add_conductor(lambda X, Y: X > 5, 1.0)
