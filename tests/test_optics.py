"""Thin-film and interface optics validated against closed-form results."""

import numpy as np
import pytest

from physpy.optics import (
    bragg_mirror,
    bragg_peak_reflectance,
    brewster_angle,
    critical_angle,
    fresnel_coefficients,
    multilayer_response,
    quarter_wave_coating,
)

ANGLES = np.linspace(0, 89, 30)


class TestFresnel:
    @pytest.mark.parametrize("pol", ["s", "p"])
    def test_energy_conservation(self, pol):
        f = fresnel_coefficients(1.0, 1.5, ANGLES, pol)
        assert np.allclose(f["R"] + f["T"], 1.0, atol=1e-14)

    def test_textbook_formulas(self):
        n1, n2 = 1.0, 1.5
        th1 = np.radians(ANGLES)
        th2 = np.arcsin(n1 * np.sin(th1) / n2)
        c1, c2 = np.cos(th1), np.cos(th2)
        rs = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
        ts = 2 * n1 * c1 / (n1 * c1 + n2 * c2)
        tp = 2 * n1 * c1 / (n2 * c1 + n1 * c2)
        fs = fresnel_coefficients(n1, n2, ANGLES, "s")
        fp = fresnel_coefficients(n1, n2, ANGLES, "p")
        assert np.allclose(fs["r"], rs) and np.allclose(fs["t"], ts)
        assert np.allclose(fp["t"], tp)
        assert np.allclose(fp["T"], n2 * c2 / (n1 * c1) * tp**2)

    def test_normal_incidence_polarization_independent(self):
        s = fresnel_coefficients(1.0, 2.4, 0.0, "s")
        p = fresnel_coefficients(1.0, 2.4, 0.0, "p")
        assert np.isclose(s["r"], p["r"]) and np.isclose(s["R"], ((2.4 - 1) / 3.4) ** 2)

    def test_brewster_angle(self):
        thB = brewster_angle(1.0, 1.5)
        assert np.isclose(thB, np.degrees(np.arctan(1.5)))
        assert fresnel_coefficients(1.0, 1.5, thB, "p")["R"] < 1e-25
        assert fresnel_coefficients(1.0, 1.5, thB, "s")["R"] > 0.1

    def test_total_internal_reflection(self):
        thc = critical_angle(1.5, 1.0)
        assert np.isclose(thc, np.degrees(np.arcsin(1 / 1.5)))
        for pol in "sp":
            f = fresnel_coefficients(1.5, 1.0, thc + 5, pol)
            assert np.isclose(f["R"], 1.0) and f["T"] == pytest.approx(0.0, abs=1e-15)
        with pytest.raises(ValueError):
            critical_angle(1.0, 1.5)

    def test_bare_interface_equals_empty_stack(self):
        for pol in "sp":
            f = fresnel_coefficients(1.0, 1.7, ANGLES, pol)
            m = multilayer_response([], [], 600e-9, 1.0, 1.7, ANGLES, pol)
            assert np.allclose(f["R"], m["R"]) and np.allclose(f["r"], m["r"])


class TestMultilayer:
    def test_quarter_wave_antireflection(self):
        n_c, d = quarter_wave_coating(1.5, 550e-9)
        assert multilayer_response([n_c], [d], 550e-9, 1.0, 1.5)["R"] < 1e-25
        bare = multilayer_response([], [], 550e-9, 1.0, 1.5)["R"]
        assert np.isclose(bare, 0.04)
        # Off-design it still beats the bare surface across the visible
        lam = np.linspace(450e-9, 700e-9, 50)
        assert np.all(multilayer_response([n_c], [d], lam, 1.0, 1.5)["R"] < bare)

    def test_half_wave_layer_is_absent(self):
        """A λ/2 layer leaves the reflectance of the bare substrate unchanged."""
        lam, n = 600e-9, 2.1
        with_layer = multilayer_response([n], [lam / (2 * n)], lam, 1.0, 1.5)["R"]
        assert np.isclose(with_layer, multilayer_response([], [], lam, 1.0, 1.5)["R"])

    @pytest.mark.parametrize("pairs", [1, 4, 10])
    def test_bragg_mirror_peak(self, pairs):
        idx, th = bragg_mirror(2.3, 1.38, pairs, 1e-6)
        R = multilayer_response(idx, th, 1e-6, 1.0, 1.52)["R"]
        assert np.isclose(R, bragg_peak_reflectance(2.3, 1.38, pairs, 1.0, 1.52), rtol=1e-12)

    def test_bragg_stopband_width(self):
        """Stop band: Δλ/λ0 = (4/π) arcsin((nH - nL)/(nH + nL))."""
        nH, nL, lam0 = 2.3, 1.38, 1e-6
        idx, th = bragg_mirror(nH, nL, 25, lam0)
        lam = np.linspace(0.7e-6, 1.4e-6, 20001)
        R = multilayer_response(idx, th, lam, 1.0, 1.0)["R"]
        inside = lam[R > 0.99]
        width = (lam0 / inside.min() - lam0 / inside.max())   # in g = λ0/λ units
        expected = 4 / np.pi * np.arcsin((nH - nL) / (nH + nL))
        assert width == pytest.approx(expected, rel=0.03)

    def test_fabry_perot_airy_formula(self):
        """Lossless slab in air: T = 1 / (1 + F sin²(δ/2)), F = 4R1/(1-R1)²."""
        n, d = 1.5, 3e-6
        lam = np.linspace(500e-9, 800e-9, 400)
        T = multilayer_response([n], [d], lam)["T"]
        R1 = ((n - 1) / (n + 1)) ** 2
        F = 4 * R1 / (1 - R1) ** 2
        delta = 4 * np.pi * n * d / lam
        assert np.allclose(T, 1 / (1 + F * np.sin(delta / 2) ** 2), atol=1e-12)

    def test_absorbing_film(self):
        n = 1.5 + 0.1j
        lam = np.linspace(400e-9, 800e-9, 20)
        m = multilayer_response([n], [1e-6], lam)
        assert np.all(m["A"] > 0) and np.all(m["A"] < 1)
        assert np.allclose(m["R"] + m["T"] + m["A"], 1)
        # Thick film: T ≈ (1 - R1)² exp(-4πκd/λ) when multiple reflections are weak
        R1 = abs((1 - n) / (1 + n)) ** 2
        approx = (1 - R1) ** 2 * np.exp(-4 * np.pi * 0.1 * 1e-6 / lam)
        assert np.allclose(m["T"], approx, rtol=0.03)

    def test_metal_mirror(self):
        assert multilayer_response([], [], 600e-9, 1.0, 0.05 + 4j)["R"] > 0.98

    @pytest.mark.parametrize("pol", ["s", "p"])
    def test_oblique_stack_conserves_energy(self, pol):
        idx, th = bragg_mirror(2.0, 1.45, 5, 800e-9)
        m = multilayer_response(idx, th, np.linspace(600e-9, 1000e-9, 50), 1.0, 1.52, 35.0, pol)
        assert np.allclose(m["R"] + m["T"], 1.0, atol=1e-12)

    def test_frustrated_total_internal_reflection(self):
        """Evanescent coupling across a thin air gap between two glass prisms."""
        lam = 600e-9
        thc = critical_angle(1.5, 1.0)
        T = [multilayer_response([1.0], [g], lam, 1.5, 1.5, thc + 10, "s")["T"]
             for g in (50e-9, 200e-9, 800e-9)]
        assert T[0] > T[1] > T[2] > 0 and T[2] < 1e-3
