"""Validation of the 1D Yee FDTD solver against exact electromagnetics."""

import numpy as np
import pytest

from physpy.constants import c_light, epsilon_0, mu_0
from physpy.electromagnetism.waves_em import FDTDSolver1D, gaussian_pulse, ricker_wavelet
from physpy.optics import multilayer_response

C = c_light


def pulse_for(solver, cells=20):
    w = cells * solver.dx / C
    return gaussian_pulse(t0=5 * w, width=w), w


class TestPropagation:
    def test_magic_time_step_is_exact(self):
        """At S = 1 a pulse travels at exactly c with no change of shape."""
        s = FDTDSolver1D(0, 1, 1001, cfl=1.0)
        src, _ = pulse_for(s)
        out = s.solve(t_max=1.0 / C, source_func=src, source_pos_idx=200, probes=[400, 800])
        p1, p2 = out["probes"][400], out["probes"][800]
        lag = np.argmax(p2) - np.argmax(p1)
        assert lag * s.dt == pytest.approx(400 * s.dx / C, rel=1e-12)
        assert np.max(np.abs(np.roll(p1, lag) - p2)) < 1e-9 * p1.max()

    def test_right_moving_wave_has_B_equal_minus_E_over_c(self):
        s = FDTDSolver1D(0, 1, 1001, cfl=1.0)
        src, _ = pulse_for(s)
        s.solve(t_max=0.6 / C, source_func=src, source_pos_idx=200)
        right = s.x > 0.45
        i = np.flatnonzero(right)[np.argmax(np.abs(s.E[right]))]
        B_at_node = 0.5 * (s.B[i - 1] + s.B[i])
        assert B_at_node == pytest.approx(-s.E[i] / C, rel=5e-3)

    def test_speed_in_dielectric(self):
        n = 2.0
        s = FDTDSolver1D(0, 2, 4001, cfl=0.99, eps_r=lambda x: np.where(x > 1.0, n**2, 1.0))
        src, _ = pulse_for(s, 30)
        out = s.solve(t_max=2.6 / C, source_func=src, source_pos_idx=1000, probes=[2600, 3400])
        lag = np.argmax(out["probes"][3400]) - np.argmax(out["probes"][2600])
        assert 800 * s.dx / (lag * s.dt) == pytest.approx(C / n, rel=3e-3)

    def test_numerical_dispersion_relation(self):
        """Measured phase velocity of a 10-points-per-wavelength wave matches Yee's dispersion."""
        s = FDTDSolver1D(0, 1, 2001, cfl=0.5)
        lam = 10 * s.dx
        f = C / lam
        ramp = lambda t: np.sin(2 * np.pi * f * t) * min(1.0, t * f / 5)  # noqa: E731
        out = s.solve(t_max=0.9 / C, source_func=ramp, source_pos_idx=100, probes=[700, 1300],
                      hard_source=True)
        a, b = out["probes"][700], out["probes"][1300]
        t = out["t_probe"]
        late = t > 0.75 / C
        # Phase difference from the analytic signal over the steady window
        phase = np.angle(np.sum(b[late] * np.exp(-2j * np.pi * f * t[late]))
                         / np.sum(a[late] * np.exp(-2j * np.pi * f * t[late])))
        v_expected = s.numerical_phase_velocity(f)
        k_num = 2 * np.pi * f / v_expected
        expected_phase = np.angle(np.exp(-1j * k_num * 600 * s.dx))
        assert phase == pytest.approx(expected_phase, abs=2e-3)
        assert v_expected < C  # the Yee grid is slightly slow at S < 1


class TestInterfaces:
    def test_fresnel_reflection_and_transmission(self):
        n = 2.0
        s = FDTDSolver1D(0, 2, 4001, cfl=0.99,
                         eps_r=lambda x: np.where(x > 1.0 + 0.25e-3, n**2, 1.0))
        src, w = pulse_for(s, 30)
        out = s.solve(t_max=1.6 / C, source_func=src, source_pos_idx=1000, probes=[1500, 2600])
        a, b, t = out["probes"][1500], out["probes"][2600], out["t_probe"]
        inc = a.max()
        after = t > t[np.argmax(a)] + 4 * w
        refl = a[after][np.argmax(np.abs(a[after]))]
        assert refl / inc == pytest.approx((1 - n) / (1 + n), abs=2e-3)
        assert b.max() / inc == pytest.approx(2 / (1 + n), abs=2e-3)

    def test_pec_reflects_with_inversion(self):
        s = FDTDSolver1D(0, 1, 1001, cfl=1.0, boundary="pec")
        src, w = pulse_for(s)
        out = s.solve(t_max=1.4 / C, source_func=src, source_pos_idx=500, probes=[800])
        p, t = out["probes"][800], out["t_probe"]
        after = t > t[np.argmax(p)] + 4 * w
        assert p[after].min() == pytest.approx(-p.max(), rel=1e-9)

    def test_slab_reflectance_spectrum_matches_thin_film_theory(self):
        """FDTD reflection spectrum of a dielectric slab = analytic Fabry-Pérot (Airy) result."""
        n, N = 1.8, 6001
        L = 3.0
        dx = L / (N - 1)
        x_a = 1.5 + 0.5 * dx           # interfaces on half nodes
        d = 200 * dx
        slab = lambda x: np.where((x > x_a) & (x < x_a + d), n**2, 1.0)  # noqa: E731
        src = ricker_wavelet(f_peak=C / (60 * dx))
        kw = dict(t_max=6.0 / C, source_func=src, source_pos_idx=1000, probes=[1200])
        ref = FDTDSolver1D(0, L, N, cfl=0.99).solve(**kw)["probes"][1200]
        tot = FDTDSolver1D(0, L, N, cfl=0.99, eps_r=slab).solve(**kw)["probes"][1200]
        dt = 0.99 * dx / C
        nfft = 8 * len(ref)
        freqs = np.fft.rfftfreq(nfft, dt)
        Fi = np.fft.rfft(ref, nfft)
        Fr = np.fft.rfft(tot - ref, nfft)
        band = np.abs(Fi) > 0.2 * np.abs(Fi).max()
        R_fdtd = np.abs(Fr[band] / Fi[band]) ** 2
        R_exact = multilayer_response([n], [d], C / freqs[band])["R"]
        err = np.abs(R_fdtd - R_exact)
        ppw = C / freqs[band] / (n * dx)        # grid points per wavelength inside the slab
        well_resolved = ppw >= 40
        assert R_exact[well_resolved].max() > 0.2 and R_exact[well_resolved].min() < 0.02
        assert err[well_resolved].max() < 0.008
        # Residual error is Yee numerical dispersion: it shrinks with resolution
        assert err[ppw >= 80].max() < 0.25 * err[(ppw >= 30) & (ppw < 40)].max()


class TestConservationAndBoundaries:
    @pytest.mark.parametrize("boundary,N", [("pec", 501), ("periodic", 500)])
    def test_discrete_energy_conserved(self, boundary, N):
        s = FDTDSolver1D(0, 1, N, cfl=0.9, boundary=boundary)
        src, w = pulse_for(s, 8)
        s.solve(t_max=12 * w, source_func=src, source_pos_idx=100)
        E0 = s.total_energy()
        s.solve(t_max=20 / C, source_func=lambda t: 0.0, reset=False)
        assert s.total_energy() == pytest.approx(E0, rel=1e-12)

    def test_mur_boundary_absorbs(self):
        s = FDTDSolver1D(0, 1, 501, cfl=0.99, boundary="mur")
        src, w = pulse_for(s, 8)
        s.solve(t_max=12 * w, source_func=src, source_pos_idx=250)
        E0 = s.total_energy()
        s.solve(t_max=3 / C, source_func=lambda t: 0.0, reset=False)
        assert s.total_energy() < 1e-8 * E0

    def test_cavity_resonances(self):
        """A PEC cavity of length L rings at f_m = m c / (2L)."""
        L = 1.0
        s = FDTDSolver1D(0, L, 201, cfl=1.0, boundary="pec")
        src, _ = pulse_for(s, 2)
        out = s.solve(t_max=400 * L / C, source_func=src, source_pos_idx=37, probes=[61])
        p = out["probes"][61]
        nfft = 8 * len(p)
        spec = np.abs(np.fft.rfft(p * np.hanning(len(p)), nfft))
        freqs = np.fft.rfftfreq(nfft, s.dt)
        f1 = C / (2 * L)
        for m in (1, 2, 3, 4):
            win = (freqs > (m - 0.4) * f1) & (freqs < (m + 0.4) * f1)
            f_peak = freqs[win][np.argmax(spec[win])]
            assert f_peak == pytest.approx(m * f1, rel=2e-3)

    def test_lossy_medium_attenuation(self):
        """CW wave in a conductor decays as exp(-αx) with the exact α."""
        f = 3e8
        w = 2 * np.pi * f
        sigma = 0.1 * w * epsilon_0
        s = FDTDSolver1D(0, 3, 3001, cfl=0.99, conductivity=sigma)
        ramp = lambda t: np.sin(w * t) * min(1.0, t * f / 3)  # noqa: E731
        out = s.solve(t_max=6 / f, source_func=ramp, source_pos_idx=300, probes=[800, 1300],
                      hard_source=True)
        late = out["t_probe"] > 4 / f
        A1 = np.max(np.abs(out["probes"][800][late]))
        A2 = np.max(np.abs(out["probes"][1300][late]))
        alpha = w * np.sqrt(mu_0 * epsilon_0 / 2) * np.sqrt(np.sqrt(1 + (sigma / (w * epsilon_0)) ** 2) - 1)
        assert np.log(A1 / A2) / (500 * s.dx) == pytest.approx(alpha, rel=0.02)


class TestAPI:
    def test_grid_and_staggering(self):
        s = FDTDSolver1D(x_min=0, x_max=1.0, num_points=256)
        assert len(s.x) == 256 and s.x[0] == 0 and np.isclose(s.x[-1], 1.0)
        assert len(s.B) == 255 and np.allclose(s.x_B, s.x[:-1] + s.dx / 2)
        assert s.dt == pytest.approx(0.99 * s.dx / C)

    def test_frames(self):
        s = FDTDSolver1D(0, 1, 128)
        out = s.solve(t_max=200 * s.dt, save_every=10)
        assert out["E"].shape == (21, 128) and out["B"].shape == (21, 127)
        assert np.allclose(np.diff(out["t"]), 10 * s.dt)

    def test_validation(self):
        with pytest.raises(ValueError):
            FDTDSolver1D(cfl=1.2)
        with pytest.raises(ValueError):
            FDTDSolver1D(boundary="open")
        with pytest.raises(ValueError):
            FDTDSolver1D(num_points=10, eps_r=np.ones(5))
        with pytest.raises(ValueError):
            FDTDSolver1D(eps_r=-1.0)

    def test_energy_density_and_poynting(self):
        s = FDTDSolver1D(0, 1, 16)
        E, B = np.full(16, 2.0), np.full(16, -2.0 / C)
        assert np.allclose(s.energy_density(E, B), epsilon_0 * 4.0)
        assert np.allclose(s.poynting_vector(E, B), 4.0 / (mu_0 * C))  # flows toward +x
