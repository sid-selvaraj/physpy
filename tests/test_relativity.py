"""Special relativity, each result checked by an independent route."""

import numpy as np
import pytest

from physpy.constants import c_light as c
from physpy.constants import e_charge, h_planck, m_electron, m_proton
from physpy.relativity import (
    ChargedParticle, aberration, add_velocities, beta_from_gamma, boost, boost_matrix,
    compton_wavelength_shift, decay_products, doppler_factor, four_momentum, four_velocity, gamma,
    interval_squared, invariant_mass, kinetic_energy, lab_four_momentum, length_contraction, mandelstam_s,
    minkowski_dot, momentum, photon_rocket_mass_ratio, rapidity, rest_energy, speed_from_kinetic_energy,
    thomas_wigner_angle, threshold_beam_energy, time_dilation, total_energy, two_body_decay_momentum,
    velocity_from_four_velocity,
)

ETA = np.diag([1.0, -1.0, -1.0, -1.0])
MEV = e_charge * 1e6                       # joules
MEV_C2 = MEV / c**2                        # kg
MEV_C = MEV / c                            # kg m/s


def random_velocity(rng, max_beta=0.95):
    d = rng.normal(size=3)
    return d / np.linalg.norm(d) * rng.uniform(0.0, max_beta) * c


class TestLorentzTransformations:
    @pytest.mark.parametrize("seed", range(6))
    def test_boost_matrix_is_a_lorentz_transformation(self, seed):
        v = random_velocity(np.random.default_rng(seed))
        L = boost_matrix(v)
        assert np.allclose(L.T @ ETA @ L, ETA, atol=1e-12)           # preserves the metric
        assert np.linalg.det(L) == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(L, L.T)                                   # a pure boost is symmetric
        assert np.allclose(boost_matrix(-v) @ L, np.eye(4), atol=1e-12)

    @pytest.mark.parametrize("seed", range(6))
    def test_interval_is_invariant(self, seed):
        rng = np.random.default_rng(10 + seed)
        event = np.concatenate([[rng.normal()], rng.normal(size=3)]) * 1e3
        assert interval_squared(boost(event, random_velocity(rng))) == pytest.approx(
            interval_squared(event), rel=1e-10)

    def test_collinear_boosts_compose_by_rapidity(self):
        v1, v2 = 0.6 * c, 0.7 * c
        composite = boost_matrix([v1, 0, 0]) @ boost_matrix([v2, 0, 0])
        v = (v1 + v2) / (1 + v1 * v2 / c**2)
        assert np.allclose(composite, boost_matrix([v, 0, 0]), atol=1e-12)
        assert rapidity(v) == pytest.approx(rapidity(v1) + rapidity(v2), rel=1e-12)

    def test_closed_form_velocity_addition_agrees_with_boosting_four_velocities(self):
        """General (non-collinear) case: closed form vs transforming the particle's four-velocity."""
        rng = np.random.default_rng(3)
        for _ in range(8):
            v, u = random_velocity(rng), random_velocity(rng)
            via_boost = velocity_from_four_velocity(boost(four_velocity(u), -v))
            assert np.allclose(add_velocities(v, u), via_boost, rtol=1e-10, atol=1e-6)

    def test_velocity_addition_never_reaches_c_and_is_not_commutative(self):
        v, u = np.array([0.99 * c, 0, 0]), np.array([0.99 * c, 0, 0])
        assert np.linalg.norm(add_velocities(v, u)) < c
        assert add_velocities([0.9 * c, 0, 0], [0, 0.9 * c, 0]) != pytest.approx(
            add_velocities([0, 0.9 * c, 0], [0.9 * c, 0, 0]))
        a, b = add_velocities([0.5 * c, 0, 0], [0, 0.5 * c, 0]), add_velocities([0, 0.5 * c, 0], [0.5 * c, 0, 0])
        assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(b), rel=1e-12)   # same speed, rotated direction

    def test_light_speed_is_invariant(self):
        assert np.linalg.norm(add_velocities([0.8 * c, 0, 0], [0.9999999 * c, 0, 0])) < c
        photon = np.array([1.0, 0.6, 0.8, 0.0])                      # a null four-vector
        assert interval_squared(boost(photon, random_velocity(np.random.default_rng(1)))) == pytest.approx(0, abs=1e-12)

    def test_four_velocity_norm_is_c(self):
        u = four_velocity(random_velocity(np.random.default_rng(5)))
        assert minkowski_dot(u, u) == pytest.approx(c**2, rel=1e-12)

    def test_time_dilation_by_boosting_events(self):
        tau, v = 2.197e-6, 0.994 * c                                 # muon lifetime and speed
        proper = np.array([c * tau, 0, 0, 0])                         # two ticks of a clock at the origin
        assert boost(proper, [-v, 0, 0])[0] / c == pytest.approx(gamma(v) * tau, rel=1e-12)
        assert time_dilation(tau, v) == pytest.approx(gamma(v) * tau)
        assert gamma(0.994 * c) == pytest.approx(9.1424, rel=1e-4)

    def test_length_contraction_by_simultaneous_events(self):
        """Measure a moving rod's ends at the same instant of the new frame, using explicit boosts."""
        L0, v = 3.0, 0.8 * c
        Lam = boost_matrix([v, 0, 0])
        ct_end = -Lam[0, 1] * L0 / Lam[0, 0]                          # time of the far-end event with t' = 0
        end = Lam @ np.array([ct_end, L0, 0, 0])
        start = Lam @ np.array([0, 0, 0, 0])
        assert end[0] == pytest.approx(0, abs=1e-12) and start[0] == 0
        assert abs(end[1] - start[1]) == pytest.approx(L0 / gamma(v), rel=1e-12)
        assert length_contraction(L0, v) == pytest.approx(L0 * 0.6)

    def test_gamma_helpers(self):
        assert gamma(0.6 * c) == pytest.approx(1.25)
        assert beta_from_gamma(1.25) == pytest.approx(0.6)
        g = 1.0 + 1e-14                                   # the stored float is 1 + 9.99e-15, so use what is really stored
        assert beta_from_gamma(g) == pytest.approx(np.sqrt(2 * (g - 1.0)), rel=1e-6)   # no cancellation
        for bad in (c, 1.5 * c):
            with pytest.raises(ValueError):
                gamma(bad)
        with pytest.raises(ValueError):
            beta_from_gamma(0.5)

    def test_velocity_validation(self):
        with pytest.raises(ValueError):
            boost_matrix([c, 0, 0])
        with pytest.raises(ValueError):
            boost_matrix([1.0, 2.0])
        assert np.allclose(boost_matrix(0.0), np.eye(4))
        assert np.allclose(boost_matrix([3.0, 0, 0]), boost_matrix(3.0))


class TestDopplerAberration:
    @pytest.mark.parametrize("beta", [0.1, 0.6, 0.95])
    def test_longitudinal_doppler(self, beta):
        assert doppler_factor(beta * c, 0.0) == pytest.approx(np.sqrt((1 + beta) / (1 - beta)))
        assert doppler_factor(beta * c, np.pi) == pytest.approx(np.sqrt((1 - beta) / (1 + beta)))

    @pytest.mark.parametrize("emission_angle", [0.0, 0.7, 1.9, 3.0])
    def test_doppler_by_boosting_a_photon(self, emission_angle):
        """Photon emitted in the source frame, then boosted to the observer's frame."""
        beta = 0.7
        k_src = np.array([1.0, np.cos(emission_angle), np.sin(emission_angle), 0.0])      # f0 = 1
        k_obs = boost(k_src, [-beta * c, 0, 0])             # observer moves at -v as seen by the source
        theta_obs = np.arccos(k_obs[1] / k_obs[0])           # angle to the source's velocity (+x)
        assert k_obs[0] == pytest.approx(doppler_factor(beta * c, theta_obs), rel=1e-12)

    def test_transverse_doppler_is_time_dilation(self):
        assert doppler_factor(0.8 * c, np.pi / 2) == pytest.approx(0.6)       # 1 / gamma

    @pytest.mark.parametrize("angle", [0.3, 1.2, 2.5])
    def test_aberration_by_boosting_a_photon(self, angle):
        beta = 0.5
        k = np.array([1.0, np.cos(angle), np.sin(angle), 0.0])
        k2 = boost(k, [beta * c, 0, 0])
        assert aberration(beta * c, angle) == pytest.approx(np.arccos(k2[1] / k2[0]), rel=1e-12)

    def test_aberration_of_a_perpendicular_ray(self):
        """A ray perpendicular to the motion in one frame leans backward by arccos(-b) in a frame moving along +x."""
        assert aberration(0.9 * c, np.pi / 2) == pytest.approx(np.arccos(-0.9), rel=1e-12)
        assert aberration(0.9 * c, np.pi / 2) > np.pi / 2
        assert aberration(0.9 * c, np.pi) == pytest.approx(np.pi)             # head-on ray stays head-on


class TestThomasWigner:
    @staticmethod
    def rotation_angle(v1, v2):
        w = add_velocities(v1, v2)
        # B2 B1 = R B(w): the combined transformation is a pure boost to the final frame's velocity w, then a rotation
        R = boost_matrix(v2) @ boost_matrix(v1) @ np.linalg.inv(boost_matrix(w))
        assert np.allclose(R[0], [1, 0, 0, 0], atol=1e-12) and np.allclose(R[:, 0], [1, 0, 0, 0], atol=1e-12)
        r = R[1:, 1:]
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)               # a proper rotation
        return np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))

    @pytest.mark.parametrize("v1,v2", [([0.8, 0, 0], [0, 0.8, 0]), ([0.5, 0.3, 0], [-0.2, 0.7, 0.1]),
                                       ([0.9, 0, 0], [0.1, 0.9, 0.2])])
    def test_formula_matches_extracted_rotation(self, v1, v2):
        v1, v2 = np.array(v1) * c, np.array(v2) * c
        assert thomas_wigner_angle(v1, v2) == pytest.approx(self.rotation_angle(v1, v2), rel=1e-9)

    def test_collinear_has_no_rotation_and_low_speed_limit(self):
        assert thomas_wigner_angle([0.5 * c, 0, 0], [0.7 * c, 0, 0]) == pytest.approx(0, abs=1e-6)
        b = 1e-3
        small = thomas_wigner_angle([b * c, 0, 0], [0, b * c, 0])
        assert small == pytest.approx(0.5 * b * b, rel=1e-5)             # (1/2)|v1 x v2| / c^2
        assert thomas_wigner_angle([1.0, 0, 0], [0, 1.0, 0]) == pytest.approx(0.5 * (1 / c) ** 2, rel=1e-5)  # no cancellation at 1 m/s
        assert thomas_wigner_angle([0, 0, 0], [0.5 * c, 0, 0]) == 0.0


class TestKinematics:
    def test_low_speed_kinetic_energy_has_no_cancellation(self):
        assert kinetic_energy(1.0, 1.0) == pytest.approx(0.5, rel=1e-12)  # naive (gamma - 1) m c^2 is garbage here
        v = 0.9 * c
        assert kinetic_energy(2.0, v) == pytest.approx((gamma(v) - 1) * 2.0 * c**2, rel=1e-12)

    def test_energy_momentum_relation(self):
        m, v = 3e-27, 0.77 * c
        E, p = total_energy(m, v), momentum(m, v)
        assert E**2 == pytest.approx((p * c) ** 2 + rest_energy(m) ** 2, rel=1e-12)
        assert E == pytest.approx(rest_energy(m) + kinetic_energy(m, v), rel=1e-12)

    def test_speed_from_kinetic_energy_round_trip(self):
        for v in (1.0, 1e5, 0.5 * c, 0.999999 * c):
            assert speed_from_kinetic_energy(m_electron, kinetic_energy(m_electron, v)) == pytest.approx(v, rel=1e-9)
        with pytest.raises(ValueError):
            speed_from_kinetic_energy(1.0, -1.0)

    def test_single_particle_invariant_mass_is_rest_mass(self):
        assert invariant_mass(four_momentum(m_proton, random_velocity(np.random.default_rng(2)))) == pytest.approx(
            m_proton, rel=1e-12)

    @pytest.mark.parametrize("M,m1,m2,expected", [
        (139.57039, 105.6583755, 0.0, 29.792),          # pi+ -> mu+ nu
        (493.677, 105.6583755, 0.0, 235.53),            # K+  -> mu+ nu
    ])
    def test_two_body_decay_momentum_known_values(self, M, m1, m2, expected):
        p = two_body_decay_momentum(M * MEV_C2, m1 * MEV_C2, m2 * MEV_C2)
        assert p / MEV_C == pytest.approx(expected, abs=0.01)

    def test_decay_conserves_four_momentum(self):
        M, m1, m2 = 497.6 * MEV_C2, 139.57 * MEV_C2, 139.57 * MEV_C2    # K0 -> pi+ pi-
        p1, p2 = decay_products(M, m1, m2, direction=(1, 2, 3))
        assert np.allclose(p1 + p2, [M * c, 0, 0, 0], rtol=1e-12, atol=1e-30)
        assert invariant_mass(p1) == pytest.approx(m1, rel=1e-12)
        assert invariant_mass(p1, p2) == pytest.approx(M, rel=1e-12)

    def test_decay_in_flight_boost_reproduces_parent_four_momentum(self):
        """Boost both products to the lab: their sum must be the parent's four-momentum (checks the sign too)."""
        M, m1, m2 = 139.57 * MEV_C2, 105.66 * MEV_C2, 0.0
        V = np.array([0.3, -0.5, 0.6]) * c * 0.9
        p1, p2 = decay_products(M, m1, m2, direction=(0.2, 0.9, -0.4))
        q1, q2 = lab_four_momentum(p1, V), lab_four_momentum(p2, V)
        assert np.allclose(q1 + q2, four_momentum(M, V), rtol=1e-10)
        assert invariant_mass(q1, q2) == pytest.approx(M, rel=1e-9)
        assert invariant_mass(q1) == pytest.approx(m1, rel=1e-9)

    def test_lab_energy_range_of_a_decay_product(self):
        M, m1, m2 = 139.57 * MEV_C2, 105.66 * MEV_C2, 0.0
        beta = 0.8
        g = float(gamma(beta * c))
        p1, _ = decay_products(M, m1, m2, direction=(0, 0, 1))
        pstar = p1[3]
        for sign in (+1, -1):
            pr, _ = decay_products(M, m1, m2, direction=(0, 0, sign))
            lab = lab_four_momentum(pr, [0, 0, beta * c])
            assert lab[0] == pytest.approx(g * (p1[0] + sign * beta * pstar), rel=1e-10)    # E/c = g (E*/c + b p*_par)

    def test_forbidden_decay(self):
        with pytest.raises(ValueError):
            two_body_decay_momentum(1.0, 0.7, 0.5)
        with pytest.raises(ValueError):
            decay_products(1.0, 0.4, 0.4, direction=(0, 0, 0))

    def test_proton_proton_antiproton_threshold(self):
        """p p -> p p p pbar needs a beam kinetic energy of 6 m c^2 on a fixed target."""
        E_th = threshold_beam_energy(m_proton, m_proton, [m_proton] * 4)
        assert E_th == pytest.approx(7 * rest_energy(m_proton), rel=1e-12)
        # build the collision explicitly and measure its invariant mass
        v_beam = speed_from_kinetic_energy(m_proton, E_th - rest_energy(m_proton))
        beam = four_momentum(m_proton, [v_beam, 0, 0])
        target = four_momentum(m_proton, [0, 0, 0])
        assert invariant_mass(beam, target) == pytest.approx(4 * m_proton, rel=1e-9)
        assert mandelstam_s(beam, target) == pytest.approx((4 * m_proton * c) ** 2, rel=1e-9)

    def test_photoproduction_threshold(self):
        """gamma p -> pi0 p: threshold photon energy ~ 144.7 MeV."""
        m_pi0 = 134.9768 * MEV_C2
        E_th = threshold_beam_energy(0.0, m_proton, [m_proton, m_pi0])
        assert E_th / MEV == pytest.approx(144.7, abs=0.1)
        photon = np.array([E_th / c, E_th / c, 0, 0])
        assert invariant_mass(photon, four_momentum(m_proton, [0, 0, 0])) == pytest.approx(m_proton + m_pi0, rel=1e-9)
        with pytest.raises(ValueError):
            threshold_beam_energy(m_proton, m_proton, [m_proton])

    @pytest.mark.parametrize("theta", [0.3, np.pi / 2, 2.6, np.pi])
    def test_compton_by_four_momentum_conservation(self, theta):
        lam = 2.0e-12
        k_in = h_planck / lam * np.array([1.0, 1.0, 0, 0])
        lam2 = lam + compton_wavelength_shift(theta, m_electron)
        k_out = h_planck / lam2 * np.array([1.0, np.cos(theta), np.sin(theta), 0])
        p_e_out = four_momentum(m_electron, [0, 0, 0]) + k_in - k_out
        assert minkowski_dot(p_e_out, p_e_out) == pytest.approx((m_electron * c) ** 2, rel=1e-9)
        assert compton_wavelength_shift(np.pi / 2, m_electron) == pytest.approx(2.42631e-12, rel=1e-5)

    def test_photon_rocket_by_conservation(self):
        beta, m_final = 0.6, 1.0
        M0 = float(photon_rocket_mass_ratio(beta * c)) * m_final
        rocket = four_momentum(m_final, [beta * c, 0, 0])
        initial = np.array([M0 * c, 0, 0, 0])
        photon = initial - rocket                                       # whatever is left must be the exhaust
        assert minkowski_dot(photon, photon) == pytest.approx(0, abs=1e-6 * (M0 * c) ** 2)   # massless
        assert photon[1] < 0                                           # emitted backwards
        assert photon_rocket_mass_ratio(0.0) == 1.0
        with pytest.raises(ValueError):
            photon_rocket_mass_ratio(c)


class TestChargedParticleDynamics:
    electron = ChargedParticle(m_electron, -e_charge)

    def test_pure_magnetic_field_conserves_energy_exactly_at_any_step_size(self):
        B = np.array([0.0, 0.0, 1.0])
        for steps in (7, 50, 2000):                                      # even a few steps per orbit
            out = self.electron.integrate([0, 0, 0], [0.6 * c, 0.3 * c, 0.1 * c], 1e-9, steps, B=B)
            assert np.ptp(out["kinetic_energy"]) < 1e-13 * out["kinetic_energy"][0]
            assert np.allclose(out["gamma"], out["gamma"][0], rtol=1e-13)

    def test_relativistic_gyrofrequency_and_radius(self):
        B, beta = 0.01, 0.9
        v = beta * c
        w = self.electron.cyclotron_frequency(B, v)
        r = self.electron.gyroradius(B, v)
        assert w == pytest.approx(abs(-e_charge) * B / (gamma(v) * m_electron))
        T = 2 * np.pi / w
        out = self.electron.integrate([0, 0, 0], [0, v, 0], 3 * T, 6000, B=[0, 0, B])
        x = out["x"]
        centre = 0.5 * (x.max(axis=0) + x.min(axis=0))
        assert np.hypot(*(x[:, :2] - centre[:2]).T).mean() == pytest.approx(r, rel=2e-3)
        phase = np.unwrap(np.arctan2(x[:, 1] - centre[1], x[:, 0] - centre[0]))
        slope = np.polyfit(out["t"], phase, 1)[0]
        assert abs(slope) == pytest.approx(w, rel=2e-3)
        assert np.sign(slope) == +1                                        # an electron circles counter-clockwise about +z

    def test_gyration_error_is_second_order(self):
        B, v = 0.02, 0.5 * c
        w = self.electron.cyclotron_frequency(B, v)
        T = 2 * np.pi / w
        errs = []
        for steps in (100, 200, 400):
            out = self.electron.integrate([0, 0, 0], [0, v, 0], T, steps, B=[0, 0, B])
            errs.append(np.linalg.norm(out["x"][-1]))                      # should return to the start after one period
        assert errs[0] / errs[1] == pytest.approx(4, rel=0.1) and errs[1] / errs[2] == pytest.approx(4, rel=0.1)

    def test_hyperbolic_motion_in_a_uniform_electric_field(self):
        E = 1e6
        proton = ChargedParticle(m_proton, e_charge)
        a = e_charge * E / m_proton
        t_max = 5 * c / a                                                   # reaches gamma ~ 5
        out = proton.integrate([0, 0, 0], [0, 0, 0], t_max, 20000, E=[E, 0, 0])
        x_exact, v_exact = proton.hyperbolic_motion(out["t"] + 0.5 * (out["t"][1] - out["t"][0]), E)
        assert np.allclose(out["v"][:, 0], v_exact, rtol=1e-9, atol=1e-6)
        x_exact_int = proton.hyperbolic_motion(out["t"], E)[0]               # positions live at the integer steps
        assert np.max(np.abs(out["x"][:, 0] - x_exact_int)) < 1e-7 * c**2 / a   # midpoint rule: O(dt^2), here ~1e-8
        assert out["v"][-1, 0] < c and out["gamma"][-1] == pytest.approx(np.sqrt(1 + 25), rel=1e-3)

    def test_work_energy_theorem(self):
        E, q = 3e5, e_charge
        proton = ChargedParticle(m_proton, q)
        out = proton.integrate([0, 0, 0], [0, 0, 0], 2e-6, 4000, E=[0, E, 0])
        dt = out["t"][1] - out["t"][0]
        y_half = out["x"][:, 1] + 0.5 * dt * out["v"][:, 1]                  # position at the half-step times (2nd order)
        late = slice(500, None)                                               # early on, y ~ a dt^2 is comparable to its own error
        assert np.allclose(out["kinetic_energy"][late], q * E * y_half[late], rtol=1e-6)

    def test_exb_drift_is_exact_for_E_below_cB(self):
        Ey, Bz = 0.3 * c * 0.01, 0.01                                       # E = 0.3 c B
        drift = ChargedParticle.exb_drift([0, Ey, 0], [0, 0, Bz])
        assert np.allclose(drift, [0.3 * c, 0, 0], rtol=1e-12)
        w = self.electron.cyclotron_frequency(Bz, 0.0)
        T = 2 * np.pi / w
        out = self.electron.integrate([0, 0, 0], [0, 0, 0], 300 * T, 300 * 400, E=[0, Ey, 0], B=[0, 0, Bz])
        mean_velocity = out["x"][-1] / out["t"][-1]
        assert mean_velocity[0] == pytest.approx(0.3 * c, rel=5e-3)
        assert abs(mean_velocity[1]) < 5e-3 * c and out["gamma"].max() < 1 / np.sqrt(1 - 0.3**2) * 2.5
        with pytest.raises(ValueError):
            ChargedParticle.exb_drift([c * 2.0, 0, 0], [0, 0, 1.0])

    def test_charge_sign_reverses_the_gyration_direction(self):
        positron = ChargedParticle(m_electron, e_charge)
        a = self.electron.integrate([0, 0, 0], [0, 1e6, 0], 1e-9, 200, B=[0, 0, 0.1])["x"][-1]
        b = positron.integrate([0, 0, 0], [0, 1e6, 0], 1e-9, 200, B=[0, 0, 0.1])["x"][-1]
        assert a[0] == pytest.approx(-b[0], rel=1e-9) and a[1] == pytest.approx(b[1], rel=1e-9)

    def test_energy_conserved_in_a_nonuniform_magnetic_field(self):
        L = 0.05

        def B(t, x):                                                         # a magnetic bottle (B_z grows with |z|)
            Bz = 0.1 * (1 + (x[2] / L) ** 2)
            return np.array([-0.1 * x[0] * x[2] / L**2, -0.1 * x[1] * x[2] / L**2, Bz])

        out = self.electron.integrate([1e-4, 0, 0], [0.2 * c, 0.1 * c, 0.1 * c], 5e-8, 20000, B=B)
        assert np.ptp(out["kinetic_energy"]) < 1e-12 * out["kinetic_energy"][0]

    def test_magnetic_mirror_conserves_the_adiabatic_invariant_and_reflects_at_the_predicted_point(self):
        """B_z = B0 (1 + z^2/L^2), with B_r from div B = 0. mu = u_perp^2 / B is conserved while the
        particle bounces; reflection happens where B = B0 v^2 / v_perp0^2, i.e. z = L sqrt(v^2/v_perp0^2 - 1)."""
        L, B0 = 0.5, 0.1

        def B(t, x):
            dBz = B0 * 2 * x[2] / L**2
            return np.array([-0.5 * x[0] * dBz, -0.5 * x[1] * dBz, B0 * (1 + (x[2] / L) ** 2)])

        v_perp, v_par = 0.3 * c, 0.1 * c
        T = 2 * np.pi / self.electron.cyclotron_frequency(B0, np.hypot(v_perp, v_par))
        out = self.electron.integrate([0, 0, 0], [v_perp, 0, v_par], 160 * T, 16000, B=B)
        x, u = out["x"], out["u"]
        Bvec = np.array([B(0.0, p) for p in x])
        Bmag = np.linalg.norm(Bvec, axis=1)
        u_par = np.sum(u * Bvec, axis=1) / Bmag
        mu = (np.sum(u**2, axis=1) - u_par**2) / Bmag
        assert np.ptp(mu) / mu.mean() < 5e-4
        z_mirror = L * np.sqrt((v_perp**2 + v_par**2) / v_perp**2 - 1.0)
        assert x[:, 2].max() == pytest.approx(z_mirror, rel=2e-3)
        assert x[:, 2].min() == pytest.approx(-z_mirror, rel=2e-3)
        assert np.sum(np.diff(np.sign(u_par)) != 0) >= 2                    # it bounced at both ends

    def test_validation(self):
        with pytest.raises(ValueError):
            ChargedParticle(0.0, 1.0)
        with pytest.raises(ValueError):
            self.electron.integrate([0, 0, 0], [c, 0, 0], 1e-9, 10)
        with pytest.raises(ValueError):
            self.electron.integrate([0, 0], [0, 0, 0], 1e-9, 10)
        with pytest.raises(ValueError):
            self.electron.integrate([0, 0, 0], [0, 0, 0], 1e-9, 0)
        with pytest.raises(ValueError):
            self.electron.integrate([0, 0, 0], [0, 0, 0], 1e-9, 10, E=[1.0, 2.0])
        with pytest.raises(ValueError):
            self.electron.hyperbolic_motion(1.0, 0.0)
