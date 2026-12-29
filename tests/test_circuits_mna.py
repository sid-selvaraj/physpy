"""Rigorous validation of the Modified Nodal Analysis engine.

Every test checks against a closed-form circuit-theory result or a
network theorem (KCL, Tellegen, superposition, Thévenin).
"""

import numpy as np
import pytest

from physpy.electromagnetism.circuits import (
    ACCurrentSource,
    ACVoltageSource,
    Capacitor,
    Circuit,
    CurrentSource,
    Inductor,
    Resistor,
    VoltageSource,
)


def ground_circuit():
    c = Circuit()
    c.add_node(0, gnd=True)
    return c


# ---------------------------------------------------------------------------
# DC
# ---------------------------------------------------------------------------

class TestDC:
    def test_floating_voltage_source(self):
        """A voltage source between two non-ground nodes (old solver got this wrong).

        0 --R1(1k)-- 1 --[V=5V, 1->2]-- 2 --R2(1k)-- 0, plus 10 V at node 3 feeding node 1.
        """
        c = ground_circuit()
        c.add(0, 3, VoltageSource("Vin", 10.0))
        c.add(3, 1, Resistor("Ra", 1000.0))
        c.add(1, 2, VoltageSource("Vf", 5.0))      # V2 = V1 + 5
        c.add(2, 0, Resistor("Rb", 1000.0))
        sol = c.solve_dc()
        V = sol["node_voltages"]
        # Series loop: 10 + 5 = I (Ra + Rb)  ->  I = 7.5 mA, V1 = 10 - 7.5 = 2.5, V2 = 7.5
        assert np.isclose(V[2] - V[1], 5.0)
        assert np.isclose(V[1], 2.5)
        assert np.isclose(V[2], 7.5)
        assert np.isclose(sol["branch_currents"]["Vf"], 7.5e-3)
        assert np.isclose(sol["branch_currents"]["Vin"], 7.5e-3)

    def test_voltage_source_current_with_mixed_loads(self):
        """Source current equals total load current, including through current sources."""
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V1", 12.0))
        c.add(1, 0, Resistor("R1", 100.0))
        c.add(1, 2, Resistor("R2", 200.0))
        c.add(2, 0, Resistor("R3", 400.0))
        c.add(1, 0, CurrentSource("Isink", 0.01))   # draws 10 mA out of node 1
        sol = c.solve_dc()
        I_expected = 12 / 100 + 12 / 600 + 0.01
        assert np.isclose(sol["branch_currents"]["V1"], I_expected)

    def test_inductor_is_dc_short_with_solved_current(self):
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V1", 9.0))
        c.add(1, 2, Resistor("R1", 300.0))
        c.add(2, 0, Inductor("L1", 1e-3))
        sol = c.solve_dc()
        assert np.isclose(sol["node_voltages"][2], 0.0, atol=1e-12)
        assert np.isclose(sol["branch_currents"]["L1"], 9.0 / 300.0)

    def test_capacitor_is_dc_open(self):
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V1", 9.0))
        c.add(1, 2, Resistor("R1", 300.0))
        c.add(2, 0, Capacitor("C1", 1e-6))
        c.add(2, 0, Resistor("R2", 600.0))
        sol = c.solve_dc()
        assert np.isclose(sol["node_voltages"][2], 6.0)
        assert sol["branch_currents"]["C1"] == 0.0

    def test_wheatstone_bridge_balanced(self):
        """Balanced bridge (R1/R2 = R3/R4) carries no current through the galvanometer."""
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V", 10.0))
        c.add(1, 2, Resistor("R1", 100.0))
        c.add(2, 0, Resistor("R2", 200.0))
        c.add(1, 3, Resistor("R3", 150.0))
        c.add(3, 0, Resistor("R4", 300.0))
        c.add(2, 3, Resistor("Rg", 50.0))
        sol = c.solve_dc()
        assert abs(sol["branch_currents"]["Rg"]) < 1e-15

    def test_kcl_every_node(self):
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V1", 5.0))
        c.add(1, 2, Resistor("R1", 220.0))
        c.add(2, 3, Resistor("R2", 330.0))
        c.add(3, 0, Resistor("R3", 470.0))
        c.add(2, 0, Resistor("R4", 1000.0))
        c.add(0, 3, CurrentSource("I1", 2e-3))
        sol = c.solve_dc()
        I = sol["branch_currents"]
        for node in c.nodes:
            net = 0.0
            for conn in c.connections:
                if conn.from_node == node:
                    net -= I[conn.element.name]
                if conn.to_node == node:
                    net += I[conn.element.name]
            assert abs(net) < 1e-12, f"KCL violated at node {node}: {net}"

    def test_tellegen_power_balance(self):
        """Sum of absorbed power over all elements is exactly zero."""
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V1", 5.0))
        c.add(1, 2, Resistor("R1", 220.0))
        c.add(2, 0, Resistor("R2", 330.0))
        c.add(0, 2, CurrentSource("I1", 3e-3))
        c.add(2, 3, Inductor("L1", 1e-3))
        c.add(3, 0, Resistor("R3", 100.0))
        P = c.solve_dc()["power"]
        assert abs(sum(P.values())) < 1e-12
        assert P["R1"] > 0 and P["R2"] > 0 and P["R3"] > 0

    def test_superposition(self):
        """Response to two sources = sum of responses to each alone."""
        def build(v, i):
            c = ground_circuit()
            c.add(0, 1, VoltageSource("V", v))
            c.add(1, 2, Resistor("R1", 100.0))
            c.add(2, 0, Resistor("R2", 300.0))
            c.add(0, 2, CurrentSource("I", i))
            return c.solve_dc()["node_voltages"][2]

        assert np.isclose(build(6.0, 0.02), build(6.0, 0.0) + build(0.0, 0.02))

    def test_thevenin_equivalent(self):
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V", 12.0))
        c.add(1, 2, Resistor("R1", 4000.0))
        c.add(2, 0, Resistor("R2", 12000.0))
        th = c.thevenin(2)
        assert np.isclose(th["V_th"], 9.0)
        assert np.isclose(th["R_th"], 3000.0)
        # Loading with R_L gives V_th * R_L / (R_th + R_L)
        c.add(2, 0, Resistor("RL", 6000.0))
        assert np.isclose(c.solve_dc()["node_voltages"][2], 9.0 * 6000 / 9000)

    def test_floating_node_raises(self):
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V", 1.0))
        c.add(1, 0, Resistor("R", 1.0))
        c.add(2, 3, Resistor("Rfloat", 1.0))
        with pytest.raises(ValueError, match="singular"):
            c.solve_dc()

    def test_validation(self):
        with pytest.raises(ValueError):
            Resistor("R", 0.0)
        with pytest.raises(ValueError):
            Capacitor("C", -1.0)
        c = ground_circuit()
        c.add(0, 1, Resistor("R", 1.0))
        with pytest.raises(ValueError, match="Duplicate"):
            c.add(1, 0, Resistor("R", 2.0))
        with pytest.raises(ValueError, match="ground"):
            Circuit().solve_dc()

    def test_add_node_preserves_ground(self):
        c = Circuit()
        c.add_node(0, gnd=True)
        c.add_node(0)
        assert c.nodes[0]["gnd"]


# ---------------------------------------------------------------------------
# AC
# ---------------------------------------------------------------------------

class TestAC:
    def test_rc_lowpass_transfer_function(self):
        R, C = 1e3, 100e-9
        fc = 1 / (2 * np.pi * R * C)
        c = ground_circuit()
        c.add(0, 1, ACVoltageSource("Vin", 1.0, frequency=fc))
        c.add(1, 2, Resistor("R", R))
        c.add(2, 0, Capacitor("C", C))
        f = np.logspace(1, 6, 60)
        resp = c.frequency_response(f, output_node=2)
        H_exact = 1 / (1 + 1j * 2 * np.pi * f * R * C)
        assert np.allclose(resp["H"], H_exact, rtol=1e-10)
        # -3 dB and -45 degrees at the corner frequency
        at_fc = c.frequency_response([fc], output_node=2)
        assert np.isclose(at_fc["magnitude_db"][0], -10 * np.log10(2), atol=1e-9)
        assert np.isclose(at_fc["phase_deg"][0], -45.0, atol=1e-9)

    def test_rlc_bandpass_peak_and_bandwidth(self):
        """Series RLC, output across R: peak at f0, bandwidth = R/(2πL)."""
        R, L, C = 50.0, 10e-3, 1e-6
        f0 = 1 / (2 * np.pi * np.sqrt(L * C))
        c = ground_circuit()
        c.add(0, 1, ACVoltageSource("Vin", 1.0, frequency=f0))
        c.add(1, 2, Inductor("L", L))
        c.add(2, 3, Capacitor("C", C))
        c.add(3, 0, Resistor("R", R))
        f = np.linspace(0.5 * f0, 1.5 * f0, 20001)
        mag = np.abs(c.frequency_response(f, output_node=3)["H"])
        assert np.isclose(f[np.argmax(mag)], f0, rtol=1e-4)
        half_power = f[mag >= 1 / np.sqrt(2)]
        bw = half_power[-1] - half_power[0]
        assert np.isclose(bw, R / (2 * np.pi * L), rtol=2e-3)

    def test_ac_current_source_parallel_rlc(self):
        """Parallel RLC driven by a current source: at resonance V = I·R."""
        R, L, C, I0 = 2000.0, 1e-3, 1e-9, 1e-3
        f0 = 1 / (2 * np.pi * np.sqrt(L * C))
        c = ground_circuit()
        c.add(0, 1, ACCurrentSource("I", I0, frequency=f0))
        c.add(1, 0, Resistor("R", R))
        c.add(1, 0, Inductor("L", L))
        c.add(1, 0, Capacitor("C", C))
        sol = c.solve_ac()
        assert np.isclose(sol["node_voltages"][1], I0 * R, rtol=1e-9)
        # Tank currents are Q times the drive and cancel each other
        Q = R * np.sqrt(C / L)
        assert np.isclose(abs(sol["branch_currents"]["L"]), Q * I0, rtol=1e-9)
        assert np.isclose(sol["branch_currents"]["L"] + sol["branch_currents"]["C"], 0, atol=1e-15)

    def test_complex_power_balance(self):
        c = ground_circuit()
        c.add(0, 1, ACVoltageSource("V", 10.0, frequency=1e3, phase_deg=30))
        c.add(1, 2, Resistor("R", 50.0))
        c.add(2, 0, Inductor("L", 5e-3))
        c.add(2, 0, Capacitor("C", 2e-6))
        S = c.solve_ac()["power"]
        assert abs(sum(S.values())) < 1e-12
        assert np.isclose(S["R"].imag, 0, atol=1e-15)   # resistor: real power only
        assert abs(S["L"].real) < 1e-15                 # inductor: reactive only
        assert S["L"].imag > 0 > S["C"].imag

    def test_dc_sources_inactive_in_ac(self):
        """Superposition: DC sources are shorted/opened in AC analysis."""
        c = ground_circuit()
        c.add(0, 1, ACVoltageSource("Vac", 1.0, frequency=1e3))
        c.add(1, 2, Resistor("R1", 100.0))
        c.add(2, 3, VoltageSource("Vdc", 5.0))   # shorted in AC
        c.add(3, 0, Resistor("R2", 100.0))
        c.add(0, 2, CurrentSource("Idc", 1.0))   # open in AC
        sol = c.solve_ac()
        assert np.isclose(sol["node_voltages"][3], 0.5)

    def test_frequency_inference(self):
        c = ground_circuit()
        c.add(0, 1, ACVoltageSource("V1", 1.0, frequency=50.0))
        c.add(1, 0, Resistor("R", 1.0))
        assert c.solve_ac()["frequency"] == 50.0
        c.add(0, 2, ACVoltageSource("V2", 1.0, frequency=60.0))
        c.add(2, 0, Resistor("R2", 1.0))
        with pytest.raises(ValueError, match="several frequencies"):
            c.solve_ac()
        # Explicit frequency: only matching sources are active
        sol = c.solve_ac(60.0)
        assert np.isclose(sol["node_voltages"][1], 0.0)
        assert np.isclose(sol["node_voltages"][2], 1.0)


# ---------------------------------------------------------------------------
# Transient
# ---------------------------------------------------------------------------

class TestTransient:
    def test_rc_charging(self):
        R, C, V = 1e3, 1e-6, 5.0
        tau = R * C
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V", V))
        c.add(1, 2, Resistor("R", R))
        c.add(2, 0, Capacitor("C", C))
        sol = c.solve_transient(t_max=5 * tau, dt=tau / 200)
        exact = V * (1 - np.exp(-sol["t"] / tau))
        assert np.max(np.abs(sol["node_voltages"][2] - exact)) < 5e-3 * V
        # Capacitor current consistent with C dV/dt ≈ (V - Vc)/R
        i_exact = V / R * np.exp(-sol["t"][1:] / tau)
        assert np.allclose(sol["branch_currents"]["C"][-1], i_exact[-1], atol=1e-5)

    def test_trapezoidal_is_second_order(self):
        R, C, V = 1e3, 1e-6, 1.0
        tau = R * C

        def err(dt):
            c = ground_circuit()
            c.add(0, 1, VoltageSource("V", V))
            c.add(1, 2, Resistor("R", R))
            c.add(2, 0, Capacitor("C", C))
            s = c.solve_transient(t_max=2 * tau, dt=dt, initial="zero")
            # Compare away from the startup step
            mask = s["t"] > 0.5 * tau
            return np.max(np.abs(s["node_voltages"][2][mask] - V * (1 - np.exp(-s["t"][mask] / tau))))

        e1, e2 = err(tau / 50), err(tau / 100)
        assert e1 / e2 > 1.8   # halving dt cuts error by >1.8x (≈ 2-4x)

    def test_rl_current_rise(self):
        R, L, V = 10.0, 1e-3, 1.0
        tau = L / R
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V", V))
        c.add(1, 2, Resistor("R", R))
        c.add(2, 0, Inductor("L", L))
        sol = c.solve_transient(t_max=6 * tau, dt=tau / 200)
        exact = V / R * (1 - np.exp(-sol["t"] / tau))
        assert np.max(np.abs(sol["branch_currents"]["L"] - exact)) < 5e-3 * V / R

    def test_lc_oscillation_frequency_and_energy(self):
        """Lossless LC from DC initial state oscillates at 1/(2π√LC) with constant energy."""
        L, C = 1e-3, 1e-6
        f0 = 1 / (2 * np.pi * np.sqrt(L * C))
        # DC state: a 1 A source holds 1 A in L (C at 0 V); it switches off at t = 0+.
        c2 = ground_circuit()
        c2.add(0, 2, CurrentSource("Ikick", 1.0, waveform=lambda t: 0.0))
        c2.add(2, 0, Inductor("L", L))
        c2.add(2, 0, Capacitor("C", C))
        T = 1 / f0
        sol = c2.solve_transient(t_max=20 * T, dt=T / 400, initial="dc")
        iL = sol["branch_currents"]["L"]
        vC = sol["node_voltages"][2]
        energy = 0.5 * L * iL**2 + 0.5 * C * vC**2
        assert np.isclose(iL[0], 1.0)
        assert np.max(np.abs(energy / energy[0] - 1)) < 1e-3
        # Frequency from zero crossings of the inductor current
        # count each crossing once, even if a sample lands exactly on zero (np.sign would give 0 and double-count)
        down = (iL[:-1] > 0) & (iL[1:] <= 0)
        up = (iL[:-1] < 0) & (iL[1:] >= 0)
        crossings = sol["t"][1:][down | up]
        f_meas = 1 / (2 * np.mean(np.diff(crossings)))
        assert np.isclose(f_meas, f0, rtol=1e-3)

    def test_transient_converges_to_phasor_steady_state(self):
        """After transients decay, the time-domain solution equals Re{V e^{jωt}}."""
        R, C, f = 1e3, 1e-6, 500.0
        c = ground_circuit()
        c.add(0, 1, ACVoltageSource("V", 2.0, frequency=f, phase_deg=20))
        c.add(1, 2, Resistor("R", R))
        c.add(2, 0, Capacitor("C", C))
        V2 = c.solve_ac()["node_voltages"][2]
        T = 1 / f
        sol = c.solve_transient(t_max=20 * T, dt=T / 500)
        t = sol["t"]
        mask = t > 15 * T  # >> RC = 1 ms
        steady = np.real(V2 * np.exp(1j * 2 * np.pi * f * t[mask]))
        assert np.max(np.abs(sol["node_voltages"][2][mask] - steady)) < 2e-4

    def test_underdamped_rlc_step(self):
        """Series RLC step response matches the analytic underdamped solution."""
        R, L, C, V = 20.0, 10e-3, 1e-6, 1.0
        a = R / (2 * L)
        w0 = 1 / np.sqrt(L * C)
        wd = np.sqrt(w0**2 - a**2)
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V", V))
        c.add(1, 2, Resistor("R", R))
        c.add(2, 3, Inductor("L", L))
        c.add(3, 0, Capacitor("C", C))
        T = 2 * np.pi / wd
        sol = c.solve_transient(t_max=5 * T, dt=T / 1000)
        t = sol["t"]
        exact = V * (1 - np.exp(-a * t) * (np.cos(wd * t) + a / wd * np.sin(wd * t)))
        assert np.max(np.abs(sol["node_voltages"][3] - exact)) < 2e-3

    def test_backward_euler_option(self):
        c = ground_circuit()
        c.add(0, 1, VoltageSource("V", 1.0))
        c.add(1, 2, Resistor("R", 1.0))
        c.add(2, 0, Capacitor("C", 1.0))
        sol = c.solve_transient(t_max=5.0, dt=0.01, method="backward_euler")
        assert np.isclose(sol["node_voltages"][2][-1], 1 - np.exp(-5.0), atol=5e-3)
        with pytest.raises(ValueError):
            c.solve_transient(t_max=1.0, dt=0.1, method="rk4")
