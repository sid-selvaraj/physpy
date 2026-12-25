"""Edge cases, error handling and secondary API of the circuit engine."""

import numpy as np
import pytest

from physpy.electromagnetism.circuits import (
    ACCurrentSource, ACVoltageSource, Capacitor, Circuit, CurrentSource, Inductor, Resistor,
    VoltageSource,
)
from physpy.electromagnetism.circuits_ac import ACCircuit


def base():
    c = Circuit()
    c.add_node(0, gnd=True)
    return c


class TestIllPosedNetlists:
    def test_floating_island(self):
        c = base()
        c.add(0, 1, VoltageSource("V", 5))
        c.add(1, 2, Resistor("R", 100))
        c.add(3, 4, Resistor("R2", 50))
        with pytest.raises(ValueError, match="singular"):
            c.solve_dc()

    def test_parallel_ideal_voltage_sources(self):
        c = base()
        c.add(0, 1, VoltageSource("V1", 5))
        c.add(0, 1, VoltageSource("V2", 6))
        with pytest.raises(ValueError, match="singular"):
            c.solve_dc()

    def test_current_source_into_open_circuit(self):
        c = base()
        c.add(0, 1, CurrentSource("I", 1e-3))
        with pytest.raises(ValueError, match="singular"):
            c.solve_dc()

    def test_no_ground(self):
        c = Circuit()
        c.add(1, 2, Resistor("R", 1))
        with pytest.raises(ValueError, match="ground"):
            c.solve_dc()

    def test_multiple_grounds(self):
        c = base()
        c.add_node(5, gnd=True)
        c.add(0, 1, Resistor("R", 1))
        with pytest.raises(ValueError, match="Multiple ground"):
            c.solve_dc()

    def test_self_loop_and_duplicate_name(self):
        c = base()
        with pytest.raises(ValueError, match="self-loop"):
            c.add(1, 1, Resistor("R", 1))
        c.add(0, 1, Resistor("R", 1))
        with pytest.raises(ValueError):
            c.add(1, 2, Resistor("R", 2))

    def test_unpowered_network_is_all_zero(self):
        c = base()
        c.add(0, 1, Resistor("R", 1))
        assert c.solve_dc()["node_voltages"][1] == 0.0

    @pytest.mark.parametrize("make", [
        lambda: Resistor("R", 0), lambda: Resistor("R", -1), lambda: Capacitor("C", 0),
        lambda: Inductor("L", -1e-3),
    ])
    def test_element_validation(self, make):
        with pytest.raises(ValueError):
            make()

    def test_element_lookup(self):
        c = base()
        r = Resistor("R1", 5)
        c.add(0, 1, r)
        assert c.element("R1") is r
        with pytest.raises(KeyError):
            c.element("nope")


class TestAnalysisArguments:
    def test_ac_needs_frequency_when_no_ac_source(self):
        c = base()
        c.add(0, 1, VoltageSource("V", 1))
        c.add(1, 0, Resistor("R", 1))
        with pytest.raises(ValueError, match="No AC sources"):
            c.solve_ac()
        assert abs(c.solve_ac(frequency=50.0)["node_voltages"][1]) == pytest.approx(0.0)

    def test_ac_rejects_nonpositive_frequency(self):
        c = base()
        c.add(0, 1, ACVoltageSource("V", 1, frequency=10))
        c.add(1, 0, Resistor("R", 1))
        with pytest.raises(ValueError, match="frequency"):
            c.solve_ac(frequency=0.0)

    def test_transient_argument_validation(self):
        c = base()
        c.add(0, 1, VoltageSource("V", 1))
        c.add(1, 0, Resistor("R", 1))
        with pytest.raises(ValueError):
            c.solve_transient(t_max=1.0, dt=-1.0)
        with pytest.raises(ValueError):
            c.solve_transient(t_max=1.0, dt=0.1, initial="warm")
        with pytest.raises(ValueError):
            c.solve_transient(t_max=1.0, dt=0.1, method="rk4")

    def test_frequency_response_source_selection(self):
        c = ACCircuit()
        c.add_node(0, gnd=True)
        c.add_ac_voltage_source(ACVoltageSource("V1", 1.0, frequency=1e3), 0, 1)
        c.add_ac_voltage_source(ACVoltageSource("V2", 2.0, frequency=2e3), 0, 3)
        c.add(1, 2, Resistor("R", 1e3))
        c.add(2, 0, Capacitor("C", 1e-7))
        c.add(3, 2, Resistor("R2", 1e3))
        with pytest.raises(ValueError, match="exactly one"):
            c.frequency_response([100.0], output_node=2)
        f = np.array([10.0, 1e3, 1e5])
        H = c.frequency_response(f, output_node=2, input_source="V1")["H"]
        # V2 is silenced and appears as a resistor to ground: divider (R2 || 1/jwC) over R
        w = 2 * np.pi * f
        Zc = 1 / (1j * w * 1e-7)
        Zp = 1 / (1 / 1e3 + 1 / Zc)            # R2 to the grounded V2, in parallel with C
        assert np.allclose(H, Zp / (1e3 + Zp), rtol=1e-9)
        # frequencies of the sources are restored afterwards
        assert [s.frequency for s in c.ac_voltage_sources] == [1e3, 2e3]

    def test_summary_lists_elements(self):
        c = ACCircuit()
        c.add_node(0, gnd=True)
        c.add_ac_voltage_source(ACVoltageSource("Vs", 5.0, frequency=60.0, phase_deg=30), 0, 1)
        c.add_ac_current_source(ACCurrentSource("Is", 1e-3, frequency=60.0), 0, 2)
        c.add(1, 2, Resistor("R1", 100.0))
        c.add(2, 0, Capacitor("C1", 1e-6))
        c.add(1, 0, Inductor("L1", 1e-3))
        text = c.summary()
        for token in ("Vs", "Is", "R1", "C1", "L1", "60.0 Hz", "phase 30", "(GND)"):
            assert token in text
        assert len(c.ac_current_sources) == 1


class TestSourceAndElementDetails:
    def test_ac_source_time_functions(self):
        v = ACVoltageSource("V", 3.0, frequency=50.0, phase_deg=90.0)
        i = ACCurrentSource("I", 2.0, frequency=50.0, phase_deg=0.0)
        assert v.value_at(0.0) == pytest.approx(0.0, abs=1e-12)
        assert i.value_at(0.0) == pytest.approx(2.0)
        assert i.value_at(0.01) == pytest.approx(-2.0)
        assert v.omega == pytest.approx(2 * np.pi * 50)
        assert i.omega == pytest.approx(2 * np.pi * 50)
        assert v.phasor == pytest.approx(3.0j)

    def test_reactive_dc_limits(self):
        assert Capacitor("C", 1e-6).impedance(0) == complex(np.inf)
        assert Inductor("L", 1e-3).get_admittance(0) == complex(np.inf)
        assert Resistor("R", 7).impedance(1e3) == 7
        assert VoltageSource("V", 1).get_admittance() == 0
        assert CurrentSource("I", 1).get_admittance() == 0

    def test_inductor_dc_is_a_short(self):
        c = base()
        c.add(0, 1, VoltageSource("V", 6.0))
        c.add(1, 2, Inductor("L", 1e-3))
        c.add(2, 0, Resistor("R", 3.0))
        sol = c.solve_dc()
        assert sol["node_voltages"][2] == pytest.approx(6.0)
        assert sol["branch_currents"]["L"] == pytest.approx(2.0)


class TestThevenin:
    def test_norton_source_with_resistor(self):
        # current source I driving node 1 in parallel with R: Vth = I R, Rth = R
        c = base()
        c.add(0, 1, CurrentSource("I", 2e-3))
        c.add(1, 0, Resistor("R", 500.0))
        th = c.thevenin(1)
        assert th["V_th"] == pytest.approx(1.0)
        assert th["R_th"] == pytest.approx(500.0)
        assert th["I_N"] == pytest.approx(2e-3)

    def test_mixed_sources_load_equivalence(self):
        """Replacing the network by (Vth, Rth) gives the same load current."""
        c = base()
        c.add(0, 1, VoltageSource("V", 10.0))
        c.add(1, 2, Resistor("R1", 200.0))
        c.add(0, 2, CurrentSource("I", 5e-3))
        c.add(2, 0, Resistor("R2", 300.0))
        th = c.thevenin(2)
        RL = 150.0
        c.add(2, 0, Resistor("RL", RL))
        v_load = c.solve_dc()["node_voltages"][2]
        assert v_load == pytest.approx(th["V_th"] * RL / (th["R_th"] + RL), rel=1e-9)

    def test_thevenin_does_not_mutate_circuit(self):
        c = base()
        c.add(0, 1, VoltageSource("V", 5.0))
        c.add(1, 2, Resistor("R", 10))
        c.add(2, 0, Resistor("R2", 10))
        n = len(c.connections)
        c.thevenin(2)
        assert len(c.connections) == n and c.element("V").voltage == 5.0
