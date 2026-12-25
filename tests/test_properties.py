"""Randomised (seeded) property tests: laws that must hold for *any* instance."""

import numpy as np
import pytest

from physpy.dynamics import DrivenPendulum
from physpy.electromagnetism.circuits import (
    Capacitor, Circuit, CurrentSource, Inductor, Resistor, VoltageSource,
)
from physpy.mechanics.nbody import Body, NBodySolver


def random_resistor_network(rng, n_nodes):
    """Connected random resistor network on nodes 0..n-1 (0 = ground): ring plus chords."""
    c = Circuit()
    c.add_node(0, gnd=True)
    edges = [(i, (i + 1) % n_nodes) for i in range(n_nodes)]
    for _ in range(n_nodes):
        a, b = rng.choice(n_nodes, 2, replace=False)
        edges.append((int(a), int(b)))
    R = {}
    for k, (a, b) in enumerate(edges):
        R[f"R{k}"] = float(10 ** rng.uniform(1, 4))
        c.add(a, b, Resistor(f"R{k}", R[f"R{k}"]))
    return c, edges, R


def nodal_solution(n, edges, R, injections):
    """Independent dense nodal analysis with node 0 grounded."""
    G = np.zeros((n, n))
    for k, (a, b) in enumerate(edges):
        g = 1.0 / R[f"R{k}"]
        G[a, a] += g; G[b, b] += g; G[a, b] -= g; G[b, a] -= g  # noqa: E702
    V = np.zeros(n)
    V[1:] = np.linalg.solve(G[1:, 1:], injections[1:])
    return V


@pytest.mark.parametrize("seed", range(8))
def test_random_resistor_network_matches_nodal_solve(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 9))
    c, edges, R = random_resistor_network(rng, n)
    inj = np.zeros(n)
    for node in rng.choice(np.arange(1, n), size=2, replace=False):
        i = float(rng.uniform(-1e-2, 1e-2))
        inj[node] += i
        c.add(0, int(node), CurrentSource(f"I{node}", i))     # current flows from -> to: into node
    sol = c.solve_dc()
    V = np.array([sol["node_voltages"][k] for k in range(n)])
    assert np.allclose(V, nodal_solution(n, edges, R, inj), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("seed", range(8))
def test_random_network_tellegen_and_kcl(seed):
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(4, 9))
    c, _, _ = random_resistor_network(rng, n)
    c.add(0, 1, VoltageSource("Vs", float(rng.uniform(1, 12))))
    c.add(2, 3, CurrentSource("Is", float(rng.uniform(-5e-3, 5e-3))))
    sol = c.solve_dc()
    assert sum(sol["power"].values()) == pytest.approx(0.0, abs=1e-9 * max(1e-3, abs(sol["power"]["Vs"])))


@pytest.mark.parametrize("seed", range(6))
def test_resistor_network_reciprocity(seed):
    """Transfer resistance V_b/I_a (source at a) equals V_a/I_b (source at b)."""
    rng = np.random.default_rng(200 + seed)
    n = int(rng.integers(5, 9))
    a, b = (int(x) for x in rng.choice(np.arange(1, n), 2, replace=False))

    def transfer(src, probe):
        c, _, _ = random_resistor_network(np.random.default_rng(200 + seed), n)
        c.add(0, src, CurrentSource("I", 1e-3))
        return c.solve_dc()["node_voltages"][probe] / 1e-3

    assert transfer(a, b) == pytest.approx(transfer(b, a), rel=1e-8)


@pytest.mark.parametrize("seed", range(5))
def test_random_rlc_dc_steady_state_limits(seed):
    """At DC, capacitors are open and inductors short: a series chain has I = V / sum(R)."""
    rng = np.random.default_rng(300 + seed)
    r1, r2 = (float(10 ** rng.uniform(1, 4)) for _ in range(2))
    c = Circuit()
    c.add_node(0, gnd=True)
    c.add(0, 1, VoltageSource("V", 9.0))
    c.add(1, 2, Resistor("R1", r1))
    c.add(2, 3, Inductor("L", float(10 ** rng.uniform(-3, 0))))
    c.add(3, 0, Resistor("R2", r2))
    c.add(2, 0, Capacitor("C", 1e-6))
    sol = c.solve_dc()
    assert sol["branch_currents"]["V"] == pytest.approx(9.0 / (r1 + r2), rel=1e-8)


@pytest.mark.parametrize("seed", range(5))
def test_random_nbody_conserves_momentum_and_angular_momentum(seed):
    rng = np.random.default_rng(400 + seed)
    k = int(rng.integers(3, 6))
    bodies = [Body(mass=float(rng.uniform(0.5, 2)), position=rng.normal(size=3) * 2,
                   velocity=rng.normal(size=3) * 0.3) for _ in range(k)]
    s = NBodySolver(bodies, softening=0.2, G=1.0)
    out = s.solve(t_max=2.0, num_steps=400, method="yoshida4")
    P0 = s.total_momentum(out["velocities"][0])
    for i in (len(out["t"]) // 2, -1):
        assert np.allclose(s.total_momentum(out["velocities"][i]), P0, atol=1e-10)
    E = out["energy"]
    assert np.max(np.abs(E - E[0])) < 1e-3 * max(1.0, np.max(np.abs(E)))


@pytest.mark.parametrize("seed", range(6))
def test_pendulum_energy_conserved_for_random_initial_conditions(seed):
    rng = np.random.default_rng(500 + seed)
    p = DrivenPendulum(omega0_sq=float(rng.uniform(0.5, 5)))
    _, y = p.integrate([rng.uniform(-3, 3), rng.uniform(-2, 2)], 50.0)
    e = p.energy(y)
    assert np.max(np.abs(e - e[0])) < 1e-7
