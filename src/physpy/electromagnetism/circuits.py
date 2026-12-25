"""
physpy.electromagnetism.circuits
=================================
Linear circuit analysis with Modified Nodal Analysis (MNA).

One assembly engine powers three analyses:

- **DC operating point** (:meth:`Circuit.solve_dc`) — capacitors are open
  circuits, inductors are short circuits (their DC current is solved for).
- **AC steady state** (:meth:`Circuit.solve_ac`) — phasor analysis with
  complex impedances ``Z_R = R``, ``Z_C = 1/(jωC)``, ``Z_L = jωL``.
- **Transient** (:meth:`Circuit.solve_transient`) — time-domain integration
  using trapezoidal-rule companion models (A-stable, second order).

Sign conventions
----------------
Every element is connected ``from_node -> to_node``.

- The reported branch current of *any* element is the current flowing
  through it in the direction ``from_node -> to_node``.
- A voltage source raises the potential of ``to_node`` above ``from_node``:
  ``V(to) - V(from) = voltage``. So ``add_connection(0, 1, VoltageSource(..., 10))``
  puts node 1 at +10 V, and a source driving a load reports a *positive*
  current (it pushes current out of its + terminal).
- A current source drives ``current`` amperes through itself from
  ``from_node`` to ``to_node`` (i.e. it injects current into ``to_node``).
- ``power[name]`` is the power *absorbed* by the element,
  ``(V(from) - V(to)) * I``. Sources delivering power show negative values.
  By Tellegen's theorem the absorbed powers always sum to zero.

Sources and superposition
-------------------------
DC sources (:class:`VoltageSource`, :class:`CurrentSource`) are active only in
DC analysis; AC sources (:class:`ACVoltageSource`, :class:`ACCurrentSource`)
only in AC analysis at their own frequency. An inactive voltage source is a
short circuit and an inactive current source is an open circuit, exactly as
in the superposition theorem. In transient analysis every source is active,
each with its own waveform.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections.abc import Callable

import numpy as np

# ---------------------------------------------------------------------------
# Circuit elements
# ---------------------------------------------------------------------------


@dataclass
class CircuitElement(ABC):
    """Base class for two-terminal circuit elements."""

    name: str

    @abstractmethod
    def get_admittance(self, frequency: float = 0) -> complex:
        """Admittance ``Y = 1/Z`` at ``frequency`` (Hz). DC is ``frequency=0``."""


@dataclass
class Resistor(CircuitElement):
    """Ideal resistor with resistance ``resistance`` (Ω, must be > 0)."""

    resistance: float

    def __post_init__(self):
        if not self.resistance > 0:
            raise ValueError(f"{self.name}: resistance must be positive, got {self.resistance}")

    def get_admittance(self, frequency: float = 0) -> complex:
        return 1.0 / self.resistance

    def impedance(self, frequency: float) -> complex:
        return complex(self.resistance)


@dataclass
class Capacitor(CircuitElement):
    """Ideal capacitor with capacitance ``capacitance`` (F). Open circuit at DC."""

    capacitance: float

    def __post_init__(self):
        if not self.capacitance > 0:
            raise ValueError(f"{self.name}: capacitance must be positive, got {self.capacitance}")

    def get_admittance(self, frequency: float = 0) -> complex:
        return 1j * 2 * np.pi * frequency * self.capacitance

    def impedance(self, frequency: float) -> complex:
        if frequency == 0:
            return complex(np.inf)
        return 1.0 / (1j * 2 * np.pi * frequency * self.capacitance)


@dataclass
class Inductor(CircuitElement):
    """Ideal inductor with inductance ``inductance`` (H). Short circuit at DC."""

    inductance: float

    def __post_init__(self):
        if not self.inductance > 0:
            raise ValueError(f"{self.name}: inductance must be positive, got {self.inductance}")

    def get_admittance(self, frequency: float = 0) -> complex:
        if frequency == 0:
            return complex(np.inf)
        return 1.0 / (1j * 2 * np.pi * frequency * self.inductance)

    def impedance(self, frequency: float) -> complex:
        return 1j * 2 * np.pi * frequency * self.inductance


@dataclass
class VoltageSource(CircuitElement):
    """
    Ideal DC voltage source: ``V(to) - V(from) = voltage``.

    ``waveform``, if given, is a function ``v(t)`` used in transient analysis
    instead of the constant ``voltage`` (e.g. a pulse or a ramp).
    """

    voltage: float
    waveform: Callable[[float], float] | None = None

    def get_admittance(self, frequency: float = 0) -> complex:
        return 0

    def value_at(self, t: float) -> float:
        return float(self.waveform(t)) if self.waveform is not None else self.voltage


@dataclass
class CurrentSource(CircuitElement):
    """
    Ideal DC current source driving ``current`` amperes from ``from_node``
    to ``to_node`` through itself. ``waveform`` overrides it in transients.
    """

    current: float
    waveform: Callable[[float], float] | None = None

    def get_admittance(self, frequency: float = 0) -> complex:
        return 0

    def value_at(self, t: float) -> float:
        return float(self.waveform(t)) if self.waveform is not None else self.current


@dataclass
class ACVoltageSource(CircuitElement):
    """Sinusoidal voltage source ``V(t) = V0 cos(2πft + φ)``."""

    voltage_amplitude: float
    frequency: float
    phase_deg: float = 0.0

    def get_admittance(self, frequency: float = 0) -> complex:
        return 0

    @property
    def omega(self) -> float:
        """Angular frequency ω = 2πf (rad/s)."""
        return 2 * np.pi * self.frequency

    @property
    def phasor(self) -> complex:
        """Phasor ``V0·exp(jφ)`` (peak-amplitude convention)."""
        return self.voltage_amplitude * np.exp(1j * np.radians(self.phase_deg))

    def value_at(self, t: float) -> float:
        return self.voltage_amplitude * np.cos(self.omega * t + np.radians(self.phase_deg))


@dataclass
class ACCurrentSource(CircuitElement):
    """Sinusoidal current source ``I(t) = I0 cos(2πft + φ)``, from -> to."""

    current_amplitude: float
    frequency: float
    phase_deg: float = 0.0

    def get_admittance(self, frequency: float = 0) -> complex:
        return 0

    @property
    def omega(self) -> float:
        """Angular frequency in rad/s."""
        return 2 * np.pi * self.frequency

    @property
    def phasor(self) -> complex:
        """Complex peak-amplitude phasor ``I e^{j phi}``."""
        return self.current_amplitude * np.exp(1j * np.radians(self.phase_deg))

    def value_at(self, t: float) -> float:
        return self.current_amplitude * np.cos(self.omega * t + np.radians(self.phase_deg))


_VSOURCES = (VoltageSource, ACVoltageSource)
_ISOURCES = (CurrentSource, ACCurrentSource)


@dataclass
class Connection:
    """An element placed between two nodes."""

    from_node: int
    to_node: int
    element: CircuitElement


# ---------------------------------------------------------------------------
# Circuit + MNA engine
# ---------------------------------------------------------------------------


class Circuit:
    """
    A linear circuit, solved with Modified Nodal Analysis.

    Examples
    --------
    >>> c = Circuit()
    >>> c.add_node(0, gnd=True)
    >>> _ = c.add_connection(0, 1, VoltageSource('V1', voltage=10.0))
    >>> _ = c.add_connection(1, 2, Resistor('R1', resistance=1000.0))
    >>> _ = c.add_connection(2, 0, Resistor('R2', resistance=1000.0))
    >>> round(c.solve_dc()['node_voltages'][2], 6)
    5.0
    """

    def __init__(self):
        self.nodes: dict[int, dict] = {}
        self.connections: list[Connection] = []

    # -- construction -------------------------------------------------------

    def add_node(self, node_id: int, gnd: bool = False, voltage: float = 0.0):
        """Declare a node. Re-adding a node never clears its ground flag."""
        if node_id in self.nodes:
            self.nodes[node_id]["gnd"] = self.nodes[node_id]["gnd"] or gnd
        else:
            self.nodes[node_id] = {"gnd": gnd, "voltage": voltage}

    def add_connection(self, from_node: int, to_node: int, element: CircuitElement):
        """Place ``element`` between ``from_node`` and ``to_node``."""
        if from_node == to_node:
            raise ValueError(f"{element.name}: both terminals on node {from_node} (self-loop)")
        if any(c.element.name == element.name for c in self.connections):
            raise ValueError(f"Duplicate element name {element.name!r}")
        self.add_node(from_node)
        self.add_node(to_node)
        self.connections.append(Connection(from_node, to_node, element))
        return element

    # Convenience alias
    add = add_connection

    @property
    def voltage_sources(self) -> list[tuple[int, int, CircuitElement]]:
        """``(from_node, to_node, element)`` for every independent DC voltage source."""
        return [(c.from_node, c.to_node, c.element) for c in self.connections
                if isinstance(c.element, _VSOURCES)]

    def element(self, name: str) -> CircuitElement:
        """Return the element named ``name``; raise ``KeyError`` if there is none."""
        for c in self.connections:
            if c.element.name == name:
                return c.element
        raise KeyError(name)

    # -- MNA core -----------------------------------------------------------

    def _ground(self) -> int:
        gnd = [n for n, d in self.nodes.items() if d["gnd"]]
        if len(gnd) > 1:
            raise ValueError(f"Multiple ground nodes declared: {gnd}")
        if gnd:
            return gnd[0]
        raise ValueError("Circuit must have a ground node (add_node(n, gnd=True))")

    def _layout(self, extra_branch: Callable[[CircuitElement], bool]):
        """Index map: non-ground nodes first, then extra branch-current unknowns."""
        gnd = self._ground()
        nodes = sorted(n for n in self.nodes if n != gnd)
        idx = {n: i for i, n in enumerate(nodes)}
        branches = {}
        for c in self.connections:
            if extra_branch(c.element):
                branches[c.element.name] = len(nodes) + len(branches)
        return gnd, idx, branches, len(nodes) + len(branches)

    @staticmethod
    def _stamp_admittance(A, idx, a, b, y):
        ia, ib = idx.get(a), idx.get(b)
        if ia is not None:
            A[ia, ia] += y
        if ib is not None:
            A[ib, ib] += y
        if ia is not None and ib is not None:
            A[ia, ib] -= y
            A[ib, ia] -= y

    @staticmethod
    def _stamp_branch(A, idx, a, b, k):
        """Branch current k flows a -> b through the element."""
        ia, ib = idx.get(a), idx.get(b)
        if ia is not None:
            A[ia, k] += 1
            A[k, ia] += 1
        if ib is not None:
            A[ib, k] -= 1
            A[k, ib] -= 1

    @staticmethod
    def _inject(z, idx, a, b, current):
        """Current source pushing ``current`` from a to b through itself."""
        if a in idx:
            z[idx[a]] -= current
        if b in idx:
            z[idx[b]] += current

    def _solve_linear(self, A, z):
        try:
            x = np.linalg.solve(A, z)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "Circuit matrix is singular. Common causes: a floating node with no "
                "DC path to ground, a loop of ideal voltage sources/inductors, or a "
                "cut-set of current sources/capacitors."
            ) from exc
        if not np.all(np.isfinite(x)):
            raise ValueError("Circuit solution is not finite (ill-posed circuit)")
        return x

    def _package(self, x, gnd, idx, branches, current_of, cast):
        V = {gnd: cast(0)}
        for n, i in idx.items():
            V[n] = cast(x[i])
        I, P = {}, {}
        for c in self.connections:
            e = c.element
            v = V[c.from_node] - V[c.to_node]
            i = cast(current_of(c, v, x, branches))
            I[e.name] = i
            P[e.name] = v * (np.conj(i) if cast is complex else i)
        return V, I, P

    # -- DC -----------------------------------------------------------------

    def solve_dc(self) -> dict:
        """
        DC operating point.

        Returns
        -------
        dict with ``node_voltages`` {node: V}, ``branch_currents`` {name: A}
        and ``power`` {name: W absorbed}.
        """
        def is_branch(e):
            return isinstance(e, (*_VSOURCES, Inductor))

        gnd, idx, branches, n = self._layout(is_branch)
        A = np.zeros((n, n))
        z = np.zeros(n)

        for c in self.connections:
            e, a, b = c.element, c.from_node, c.to_node
            if isinstance(e, Resistor):
                self._stamp_admittance(A, idx, a, b, 1.0 / e.resistance)
            elif isinstance(e, (*_VSOURCES, Inductor)):
                k = branches[e.name]
                self._stamp_branch(A, idx, a, b, k)
                # Constraint V(a) - V(b) = -Vs  (i.e. V(b) - V(a) = Vs); inductor: 0
                z[k] = -e.voltage if isinstance(e, VoltageSource) else 0.0
            elif isinstance(e, CurrentSource):
                self._inject(z, idx, a, b, e.current)
            # Capacitors and AC current sources: open circuit at DC.

        x = self._solve_linear(A, z)

        def current_of(c, v, x, branches):
            e = c.element
            if isinstance(e, Resistor):
                return v / e.resistance
            if e.name in branches:
                return x[branches[e.name]]
            if isinstance(e, CurrentSource):
                return e.current
            return 0.0

        V, I, P = self._package(x, gnd, idx, branches, current_of, float)
        return {"node_voltages": V, "branch_currents": I, "power": P}

    # -- AC -----------------------------------------------------------------

    def _infer_frequency(self) -> float:
        freqs = {c.element.frequency for c in self.connections
                 if isinstance(c.element, (ACVoltageSource, ACCurrentSource))}
        if len(freqs) == 1:
            return freqs.pop()
        if not freqs:
            raise ValueError("No AC sources in circuit; pass frequency= explicitly")
        raise ValueError(f"AC sources at several frequencies {sorted(freqs)}; pass frequency=")

    def solve_ac(self, frequency: float | None = None) -> dict:
        """
        Phasor (sinusoidal steady-state) analysis at ``frequency`` (Hz).

        Only AC sources whose own frequency equals ``frequency`` are active.
        Phasors use the peak-amplitude convention: a node voltage phasor ``V``
        means ``v(t) = |V| cos(ωt + arg V)``.

        Returns
        -------
        dict with complex ``node_voltages`` and ``branch_currents``,
        ``magnitudes_V``, ``phases_V`` (degrees), element ``impedances`` (Ω),
        and complex ``power`` (VA absorbed, ``S = ½·V·I*``).
        """
        f = self._infer_frequency() if frequency is None else float(frequency)
        if f <= 0:
            raise ValueError("AC analysis requires frequency > 0; use solve_dc() for DC")

        gnd, idx, branches, n = self._layout(lambda e: isinstance(e, _VSOURCES))
        A = np.zeros((n, n), dtype=complex)
        z = np.zeros(n, dtype=complex)

        def active(e):
            return isinstance(e, (ACVoltageSource, ACCurrentSource)) and np.isclose(e.frequency, f)

        for c in self.connections:
            e, a, b = c.element, c.from_node, c.to_node
            if isinstance(e, (Resistor, Capacitor, Inductor)):
                self._stamp_admittance(A, idx, a, b, e.get_admittance(f))
            elif isinstance(e, _VSOURCES):
                k = branches[e.name]
                self._stamp_branch(A, idx, a, b, k)
                z[k] = -e.phasor if active(e) else 0.0
            elif isinstance(e, ACCurrentSource) and active(e):
                self._inject(z, idx, a, b, e.phasor)

        x = self._solve_linear(A, z)

        def current_of(c, v, x, branches):
            e = c.element
            if isinstance(e, (Resistor, Capacitor, Inductor)):
                return v * e.get_admittance(f)
            if e.name in branches:
                return x[branches[e.name]]
            if isinstance(e, ACCurrentSource) and active(e):
                return e.phasor
            return 0.0

        V, I, P = self._package(x, gnd, idx, branches, current_of, complex)
        P = {k: 0.5 * p for k, p in P.items()}
        return {
            "frequency": f,
            "node_voltages": V,
            "branch_currents": I,
            "magnitudes_V": {k: abs(v) for k, v in V.items()},
            "phases_V": {k: float(np.degrees(np.angle(v))) for k, v in V.items()},
            "impedances": {c.element.name: c.element.impedance(f) for c in self.connections
                           if hasattr(c.element, "impedance")},
            "power": P,
        }

    def frequency_response(self, frequencies, output_node: int, input_source: str | None = None,
                           reference_node: int | None = None) -> dict:
        """
        Transfer function ``H(f) = V_out / V_in`` over a frequency sweep.

        The input is the (single, or named) AC voltage source; its amplitude
        is irrelevant because ``H`` is a ratio. Returns ``frequency``,
        complex ``H``, ``magnitude_db`` and ``phase_deg`` arrays.
        """
        srcs = [c.element for c in self.connections if isinstance(c.element, ACVoltageSource)]
        if input_source is not None:
            srcs = [s for s in srcs if s.name == input_source]
        if len(srcs) != 1:
            raise ValueError("frequency_response needs exactly one AC voltage source "
                             "(or input_source= to pick one)")
        src = srcs[0]
        others = [c.element for c in self.connections
                  if isinstance(c.element, (ACVoltageSource, ACCurrentSource)) and c.element is not src]
        saved_f = src.frequency
        saved_others = [o.frequency for o in others]
        freqs = np.atleast_1d(np.asarray(frequencies, dtype=float))
        H = np.empty(len(freqs), dtype=complex)
        try:
            for o in others:  # silence other sources so H is a pure transfer function
                o.frequency = -1.0
            for i, f in enumerate(freqs):
                src.frequency = f
                sol = self.solve_ac(f)
                vref = sol["node_voltages"][reference_node] if reference_node is not None else 0
                H[i] = (sol["node_voltages"][output_node] - vref) / src.phasor
        finally:
            src.frequency = saved_f
            for o, f in zip(others, saved_others):
                o.frequency = f
        return {
            "frequency": freqs,
            "H": H,
            "magnitude_db": 20 * np.log10(np.abs(H)),
            "phase_deg": np.degrees(np.unwrap(np.angle(H))),
        }

    # -- Transient ----------------------------------------------------------

    def solve_transient(self, t_max: float, dt: float, initial: str = "zero",
                        method: str = "trapezoidal") -> dict:
        """
        Time-domain simulation from ``t = 0`` to ``t_max`` with step ``dt``.

        Parameters
        ----------
        initial : {'zero', 'dc'}
            ``'zero'``: all capacitors discharged and inductor currents zero at
            ``t = 0`` (sources switch on at t = 0). ``'dc'``: start from the DC
            operating point.
        method : {'trapezoidal', 'backward_euler'}
            Trapezoidal is second-order and energy-preserving for lossless LC
            circuits; backward Euler is first-order but heavily damped. A
            single backward-Euler step is always used to start trapezoidal
            integration so step discontinuities don't cause ringing.

        Returns
        -------
        dict with ``t`` (array), ``node_voltages`` {node: array} and
        ``branch_currents`` {name: array}.
        """
        if method not in ("trapezoidal", "backward_euler"):
            raise ValueError(f"Unknown method {method!r}")
        if dt <= 0 or t_max <= 0:
            raise ValueError("dt and t_max must be positive")

        def is_branch(e):
            return isinstance(e, (*_VSOURCES, Inductor))

        gnd, idx, branches, n = self._layout(is_branch)
        steps = int(round(t_max / dt))
        t = np.arange(steps + 1) * dt

        caps = [c for c in self.connections if isinstance(c.element, Capacitor)]
        inds = [c for c in self.connections if isinstance(c.element, Inductor)]

        # State: capacitor voltages/currents and inductor voltages/currents.
        vC = {c.element.name: 0.0 for c in caps}
        iC = {c.element.name: 0.0 for c in caps}
        vL = {c.element.name: 0.0 for c in inds}
        iL = {c.element.name: 0.0 for c in inds}

        def node_v(x, node):
            return 0.0 if node == gnd else x[idx[node]]

        if initial == "dc":
            op = self.solve_dc()
            for c in caps:
                vC[c.element.name] = op["node_voltages"][c.from_node] - op["node_voltages"][c.to_node]
            for c in inds:
                iL[c.element.name] = op["branch_currents"][c.element.name]
            x_prev = np.zeros(n)
            for node, i in idx.items():
                x_prev[i] = op["node_voltages"][node]
            for name, k in branches.items():
                x_prev[k] = op["branch_currents"][name]
        elif initial == "zero":
            x_prev = np.zeros(n)
        else:
            raise ValueError("initial must be 'zero' or 'dc'")

        X = np.zeros((steps + 1, n))
        X[0] = x_prev

        def build(h, trap):
            A = np.zeros((n, n))
            for c in self.connections:
                e, a, b = c.element, c.from_node, c.to_node
                if isinstance(e, Resistor):
                    self._stamp_admittance(A, idx, a, b, 1.0 / e.resistance)
                elif isinstance(e, Capacitor):
                    self._stamp_admittance(A, idx, a, b, (2.0 if trap else 1.0) * e.capacitance / h)
                elif is_branch(e):
                    k = branches[e.name]
                    self._stamp_branch(A, idx, a, b, k)
                    if isinstance(e, Inductor):
                        A[k, k] -= (2.0 if trap else 1.0) * e.inductance / h
            return A

        A_be = build(dt, trap=False)
        A_tr = build(dt, trap=True)

        for step in range(1, steps + 1):
            tn = t[step]
            trap = method == "trapezoidal" and step > 1
            A = A_tr if trap else A_be
            z = np.zeros(n)
            for c in self.connections:
                e, a, b = c.element, c.from_node, c.to_node
                if isinstance(e, _VSOURCES):
                    z[branches[e.name]] = -e.value_at(tn)
                elif isinstance(e, _ISOURCES):
                    self._inject(z, idx, a, b, e.value_at(tn))
                elif isinstance(e, Capacitor):
                    G = (2.0 if trap else 1.0) * e.capacitance / dt
                    hist = G * vC[e.name] + (iC[e.name] if trap else 0.0)
                    # History current source in parallel, flowing b -> a.
                    self._inject(z, idx, b, a, hist)
                elif isinstance(e, Inductor):
                    k = branches[e.name]
                    R = (2.0 if trap else 1.0) * e.inductance / dt
                    z[k] = -R * iL[e.name] - (vL[e.name] if trap else 0.0)
            x = self._solve_linear(A, z)
            X[step] = x
            for c in caps:
                name = c.element.name
                v_new = node_v(x, c.from_node) - node_v(x, c.to_node)
                G = (2.0 if trap else 1.0) * c.element.capacitance / dt
                iC[name] = G * (v_new - vC[name]) - (iC[name] if trap else 0.0)
                vC[name] = v_new
            for c in inds:
                name = c.element.name
                vL[name] = node_v(x, c.from_node) - node_v(x, c.to_node)
                iL[name] = x[branches[name]]

        V = {gnd: np.zeros(steps + 1)}
        for node, i in idx.items():
            V[node] = X[:, i]
        I = {}
        for c in self.connections:
            e = c.element
            v = V[c.from_node] - V[c.to_node]
            if isinstance(e, Resistor):
                I[e.name] = v / e.resistance
            elif e.name in branches:
                I[e.name] = X[:, branches[e.name]]
            elif isinstance(e, _ISOURCES):
                I[e.name] = np.array([e.value_at(tt) for tt in t])
            elif isinstance(e, Capacitor):
                # Consistent with the integration rule used.
                cur = np.zeros(steps + 1)
                for s in range(1, steps + 1):
                    trap = method == "trapezoidal" and s > 1
                    G = (2.0 if trap else 1.0) * e.capacitance / dt
                    cur[s] = G * (v[s] - v[s - 1]) - (cur[s - 1] if trap else 0.0)
                I[e.name] = cur
        return {"t": t, "node_voltages": V, "branch_currents": I}

    # -- Network theorems ---------------------------------------------------

    def thevenin(self, node: int) -> dict:
        """
        DC Thévenin equivalent seen between ``node`` and ground.

        ``V_th`` is the open-circuit voltage; ``R_th`` is found by injecting a
        1 A test current with all independent sources zeroed.
        """
        V_th = self.solve_dc()["node_voltages"][node]
        probe = Circuit()
        probe.nodes = {k: dict(v) for k, v in self.nodes.items()}
        for c in self.connections:
            e = c.element
            if isinstance(e, VoltageSource):
                e = VoltageSource(e.name, 0.0)
            elif isinstance(e, CurrentSource):
                e = CurrentSource(e.name, 0.0)
            probe.connections.append(Connection(c.from_node, c.to_node, e))
        probe.add_connection(self._ground(), node, CurrentSource("__probe__", 1.0))
        R_th = probe.solve_dc()["node_voltages"][node]
        return {"V_th": V_th, "R_th": R_th,
                "I_N": V_th / R_th if R_th != 0 else np.inf}

    # -- Reporting ----------------------------------------------------------

    def summary(self) -> str:
        """Human-readable netlist."""
        units = {Resistor: ("resistance", "Ω"), Capacitor: ("capacitance", "F"),
                 Inductor: ("inductance", "H"), VoltageSource: ("voltage", "V"),
                 CurrentSource: ("current", "A"),
                 ACVoltageSource: ("voltage_amplitude", "V peak"),
                 ACCurrentSource: ("current_amplitude", "A peak")}
        lines = ["Circuit Summary", "=" * 40, "Nodes:"]
        for node in sorted(self.nodes):
            lines.append(f"  Node {node}{' (GND)' if self.nodes[node]['gnd'] else ''}")
        lines.append("\nElements:")
        for c in self.connections:
            e = c.element
            lines.append(f"  {e.name}: Node {c.from_node} -> Node {c.to_node}")
            attr, unit = units.get(type(e), (None, ""))
            if attr:
                label = attr.replace("_", " ").capitalize()
                lines.append(f"    {label}: {getattr(e, attr)} {unit}")
            if isinstance(e, (ACVoltageSource, ACCurrentSource)):
                lines.append(f"    Frequency: {e.frequency} Hz, phase {e.phase_deg}°")
        return "\n".join(lines)
