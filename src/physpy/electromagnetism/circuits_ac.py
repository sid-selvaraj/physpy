"""
physpy.electromagnetism.circuits_ac
===================================
AC (phasor) circuit analysis.

All analysis lives in :class:`physpy.electromagnetism.circuits.Circuit`, which
handles DC, AC and transient analysis with one Modified Nodal Analysis engine.
This module keeps the :class:`ACCircuit` convenience API: it remembers the
frequency of the most recently added AC source so ``solve_ac()`` can be
called without arguments.
"""

from __future__ import annotations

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

__all__ = [
    "ACCircuit", "ACVoltageSource", "ACCurrentSource",
    "Resistor", "Capacitor", "Inductor", "VoltageSource", "CurrentSource",
]


class ACCircuit(Circuit):
    """
    A :class:`Circuit` with a default analysis frequency.

    Examples
    --------
    >>> c = ACCircuit()
    >>> c.add_node(0, gnd=True)
    >>> _ = c.add_ac_voltage_source(ACVoltageSource('V1', 10.0, frequency=1e3), 0, 1)
    >>> _ = c.add_connection(1, 0, Resistor('R1', 1000.0))
    >>> round(abs(c.solve_ac()['branch_currents']['R1']), 9)
    0.01
    """

    def __init__(self):
        super().__init__()
        self.frequency: float = 0.0

    @property
    def ac_voltage_sources(self) -> list[ACVoltageSource]:
        """All :class:`ACVoltageSource` elements, in insertion order."""
        return [c.element for c in self.connections if isinstance(c.element, ACVoltageSource)]

    @property
    def ac_current_sources(self) -> list[ACCurrentSource]:
        """All :class:`ACCurrentSource` elements, in insertion order."""
        return [c.element for c in self.connections if isinstance(c.element, ACCurrentSource)]

    def add_connection(self, from_node, to_node, element):
        """Add an element and remember the frequency of any AC source as the default."""
        element = super().add_connection(from_node, to_node, element)
        if isinstance(element, (ACVoltageSource, ACCurrentSource)):
            self.frequency = element.frequency
        return element

    add = add_connection

    def add_ac_voltage_source(self, source: ACVoltageSource, from_node: int, to_node: int):
        """Add an AC voltage source; ``V(to) - V(from) = source`` (phasor)."""
        return self.add_connection(from_node, to_node, source)

    def add_ac_current_source(self, source: ACCurrentSource, from_node: int, to_node: int):
        """Add an AC current source driving current from ``from_node`` to ``to_node``."""
        return self.add_connection(from_node, to_node, source)

    def solve_ac(self, frequency: float | None = None) -> dict:
        """Phasor solution; ``frequency`` defaults to the one remembered from the AC sources."""
        if frequency is None and self.frequency > 0:
            frequency = self.frequency
        return super().solve_ac(frequency)
