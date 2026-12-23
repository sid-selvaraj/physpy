"""
physpy.electromagnetism
=======================
Electrostatics (point charges and a Laplace/Poisson boundary-value solver), linear circuits (DC / AC / transient via Modified Nodal
Analysis) and 1D electromagnetic wave propagation (Yee FDTD).
"""

from physpy.electromagnetism.statics import PointCharge, ElectricDipole, ElectricField
from physpy.electromagnetism.circuits import (
    Resistor, Capacitor, Inductor, VoltageSource, CurrentSource,
    ACVoltageSource, ACCurrentSource, Circuit,
)
from physpy.electromagnetism.circuits_ac import ACCircuit
from physpy.electromagnetism.waves_em import FDTDSolver1D, gaussian_pulse, ricker_wavelet
from physpy.electromagnetism.laplace import LaplaceSolver2D

__all__ = [
    "PointCharge", "ElectricDipole", "ElectricField",
    "Resistor", "Capacitor", "Inductor", "VoltageSource", "CurrentSource",
    "ACVoltageSource", "ACCurrentSource", "Circuit", "ACCircuit",
    "FDTDSolver1D", "gaussian_pulse", "ricker_wavelet", "LaplaceSolver2D",
]
