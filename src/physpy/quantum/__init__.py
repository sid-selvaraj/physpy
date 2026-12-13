"""
physpy.quantum
==============
Quantum mechanics simulations and solvers.

Includes:
- **1D Schrödinger** — time-independent Schrödinger equation solver for 1D potentials
  - Particle in a box, harmonic oscillator, quantum wells
  - Eigenvalue problems using sparse matrix methods
  - Wavefunction visualization and probability densities
"""

from physpy.quantum.schrodinger_1d import (
    SchrodingerSolver1D, ParticleInABox, QuantumHarmonicOscillator,
    FiniteSquareWell, CustomPotential
)
from physpy.quantum.schrodinger_1d import (
    CoulombRadial, LinearPotential, MorsePotential,
)
from physpy.quantum.schrodinger_1d_timedep import (
    SchrodingerSolverTimeDep1D, free_gaussian_width, gaussian_wavepacket,
)
from physpy.quantum.scattering import (
    RectangularBarrier, StepPotential, transmission_coefficient,
)
from physpy.quantum.schrodinger_2d import (
    SchrodingerSolver2D, ParticleInBox2D, HarmonicOscillator2D, CustomPotential2D,
    CircularWell2D,
)

__all__ = [
    "SchrodingerSolver1D",
    "SchrodingerSolverTimeDep1D",
    "SchrodingerSolver2D",
    "ParticleInABox",
    "QuantumHarmonicOscillator",
    "FiniteSquareWell",
    "CustomPotential",
    "ParticleInBox2D",
    "HarmonicOscillator2D",
    "CustomPotential2D",
    "CircularWell2D",
    "MorsePotential",
    "LinearPotential",
    "CoulombRadial",
    "gaussian_wavepacket",
    "free_gaussian_width",
    "RectangularBarrier",
    "StepPotential",
    "transmission_coefficient",
]
