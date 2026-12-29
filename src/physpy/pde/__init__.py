"""Partial-differential-equation solvers: heat/diffusion and the 1D wave equation."""

from physpy.pde.heat import HeatSolver1D, HeatSolver2D
from physpy.pde.wave import WaveSolver1D

__all__ = ["HeatSolver1D", "HeatSolver2D", "WaveSolver1D"]
