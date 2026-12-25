"""Smoke tests: every plot() builds a figure without error and returns axes.

These do not judge aesthetics; they catch API drift, shape errors and
crashes in the visualisation paths, which otherwise go unexecuted.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from physpy.electromagnetism import ElectricDipole, ElectricField, PointCharge  # noqa: E402
from physpy.electromagnetism.laplace import LaplaceSolver2D  # noqa: E402
from physpy.electromagnetism.waves_em import FDTDSolver1D, gaussian_pulse  # noqa: E402
from physpy.mechanics import Projectile  # noqa: E402
from physpy.mechanics.nbody import NBodySolver, figure_eight, two_body_orbit  # noqa: E402
from physpy.quantum import (  # noqa: E402
    FiniteSquareWell, ParticleInBox2D, QuantumHarmonicOscillator, SchrodingerSolver1D,
    SchrodingerSolver2D, SchrodingerSolverTimeDep1D, gaussian_wavepacket,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_electric_field_plot():
    field = ElectricField(charges=[PointCharge(1e-9, -0.5, 0), PointCharge(-1e-9, 0.5, 0)],
                          dipoles=[ElectricDipole(1e-9, 0.0, 1.0, 0.0, 1.2)])
    assert field.plot(show=False) is not None
    assert field.plot(show=False, field_arrows=False, potential_contours=False) is not None


def test_laplace_plot_with_conductor():
    s = LaplaceSolver2D((-1, 1), (-1, 1), 41, 41, boundary={"left": 0, "right": 0, "bottom": 0, "top": 0})
    s.add_conductor(lambda X, Y: X**2 + Y**2 < 0.1, potential=1.0)
    assert s.plot(show=False) is not None
    assert s.plot(show=False, streamlines=False) is not None


def test_nbody_plot():
    bodies, period = figure_eight()
    solver = NBodySolver(bodies, G=1.0)
    out = solver.solve(t_max=period / 4, num_steps=50, method="leapfrog")
    assert solver.plot(out, show=False) is not None
    solver2 = NBodySolver(two_body_orbit(1e30, 1e28, 1e11, 0.3))
    assert solver2.plot(solver2.solve(t_max=1e5, num_steps=50), show=False) is not None


def test_fdtd_plot_uniform_and_dielectric():
    for eps in (1.0, np.where(np.linspace(0, 1, 301) > 0.5, 4.0, 1.0)):
        s = FDTDSolver1D(0, 1, 301, eps_r=eps)
        w = 20 * s.dx / 2.998e8
        out = s.solve(t_max=1.0 / 2.998e8, source_func=gaussian_pulse(5 * w, w), source_pos_idx=50)
        assert s.plot(out, show=False) is not None
        assert s.plot(out, frames=[0, 2], show=False) is not None


def test_1d_eigenstate_plot():
    for pot, (a, b) in [(QuantumHarmonicOscillator(omega=1e15), (-5e-9, 5e-9)),
                        (FiniteSquareWell(L=1e-9, V0=3e-19), (-2e-9, 2e-9))]:
        s = SchrodingerSolver1D(pot, a, b, num_points=300, num_states=4)
        assert s.plot(show=False, num_states=3) is not None


def test_timedep_plot_evolution():
    q = QuantumHarmonicOscillator(omega=1e15)
    ell = q.length_scale()
    s = SchrodingerSolverTimeDep1D(q, -10 * ell, 10 * ell, num_points=128)
    psi0 = gaussian_wavepacket(s.x, ell, 0.5 * ell, k0=0.0)
    t, psi = s.evolve(t_max=2e-15, num_steps=40, initial_psi=psi0, num_frames=10)
    axes = s.plot_evolution(t, psi, show=False)
    assert len(axes) == 2
    assert s.plot_evolution(t, psi, ax=plt.subplots()[1], show=False) is not None


def test_2d_plot():
    box = ParticleInBox2D(Lx=1e-9, Ly=1e-9)
    s = SchrodingerSolver2D(box, (0, 1e-9), (0, 1e-9), 30, 30, num_states=3)
    assert s.plot(show=False, state_idx=1) is not None
    fig, ax = plt.subplots()
    assert s.plot(ax=ax, show=False) is ax


def test_projectile_plot():
    ax = Projectile(20, 45).plot(show=False)
    assert len(ax.lines) == 1
