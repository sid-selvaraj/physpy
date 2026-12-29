# PhysPy

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests: 549 passing](https://img.shields.io/badge/Tests-549%20passing-brightgreen.svg)](#running-the-tests)
[![Coverage: 99%](https://img.shields.io/badge/Coverage-99%25-green.svg)](#running-the-tests)

**An open-source Python toolkit for computational physics, where every solver is checked against exact physics.**

PhysPy simulates and visualizes mechanics, electromagnetism, quantum mechanics
and optics on top of NumPy and SciPy. Each numerical method is tested against
closed-form solutions, conservation laws or theorems, often to 1e-6 or better,
and the test suite also measures each method's convergence order.

## Why PhysPy?

Most physics simulation code lives in one-off notebooks, and it is easy to get
subtly wrong in ways that still produce plausible-looking plots. PhysPy is
built around three ideas:

- **Validated, not just plausible.** A wavepacket must spread exactly as
  `σ(t) = σ₀√(1 + (ħt/2mσ₀²)²)`. A Bragg mirror must hit its closed-form peak
  reflectance. A circuit must satisfy Tellegen's theorem to rounding error.
- **Physics first, plots second.** `solve()`-style methods return plain NumPy
  data, and `plot()` is an optional layer on top.
- **Real numerical methods.** PhysPy uses Modified Nodal Analysis, 4th-order
  finite differences, shift-invert Lanczos, split-step Fourier, Yee FDTD and
  characteristic-matrix optics, each documented with its accuracy and its
  limits.

## Installation

```bash
git clone https://github.com/sid-selvaraj/physpy.git
cd physpy
pip install -e ".[dev]"
```

## What's inside

| Domain | Module | Highlights |
|---|---|---|
| Mechanics | `physpy.mechanics` | Projectile motion with quadratic drag and launch height (exact drag solutions as checks); N-body gravity with symplectic integrators; Kepler, Lagrange and figure-eight orbits |
| Electrostatics | `physpy.electromagnetism.statics`, `.laplace` | Point charges and dipoles (vectorized); Laplace/Poisson solver with conductors, dielectrics and capacitance |
| Circuits | `physpy.electromagnetism.circuits` | MNA engine for **DC**, **AC phasor**, **frequency response** and **transient** analysis; Thévenin equivalents; per-element power |
| EM waves | `physpy.electromagnetism.waves_em` | 1D Yee FDTD with dielectric, magnetic and lossy materials; Mur, PEC and periodic boundaries |
| Quantum (1D) | `physpy.quantum` | Eigenstates (O(h⁴) stencil, exact hard walls), wavepacket dynamics (split-step Fourier), imaginary-time ground states, transfer-matrix scattering |
| Quantum (2D) | `physpy.quantum.schrodinger_2d` | Eigenstates on rectangles or arbitrary hard-wall shapes |
| Statistical mechanics | `physpy.thermo` | 2D Ising model (Metropolis and Wolff samplers, Onsager's exact solution, exact enumeration); canonical thermodynamics from any set of energy levels; Maxwell-Boltzmann gas; Planck radiation |
| Relativity | `physpy.relativity` | Lorentz boosts, velocity addition, Doppler and aberration, Thomas-Wigner rotation; decays, thresholds and Compton scattering from four-momenta; Boris-integrated charged-particle motion in E and B fields |
| PDE solvers | `physpy.pde` | Heat/diffusion equation in 1D and 2D (Crank-Nicolson or backward Euler, Dirichlet and Neumann boundaries, sources); 1D wave equation with exactly conserved discrete energy |
| Optics | `physpy.optics` | Fresnel coefficients, Brewster and critical angles, multilayer thin films (AR coatings, Bragg mirrors, Fabry-Pérot) |
| Nonlinear dynamics | `physpy.dynamics` | Driven damped pendulum, Lorenz system, logistic map; full Lyapunov spectra (QR method with analytic Jacobians); Poincaré sections, bifurcation data, Kaplan-Yorke dimension |

All inputs and outputs use **SI units**.

## Quickstart

### Mechanics: projectile with air drag

```python
from physpy import Projectile

baseball = Projectile(v0=30, angle_deg=45, mass=0.145,
                      drag_coefficient=0.47, cross_section_area=0.0042, height=1.0)
s = baseball.summary()
print(f"Range with drag:    {s['range']:.1f} m")                    # 60.1 m
print(f"Range without drag: {baseball.range_analytic():.1f} m")     # 92.8 m
print(f"Terminal velocity:  {baseball.terminal_velocity():.1f} m/s")  # 34.3 m/s
print(f"Best angle:         {baseball.optimal_angle():.1f} deg")    # 41.2 deg (45 without drag)
print(f"Impact: {s['impact_speed']:.1f} m/s at {s['impact_angle_deg']:.0f} deg below horizontal")
# baseball.plot()
```

### Mechanics: orbits that stay closed

```python
from physpy.mechanics import NBodySolver, two_body_orbit, figure_eight

# A Kepler ellipse (e = 0.6), integrated with a 4th-order symplectic method
s = NBodySolver(two_body_orbit(m1=1e30, m2=1e28, a=1e11, e=0.6))
sol = s.solve(t_max=2.42e7, num_steps=4000, method="yoshida4")   # ≈ one period
print(abs(sol["energy"] / sol["energy"][0] - 1).max())          # ~1e-9

# The three-body figure-eight choreography (G = 1 units)
bodies, period = figure_eight()
fig8 = NBodySolver(bodies, G=1.0).solve(period, 4000, method="yoshida4")
print(abs(fig8["positions"][-1] - fig8["positions"][0]).max())   # back to start, ~1e-8
# s.plot(sol)
```

### Electrostatics: a coaxial cable's capacitance

```python
import numpy as np
from physpy.electromagnetism import LaplaceSolver2D
from physpy.constants import epsilon_0

s = LaplaceSolver2D((-1, 1), (-1, 1), nx=201, ny=201)
inner = s.add_conductor(lambda X, Y: np.hypot(X, Y) <= 0.2, potential=1.0)
s.add_conductor(lambda X, Y: np.hypot(X, Y) >= 0.8, potential=0.0)
s.solve()
print(s.capacitance(inner) / (2 * np.pi * epsilon_0 / np.log(4)))   # ≈ 0.985 (staircased circles)
# s.plot()
```

### Circuits: DC, AC and transient analysis on one netlist

```python
import numpy as np
from physpy.electromagnetism import (
    Circuit, Resistor, Capacitor, Inductor, VoltageSource, ACVoltageSource,
)

# DC: a voltage divider and its Thévenin equivalent
c = Circuit()
c.add_node(0, gnd=True)
c.add(0, 1, VoltageSource("V1", 12.0))     # V(1) - V(0) = 12 V
c.add(1, 2, Resistor("R1", 4000.0))
c.add(2, 0, Resistor("R2", 12000.0))
dc = c.solve_dc()
print(dc["node_voltages"][2], dc["branch_currents"]["V1"])   # 9.0 V, 0.75 mA
print(c.thevenin(2))                                          # V_th = 9 V, R_th = 3 kΩ

# AC: series RLC band-pass, output across R
rlc = Circuit()
rlc.add_node(0, gnd=True)
rlc.add(0, 1, ACVoltageSource("Vin", 1.0, frequency=1e3))
rlc.add(1, 2, Inductor("L", 10e-3))
rlc.add(2, 3, Capacitor("C", 1e-6))
rlc.add(3, 0, Resistor("R", 50.0))
bode = rlc.frequency_response(np.logspace(2, 4, 400), output_node=3)
f_peak = bode["frequency"][np.argmax(bode["magnitude_db"])]
print(f"resonance ≈ {f_peak:.0f} Hz")        # exact 1/(2π√LC) = 1592 Hz; sweep grid limits this

# Transient: RC charging, trapezoidal integration
rc = Circuit()
rc.add_node(0, gnd=True)
rc.add(0, 1, VoltageSource("V", 5.0))
rc.add(1, 2, Resistor("R", 1e3))
rc.add(2, 0, Capacitor("C", 1e-6))
tr = rc.solve_transient(t_max=5e-3, dt=1e-5)
print(tr["node_voltages"][2][-1])            # ≈ 5(1 - e⁻⁵) = 4.966 V
```

### Quantum: exact spectra, from a box to hydrogen

```python
from physpy.quantum import (
    SchrodingerSolver1D, ParticleInABox, MorsePotential, CoulombRadial,
)
from physpy.constants import e_charge

box = ParticleInABox(L=1e-9)
E, psi = SchrodingerSolver1D(box, x_min=0, x_max=1e-9).solve()
print(E[0] / box.energy_analytic(1) - 1)          # ~1e-11 (4th-order stencil)

# Hydrogen 1s from the radial equation: -13.6 eV
a0 = 5.29177e-11
E, u = SchrodingerSolver1D(CoulombRadial(Z=1, l=0), 0, 80 * a0,
                           num_points=8000, num_states=3).solve()
print(E / e_charge)                               # ≈ [-13.605, -3.401, -1.512] eV

# Anharmonic Morse oscillator: ladder spacing shrinks exactly as predicted
morse = MorsePotential(De=1 * e_charge, a=1e9)
E, _ = SchrodingerSolver1D(morse, -1.5e-9, 15e-9, num_points=4000).solve()
print([E[n] / morse.energy_analytic(n) - 1 for n in range(3)])   # < 1e-8
# SchrodingerSolver1D(...).plot()
```

### Quantum: wavepacket tunneling through a barrier

```python
import numpy as np
from physpy.quantum import (
    SchrodingerSolverTimeDep1D, RectangularBarrier, gaussian_wavepacket,
)
from physpy.constants import hbar, m_electron, e_charge

barrier = RectangularBarrier(V0=1 * e_charge, width=0.5e-9)
solver = SchrodingerSolverTimeDep1D(barrier, -200e-9, 200e-9, num_points=8192)

k0 = np.sqrt(2 * m_electron * 0.8 * e_charge) / hbar     # E = 0.8 eV < V0
psi0 = gaussian_wavepacket(solver.x, x0=-40e-9, sigma=5e-9, k0=k0)
t, psi = solver.evolve(t_max=1.5e-13, num_steps=3000, initial_psi=psi0, num_frames=100)

print("transmitted:", solver.probability_in_region(psi[-1], 0.25e-9, solver.x_max))
print("norm:", solver.norm_check(psi[-1]))                # 1 to ~1e-13, no renormalization
# solver.plot_evolution(t, psi)
```

The transmitted probability agrees, to within 0.5%, with the stationary-state
transmission `T(E)` averaged over the packet's momentum distribution. That
`T(E)` is available directly from `transmission_coefficient(...)`.

### Quantum: 2D states in any hard-wall shape

```python
from physpy.quantum import SchrodingerSolver2D, CircularWell2D

well = CircularWell2D(R=1e-9)                     # not separable in x, y
s = SchrodingerSolver2D(well, (-1.05e-9, 1.05e-9), (-1.05e-9, 1.05e-9),
                        num_points_x=201, num_points_y=201, num_states=6)
E, psi = s.solve()
print(E / well.spectrum(6))                       # Bessel-zero levels, within 1%
# s.plot(state_idx=1)
```

### EM waves: a pulse hitting glass (FDTD)

```python
import numpy as np
from physpy.electromagnetism import FDTDSolver1D, gaussian_pulse
from physpy.constants import c_light

n = 2.0
sim = FDTDSolver1D(0, 2, 4001, cfl=0.99,
                   eps_r=lambda x: np.where(x > 1.0, n**2, 1.0))
width = 30 * sim.dx / c_light
out = sim.solve(t_max=1.6 / c_light, source_func=gaussian_pulse(6 * width, width),
                source_pos_idx=1000, probes=[1500, 2600], save_every=50)
incident = out["probes"][1500].max()            # pulse in air, heading to the glass
transmitted = out["probes"][2600].max()         # pulse inside the glass
print(transmitted / incident)                   # Fresnel: 2/(1+n) = 0.667
# sim.plot(out)
```

### Nonlinear dynamics: chaos and Lyapunov exponents

```python
import numpy as np
from physpy.dynamics import (
    DrivenPendulum, Lorenz, lyapunov_spectrum, kaplan_yorke_dimension,
    logistic, logistic_derivative, map_lyapunov,
)

# Exact large-amplitude pendulum period via the complete elliptic integral K
p = DrivenPendulum(omega0_sq=1.0)
print(p.period(2.5) / (2 * np.pi))                    # 1.643 (small-angle theory says 1)

# Lorenz attractor: full Lyapunov spectrum
lorenz = Lorenz()
lam = lyapunov_spectrum(lorenz, [1, 1, 1], t_max=400, t_transient=50)
print(lam)                                            # [ 0.918  -0.  -14.584]  (literature: 0.906, 0, -14.572)
print(lam.sum(), lorenz.divergence)                   # -13.66666666 -13.66666667  (exact: -(sigma+1+beta))
print(kaplan_yorke_dimension(lam))                    # 2.063

# Logistic map at r = 4: the exponent is exactly ln 2
print(map_lyapunov(logistic(4.0), logistic_derivative(4.0), 0.3123, n=200_000))   # 0.693147 (ln 2 = 0.693147)
```

### Statistical mechanics: Ising model, level sums, gases and light

```python
import numpy as np
from physpy.constants import hbar, k_boltzmann
from physpy.thermo import (
    Ising2D, onsager_critical_temperature, onsager_magnetization, onsager_energy, blocking_error,
    Canonical, einstein_heat_capacity, MaxwellBoltzmann, wien_peak_wavelength, blackbody_exitance,
)

# 2D Ising model: Wolff sampling against Onsager's exact solution
print(f"T_c = {onsager_critical_temperature():.5f}")                       # 2.26919 (in units of J/k)
T = 1.8
out = Ising2D(24, T, seed=2, start="up").run(n_equilibrate=300, n_samples=3000, algorithm="wolff")
m, e = np.abs(out["magnetization"]), out["energy"]
print(f"|m|: {m.mean():.4f} +/- {blocking_error(m):.4f}   exact {onsager_magnetization(T):.4f}")   # 0.9569 +/- 0.0005   exact 0.9569
print(f"e:   {e.mean():.4f} +/- {blocking_error(e):.4f}   exact {onsager_energy(T):.4f}")          # -1.8598 +/- 0.0011   exact -1.8593

# From energy levels (here an oscillator's; any spectrum works, including ones from physpy.quantum) to heat capacity
w, T = 3e13, 300.0
levels = hbar * w * (np.arange(400) + 0.5)
print(Canonical(levels).heat_capacity(T) / k_boltzmann, einstein_heat_capacity(T, w) / k_boltzmann)  # 0.95276726599 0.95276726599

# Kinetic theory and blackbody radiation
n2 = MaxwellBoltzmann(mass=4.65e-26, temperature=300.0)
print(f"N2 mean speed {n2.mean_speed:.0f} m/s, fraction above 1 km/s: {n2.fraction_above(1000.0):.4f}")  # 476 m/s, 0.0106
print(f"Sun peak {wien_peak_wavelength(5772)*1e9:.0f} nm, power {blackbody_exitance(5772)/1e6:.2f} MW/m^2")  # 502 nm, 62.94 MW/m^2
```

### Relativity: boosts, decays and fields

```python
import numpy as np
from physpy.constants import c_light as c, e_charge, m_electron, m_proton
from physpy.relativity import (
    add_velocities, thomas_wigner_angle, doppler_factor, decay_products, lab_four_momentum, invariant_mass,
    two_body_decay_momentum, threshold_beam_energy, ChargedParticle,
)

MeV_c2, MeV_c = e_charge * 1e6 / c**2, e_charge * 1e6 / c

print(np.linalg.norm(add_velocities([0.9 * c, 0, 0], [0.9 * c, 0, 0])) / c)      # 0.99448 (not 1.8)
print(np.degrees(thomas_wigner_angle([0.8 * c, 0, 0], [0, 0.8 * c, 0])))          # 28.07: perpendicular boosts rotate the frame
print(doppler_factor(0.6 * c, 0.0))                                               # 2.0 for a source approaching at 0.6c

# pi+ -> mu+ nu, then viewed from a lab where the pion flies at 0.9c
m_pi, m_mu = 139.570 * MeV_c2, 105.658 * MeV_c2
print(two_body_decay_momentum(m_pi, m_mu, 0.0) / MeV_c)                           # 29.79 MeV/c
mu, nu = decay_products(m_pi, m_mu, 0.0, direction=(0, 0, 1))
lab = [lab_four_momentum(p, [0, 0, 0.9 * c]) for p in (mu, nu)]
print(invariant_mass(*lab) / MeV_c2)                                              # 139.57: the pion mass again

# p p -> p p p pbar on a fixed target needs 7 m c^2 of total beam energy (6 m c^2 kinetic)
print(threshold_beam_energy(m_proton, m_proton, [m_proton] * 4) / (m_proton * c**2))   # 7.0

# An electron in crossed fields drifts at E/B, however relativistic the gyration
electron = ChargedParticle(m_electron, -e_charge)
out = electron.integrate([0, 0, 0], [0, 0, 0], 3e-6, 40000, E=[0, 0.003 * c, 0], B=[0, 0, 0.01])
print(out["x"][-1, 0] / out["t"][-1] / c)                                         # 0.3001 (exact drift: 0.3)
```

### PDE solvers: heat flow and a plucked string

```python
import numpy as np
from physpy.pde import HeatSolver1D, HeatSolver2D, WaveSolver1D

# Heat: a hot spot spreading in an insulated rod; total heat is conserved to rounding error
rod = HeatSolver1D(0.0, 1.0, 201, diffusivity=0.01, left=("neumann", 0.0), right=("neumann", 0.0))
out = rod.solve(np.exp(-200 * (rod.x - 0.5) ** 2), t_max=10.0, num_steps=200)
heat = [rod.total_heat(u) for u in out["u"]]
print(f"heat drift {max(heat) - min(heat):.1e}, peak {out['u'][0].max():.2f} -> {out['u'][-1].max():.3f}")
# heat drift 1.6e-15, peak 1.00 -> 0.130

# A 2D plate: the slowest mode decays at exactly alpha pi^2 (1/Lx^2 + 1/Ly^2)
plate = HeatSolver2D((0, 2), (0, 1), 81, 41, diffusivity=0.15)
u0 = np.sin(np.pi * plate.X / 2) * np.sin(np.pi * plate.Y)
res = plate.solve(u0, t_max=1.0, num_steps=100)
print(res["u"][-1].max() / u0.max(), np.exp(-0.15 * np.pi**2 * (1 / 4 + 1) * 1.0))
# 0.15727 0.15715  (agreement to second order in h and dt)

# Wave: a plucked string at Courant number 1 is exact; the discrete energy is conserved
string = WaveSolver1D(0.0, 1.0, 401, speed=1.0, cfl=1.0)
pluck = np.exp(-((string.x - 0.3) / 0.05) ** 2)
pluck[[0, -1]] = 0.0
w = string.solve(pluck, np.zeros(401), t_max=2.0)
print(f"returns after one period: {np.max(np.abs(w['u'][-1] - pluck)):.1e}; energy drift {np.ptp(w['energy']) / w['energy'][0]:.1e}")
# returns after one period: 1.2e-15; energy drift 3.1e-15
```

### Optics: anti-reflection coatings and Bragg mirrors

```python
from physpy.optics import (
    multilayer_response, quarter_wave_coating, bragg_mirror, brewster_angle,
    fresnel_coefficients,
)

n_c, d = quarter_wave_coating(n_substrate=1.5, design_wavelength=550e-9)
print(multilayer_response([n_c], [d], 550e-9, 1.0, 1.5)["R"])     # 0 (bare glass: 0.04)

layers, thicknesses = bragg_mirror(2.3, 1.38, pairs=8, design_wavelength=1e-6)
print(multilayer_response(layers, thicknesses, 1e-6, 1.0, 1.52)["R"])   # 0.99926

print(fresnel_coefficients(1.0, 1.5, brewster_angle(1.0, 1.5), "p")["R"])   # 0
```

More complete scripts are in [`examples/`](examples/).

## Visualization Gallery

### Projectile Motion: Effect of Air Resistance
![Projectile trajectories with and without drag](docs/projectile_comparison.png)

### Electric Field: Dipole Configuration
![Electric dipole field and equipotential lines](docs/electric_dipole_field.png)

### Circuit Analysis: Voltage Divider Under Load
![Voltage divider with varying loads](docs/circuit_analysis.png)

## Verification

Every solver is tested against something independent of itself:

| Solver | Validated against |
|---|---|
| Projectile | Exact no-drag range, flight time, apex and impact speed (1e-9); optimal angle `atan(v0/sqrt(v0²+2gh))`; vertical drop with drag against `v_t tanh(gt/v_t)` and `(v_t²/g) ln cosh(gt/v_t)`; vertical throw apex time and height; terminal-velocity limit; monotone energy loss |
| N-body | Closed Kepler ellipses; Kepler's 2nd and 3rd laws; measured 2nd/4th-order convergence; bounded symplectic energy error; time reversibility; momentum and angular momentum; figure-eight choreography; Lagrange triangle |
| Laplace/Poisson | Linear and Fourier-mode solutions (O(h²)); manufactured Poisson solution; coaxial capacitance; dielectric series capacitor (D continuous); Gauss's law; energy = ½CV²; maximum principle; superposition |
| Circuits (DC/AC) | KCL at every node; Tellegen's theorem (Σ absorbed power = 0); superposition; Thévenin; RC low-pass `H(f)`; RLC resonance, bandwidth and Q; parallel-tank current magnification |
| Circuits (transient) | RC/RL exponentials; underdamped RLC step response; LC energy conservation and frequency; convergence to the AC phasor solution; measured 2nd-order accuracy |
| 1D eigenstates | Box, harmonic oscillator, finite well (transcendental roots), Morse, quantum bouncer (Airy zeros), hydrogen (−13.6 eV/n², ⟨r⟩ = 1.5 a₀); measured O(h²)/O(h⁴) convergence; node theorem; parity; Heisenberg saturation; virial theorem |
| Wavepacket dynamics | Free spreading σ(t) and group velocity (1e-10); coherent and squeezed oscillator states; Ehrenfest's theorem (static and driven); time reversibility; 2nd-order convergence in dt; tunneling vs momentum-averaged T(E) |
| Scattering | Exact barrier and step formulas (1e-11); T + R = 1; over-barrier and double-barrier resonances |
| 2D eigenstates | Separable potentials = sums of 1D levels on non-square grids (1e-9); box (O(h⁴)); 2D oscillator degeneracies; circular well (Bessel zeros) |
| FDTD | Exact propagation at the magic time step; speed c/n; Fresnel r and t; PEC inversion; discrete energy conserved to 1e-12; cavity modes m·c/2L; conductor attenuation; Yee dispersion relation; slab reflection spectrum vs thin-film theory |
| Nonlinear dynamics | Exact pendulum period (elliptic K) against integration; energy conservation; damped-envelope rate γ/2; Jacobians against finite differences; Lorenz exponents (0.906, 0, −14.572); exponent sum = trace of the Jacobian; exponents = eigenvalues at a stable fixed point; Kaplan-Yorke dimension 2.062; logistic exponent ln 2 at r = 4; period doubling and the Feigenbaum ratio δ ≈ 4.67 |
| Statistical mechanics | Metropolis and Wolff averages against exact enumeration of every state (L = 2, 3, 4; with and without a field), including the whole energy distribution; `⟨E⟩ = −∂ln Z/∂β`; Onsager's T_c, magnetisation, energy (−√2 J at T_c) and exponent β = 1/8; finite-size scaling ⟨|m|⟩ ∝ L^(−1/8) at T_c; 1D ring against brute force; level sums against Schottky and Einstein closed forms (also from numerically computed oscillator levels); entropy two ways and the third law; Maxwell-Boltzmann moments by quadrature, Kolmogorov-Smirnov test of samples, equipartition; Wien constant, σ from numerically integrating Planck's law, Rayleigh-Jeans and Wien limits |
| Relativity | Lorentz-metric preservation, `det = 1`, inverse boost, rapidity addition; interval invariance; closed-form velocity addition against boosting four-velocities; time dilation and length contraction by transforming explicit events; Doppler shift and aberration by boosting a photon four-vector; Thomas-Wigner angle against the rotation extracted from `B₂B₁B(w)⁻¹`, including its low-speed limit; π and K decay momenta (29.79, 235.5 MeV/c); decays in flight reproduce the parent's four-momentum; p p̄ and γp→π⁰p thresholds by building the collision; Compton shift by four-momentum conservation; hyperbolic motion; relativistic gyrofrequency and radius; exact energy conservation in B; E×B drift; work-energy theorem; magnetic-mirror invariant μ and reflection point |
| PDE solvers | Heat: decaying Dirichlet, Neumann and mixed Fourier modes; spreading Gaussians in 1D and 2D; exact polynomial steady states (also with sources and fluxes); manufactured solutions reproduced to rounding (`u = x² + 2αt`) and at measured second order; exact flux balance; insulated heat conservation; the backward-Euler monotonicity and Crank-Nicolson stiff-mode amplification `(1-z)/(1+z)` they are known for. Wave: exact at Courant number 1 (d'Alembert by grid shifts, reflections by image extension); discrete energy conserved to rounding for every end condition; the exact discrete dispersion relation; second-order convergence |
| Randomised networks | Seeded random resistor networks against an independent dense nodal solve; Tellegen and KCL; reciprocity; random N-body momentum conservation; random pendulum energy conservation |
| Optics | Textbook Fresnel formulas; R + T = 1; Brewster; total and frustrated internal reflection; Bragg peak and stop-band width; Airy (Fabry-Pérot) formula; absorbing films |

### Running the tests

```bash
pytest                                   # 549 tests, ~50 seconds
pytest --doctest-modules src/physpy      # docstring examples
pytest --cov=physpy --cov-report=term-missing
```

## Units & Conventions

- **SI units everywhere.** Energies are in joules (divide by
  `physpy.constants.e_charge` to get eV). Angles are in degrees where the
  argument name says so (`angle_deg`).
- **Circuits.** Every element connects `from_node → to_node`, and its
  reported current flows through it in that direction. A
  `VoltageSource(from=a, to=b)` sets `V(b) − V(a) = voltage`, so a source
  driving a load reports positive current. `power` is the power *absorbed*,
  so sources delivering power show negative values. AC phasors use the
  peak-amplitude convention, and DC and AC sources follow superposition (each
  is inactive in the other's analysis).
- **Quantum grids.** In the eigen-solvers, the domain edges are hard walls
  and `+inf` potential values become hard walls. The time-dependent solver
  uses a periodic domain, with optional absorbing layers.
- **Complex refractive index** `n + iκ`, with `κ > 0` meaning absorption.

## Architecture

```python
@dataclass
class PhysicalSystem:
    def energy_analytic(self, ...):  # ground truth, where one exists
    def solve(self) -> data:         # numerical method, returns NumPy data
    def plot(self, ax=None, show=True):  # optional visualization
```

- Computation never depends on matplotlib, which is imported lazily inside
  `plot()`.
- Solvers cache their results, so plotting never repeats a computation.
- Each module docstring states the method, its order of accuracy, and its
  sign conventions.

## Roadmap

### ✅ Completed
- [x] **Mechanics**: projectile motion (analytic + numerical, with drag)
- [x] **Mechanics**: vectorized N-body with symplectic integrators and exact-orbit validation
- [x] **Electrostatics**: point charges, dipoles, vectorized field and potential maps
- [x] **Electrostatics**: Laplace/Poisson boundary-value solver (conductors, dielectrics, capacitance)
- [x] **Circuits**: MNA engine for DC, AC, frequency response, transient, Thévenin
- [x] **EM waves**: 1D Yee FDTD in dielectric, magnetic and lossy media
- [x] **Quantum**: 1D eigenstates (seven exactly solvable potentials), split-step
  wavepacket dynamics, imaginary-time ground states, transfer-matrix scattering
- [x] **Quantum**: 2D eigenstates on arbitrary hard-wall domains
- [x] **Optics**: Fresnel, Brewster, TIR, multilayer thin films
- [x] **Nonlinear dynamics**: driven pendulum, Lorenz, logistic map, Lyapunov spectra
- [x] **Statistical mechanics**: Ising model (Onsager), canonical ensembles, Maxwell-Boltzmann, blackbody
- [x] **Relativity**: Lorentz transformations, relativistic kinematics and decays, charged-particle dynamics
- [x] CI (GitHub Actions: Python 3.10–3.12, ruff, tests, doctests, examples)

### 💡 Ideas for next

- Radiative and general-relativistic extensions (gravitational lensing, geodesics)
- 2D/3D FDTD and frequency-domain EM solvers
- Many-body quantum methods (Hartree-Fock, exact diagonalisation of spin chains)
- Hydrodynamics (advection-diffusion, shallow water) and variable-coefficient PDEs

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).
The one hard rule is that every new solver ships with at least one test
against an independent, exact result.

## License

MIT — see [LICENSE](LICENSE).
