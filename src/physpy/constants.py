"""
physpy.constants
=================
Physical constants for use throughout PhysPy, in SI units.

We wrap ``scipy.constants`` rather than redefining values by hand. scipy's
constants are sourced from CODATA (the internationally recognized reference
for physical constants) and are kept up to date with each scipy release.
Wrapping them here does two things:

1. Gives physics-friendly names, so a user writes ``physpy.constants.hbar``
   instead of remembering scipy's naming conventions.
2. Gives PhysPy a single place to add *derived* constants later (Bohr
   radius, Rydberg energy, Compton wavelength, ...) without every module
   needing to import ``scipy.constants`` directly.
"""

from math import pi

try:
    from scipy import constants as _c  # type: ignore[import]
except ImportError as exc:
    raise ImportError(
        "physpy.constants requires scipy. Install scipy to use this module."
    ) from exc

# --- Fundamental constants (SI units) ---
c_light = _c.c              # speed of light in vacuum, m/s
G_grav = _c.G                # Newtonian gravitational constant, m^3 kg^-1 s^-2
h_planck = _c.h              # Planck constant, J s
hbar = _c.hbar                # reduced Planck constant, J s
k_boltzmann = _c.k           # Boltzmann constant, J/K
e_charge = _c.e              # elementary charge, C
epsilon_0 = _c.epsilon_0      # vacuum permittivity, F/m
mu_0 = _c.mu_0                # vacuum permeability, N/A^2
N_avogadro = _c.N_A          # Avogadro's number, 1/mol

# --- Particle rest masses (kg) ---
m_electron = _c.m_e
m_proton = _c.m_p
m_neutron = _c.m_n

# --- Convenience / Earth-surface constants ---
g_earth = 9.80665  # standard gravity, m/s^2 (exact by international definition)

# --- Derived constants (computed from the fundamental ones above, SI units) ---
eV = e_charge                                                # one electron-volt, in joules
alpha_fine = e_charge**2 / (4 * pi * epsilon_0 * hbar * c_light)   # fine-structure constant
a_bohr = 4 * pi * epsilon_0 * hbar**2 / (m_electron * e_charge**2)  # Bohr radius, m
rydberg_energy = m_electron * e_charge**4 / (2 * (4 * pi * epsilon_0 * hbar) ** 2)  # J (13.606 eV)
compton_wavelength = h_planck / (m_electron * c_light)        # electron Compton wavelength, m
sigma_stefan_boltzmann = (
    2 * pi**5 * k_boltzmann**4 / (15 * h_planck**3 * c_light**2)
)                                                            # W m^-2 K^-4
impedance_free_space = mu_0 * c_light                        # Z0 ~ 376.73 ohm
