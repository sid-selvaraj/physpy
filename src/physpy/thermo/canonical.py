"""Canonical-ensemble thermodynamics from a list of energy levels.

Given levels ``E_i`` (joules) with degeneracies ``g_i``, every equilibrium
quantity at temperature ``T`` follows from ``Z = sum g_i exp(-E_i / kT)``.
All sums are shifted by the ground energy and evaluated in log space, so
they stay finite from ``T -> 0`` to very high temperature.

The levels can come from anywhere, including the numerical spectra of
:mod:`physpy.quantum`, which makes it easy to go from a Hamiltonian to its
heat capacity.
"""

from __future__ import annotations

import numpy as np

from physpy.constants import k_boltzmann


class Canonical:
    """Thermodynamics of a system with discrete energy levels.

    Parameters
    ----------
    energies : array of level energies in joules (any order; at least one).
    degeneracies : multiplicity of each level (default all 1).

    Examples
    --------
    >>> two_level = Canonical([0.0, 1e-21])
    >>> round(float(two_level.probabilities(1e30)[1]), 6)   # T -> infinity: equal populations
    0.5
    """

    def __init__(self, energies, degeneracies=None):
        E = np.asarray(energies, dtype=float).ravel()
        if E.size == 0:
            raise ValueError("need at least one energy level")
        if not np.all(np.isfinite(E)):
            raise ValueError("energies must be finite")
        g = np.ones_like(E) if degeneracies is None else np.asarray(degeneracies, dtype=float).ravel()
        if g.shape != E.shape:
            raise ValueError("degeneracies must match energies in length")
        if np.any(g <= 0):
            raise ValueError("degeneracies must be positive")
        self.E = E
        self.g = g
        self.E0 = float(E.min())
        self._shifted = E - self.E0

    # -- internals ---------------------------------------------------------------------

    @staticmethod
    def _check_T(T) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        if np.any(T <= 0):
            raise ValueError("temperature must be positive")
        return T

    def _weights(self, T):
        """Boltzmann weights ``g exp(-(E - E0)/kT)``; shape ``T.shape + (n_levels,)``."""
        T = self._check_T(T)
        return self.g * np.exp(-self._shifted / (k_boltzmann * T[..., None]))

    # -- thermodynamic functions -----------------------------------------------------------

    def probabilities(self, T) -> np.ndarray:
        """Occupation probability of each *level* (including its degeneracy)."""
        w = self._weights(T)
        return w / w.sum(axis=-1, keepdims=True)

    def log_partition_function(self, T):
        """``ln Z`` measured from the true energy zero (includes ``-E0/kT``)."""
        T = self._check_T(T)
        return np.log(self._weights(T).sum(axis=-1)) - self.E0 / (k_boltzmann * T)

    def partition_function(self, T):
        """``Z = sum g exp(-E/kT)``; may overflow for large ``|E0|/kT`` (use :meth:`log_partition_function`)."""
        return np.exp(self.log_partition_function(T))

    def internal_energy(self, T):
        """Mean energy ``<E>`` in joules."""
        return np.sum(self.probabilities(T) * self.E, axis=-1)

    def energy_variance(self, T):
        """``<E^2> - <E>^2`` (about the mean, so no cancellation from the energy zero)."""
        p = self.probabilities(T)
        mean = np.sum(p * self._shifted, axis=-1)
        return np.sum(p * self._shifted**2, axis=-1) - mean**2

    def heat_capacity(self, T):
        """``C = Var(E) / (k T^2)`` in J/K."""
        T = self._check_T(T)
        return self.energy_variance(T) / (k_boltzmann * T**2)

    def free_energy(self, T):
        """Helmholtz free energy ``F = -kT ln Z`` in joules."""
        T = self._check_T(T)
        return -k_boltzmann * T * self.log_partition_function(T)

    def entropy(self, T):
        """``S = (U - F) / T`` in J/K."""
        T = self._check_T(T)
        return (self.internal_energy(T) - self.free_energy(T)) / T

    def entropy_gibbs(self, T):
        """``S = -k sum_i p_i ln(p_i / g_i)`` over microstates; equals :meth:`entropy`."""
        p = self.probabilities(T)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(p > 0, p * np.log(p / self.g), 0.0)
        return -k_boltzmann * terms.sum(axis=-1)


def two_level_heat_capacity(T, gap: float):
    """Schottky anomaly: ``C/k = x^2 e^x / (1 + e^x)^2`` with ``x = gap / kT`` (closed form)."""
    x = gap / (k_boltzmann * np.asarray(T, dtype=float))
    return k_boltzmann * x**2 * np.exp(x) / (1.0 + np.exp(x)) ** 2


def einstein_heat_capacity(T, omega: float):
    """Quantum harmonic oscillator: ``C/k = x^2 e^x / (e^x - 1)^2`` with ``x = hbar omega / kT``."""
    from physpy.constants import hbar

    x = hbar * omega / (k_boltzmann * np.asarray(T, dtype=float))
    return k_boltzmann * x**2 * np.exp(x) / np.expm1(x) ** 2
