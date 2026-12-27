"""Maxwell-Boltzmann gas and blackbody radiation."""

from __future__ import annotations

import numpy as np
from scipy import integrate, optimize
from scipy.special import erf, erfc

from physpy.constants import c_light, h_planck, k_boltzmann


class MaxwellBoltzmann:
    """Speed and velocity distributions of an ideal gas of molecules of ``mass`` kg at ``temperature`` K.

    Examples
    --------
    >>> n2 = MaxwellBoltzmann(mass=4.65e-26, temperature=300.0)
    >>> round(float(n2.mean_speed))                    # m/s
    476
    """

    def __init__(self, mass: float, temperature: float):
        if mass <= 0 or temperature <= 0:
            raise ValueError("mass and temperature must be positive")
        self.mass = float(mass)
        self.temperature = float(temperature)
        self.a = float(np.sqrt(k_boltzmann * temperature / mass))      # per-component std dev

    @property
    def most_probable_speed(self) -> float:
        """``sqrt(2kT/m)``: the peak of the speed distribution."""
        return float(np.sqrt(2.0) * self.a)

    @property
    def mean_speed(self) -> float:
        """``sqrt(8kT / pi m)``."""
        return float(np.sqrt(8.0 / np.pi) * self.a)

    @property
    def rms_speed(self) -> float:
        """``sqrt(3kT/m)``."""
        return float(np.sqrt(3.0) * self.a)

    def pdf(self, v):
        """Speed density ``4 pi v^2 (m / 2 pi kT)^{3/2} exp(-m v^2 / 2kT)`` in s/m."""
        v = np.asarray(v, dtype=float)
        a = self.a
        return np.sqrt(2.0 / np.pi) * v**2 / a**3 * np.exp(-(v**2) / (2 * a**2))

    def cdf(self, v):
        """Fraction of molecules slower than ``v``."""
        v = np.asarray(v, dtype=float)
        x = v / self.a
        return erf(x / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * x * np.exp(-(x**2) / 2)

    def fraction_above(self, v):
        """Fraction of molecules faster than ``v`` (e.g. for an escape speed).

        Evaluated as ``erfc(x/sqrt2) + sqrt(2/pi) x exp(-x^2/2)`` (``x = v/a``): both terms are
        positive, so the far tail keeps full relative precision, whereas ``1 - cdf`` would
        round to exactly zero below about 1e-16.
        """
        x = np.asarray(v, dtype=float) / self.a
        return erfc(x / np.sqrt(2.0)) + np.sqrt(2.0 / np.pi) * x * np.exp(-(x**2) / 2)

    def sample_velocities(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """``n`` velocity vectors, shape (n, 3): independent Gaussians of std ``sqrt(kT/m)``."""
        if n < 1:
            raise ValueError("n must be >= 1")
        rng = np.random.default_rng() if rng is None else rng
        return rng.normal(0.0, self.a, size=(int(n), 3))

    def sample_speeds(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """``n`` speeds, drawn as the norms of Gaussian velocity vectors."""
        return np.linalg.norm(self.sample_velocities(n, rng), axis=1)


def planck_spectral_radiance(wavelength, temperature):
    """Blackbody spectral radiance ``B_lambda`` in W sr^-1 m^-3 (wavelength in metres)."""
    lam = np.asarray(wavelength, dtype=float)
    if np.any(lam <= 0) or temperature <= 0:
        raise ValueError("wavelength and temperature must be positive")
    x = h_planck * c_light / (lam * k_boltzmann * temperature)
    with np.errstate(over="ignore"):         # exp overflow -> inf -> radiance 0, the correct limit
        return 2.0 * h_planck * c_light**2 / lam**5 / np.expm1(x)


def wien_peak_wavelength(temperature: float) -> float:
    """Wavelength (m) at which ``B_lambda`` peaks, found by solving ``(x - 5) e^x + 5 = 0`` numerically."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    x = optimize.brentq(lambda x: (x - 5.0) * np.exp(x) + 5.0, 4.0, 6.0, xtol=1e-14)
    return float(h_planck * c_light / (x * k_boltzmann * temperature))


def blackbody_exitance(temperature: float) -> float:
    """Total emitted power per area (W/m^2), by numerically integrating Planck's law over all wavelengths."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    lam_peak = wien_peak_wavelength(temperature)

    def integrand(lam):
        return np.pi * planck_spectral_radiance(lam, temperature)

    parts = [(1e-3 * lam_peak, lam_peak), (lam_peak, 10 * lam_peak), (10 * lam_peak, 1e5 * lam_peak)]
    return float(sum(integrate.quad(integrand, a, b, epsabs=0, epsrel=1e-12, limit=200)[0] for a, b in parts))
