"""
physpy.optics
=============
Wave optics of planar structures: Fresnel coefficients, Brewster and
critical angles, and multilayer thin-film stacks (anti-reflection
coatings, Bragg mirrors, Fabry-Pérot etalons).
"""

from physpy.optics.thin_film import (
    bragg_mirror,
    bragg_peak_reflectance,
    brewster_angle,
    critical_angle,
    fresnel_coefficients,
    multilayer_response,
    quarter_wave_coating,
)

__all__ = [
    "fresnel_coefficients", "brewster_angle", "critical_angle",
    "multilayer_response", "quarter_wave_coating", "bragg_mirror", "bragg_peak_reflectance",
]
