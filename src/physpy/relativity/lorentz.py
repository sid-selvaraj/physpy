"""Lorentz transformations and special-relativistic kinematics of events and velocities.

Conventions
-----------
* SI units. Events are four-vectors ``(c t, x, y, z)`` in metres, so every
  component has the same unit. Arrays may carry leading batch dimensions.
* Metric signature ``(+, -, -, -)``: ``a . b = a0 b0 - a1 b1 - a2 b2 - a3 b3``.
* A *boost with velocity* ``v`` maps coordinates of frame S to those of a
  frame S' that moves with velocity ``v`` relative to S (so a particle at rest
  in S moves with ``-v`` in S').
* Velocities are 3-vectors in m/s with ``|v| < c`` (checked).
"""

from __future__ import annotations

import numpy as np

from physpy.constants import c_light

ETA = np.diag([1.0, -1.0, -1.0, -1.0])


def _as_velocity(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if v.shape == ():                      # a bare number means motion along x
        v = np.array([float(v), 0.0, 0.0])
    if v.shape != (3,):
        raise ValueError("velocity must be a 3-vector (or a scalar along x)")
    if np.linalg.norm(v) >= c_light:
        raise ValueError("speed must be below the speed of light")
    return v


def gamma(speed):
    """Lorentz factor ``1 / sqrt(1 - v^2/c^2)`` for speed(s) in m/s."""
    speed = np.abs(np.asarray(speed, dtype=float))
    if np.any(speed >= c_light):
        raise ValueError("speed must be below the speed of light")
    return 1.0 / np.sqrt(1.0 - (speed / c_light) ** 2)


def beta_from_gamma(g):
    """Speed in units of c from a Lorentz factor ``g >= 1`` (accurate near ``g = 1``)."""
    g = np.asarray(g, dtype=float)
    if np.any(g < 1.0):
        raise ValueError("gamma must be >= 1")
    return np.sqrt((g - 1.0) * (g + 1.0)) / g


def rapidity(speed):
    """Rapidity ``artanh(v/c)``; rapidities of collinear velocities simply add."""
    speed = np.asarray(speed, dtype=float)
    if np.any(np.abs(speed) >= c_light):
        raise ValueError("speed must be below the speed of light")
    return np.arctanh(speed / c_light)


def minkowski_dot(a, b):
    """Invariant product ``a0 b0 - a . b`` of four-vectors (broadcasts over leading dimensions)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a[..., 0] * b[..., 0] - np.sum(a[..., 1:] * b[..., 1:], axis=-1)


def interval_squared(event):
    """Spacetime interval ``(c t)^2 - x^2``: positive timelike, negative spacelike, zero lightlike."""
    return minkowski_dot(event, event)


def boost_matrix(velocity) -> np.ndarray:
    """4x4 matrix of the pure boost to a frame moving with ``velocity`` (m/s) relative to the current one.

    ``Lambda = [[g, -g b^T], [-g b, I + (g-1) b b^T / b^2]]`` with ``b = v/c``.
    """
    v = _as_velocity(velocity)
    b = v / c_light
    b2 = float(b @ b)
    if b2 == 0.0:
        return np.eye(4)
    g = 1.0 / np.sqrt(1.0 - b2)
    L = np.eye(4)
    L[0, 0] = g
    L[0, 1:] = L[1:, 0] = -g * b
    L[1:, 1:] += (g - 1.0) * np.outer(b, b) / b2
    return L


def boost(four_vector, velocity) -> np.ndarray:
    """Components of ``four_vector`` (shape (..., 4)) in the frame moving with ``velocity``."""
    return np.asarray(four_vector, dtype=float) @ boost_matrix(velocity).T


def add_velocities(v, u_prime) -> np.ndarray:
    """Velocity in S of a particle moving at ``u_prime`` in a frame S' that moves at ``v`` relative to S.

    Closed form (not commutative for non-collinear velocities):
    ``(v + u'/g + (g/(1+g)) (v.u'/c^2) v) / (1 + v.u'/c^2)`` with ``g = gamma(v)``.
    """
    v, u = _as_velocity(v), _as_velocity(u_prime)
    g = float(gamma(np.linalg.norm(v)))
    vu = float(v @ u) / c_light**2
    return (v + u / g + (g / (1.0 + g)) * vu * v) / (1.0 + vu)


def four_velocity(velocity) -> np.ndarray:
    """``(gamma c, gamma v)``, whose invariant norm is c."""
    v = _as_velocity(velocity)
    g = float(gamma(np.linalg.norm(v)))
    return g * np.concatenate([[c_light], v])


def velocity_from_four_velocity(u4) -> np.ndarray:
    """Ordinary velocity ``c u / u0`` from a four-velocity (or any timelike four-vector)."""
    u4 = np.asarray(u4, dtype=float)
    return c_light * u4[..., 1:] / u4[..., :1]


def time_dilation(proper_time, speed):
    """Lab-frame duration of a proper time interval: ``gamma tau``."""
    return gamma(speed) * np.asarray(proper_time, dtype=float)


def length_contraction(proper_length, speed):
    """Length measured in a frame where the object moves at ``speed``: ``L0 / gamma``."""
    return np.asarray(proper_length, dtype=float) / gamma(speed)


def doppler_factor(speed, angle: float = 0.0):
    """``f_observed / f_emitted`` for a source moving at ``speed`` (m/s).

    ``angle`` is measured *in the observer's frame* between the source's velocity and the direction
    from the source to the observer: 0 is straight toward the observer (blue shift, factor
    ``sqrt((1+b)/(1-b))``), ``pi`` straight away. ``f_obs = f_src / (gamma (1 - b cos(angle)))``.
    """
    b = np.asarray(speed, dtype=float) / c_light
    return 1.0 / (gamma(speed) * (1.0 - b * np.cos(angle)))


def aberration(speed, angle):
    """Direction of a light ray in a frame moving at ``speed`` along +x relative to the one where the
    ray makes ``angle`` with +x: ``cos(angle') = (cos(angle) - b) / (1 - b cos(angle))``.
    """
    b = np.asarray(speed, dtype=float) / c_light
    cos_a = np.cos(angle)
    return np.arccos((cos_a - b) / (1.0 - b * cos_a))


def thomas_wigner_angle(v1, v2) -> float:
    """Rotation angle (rad) of the Thomas-Wigner rotation: boosting with ``v1`` and then ``v2`` equals a
    single boost with their relativistic sum, followed by a rotation of this angle. Zero for collinear
    velocities, and ``~ |v1 x v2| / (2 c^2)`` at low speed.

    Evaluated as ``2 atan2(sin(t), K + cos(t))`` where ``t`` is the angle between the velocities and
    ``K = sqrt((g1 + 1)(g2 + 1) / ((g1 - 1)(g2 - 1)))``; unlike an ``arccos`` of a number near 1 this stays
    accurate for tiny rotations.
    """
    v1, v2 = _as_velocity(v1), _as_velocity(v2)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    g1, g2 = float(gamma(n1)), float(gamma(n2))
    gm1 = lambda g, n: g * g * (n / c_light) ** 2 / (1.0 + g)       # g - 1 without cancellation  # noqa: E731
    K = np.sqrt((g1 + 1.0) * (g2 + 1.0) / (gm1(g1, n1) * gm1(g2, n2)))
    cos_t = float(v1 @ v2) / (n1 * n2)
    sin_t = float(np.linalg.norm(np.cross(v1, v2))) / (n1 * n2)
    return float(2.0 * np.arctan2(sin_t, K + cos_t))
