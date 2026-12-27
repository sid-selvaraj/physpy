"""The 2D Ising model: Monte Carlo sampling and its exact solutions.

Units: Boltzmann's constant is 1, so temperature is in units of ``J / k_B``
and energies are in units of ``J``. Spins are +1/-1 on an ``L x L`` square
lattice with periodic boundaries,

    E = -J sum_<ij> s_i s_j - h sum_i s_i.

Two samplers are provided:

* **Metropolis** sweeps with a checkerboard update. The two sublattices
  decouple (every neighbour of an even site is odd), so updating each
  sublattice in parallel satisfies detailed balance exactly.
* **Wolff** single-cluster updates (zero field only), which almost removes
  critical slowing down near ``T_c``.

Exact results used for validation:

* Onsager's ``T_c = 2J / ln(1 + sqrt 2)``, spontaneous magnetisation and
  internal energy of the infinite lattice,
* brute-force enumeration of every state of a small lattice (``2 <= L <= 4``),
* the closed-form partition function of the periodic 1D chain.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ellipk

TC_OVER_J = 2.0 / np.log(1.0 + np.sqrt(2.0))      # 2.26918531...


# ---------------------------------------------------------------------------
# Exact results
# ---------------------------------------------------------------------------

def onsager_critical_temperature(J: float = 1.0) -> float:
    """Critical temperature ``2J / ln(1 + sqrt 2)`` in units where ``k_B = 1``."""
    return float(TC_OVER_J * J)


def onsager_magnetization(T, J: float = 1.0):
    """Spontaneous magnetisation per site of the infinite lattice (Yang 1952): zero for ``T >= T_c``."""
    T = np.asarray(T, dtype=float)
    if np.any(T <= 0):
        raise ValueError("temperature must be positive")
    x = 2.0 * J / T
    # sinh(x)^-4 = (2 e^-x / (1 - e^-2x))^4, written so it neither overflows at low T nor loses precision
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        s_inv4 = (2.0 * np.exp(-x) / -np.expm1(-2.0 * x)) ** 4
        m = np.where(T < onsager_critical_temperature(J), np.maximum(1.0 - s_inv4, 0.0) ** 0.125, 0.0)
    return m if m.ndim else float(m)


def onsager_energy(T, J: float = 1.0):
    """Internal energy per site of the infinite lattice at zero field (Onsager 1944).

    ``u = -J coth(2K) [1 + (2/pi)(2 tanh^2(2K) - 1) K1(k)]``, with ``K = J/T``,
    ``k = 2 sinh(2K) / cosh^2(2K)``. At ``T_c`` it equals ``-sqrt(2) J``.
    """
    T = np.asarray(T, dtype=float)
    if np.any(T <= 0):
        raise ValueError("temperature must be positive")
    K = J / T
    k = 2.0 * np.sinh(2 * K) / np.cosh(2 * K) ** 2
    kp = 2.0 * np.tanh(2 * K) ** 2 - 1.0
    at_tc = np.isclose(T, onsager_critical_temperature(J), rtol=1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        K1 = ellipk(np.minimum(k**2, 1.0))
        u = -J / np.tanh(2 * K) * (1.0 + 2.0 / np.pi * kp * K1)
    u = np.where(at_tc, -np.sqrt(2.0) * J, u)
    return u if u.ndim else float(u)


def onsager_specific_heat(T, J: float = 1.0, h: float = 1e-4):
    """Heat capacity per site ``du/dT`` of the infinite lattice (central difference of :func:`onsager_energy`)."""
    T = np.asarray(T, dtype=float)
    c = (onsager_energy(T + h, J) - onsager_energy(T - h, J)) / (2 * h)
    return c if np.ndim(c) else float(c)


def ising1d_energy_per_spin(T, J: float = 1.0, n_spins: int | None = None):
    """Exact zero-field energy per spin of the periodic chain.

    Infinite chain: ``-J tanh(K)``. Ring of ``N`` spins:
    ``-J (t + t^(N-1)) / (1 + t^N)`` with ``t = tanh(K)``.
    """
    t = np.tanh(J / np.asarray(T, dtype=float))
    if n_spins is None:
        return -J * t
    if n_spins < 2:
        raise ValueError("n_spins must be >= 2")
    return -J * (t + t ** (n_spins - 1)) / (1.0 + t**n_spins)


def enumerate_ising2d(L: int, T: float, J: float = 1.0, h: float = 0.0) -> dict:
    """Exact thermodynamics of an ``L x L`` periodic lattice by summing over all ``2^(L^2)`` states.

    Returns per-site ``energy``, ``abs_magnetization``, ``magnetization_sq`` and ``specific_heat``,
    plus ``ln_Z``. Limited to ``2 <= L <= 4`` (at most 65 536 states). Bonds are counted exactly as in
    :class:`Ising2D`, so the two agree on every lattice (on L = 2 a bond appears twice).
    """
    if not 2 <= L <= 4:
        raise ValueError("enumeration supports 2 <= L <= 4")
    if T <= 0:
        raise ValueError("temperature must be positive")
    n = L * L
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    s = (2 * bits - 1).astype(np.int8).reshape(-1, L, L)
    nn = (s * np.roll(s, 1, axis=1)).sum(axis=(1, 2)) + (s * np.roll(s, 1, axis=2)).sum(axis=(1, 2))
    M = s.sum(axis=(1, 2)).astype(float)
    E = -J * nn - h * M
    w = -(E - E.min()) / T
    lnZ = np.log(np.exp(w).sum()) - E.min() / T
    p = np.exp(w) / np.exp(w).sum()
    e_mean, e2 = np.sum(p * E), np.sum(p * E**2)
    return {
        "energy": float(e_mean / n),
        "abs_magnetization": float(np.sum(p * np.abs(M)) / n),
        "magnetization_sq": float(np.sum(p * M**2) / n**2),
        "specific_heat": float((e2 - e_mean**2) / (n * T**2)),
        "ln_Z": float(lnZ),
    }


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------

def blocking_error(x, min_blocks: int = 32) -> float:
    """Standard error of the mean of a correlated series, by repeated block averaging.

    The error estimate grows with block size until blocks are uncorrelated;
    the largest value over all levels that still have ``min_blocks`` blocks is returned.
    """
    x = np.asarray(x, dtype=float)
    if x.size < min_blocks:
        raise ValueError(f"need at least {min_blocks} samples")
    best = x.std(ddof=1) / np.sqrt(x.size)
    while x.size >= 2 * min_blocks:
        x = 0.5 * (x[: x.size // 2 * 2 : 2] + x[1 : x.size // 2 * 2 : 2])
        best = max(best, x.std(ddof=1) / np.sqrt(x.size))
    return float(best)


class Ising2D:
    """Square-lattice Ising model with periodic boundaries.

    Parameters
    ----------
    L : lattice side (``L >= 2``).
    temperature : in units of ``J / k_B``.
    J : coupling (``J > 0`` is ferromagnetic).
    h : external field (Metropolis only; Wolff requires ``h = 0``).
    seed : seed for the random generator.
    start : ``"random"`` (infinite temperature) or ``"up"`` (all spins +1).

    Examples
    --------
    >>> s = Ising2D(8, temperature=1.0, seed=0, start="up")
    >>> s.energy_per_site()
    -2.0
    """

    def __init__(self, L: int, temperature: float, J: float = 1.0, h: float = 0.0,
                 seed: int | None = None, start: str = "random"):
        if L < 2:
            raise ValueError("L must be >= 2")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if start not in ("random", "up"):
            raise ValueError("start must be 'random' or 'up'")
        self.L = int(L)
        self.T = float(temperature)
        self.J = float(J)
        self.h = float(h)
        self.rng = np.random.default_rng(seed)
        self.spins = (np.ones((L, L), dtype=np.int8) if start == "up"
                      else (2 * self.rng.integers(0, 2, size=(L, L)) - 1).astype(np.int8))
        ii, jj = np.indices((L, L))
        self._parity = [(ii + jj) % 2 == p for p in (0, 1)]
        idx = np.arange(L * L).reshape(L, L)
        self._neighbors = np.stack([np.roll(idx, 1, 0), np.roll(idx, -1, 0),
                                    np.roll(idx, 1, 1), np.roll(idx, -1, 1)], axis=-1).reshape(-1, 4)

    @property
    def n_sites(self) -> int:
        """Number of spins, ``L^2``."""
        return self.L * self.L

    def _neighbor_sum(self) -> np.ndarray:
        s = self.spins
        return np.roll(s, 1, 0) + np.roll(s, -1, 0) + np.roll(s, 1, 1) + np.roll(s, -1, 1)

    def energy(self) -> float:
        """Total energy in units of J (each bond counted once)."""
        s = self.spins.astype(np.int64)
        bonds = (s * np.roll(s, 1, 0)).sum() + (s * np.roll(s, 1, 1)).sum()
        return float(-self.J * bonds - self.h * s.sum())

    def energy_per_site(self) -> float:
        """Energy per spin."""
        return self.energy() / self.n_sites

    def magnetization(self) -> float:
        """Mean spin ``sum(s) / L^2`` (signed)."""
        return float(self.spins.sum()) / self.n_sites

    def _sequential_sweep(self) -> None:
        """One sweep in random site order (any L; slow, used when L is odd)."""
        flat = self.spins.ravel()
        u = self.rng.random(self.n_sites)
        for k, site in enumerate(self.rng.permutation(self.n_sites)):
            dE = 2.0 * flat[site] * (self.J * flat[self._neighbors[site]].sum() + self.h)
            if dE <= 0 or u[k] < np.exp(-dE / self.T):
                flat[site] = -flat[site]

    def metropolis_sweep(self, n: int = 1) -> None:
        """``n`` full Metropolis sweeps (every spin offered a flip once per sweep).

        Even ``L >= 4`` uses a vectorised checkerboard update. Two cases need a sequential
        (random-order) sweep instead: on an odd torus the two sublattices are *not*
        independent (the wrap-around joins same-colour sites), which breaks detailed balance;
        and on the 2 x 2 torus every site of a domain-wall state has ``dE = 0``, so the
        checkerboard chain becomes deterministic there and cannot reach those states.
        """
        for _ in range(n):
            if self.L % 2 or self.L < 4:
                self._sequential_sweep()
                continue
            for parity in self._parity:
                dE = 2.0 * self.spins * (self.J * self._neighbor_sum() + self.h)
                accept = (dE <= 0) | (self.rng.random(self.spins.shape) < np.exp(-np.clip(dE, 0, None) / self.T))
                flip = accept & parity
                self.spins[flip] *= -1

    def wolff_step(self) -> int:
        """Grow and flip one Wolff cluster; returns its size. Requires ``h = 0`` and ``J > 0``."""
        if self.h != 0.0 or self.J <= 0:
            raise ValueError("the Wolff algorithm here needs h = 0 and J > 0")
        p_add = 1.0 - np.exp(-2.0 * self.J / self.T)
        flat = self.spins.ravel()
        seed_site = int(self.rng.integers(self.n_sites))
        sign = flat[seed_site]
        in_cluster = np.zeros(self.n_sites, dtype=bool)
        in_cluster[seed_site] = True
        frontier = np.array([seed_site])
        size = 1
        while frontier.size:
            # every bond from the current layer to an aligned site outside the cluster is tried once
            nbrs = self._neighbors[frontier].ravel()
            cand = nbrs[(flat[nbrs] == sign) & ~in_cluster[nbrs]]
            added = np.unique(cand[self.rng.random(cand.size) < p_add])
            in_cluster[added] = True
            size += added.size
            frontier = added
        flat[in_cluster] *= -1
        return size

    def run(self, n_equilibrate: int, n_samples: int, algorithm: str = "metropolis", interval: int = 1) -> dict:
        """Equilibrate, then record energy and magnetisation per site every ``interval`` updates.

        ``algorithm`` is ``"metropolis"`` (one sweep per update) or ``"wolff"`` (one cluster per update).
        Returns arrays ``energy`` and ``magnetization`` (signed) plus a ``summary`` dict with
        ``energy``, ``abs_magnetization``, ``specific_heat``, ``susceptibility`` and ``binder``.
        """
        if algorithm not in ("metropolis", "wolff"):
            raise ValueError("algorithm must be 'metropolis' or 'wolff'")
        if n_samples < 1 or n_equilibrate < 0 or interval < 1:
            raise ValueError("n_samples >= 1, n_equilibrate >= 0, interval >= 1 required")
        step = (self.metropolis_sweep if algorithm == "metropolis" else self.wolff_step)
        for _ in range(n_equilibrate):
            step()
        e = np.empty(n_samples)
        m = np.empty(n_samples)
        for i in range(n_samples):
            for _ in range(interval):
                step()
            e[i] = self.energy_per_site()
            m[i] = self.magnetization()
        N, T = self.n_sites, self.T
        m2 = np.mean(m**2)
        summary = {
            "energy": float(e.mean()),
            "abs_magnetization": float(np.abs(m).mean()),
            "specific_heat": float(N * e.var() / T**2),
            "susceptibility": float(N * (m2 - np.abs(m).mean() ** 2) / T),
            "binder": float(1.0 - np.mean(m**4) / (3.0 * m2**2)) if m2 > 0 else 0.0,
        }
        return {"energy": e, "magnetization": m, "summary": summary}
