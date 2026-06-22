# file: federated/privacy/accountant.py
"""
Exact f-DP / GDP accountant for DP-FedRie (record-level, substitution adjacency,
sampling *without replacement*).

This module computes the privacy budget of Theorem (gdp-subsampled):

    transcript V_T is  C_q(G_{mu0})^{otimes (T*tau)} - DP,

    mu0 = 2C / (B * sigma)          (per-step Gaussian, noise on the AVERAGED grad)
    q   = B / m_star                (record-level subsampling rate, WOR)
    C_q(f) = min{ f_q , f_q^{-1} }**,  f_q = q*f + (1-q)*G_0   (Dong et al. 2022)

and converts the composed trade-off function to (eps, delta) POINTWISE via the
general f-DP duality  delta(eps) = 1 + f*(-e^eps)  (convex conjugate), which
reduces to the Gaussian profile (Dong Cor.1) only in the un-subsampled case.

Design choices (locked with the paper draft):
  * EXACT numerical composition, NO central-limit / mu-GDP approximation.
  * SUBSTITUTION adjacency + sampling WITHOUT replacement  -> Dong's C_q operator.
    This is NOT the Poisson add/remove convention of Opacus / RDP accountants;
    do not cross-check against those, their (eps,delta) will not match.
  * Sensitivity Delta = 2C/B  (the factor 2 is the substitution worst case),
    sigma is the std added to the *averaged* clipped gradient -> mu0 = 2C/(B sigma).

Method.  The per-step trade-off function C_q(G_{mu0}) is built in closed form on
an alpha-grid.  Its hockey-stick curve delta(eps) = 1 - inf_alpha[e^eps alpha +
f(alpha)] is converted to a discrete privacy-loss distribution (PLD) on the
P-side, which is self-convolved T*tau times by FFT.  Composed (eps,delta) is read
off the convolved PLD.  Validated against the analytic identity
G_{mu0}^{otimes N} = G_{mu0 sqrt(N)} (the q=1 case) to ~1e-4.

Torch-free (numpy/scipy only): the budget depends solely on
(C, B, m_star, sigma, T, tau) and never on geometry, aggregator, or optimiser.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

__all__ = [
    "mu0_from_clip",
    "subsampling_rate",
    "n_steps_conservative",
    "gaussian_profile",
    "SubsampledGaussianAccountant",
    "calibrate_sigma",
]

_PHI = norm.cdf
_PHI_INV = norm.ppf


# --------------------------------------------------------------------------- #
#  Parameter helpers (the only places C, B, m_star, sigma, T, tau enter)
# --------------------------------------------------------------------------- #
def mu0_from_clip(C: float, B: int, sigma: float) -> float:
    """Per-step GDP parameter mu0 = Delta/sigma = 2C/(B*sigma).

    Sensitivity Delta = 2C/B is the substitution worst case; sigma is the std of
    the ambient Gaussian added to the *averaged* clipped minibatch gradient.
    """
    if sigma <= 0:
        return float("inf")
    return 2.0 * C / (B * sigma)


def subsampling_rate(B: int, m_star: int) -> float:
    """Record-level WOR subsampling rate q = B / m_star (smallest client)."""
    q = B / float(m_star)
    if not 0.0 < q <= 1.0:
        raise ValueError(f"q = B/m_star = {q} must be in (0, 1]; need B <= m_star.")
    return q


def n_steps_conservative(T: int, local_epochs: int, m_max: int, B: int) -> int:
    """Composition count T*tau under the epoch workflow (conservative).

    tau = local_epochs * ceil(m_max / B) uses the LARGEST client (most local
    steps -> worst composition); q = B/m_star separately uses the SMALLEST
    client (largest subsampling rate).  This is the sound single uniform upper
    bound for heterogeneous client sizes (see paper, worst-case-over-clients).
    """
    steps_per_epoch = int(np.ceil(m_max / float(B)))
    tau = local_epochs * steps_per_epoch
    return int(T * tau)


# --------------------------------------------------------------------------- #
#  Reference: analytic Gaussian profile (Dong et al. 2022, Cor. 1)
# --------------------------------------------------------------------------- #
def gaussian_profile(eps: float, mu: float) -> float:
    """delta(eps) of a mu-GDP mechanism: Phi(mu/2 - eps/mu) - e^eps Phi(-mu/2 - eps/mu)."""
    if mu <= 0:
        return 0.0
    return float(_PHI(mu / 2 - eps / mu) - np.exp(eps) * _PHI(-mu / 2 - eps / mu))


# --------------------------------------------------------------------------- #
#  Closed-form per-step trade-off function  C_q(G_mu0)
# --------------------------------------------------------------------------- #
def _G_mu(alpha: np.ndarray, mu: float) -> np.ndarray:
    return _PHI(_PHI_INV(1.0 - alpha) - mu)


def _lower_convex_hull(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Greatest convex minorant of the points (x, y), interpolated back onto x."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    hull = []
    for px, py in zip(xs.tolist(), ys.tolist()):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            # pop while the middle vertex lies on/above the chord (not lower-convex)
            if (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append((px, py))
    hx = np.array([p[0] for p in hull])
    hy = np.array([p[1] for p in hull])
    return np.interp(x, hx, hy)


def cq_gmu_tradeoff(alpha: np.ndarray, mu0: float, q: float) -> np.ndarray:
    """C_q(G_mu0)(alpha) = min{ f_q, f_q^{-1} }**,  f_q = q*G_mu0 + (1-q)*(1-alpha)."""
    f_q = q * _G_mu(alpha, mu0) + (1.0 - q) * (1.0 - alpha)
    order = np.argsort(f_q)               # f_q is convex, decreasing 1 -> 0
    f_inv = np.interp(alpha, f_q[order], alpha[order])   # reflect across diagonal
    return _lower_convex_hull(alpha, np.minimum(f_q, f_inv))


# --------------------------------------------------------------------------- #
#  PLD construction + FFT composition
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _PLD:
    """Discrete privacy-loss distribution (P-side) on a uniform eps-grid."""
    eps0: float          # smallest privacy-loss grid value
    h: float             # grid spacing
    mass: np.ndarray     # finite-part masses on eps0, eps0+h, ...
    p_inf: float         # mass at +infinity (P-support where Q has none)

    def delta(self, eps: float) -> float:
        idx = np.arange(self.mass.size)
        ell = self.eps0 + idx * self.h
        # delta(eps) = E_P[(1 - e^{eps - ell})_+] + p_inf
        z = np.clip(eps - ell, -np.inf, 0.0)          # eps-ell>0 -> term is 0
        contrib = np.where(eps - ell < 0.0, 1.0 - np.exp(z), 0.0)
        return float(np.dot(self.mass, contrib) + self.p_inf)


def _profile(eps_grid: np.ndarray, alpha: np.ndarray, f: np.ndarray) -> np.ndarray:
    """delta(eps) = 1 - inf_alpha[ e^eps * alpha + f(alpha) ]  (= 1 + f*(-e^eps)).

    f is convex decreasing, so the minimiser of c*alpha + f(alpha) is where
    f'(alpha) = -c (c = e^eps).  f' is non-decreasing; locate alpha* by binary
    search on the slope, giving an O(n_eps log n_alpha) vectorised transform
    instead of an O(n_eps * n_alpha) scan.  A few boundary candidates are added
    so the endpoints alpha in {0,1} are never missed.
    """
    c = np.exp(eps_grid)
    fp = np.gradient(f, alpha)                       # f'(alpha), non-decreasing
    # alpha*(c): smallest index with f'(alpha) >= -c
    idx = np.searchsorted(fp, -c, side="left")
    idx = np.clip(idx, 0, alpha.size - 1)
    cand = np.stack([
        c * alpha[idx] + f[idx],
        c * alpha[np.clip(idx - 1, 0, alpha.size - 1)] + f[np.clip(idx - 1, 0, alpha.size - 1)],
        c * alpha[0] + f[0],                         # alpha -> 0  (delta at large eps)
        c * alpha[-1] + f[-1],                       # alpha -> 1
    ], axis=0)
    return np.clip(1.0 - cand.min(axis=0), 0.0, 1.0)


def _step_profile(grid: np.ndarray, mu0: float, q: float, n_alpha: int) -> np.ndarray:
    """Per-step C_q(G_mu0) privacy profile delta(eps) on `grid`, alpha-grid res n_alpha."""
    alpha = np.linspace(1e-7, 1.0 - 1e-7, n_alpha)
    return _profile(grid, alpha, cq_gmu_tradeoff(alpha, mu0, q))


def _build_single_step_pld(mu0: float, q: float, eps_lo: float, eps_hi: float,
                           h: float, n_alpha: int, *, bound: str = "exact",
                           n_alpha_coarse: int | None = None) -> _PLD:
    """P-side PLD whose hockey-stick reproduces C_q(G_mu0) at the grid points.

    Solves, by back-substitution from large eps, the (upper-triangular) system
        delta(eps_i) = sum_{j: eps_j > eps_i} m_j * (1 - e^{eps_i - eps_j})  +  p_inf
    so the discrete PLD matches the target profile on the grid.

    bound='exact' : profile matched as computed (the discrete PLD is the chord
        interpolation of delta in x=e^eps; since delta is convex in x its chords
        lie above, so off-grid eps are already upper-bounded -- but the per-step
        profile itself can sit a hair *below* delta_true because the conjugate
        inf is taken over a finite alpha-grid, which slightly *overshoots* the
        true infimum).  Fast; non-certified.
    bound='upper': certified-conservative.  Refining the alpha-grid lowers the
        conjugate inf monotonically, so delta(eps) rises toward delta_true from
        below; the Richardson combination 2*delta_fine - delta_coarse therefore
        over-estimates delta_true at every grid point.  Chord interpolation
        (upper in x=e^eps) + conservative truncation (p_inf = delta(eps_hi))
        propagate the over-estimate through the exact FFT composition, so the
        composed delta is a guaranteed upper bound up to the grid resolution.
    """
    grid = np.arange(eps_lo, eps_hi + h, h)
    if bound == "exact":
        d = _step_profile(grid, mu0, q, n_alpha)
    elif bound == "upper":
        nc = n_alpha_coarse if n_alpha_coarse is not None else max(8, n_alpha // 4)
        d = np.clip(2.0 * _step_profile(grid, mu0, q, n_alpha)
                    - _step_profile(grid, mu0, q, nc), 0.0, 1.0)
    else:
        raise ValueError(f"bound must be 'exact' or 'upper', got {bound!r}")

    K = grid.size
    m = np.zeros(K)
    for i in range(K - 2, -1, -1):
        ej2 = grid[i + 2:]
        rest = np.dot(m[i + 2:], 1.0 - np.exp(grid[i] - ej2)) if ej2.size else 0.0
        coeff = 1.0 - np.exp(grid[i] - grid[i + 1])
        m[i + 1] = max((d[i] - rest) / coeff, 0.0) if coeff > 0 else 0.0
    p_inf = max(float(d[-1]), 0.0)
    return _PLD(eps0=float(grid[0]), h=h, mass=m, p_inf=p_inf)


def _compose_pld(step: _PLD, n: int, fft_pad: int = 8) -> _PLD:
    """Self-convolve the per-step PLD n times via FFT (exact discrete composition)."""
    L = step.mass.size
    size = 1
    while size < L * n + fft_pad:
        size <<= 1
    M = np.zeros(size)
    M[:L] = step.mass
    conv = np.fft.irfft(np.fft.rfft(M) ** n, n=size)
    conv[conv < 0] = 0.0
    p_inf = 1.0 - (1.0 - step.p_inf) ** n      # any infinite step -> infinite loss
    s = conv.sum()
    if s > 0:
        conv *= (1.0 - p_inf) / s              # renormalise finite part
    return _PLD(eps0=step.eps0 * n, h=step.h, mass=conv, p_inf=p_inf)


# --------------------------------------------------------------------------- #
#  Accountant
# --------------------------------------------------------------------------- #
class SubsampledGaussianAccountant:
    """Exact composition accountant for C_q(G_mu0)^{otimes n} under substitution+WOR.

    Args:
        mu0: per-step GDP parameter 2C/(B sigma).
        q:   record-level subsampling rate B/m_star.
        h:   privacy-loss grid spacing (smaller -> tighter; 0.01 default).
        eps_lo, eps_hi: per-step privacy-loss grid range.
        n_alpha: alpha-grid resolution for the closed-form trade-off function.
        bound: 'exact' (match-at-grid, fast) or 'upper' (certified-conservative;
            the reported delta/eps is a guaranteed upper bound up to grid
            resolution, never optimistic).  See _build_single_step_pld.

    The composed PLD for a given n is cached.
    """

    def __init__(self, mu0: float, q: float, *, h: float = 0.01,
                 eps_lo: float = -25.0, eps_hi: float = 60.0, n_alpha: int = 50_001,
                 bound: str = "exact"):
        if mu0 < 0:
            raise ValueError("mu0 must be >= 0")
        if bound not in ("exact", "upper"):
            raise ValueError(f"bound must be 'exact' or 'upper', got {bound!r}")
        self.mu0 = float(mu0)
        self.q = float(q)
        self.h = float(h)
        self.bound = bound
        self._eps_lo = eps_lo
        self._eps_hi = eps_hi
        self._n_alpha = n_alpha
        self._step_pld: _PLD | None = None
        self._composed: Dict[int, _PLD] = {}

    @classmethod
    def from_params(cls, C: float, B: int, m_star: int, sigma: float, **kw
                    ) -> "SubsampledGaussianAccountant":
        return cls(mu0_from_clip(C, B, sigma), subsampling_rate(B, m_star), **kw)

    def _step(self) -> _PLD:
        if self._step_pld is None:
            self._step_pld = _build_single_step_pld(
                self.mu0, self.q, self._eps_lo, self._eps_hi, self.h, self._n_alpha,
                bound=self.bound)
        return self._step_pld

    def _composed_pld(self, n: int) -> _PLD:
        if n not in self._composed:
            if n == 1:
                self._composed[n] = self._step()
            else:
                self._composed[n] = _compose_pld(self._step(), n)
        return self._composed[n]

    def delta(self, eps: float, n_steps: int) -> float:
        """delta(eps) after n_steps compositions."""
        if self.mu0 == 0.0:
            return 0.0
        return self._composed_pld(int(n_steps)).delta(eps)

    def epsilon(self, target_delta: float, n_steps: int,
                eps_hi: float = 200.0) -> float:
        """Smallest eps with delta(eps) <= target_delta after n_steps."""
        if self.mu0 == 0.0:
            return 0.0
        pld = self._composed_pld(int(n_steps))
        lo, hi = 0.0, eps_hi
        if pld.delta(hi) > target_delta:
            return float("inf")
        if pld.delta(lo) <= target_delta:
            return 0.0
        return float(brentq(lambda e: pld.delta(e) - target_delta, lo, hi, xtol=1e-4))


# --------------------------------------------------------------------------- #
#  sigma calibration (root-finding on the accountant)
# --------------------------------------------------------------------------- #
def calibrate_sigma(*, C: float, B: int, m_star: int, n_steps: int,
                    target_eps: float, target_delta: float,
                    sigma_lo: float = 1e-3, sigma_hi: float = 1e4,
                    tol: float = 1e-3, **acc_kw) -> Tuple[float, float]:
    """Smallest sigma meeting (target_eps, target_delta) after n_steps.

    Monotone: larger sigma -> smaller mu0 -> smaller eps at fixed delta.  Returns
    (sigma, realized_eps).  Raises if the target is infeasible on [sigma_lo, sigma_hi].
    """
    q = subsampling_rate(B, m_star)

    def eps_at(sigma: float) -> float:
        acc = SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma), q, **acc_kw)
        return acc.epsilon(target_delta, n_steps)

    e_hi = eps_at(sigma_hi)
    if e_hi > target_eps:
        raise ValueError(
            f"target_eps={target_eps} infeasible at sigma_hi={sigma_hi} "
            f"(eps={e_hi:.3f}); raise sigma_hi.")
    e_lo = eps_at(sigma_lo)
    if e_lo <= target_eps:
        return sigma_lo, e_lo

    sigma = float(brentq(lambda s: eps_at(s) - target_eps, sigma_lo, sigma_hi, xtol=tol))
    # brentq lands within its sigma-tolerance, so the realized eps can sit a hair
    # ABOVE target.  Round sigma up (add noise) until eps(sigma) <= target_eps, so
    # the reported budget is honoured exactly -- essential in bound='upper' mode,
    # where eps(sigma) is itself a certified upper bound on the true epsilon.
    realized = eps_at(sigma)
    guard = 0
    while realized > target_eps and guard < 64:
        sigma *= 1.0 + 4.0 * tol
        realized = eps_at(sigma)
        guard += 1
    return sigma, realized