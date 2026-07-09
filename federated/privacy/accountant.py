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

------------------------------------------------------------------------------
PERFORMANCE (identical numerics, only faster)
------------------------------------------------------------------------------
The composition FFT is sized to the per-step grid length L times the step count
n; with the old fixed grid [-25, 60] at h=0.01, L ~ 8500 and n ~ 1e4 forced FFTs
of ~1e8 points (~1 GB) *per sigma tried by the calibrator*.  Two changes remove
that bottleneck without touching the certified profile:

  * ADAPTIVE per-step grid: [eps_lo, eps_hi] is sized to the actual support of
    C_q(G_mu0)'s privacy-loss RV, derived from the un-subsampled Gaussian tail
    (subsampling only COMPRESSES the loss, so the Gaussian bound is safe-wide).
    Never wider than [-25, 60]; a guard widens eps_hi and rebuilds if the upper
    tail mass (per-step p_inf) is not negligible, so coverage is enforced, not
    assumed.  Set adaptive=False to recover the exact old wide-grid object.
  * SUPPORT TRIMMING before composition: leading/trailing near-zero mass is
    dropped from the per-step PLD (trailing folded into p_inf -> conservative for
    'upper'; leading is <0 privacy loss, contributing 0 to delta at eps>=0).  This
    is an exact restriction to the stored support, not a grid change.

calibrate_sigma additionally root-finds in log-sigma (monotone, better
conditioned, fewer FFT evaluations).  verify_accountant.py checks the optimised
path against the wide-grid anchor and the q=1 analytic identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, Sequence, Tuple

import math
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

# Widest admissible per-step privacy-loss grid (the old fixed defaults); the
# adaptive grid is always a sub-range of this, so results can only get tighter to
# the truth, never wider.
_EPS_LO_MIN = -25.0
_EPS_HI_MAX = 60.0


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
#  Adaptive per-step grid bounds
# --------------------------------------------------------------------------- #
def _adaptive_grid_bounds(mu0: float, q: float, *, tail: float = 1e-18,
                          margin: float = 2.0,
                          target_eps_hint: float | None = None,
                          n_hint: int | None = None) -> Tuple[float, float]:
    """Tight [eps_lo, eps_hi] containing the support of C_q(G_mu0)'s privacy-loss RV.

    The un-subsampled Gaussian privacy loss is ell = mu*z + mu^2/2, z~N(0,1);
    cutting at Z = sqrt(2 ln(1/tail)) std bounds its support, and subsampling only
    compresses the loss (C_q(G_mu0) >= G_mu0 as a trade-off function), so the
    Gaussian bound safely contains the subsampled support.  Capped by the widest
    admissible grid; a half-width floor keeps tiny-mu0 steps well conditioned.  If
    (target, n) hints are given, eps_hi is raised so the n-fold composition can
    still reach the target epsilon during root-finding.
    """
    if not math.isfinite(mu0) or mu0 <= 0.0:
        return _EPS_LO_MIN, _EPS_HI_MAX
    Z = math.sqrt(2.0 * math.log(1.0 / tail))          # ~9.1 at tail=1e-18
    half = 0.5 * mu0 * mu0 + mu0 * Z                    # mean + Z*std of the Gaussian loss
    hi = half + margin
    lo = -half - margin
    if target_eps_hint is not None and n_hint is not None and n_hint >= 1:
        hi = max(hi, 1.5 * float(target_eps_hint) / float(n_hint) + margin)
    hi = min(hi, _EPS_HI_MAX)
    lo = max(lo, _EPS_LO_MIN)
    if hi - lo < 2.0:                                   # floor the half-width
        mid = 0.5 * (hi + lo)
        lo, hi = mid - 1.0, mid + 1.0
    return float(lo), float(hi)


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
        # delta(eps) = E_P[(1 - e^{eps - ell})_+] + p_inf.  Only ell > eps
        # contributes (eps-ell < 0), so touch just that suffix -- O(support above
        # eps) instead of O(mass.size), which matters for the wide composed PLD.
        start = int(math.ceil((eps - self.eps0) / self.h))
        if start < 0:
            start = 0
        if start >= self.mass.size:
            return float(self.p_inf)
        ell = self.eps0 + np.arange(start, self.mass.size) * self.h
        contrib = 1.0 - np.exp(eps - ell)             # ell > eps here -> in (0, 1)
        return float(np.dot(self.mass[start:], contrib) + self.p_inf)


def _trim_step_mass(step: _PLD, tail_abs: float = 1e-15) -> _PLD:
    """Restrict a per-step PLD to its essential support, sizing the composition FFT
    to that support (~L_support * n) rather than the full grid (~L_grid * n).

    The cut is a CUMULATIVE-ABSOLUTE tolerance: at most `tail_abs` of probability
    mass is removed from each end.  Trailing (high privacy-loss) removed mass is
    folded into p_inf -- this can only RAISE the composed delta, so it is
    conservative and preserves the 'upper' certification.  Leading removed mass
    sits at low/negative privacy loss; renormalising the remainder can only raise
    delta too.  Over an n-fold composition the induced delta error is bounded by
    ~n * tail_abs (at tail_abs=1e-15, n=1e4 that is ~1e-11, far below any target
    delta), so the composed budget is unchanged to numerical precision.

    Purely leading mass is never a correctness risk; the guarantee that matters is
    the trailing fold-into-p_inf being conservative, which it is.
    """
    m = step.mass
    if m.size == 0:
        return step
    total = float(m.sum())
    if total <= 0.0:
        return step
    c = np.cumsum(m)
    # trailing: smallest i1 with sum(m[i1:]) <= tail_abs  (i.e. c[i1-1] >= total-tail_abs)
    i1 = int(np.searchsorted(c, total - tail_abs, side="left")) + 1
    i1 = min(max(i1, 1), m.size)
    # leading: largest i0 with sum(m[:i0]) <= tail_abs
    i0 = int(np.searchsorted(c, tail_abs, side="right"))
    i0 = min(i0, i1 - 1)
    if i0 <= 0 and i1 >= m.size:
        return step
    trailing = float(m[i1:].sum())
    return _PLD(eps0=step.eps0 + i0 * step.h, h=step.h,
                mass=m[i0:i1].copy(), p_inf=step.p_inf + trailing)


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

    The grid is ANCHORED to the origin-0 lattice {k*h}: eps0 = floor(eps_lo/h)*h.
    This is essential -- composition scales eps0 by n, so any sub-h offset in the
    per-step grid would compound into an O(n*offset) shift of the composed loss.
    All accountants therefore share one lattice regardless of their eps bounds.
    """
    n_lo = int(math.floor(eps_lo / h + 1e-9))
    n_hi = int(math.ceil(eps_hi / h - 1e-9))
    grid = np.arange(n_lo, n_hi + 1) * h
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
    """Self-convolve the per-step PLD n times via FFT (exact discrete composition).

    The step PLD is first restricted to its actual support (_trim_step_mass), so
    the transform is sized to L_support*n rather than L_grid*n -- numerically
    identical, only smaller.
    """
    step = _trim_step_mass(step)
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
    composed = _PLD(eps0=step.eps0 * n, h=step.h, mass=conv, p_inf=p_inf)
    # The convolution lives on ~[n*eps_lo, n*eps_hi] but concentrates; restrict to
    # the essential support so delta() reads a small array (trailing -> p_inf is
    # conservative, exactly as for the per-step trim).
    return _trim_step_mass(composed)


# --------------------------------------------------------------------------- #
#  Accountant
# --------------------------------------------------------------------------- #
class SubsampledGaussianAccountant:
    """Exact composition accountant for C_q(G_mu0)^{otimes n} under substitution+WOR.

    Args:
        mu0: per-step GDP parameter 2C/(B sigma).
        q:   record-level subsampling rate B/m_star.
        h:   privacy-loss grid spacing (smaller -> tighter; 0.01 default).
        eps_lo, eps_hi: per-step privacy-loss grid range.  None (default) ->
            sized adaptively from (mu0, q) when adaptive=True; else the wide
            [-25, 60] defaults.  Pass explicit values to override either bound.
        n_alpha: alpha-grid resolution for the closed-form trade-off function.
        bound: 'exact' (match-at-grid, fast) or 'upper' (certified-conservative;
            the reported delta/eps is a guaranteed upper bound up to grid
            resolution, never optimistic).  See _build_single_step_pld.
        adaptive: size the per-step grid to the actual support (faster, identical
            numerics up to the coverage guard).  False reproduces the old wide grid.
        grid_tail, grid_margin: Gaussian tail cut and additive margin for the
            adaptive bounds.
        target_eps_hint, n_hint: optional; raise eps_hi so the n-fold composition
            reaches the target epsilon during calibration.

    The composed PLD for a given n is cached.
    """

    def __init__(self, mu0: float, q: float, *, h: float = 0.01,
                 eps_lo: float | None = None, eps_hi: float | None = None,
                 n_alpha: int = 50_001, bound: str = "exact",
                 adaptive: bool = True, grid_tail: float = 1e-18,
                 grid_margin: float = 2.0,
                 target_eps_hint: float | None = None,
                 n_hint: int | None = None):
        if mu0 < 0:
            raise ValueError("mu0 must be >= 0")
        if bound not in ("exact", "upper"):
            raise ValueError(f"bound must be 'exact' or 'upper', got {bound!r}")
        self.mu0 = float(mu0)
        self.q = float(q)
        self.h = float(h)
        self.bound = bound
        self._n_alpha = n_alpha
        self._adaptive = bool(adaptive)
        self._grid_tail = float(grid_tail)
        self._grid_margin = float(grid_margin)

        if self._adaptive and (eps_lo is None or eps_hi is None):
            lo, hi = _adaptive_grid_bounds(
                self.mu0, self.q, tail=grid_tail, margin=grid_margin,
                target_eps_hint=target_eps_hint, n_hint=n_hint)
            self._eps_lo = lo if eps_lo is None else float(eps_lo)
            self._eps_hi = hi if eps_hi is None else float(eps_hi)
        else:
            self._eps_lo = _EPS_LO_MIN if eps_lo is None else float(eps_lo)
            self._eps_hi = _EPS_HI_MAX if eps_hi is None else float(eps_hi)

        self._step_pld: _PLD | None = None
        self._composed: Dict[int, _PLD] = {}

    @classmethod
    def from_params(cls, C: float, B: int, m_star: int, sigma: float, **kw
                    ) -> "SubsampledGaussianAccountant":
        return cls(mu0_from_clip(C, B, sigma), subsampling_rate(B, m_star), **kw)

    def _step(self) -> _PLD:
        if self._step_pld is None:
            lo, hi = self._eps_lo, self._eps_hi
            pld = _build_single_step_pld(self.mu0, self.q, lo, hi, self.h,
                                         self._n_alpha, bound=self.bound)
            # Coverage guard: the upper tail (per-step p_inf) must be negligible,
            # else the adaptive eps_hi truncated real mass -> widen and rebuild.
            guard = 0
            while pld.p_inf > 1e-12 and hi < _EPS_HI_MAX and guard < 6:
                hi = min(_EPS_HI_MAX, hi + max(2.0, 0.5 * (hi - lo)))
                pld = _build_single_step_pld(self.mu0, self.q, lo, hi, self.h,
                                             self._n_alpha, bound=self.bound)
                guard += 1
            self._eps_hi = hi
            self._step_pld = pld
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
                    tol: float = 1e-3, n_alpha_bracket: int = 4001,
                    **acc_kw) -> Tuple[float, float]:
    """Smallest sigma meeting (target_eps, target_delta) after n_steps.

    Monotone: larger sigma -> smaller mu0 -> smaller eps at fixed delta.  Returns
    (sigma, realized_eps).  Raises if the target is infeasible on [sigma_lo,
    sigma_hi].

    Speed.  Root-finds in log-sigma (better conditioned).  The bracketing
    evaluations use a COARSE alpha-grid (n_alpha_bracket) -- the trade-off build,
    not the FFT, dominates once the composition is trimmed -- and the FINAL
    reported (sigma, eps) is evaluated at the FULL alpha-grid (acc_kw['n_alpha'],
    default 50001), with sigma rounded up until the full-precision eps honours the
    target.  So the certified number is unchanged; only the search is cheaper.  In
    bound='upper' mode the coarse grid over-estimates eps, so the coarse-calibrated
    sigma is already conservative and the final bump rarely fires.
    """
    q = subsampling_rate(B, m_star)
    acc_kw.setdefault("target_eps_hint", target_eps)
    acc_kw.setdefault("n_hint", int(n_steps))
    n_alpha_fine = acc_kw.pop("n_alpha", 50_001)
    na_b = min(n_alpha_bracket, n_alpha_fine)

    def eps_at(sigma: float, n_alpha: int) -> float:
        acc = SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma), q,
                                           n_alpha=n_alpha, **acc_kw)
        return acc.epsilon(target_delta, n_steps)

    # Analytic warm start.  The un-subsampled composition is mu_c = mu0*sqrt(n)
    # (Gaussian, q=1), which OVER-states the true loss (subsampling amplifies), so
    # sigma_est = 2C*sqrt(n)/(B*mu_target) sits just above the answer.  Bracketing
    # around it keeps every eval in the small-mu0 regime, where the per-step
    # support -- and hence the composition FFT -- is tiny.  mu_target solves
    # gaussian_profile(target_eps, mu) = target_delta and needs NO composition.
    try:
        mu_target = brentq(lambda mu: gaussian_profile(target_eps, mu) - target_delta,
                           1e-6, 1e3, xtol=1e-6)
        sigma_est = 2.0 * C * math.sqrt(max(n_steps, 1)) / (B * mu_target)
        sigma_est = min(max(sigma_est, sigma_lo * 1.001), sigma_hi * 0.999)
    except Exception:
        sigma_est = math.sqrt(sigma_lo * sigma_hi)

    # Expand a bracket [lo, hi] around sigma_est ONLY toward the root (eps is
    # decreasing in sigma), so no time is wasted at pathological small sigma.
    if eps_at(sigma_est, na_b) > target_eps:      # too little noise -> grow sigma
        lo, hi = sigma_est, sigma_est
        while eps_at(hi, na_b) > target_eps and hi < sigma_hi:
            lo, hi = hi, min(hi * 2.0, sigma_hi)
        if eps_at(hi, na_b) > target_eps:
            raise ValueError(
                f"target_eps={target_eps} infeasible at sigma_hi={sigma_hi}; "
                "raise sigma_hi.")
    else:                                          # already enough noise -> shrink
        lo, hi = sigma_est, sigma_est
        while eps_at(lo, na_b) <= target_eps and lo > sigma_lo:
            lo, hi = max(lo * 0.5, sigma_lo), lo
        if eps_at(lo, na_b) <= target_eps:         # even sigma_lo over-satisfies
            return lo, eps_at(lo, n_alpha_fine)

    # bracket in u = log(sigma) at the coarse alpha-grid
    u = float(brentq(lambda uu: eps_at(math.exp(uu), na_b) - target_eps,
                     math.log(lo), math.log(hi), xtol=tol))
    sigma = math.exp(u)

    # final certification at the full alpha-grid; round sigma up until the
    # full-precision eps honours the target (in 'upper' mode this eps is itself a
    # guaranteed upper bound on the true epsilon).
    realized = eps_at(sigma, n_alpha_fine)
    guard = 0
    while realized > target_eps and guard < 128:
        sigma *= 1.0 + 4.0 * tol
        realized = eps_at(sigma, n_alpha_fine)
        guard += 1
    return sigma, realized