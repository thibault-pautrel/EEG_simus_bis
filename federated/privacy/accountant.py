# file: federated/privacy/accountant.py
"""
Certified f-DP / GDP accountant for DP-RFedProj (record-level, SUBSTITUTION
adjacency, minibatch sampling WITHOUT replacement).

Computes the budget of Theorem (gdp-subsampled):

    transcript V_T is  C_q(G_{mu0})^{otimes (T*tau)} - DP,

    mu0 = 2C / (B * sigma)          per-step GDP (noise on the AVERAGED grad)
    q   = B / m_star                record-level subsampling rate, WOR
    C_q(f) = min{ f_q, f_q^{-1} }**,  f_q = q*f + (1-q)*G_0   (Dong et al. 2022)

and converts to (eps, delta) by the f-DP duality delta(eps) = 1 + f*(-e^eps).

=============================================================================
WHAT CHANGED (and why the bound is now genuinely certified)
=============================================================================
The previous implementation evaluated the per-step profile by (i) sampling
C_q(G_mu0) on a finite alpha-grid, (ii) taking a lower convex hull, and (iii)
Richardson-extrapolating two grid resolutions to "make it an upper bound".  Steps
(i)-(ii) are OPTIMISTIC (the lower convex hull of sampled points lies ABOVE the
true greatest convex minorant, since it satisfies fewer constraints), and (iii)
is an extrapolation, not a bound.  All three are now GONE.

Two observations remove them entirely.

(1) THE CONVEX MINORANT IS IRRELEVANT.  delta is obtained from the convex
    conjugate, and h** has the SAME conjugate as h.  So with
    h := min{f_q, f_q^{-1}} we may skip ** altogether:

        delta(eps) = 1 - inf_{alpha in [0,1]} ( x*alpha + h(alpha) ),   x = e^eps.

(2) BOTH CONJUGATE BRANCHES ARE CLOSED FORM.  Define

        m(c) := inf_{alpha in [0,1]} ( c*alpha + f_q(alpha) ).

    Substituting beta = f_q^{-1}(alpha) in the second branch gives
    inf_alpha (x*alpha + f_q^{-1}(alpha)) = x * m(1/x), hence

        delta(eps) = 1 - min{ m(x),  x * m(1/x) },       x = e^eps.        (*)

    And m(c) itself is closed form.  With G_mu(alpha) = Phi(Phi^{-1}(1-alpha)-mu),

        G_mu'(alpha) = -exp( mu * Phi^{-1}(1-alpha) - mu^2/2 ),
        f_q'(alpha)  = -q*exp( mu0*Phi^{-1}(1-alpha) - mu0^2/2 ) - (1-q),

    which is strictly increasing on (0,1) with range (-inf, -(1-q)).  Therefore
      * c <= 1-q : c + f_q' < 0 everywhere -> minimum at alpha = 1, m(c) = c
                   (f_q(1) = 0);
      * c >  1-q : unique stationary point, f_q'(alpha*) = -c, i.e.
                   u* = ( log((c-1+q)/q) + mu0^2/2 ) / mu0,  alpha* = Phi(-u*),
                   m(c) = c*alpha* + f_q(alpha*).

    (*) is exact to machine precision: only Phi, Phi^{-1}, log, exp.  No
    alpha-grid, no hull, no extrapolation.  `n_alpha` is accepted for backward
    compatibility and IGNORED.

=============================================================================
CERTIFICATION OF THE COMPOSED BUDGET
=============================================================================
Composition still needs a discrete privacy-loss distribution (PLD).  The one
built here PROVABLY DOMINATES the true per-step mechanism, so by the
dominating-pair composition theorem its n-fold self-convolution dominates the
n-fold composition, and the reported delta is a true upper bound.  Three facts:

  (a) delta is CONVEX in x = e^eps.  Indeed m is concave in c (an infimum of
      affine functions of c) and x*m(1/x) is its perspective, hence concave; a
      min of concave functions is concave, so delta = 1 - concave is convex in x.

  (b) MASSES ARE MATCHED AT GRID POINTS by exact back-substitution, so the
      PLD's profile equals the true profile on the lattice.  Between lattice
      points the PLD's profile is AFFINE in x (the active index set is constant
      there), and an affine interpolant of a convex function is >= it.  So
      delta_PLD >= delta_true for every eps in [eps_lo, eps_hi].

  (c) THE TWO TAILS ARE ROUNDED THE CONSERVATIVE WAY.  Mass above eps_hi goes to
      p_inf (infinite privacy loss).  Mass below eps_lo is placed AT eps_lo by
      the residual m_0 = 1 - p_inf - sum_{j>=1} m_j, i.e. every loss below the
      grid is rounded UP.  Both moves can only increase the loss, hence delta.

`certify()` re-derives the profile from the constructed PLD and checks (b)
numerically; `verify()` cross-checks the q = 1 case against the analytic
identity G_mu0^{otimes n} = G_{mu0*sqrt(n)}.

Torch-free (numpy/scipy only).  The budget depends solely on
(C, B, m_star, sigma, T, tau) -- never on geometry, aggregator, or optimiser.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import math
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

__all__ = [
    "mu0_from_clip",
    "subsampling_rate",
    "n_steps_conservative",
    "gaussian_profile",
    "step_profile",
    "SubsampledGaussianAccountant",
    "calibrate_sigma",
]

_PHI = norm.cdf
_PHI_INV = norm.ppf
_ISF = norm.isf      # Phi^{-1}(1 - alpha), accurate for tiny alpha

# Widest admissible per-step privacy-loss grid.  The adaptive grid is always a
# sub-range of this; both tails are rounded conservatively (see module docstring),
# so a narrower grid is safe, merely looser.
_EPS_LO_MIN = -30.0
_EPS_HI_MAX = 60.0


# --------------------------------------------------------------------------- #
#  Parameter helpers (the only places C, B, m_star, sigma, T, tau enter)
# --------------------------------------------------------------------------- #
def mu0_from_clip(C: float, B: int, sigma: float) -> float:
    """Per-step GDP parameter mu0 = Delta/sigma = 2C/(B*sigma).

    Sensitivity Delta = 2C/B is the SUBSTITUTION worst case; sigma is the std of
    the ambient Gaussian added to the *averaged* clipped minibatch gradient.

    Under per-block clipping (config.dp_per_block_clip) the caller passes the
    whitened pair (C_eff = sqrt(G), s); see privacy/orchestration.py.
    """
    if sigma <= 0:
        return float("inf")
    return 2.0 * C / (B * sigma)


def subsampling_rate(B: int, m_star: int) -> float:
    """Record-level WOR subsampling rate q = B / m_star (SMALLEST client)."""
    q = B / float(m_star)
    if not 0.0 < q <= 1.0:
        raise ValueError(f"q = B/m_star = {q} must be in (0, 1]; need B <= m_star.")
    return q


def n_steps_conservative(T: int, local_epochs: int, m_max: int, B: int) -> int:
    """Composition count T*tau under the epoch workflow (conservative).

    tau = local_epochs * ceil(m_max / B) uses the LARGEST client (most local
    steps -> worst composition); q = B/m_star separately uses the SMALLEST client
    (largest subsampling rate).  Since C_q is non-increasing in q and composition
    is monotone, the pair (max q, max n) is a sound single uniform upper bound
    over the heterogeneous cohort.
    """
    steps_per_epoch = int(math.ceil(m_max / float(B)))
    return int(T * local_epochs * steps_per_epoch)


# --------------------------------------------------------------------------- #
#  Reference: analytic Gaussian profile (Dong et al. 2022, Cor. 1)
# --------------------------------------------------------------------------- #
def gaussian_profile(eps: float, mu: float) -> float:
    """delta(eps) of a mu-GDP mechanism: Phi(mu/2 - eps/mu) - e^eps Phi(-mu/2 - eps/mu)."""
    if mu <= 0:
        return 0.0
    return float(_PHI(mu / 2 - eps / mu) - np.exp(eps) * _PHI(-mu / 2 - eps / mu))


# --------------------------------------------------------------------------- #
#  CLOSED-FORM per-step privacy profile of C_q(G_mu0)      [replaces the grid]
# --------------------------------------------------------------------------- #
def _f_q(alpha: np.ndarray, mu0: float, q: float) -> np.ndarray:
    """f_q(alpha) = q*G_mu0(alpha) + (1-q)*(1-alpha).  Reference form (tests only).

    NOTE: uses norm.isf(alpha) = Phi^{-1}(1-alpha), NOT Phi^{-1}(1.0 - alpha):
    for alpha < 1e-16 the latter rounds its argument to exactly 1.0 and returns
    +inf.  The profile below avoids alpha entirely for the same reason.
    """
    return q * _PHI(_ISF(alpha) - mu0) + (1.0 - q) * (1.0 - alpha)


def _u_star(c: np.ndarray, mu0: float, q: float) -> np.ndarray:
    """Stationary point of  c*alpha + f_q(alpha)  in the u = Phi^{-1}(1-alpha) chart.

    f_q'(alpha) = -q*exp(mu0*u - mu0^2/2) - (1-q) is strictly increasing on (0,1)
    with range (-inf, -(1-q)).  Setting f_q'(alpha*) = -c gives, for c > 1-q,

        u* = ( log( (c - 1 + q) / q ) + mu0^2 / 2 ) / mu0 .

    Only called where c > 1-q (the caller masks).
    """
    return (np.log((c - 1.0 + q) / q) + 0.5 * mu0 * mu0) / mu0


def step_profile(eps: "np.ndarray | float", mu0: float, q: float) -> np.ndarray:
    """EXACT delta(eps) of ONE subsampled-Gaussian step, C_q(G_mu0)-DP.

        delta(eps) = 1 - min{ m(x), x*m(1/x) } = max{ delta_a(x), delta_b(x) },
        x = e^eps,   m(c) = inf_{alpha in [0,1]} ( c*alpha + f_q(alpha) ).

    Both branches are written CANCELLATION-FREE, in terms of the stationary point
    u* = Phi^{-1}(1-alpha*) rather than alpha* itself.  Substituting
    alpha* = Phi(-u*), 1 - alpha* = Phi(u*) and G_mu0(alpha*) = Phi(u* - mu0) into
    m and cancelling the leading 1 analytically gives

        delta_a(x) = q*Phi(mu0 - u)  -  (x - 1 + q)*Phi(-u),     u = u*(x),
        delta_b(x) = (1 - x(1-q))*Phi(v)  -  x*q*Phi(v - mu0),   v = u*(1/x),

    with delta_a(x) = 1 - x for x <= 1-q, and delta_b(x) = 0 for x >= 1/(1-q).
    Forming 1 - m(x) numerically instead would subtract two nearly-equal O(1)
    quantities and destroy every digit of delta once delta drops below ~1e-12 --
    which is exactly the regime the composition tail lives in.

    Consistency check (q = 1): u = eps/mu0 + mu0/2 and delta_a reduces to
    Phi(mu0/2 - eps/mu0) - e^eps * Phi(-mu0/2 - eps/mu0), i.e. Dong et al.'s
    Gaussian profile, to machine precision.

    Machine-precision closed form: no alpha-grid, no convex hull, no extrapolation.
    Vectorised over eps.
    """
    eps = np.atleast_1d(np.asarray(eps, dtype=float))
    if mu0 <= 0.0:
        return np.zeros_like(eps)
    if not math.isfinite(mu0):
        return np.ones_like(eps)
    x = np.exp(eps)

    # ---- branch a:  1 - m(x) ------------------------------------------------
    d_a = np.where(x <= 1.0 - q, 1.0 - x, 0.0)
    hi = x > 1.0 - q
    if np.any(hi):
        xh = x[hi]
        u = _u_star(xh, mu0, q)
        d_a[hi] = q * _PHI(mu0 - u) - (xh - 1.0 + q) * _PHI(-u)

    # ---- branch b:  1 - x*m(1/x) -------------------------------------------
    d_b = np.zeros_like(x)
    inv = 1.0 / x
    lo = inv > 1.0 - q                      # else x*m(1/x) = 1 exactly -> d_b = 0
    if np.any(lo):
        xl = x[lo]
        v = _u_star(inv[lo], mu0, q)
        d_b[lo] = (1.0 - xl * (1.0 - q)) * _PHI(v) - xl * q * _PHI(v - mu0)

    return np.clip(np.maximum(d_a, d_b), 0.0, 1.0)


# --------------------------------------------------------------------------- #
#  Adaptive per-step grid bounds
# --------------------------------------------------------------------------- #
def _adaptive_grid_bounds(mu0: float, q: float, h: float, *, tail: float = 1e-16,
                          rel_margin: float = 1.25, pad_steps: int = 20
                          ) -> Tuple[float, float]:
    """[eps_lo, eps_hi] containing the essential support of C_q(G_mu0)'s loss.

    The un-subsampled Gaussian privacy loss is ell = mu0*z + mu0^2/2, z ~ N(0,1);
    cutting at Z = sqrt(2 ln(1/tail)) standard deviations bounds its support, and
    subsampling only COMPRESSES the loss toward 0, so the Gaussian half-width
    safely contains the subsampled support.

    The margin is RELATIVE (a fraction of the half-width) plus a few lattice steps,
    never a fixed additive pad: at mu0 = 0.01 the support is +/-0.09, and a fixed
    +/-2 pad would inflate the lattice to ~16k points -- pushing the composed FFT
    to 37M points, where mass drift reaches 1e-6 and the bound stops being
    trustworthy.  With a relative margin the lattice length is ~O(1) in mu0.

    Both tails are rounded conservatively anyway (mass below eps_lo is placed AT
    eps_lo; mass above eps_hi goes to p_inf), so a too-narrow grid costs tightness,
    never soundness.
    """
    if not math.isfinite(mu0) or mu0 <= 0.0:
        return _EPS_LO_MIN, _EPS_HI_MAX
    Z = math.sqrt(2.0 * math.log(1.0 / tail))
    half = (0.5 * mu0 * mu0 + mu0 * Z) * rel_margin + pad_steps * h
    lo = max(-half, _EPS_LO_MIN)
    hi = min(half, _EPS_HI_MAX)
    return float(lo), float(hi)


def _effective_h(mu0: float, h: float) -> float:
    """Lattice spacing actually used: min(h, mu0/40), floored at 1e-4.

    The bound is valid for ANY h -- coarsening never breaks domination, it only
    loosens.  But the chord-in-x slack is O(h) PER STEP and accumulates over the
    composition, so h must be small RELATIVE TO THE NATURAL SCALE OF THE LOSS,
    which is mu0.  A fixed h = 0.01 is fine at mu0 ~ 1 but reports eps = 1.97
    where the truth is 1.38 at mu0 = 0.15 -- a 40 % over-estimate that would be
    paid for with 40 % more noise.  Tying h to mu0 removes that failure mode.
    """
    if not math.isfinite(mu0) or mu0 <= 0.0:
        return h
    return float(min(h, max(mu0 / 40.0, 1e-4)))


# --------------------------------------------------------------------------- #
#  Discrete privacy-loss distribution + exact FFT composition
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _PLD:
    """Discrete privacy-loss distribution (P-side) on a uniform eps-lattice."""
    eps0: float          # smallest privacy-loss grid value (a multiple of h)
    h: float             # grid spacing
    mass: np.ndarray     # finite-part masses at eps0, eps0+h, ...
    p_inf: float         # mass at +infinity (P-support where Q has none)
    noise: float = 0.0   # est. spurious mass from FFT round-off (0 for the step PLD)

    def delta(self, eps: float) -> float:
        """delta(eps) = E_P[(1 - e^{eps - ell})_+] + p_inf."""
        start = int(math.ceil((eps - self.eps0) / self.h))
        start = max(start, 0)
        if start >= self.mass.size:
            return float(self.p_inf)
        ell = self.eps0 + np.arange(start, self.mass.size) * self.h
        return float(np.dot(self.mass[start:], 1.0 - np.exp(eps - ell)) + self.p_inf)

    @property
    def total(self) -> float:
        return float(self.mass.sum() + self.p_inf)


def _build_step_pld(mu0: float, q: float, eps_lo: float, eps_hi: float,
                    h: float) -> _PLD:
    """PLD whose hockey-stick DOMINATES C_q(G_mu0) everywhere.

    The lattice is anchored to the origin, grid = {k*h}: composition scales eps0
    by n, so any sub-h offset would compound into an O(n*offset) shift.

    CONSTRUCTION (local, exact, non-accumulating).  Write x = e^eps.  A discrete
    PLD's profile, delta(x) = sum_{j: x_j > x} m_j (1 - x/x_j) + p_inf, is
    piecewise linear in x with knots x_j, and on (x_i, x_{i+1}) its slope is
    s_i = -sum_{j>i} m_j / x_j.  Hence m_i = x_i * (s_i - s_{i-1}) -- a second
    difference.  Matching the EXACT profile delta_i at the knots and substituting
    x_i = e^{eps_i} with eps_i - eps_{i-1} = h, every exponential cancels:

        m_i = [ (delta_{i+1} - delta_i) - e^h * (delta_i - delta_{i-1}) ] / (e^h - 1)

    for i = 1..K-1, with the convention delta_K := delta_{K-1} (the profile is flat
    at p_inf above the grid).  This is LOCAL: unlike back-substitution from the top
    -- whose error feeds forward with gain ~2 per step and blows up over a long
    lattice -- its round-off is ~eps_machine/h at every entry, with no accumulation.
    Non-negativity of m is exactly convexity of delta in x, which is a theorem
    (module docstring, (a)), so a negative entry means a numerical fault, not a
    modelling one.

    Reproduction at the knots is exact: the constructed profile has slope s_i on
    every cell and matches delta_{K-1} at the top, so integrating down recovers
    every delta_i.  Between knots it is affine in x while delta is convex in x, so
    it lies ABOVE.  Both tails are rounded conservatively:

      p_inf = delta(eps_hi)          -- all loss above the grid sent to +infinity
      m_0   = 1 - p_inf - sum_{j>=1} m_j
                                     -- all loss below the grid rounded UP to eps_lo

    m_0 contributes nothing to delta(eps) for eps >= eps_lo, so it does not inflate
    the per-step number; it matters only under composition, where it shifts sub-grid
    losses upward -- the safe direction.

    Finally, a floating-point domination guard: the reconstructed profile is
    compared with the exact one at every knot and p_inf is raised by any shortfall
    (which is ~1e-13), so the returned PLD dominates in exact arithmetic AND in
    floating point.
    """
    n_lo = int(math.floor(eps_lo / h + 1e-9))
    n_hi = int(math.ceil(eps_hi / h - 1e-9))
    grid = np.arange(n_lo, n_hi + 1) * h
    K = grid.size
    if K < 3:
        raise ValueError("privacy-loss lattice needs at least 3 points; lower h.")
    d = step_profile(grid, mu0, q)                       # EXACT, closed form
    d = np.minimum.accumulate(d)                         # delta is non-increasing
    p_inf = float(max(d[-1], 0.0))

    eh = math.exp(h)
    dd = np.diff(np.concatenate([d, d[-1:]]))            # dd[i] = d[i+1] - d[i]
    m = np.zeros(K)
    # m[i] = ( dd[i] - e^h * dd[i-1] ) / (e^h - 1),  i = 1..K-1
    m[1:] = (dd[1:K] - eh * dd[0:K - 1]) / (eh - 1.0)

    neg = float(-m[m < 0].sum()) if np.any(m < 0) else 0.0
    if neg > 1e-8:
        raise AssertionError(
            f"negative PLD mass {neg:.3e} (mu0={mu0}, q={q}, h={h}): delta is not "
            "convex in e^eps on this lattice -- refuse to certify.")
    m = np.clip(m, 0.0, None)

    # Residual mass sits at eps_lo (rounds every sub-grid loss UP: conservative).
    m[0] = 0.0
    resid = 1.0 - p_inf - float(m.sum())
    if resid < -1e-8:
        raise AssertionError(
            f"PLD mass overflow ({resid:.3e}); the lattice [{eps_lo}, {eps_hi}] is "
            "too narrow at the top.")
    m[0] = max(resid, 0.0)

    pld = _PLD(eps0=float(grid[0]), h=h, mass=m, p_inf=p_inf)

    # Floating-point domination guard at the knots.
    got = np.array([pld.delta(float(e)) for e in grid])
    shortfall = float(np.max(d - got))
    if shortfall > 0.0:
        if shortfall > 1e-6:
            raise AssertionError(
                f"PLD undershoots the exact profile by {shortfall:.3e} -- refuse to "
                "certify (mu0={mu0}, q={q}, h={h}).")
        pld = _PLD(eps0=pld.eps0, h=h, mass=m, p_inf=p_inf + shortfall)
    return pld


def _truncate(pld: _PLD, tol: float = 1e-18) -> _PLD:
    """Drop the negligible tails, CONSERVATIVELY, to keep the arrays small.

    Upper tail (cumulative mass <= tol) -> folded into p_inf, i.e. treated as an
    INFINITE privacy loss.  Lower tail (cumulative mass <= tol) -> folded into the
    lowest retained lattice point, i.e. every discarded loss is rounded UP.  Both
    moves can only increase the loss, hence delta: truncation never breaks
    domination, it only (very slightly) loosens it.  With tol = 1e-15 and the
    O(log n) truncations of binary exponentiation the total slack (which shows up as
    p_inf, i.e. as noise_floor) stays around 1e-17 -- twelve orders below any delta
    we report.  Gaussian tails mean the retained support grows only like
    sqrt(log(1/tol)), so a very small tol is nearly free.
    """
    m = pld.mass
    cum = np.cumsum(m)
    total = float(cum[-1]) if cum.size else 0.0
    if total <= 0.0:
        return pld
    # cum is non-decreasing -> searchsorted is valid here.
    lo = int(np.searchsorted(cum, tol, side="right"))
    # tail is non-INcreasing, so searchsorted would be silently wrong; scan instead.
    tail = total - cum
    below = np.flatnonzero(tail <= tol)
    hi = int(below[0]) if below.size else m.size - 1             # keep [lo, hi]
    lo = min(lo, m.size - 1)
    hi = max(hi, lo)
    kept = np.array(m[lo:hi + 1], dtype=float, copy=True)
    kept[0] += float(m[:lo].sum())                    # sub-grid losses rounded UP
    dropped_hi = float(m[hi + 1:].sum())              # supra-grid losses -> +inf
    return _PLD(eps0=pld.eps0 + lo * pld.h, h=pld.h, mass=kept,
                p_inf=pld.p_inf + dropped_hi)


def _convolve(a: _PLD, b: _PLD) -> _PLD:
    """Exact linear convolution of two PLDs on a shared lattice (FFT)."""
    n = a.mass.size + b.mass.size - 1
    size = 1 << max(1, (n - 1)).bit_length()
    conv = np.fft.irfft(np.fft.rfft(a.mass, size) * np.fft.rfft(b.mass, size),
                        n=size)[:n]
    conv[conv < 0.0] = 0.0
    want = (1.0 - a.p_inf) * (1.0 - b.p_inf)
    tot = float(conv.sum())
    if tot > 0.0:
        drift = abs(tot - want) / max(want, 1e-300)
        if drift > 1e-9:
            raise AssertionError(
                f"FFT convolution mass drift {drift:.3e} (L={n}); refuse to certify.")
        conv *= want / tot                            # round-off correction only
    return _PLD(eps0=a.eps0 + b.eps0, h=a.h, mass=conv, p_inf=1.0 - want)


def _compose_pld(step: _PLD, n: int, tol: float = 1e-18) -> _PLD:
    """n-fold self-composition by TRUNCATING BINARY EXPONENTIATION.

    The obvious implementation -- zero-pad to L*n and take rfft(M)**n -- is what a
    single-shot FFT power costs, and it fails twice over at realistic n.  At
    n = T*tau = 154*6*15 = 13860 (the fl_local_epochs=6 default) the padded array is
    16.7M points, and raising each Fourier coefficient to the 13860-th power
    amplifies double-precision round-off until the composed mass drifts by ~1e-6 --
    at which point the "certified" bound is certifying round-off.

    Binary exponentiation instead performs O(log n) convolutions, and truncating the
    negligible tails after each one keeps every array at the size of the ACTUAL
    support (the composed loss concentrates at mean +- O(sqrt(n)) sd, not at the
    worst case n * max-loss).  Arrays stay ~10^3-10^4 points instead of 10^7, and
    the round-off never compounds.  Truncation is conservative in both tails
    (see _truncate), so domination -- and hence the certificate -- survives.
    """
    if n < 1:
        raise ValueError("n_steps must be >= 1")
    if n == 1:
        return step
    result: Optional[_PLD] = None
    base = _truncate(step, tol)
    k = int(n)
    while k:
        if k & 1:
            result = base if result is None else _truncate(_convolve(result, base), tol)
        k >>= 1
        if k:
            base = _truncate(_convolve(base, base), tol)
    assert result is not None
    return result


# --------------------------------------------------------------------------- #
#  Accountant
# --------------------------------------------------------------------------- #
class SubsampledGaussianAccountant:
    """Certified composition accountant for C_q(G_mu0)^{otimes n}, substitution + WOR.

    Args:
        mu0: per-step GDP parameter 2C/(B sigma).
        q:   record-level subsampling rate B/m_star.
        h:   privacy-loss lattice spacing (smaller -> tighter; 0.01 default).
        eps_lo, eps_hi: per-step lattice range.  None -> sized adaptively.
        adaptive: size the lattice to the essential support (faster, sound either way).
        grid_tail: Gaussian tail cut used to size the lattice (1e-16).

    Deprecated / accepted-and-ignored (kept so existing callers keep working):
        n_alpha, bound, target_eps_hint, n_hint.  The per-step profile is now
        closed form, so there is no alpha-grid to size and no 'exact' vs 'upper'
        distinction: the reported delta is ALWAYS an upper bound.
    """

    _warned = False        # module-level: warn once, not once per calibration probe

    def __init__(self, mu0: float, q: float, *, h: float = 0.01,
                 eps_lo: Optional[float] = None, eps_hi: Optional[float] = None,
                 adaptive: bool = True, grid_tail: float = 1e-16,
                 # --- deprecated, ignored ---
                 n_alpha: Optional[int] = None, bound: Optional[str] = None,
                 target_eps_hint: Optional[float] = None,
                 n_hint: Optional[int] = None):
        if mu0 < 0:
            raise ValueError("mu0 must be >= 0")
        if bound not in (None, "exact", "upper"):
            raise ValueError(f"bound must be 'exact' or 'upper', got {bound!r}")
        self.mu0 = float(mu0)
        self.q = float(q)
        self.h_requested = float(h)
        self.h = _effective_h(self.mu0, float(h))   # tied to the scale of the loss
        self.bound = "certified"          # the only mode now
        self._adaptive = bool(adaptive)
        self._grid_tail = float(grid_tail)

        if self._adaptive and (eps_lo is None or eps_hi is None):
            lo, hi = _adaptive_grid_bounds(self.mu0, self.q, self.h,
                                           tail=grid_tail)
        else:
            lo, hi = _EPS_LO_MIN, _EPS_HI_MAX
        self._eps_lo = lo if eps_lo is None else float(eps_lo)
        self._eps_hi = hi if eps_hi is None else float(eps_hi)

        self._step_pld: Optional[_PLD] = None
        self._composed: Dict[int, _PLD] = {}

    @classmethod
    def from_params(cls, C: float, B: int, m_star: int, sigma: float, **kw
                    ) -> "SubsampledGaussianAccountant":
        return cls(mu0_from_clip(C, B, sigma), subsampling_rate(B, m_star), **kw)

    # -- construction ------------------------------------------------------- #
    def _step(self) -> _PLD:
        if self._step_pld is None:
            lo, hi = self._eps_lo, self._eps_hi
            pld = _build_step_pld(self.mu0, self.q, lo, hi, self.h)
            # Coverage guard: p_inf is REAL mass sent to +infinity.  It is
            # conservative, but if it is not negligible the bound is loose --
            # widen the top of the lattice and rebuild.
            guard = 0
            while pld.p_inf > 1e-14 and hi < _EPS_HI_MAX and guard < 8:
                hi = min(_EPS_HI_MAX, hi + max(2.0, 0.5 * (hi - lo)))
                pld = _build_step_pld(self.mu0, self.q, lo, hi, self.h)
                guard += 1
            self._eps_hi = hi
            self._step_pld = pld
        return self._step_pld

    def _composed_pld(self, n: int) -> _PLD:
        n = int(n)
        if n not in self._composed:
            self._composed[n] = _compose_pld(self._step(), n)
        return self._composed[n]

    # -- readout ------------------------------------------------------------ #
    def noise_floor(self, n_steps: int) -> float:
        """Smallest delta this accountant can RESOLVE after n_steps compositions.

        `rfft(M)**n` amplifies double-precision round-off by roughly n * eps_machine,
        so the composed PLD carries ~1e-16 * n * (support size) of spurious mass in
        its far tail.  Below that level the reported delta is numerical noise, not a
        privacy quantity (it is still an over-estimate, hence safe -- but useless).
        This is exactly the composed p_inf.  delta(eps) = E[(1 - e^{eps-ell})_+] +
        p_inf >= p_inf for EVERY eps, so no delta below p_inf is representable --
        p_inf is the floor by construction.  And p_inf is precisely where the
        numerical slack lives: it accumulates the conservatively-folded upper tails
        from _truncate (~1e-15 each, O(log n) of them) plus the step lattice's own
        top-tail cut.  It is an honest over-estimate, not round-off, but a target
        delta at or below it is still meaningless.

        (Before the switch to truncating binary exponentiation this had to be
        estimated by reading delta out on the FFT round-off plateau, since the
        one-shot rfft(M)**n left ~1e-11 of spurious mass smeared across a 10^7-point
        array.  Binary exponentiation keeps the arrays at the size of the actual
        support, so that plateau is gone and the floor is simply p_inf.)
        """
        return float(self._composed_pld(n_steps).p_inf)

    def delta(self, eps: float, n_steps: int) -> float:
        """Upper bound on delta(eps) after n_steps compositions."""
        if self.mu0 == 0.0:
            return 0.0
        if not math.isfinite(self.mu0):
            return 1.0
        return self._composed_pld(n_steps).delta(float(eps))

    def epsilon(self, target_delta: float, n_steps: int,
                eps_hi: float = 500.0) -> float:
        """Smallest eps whose (upper-bounded) delta is <= target_delta."""
        if self.mu0 == 0.0:
            return 0.0
        if not math.isfinite(self.mu0):
            return float("inf")
        pld = self._composed_pld(n_steps)
        # Resolve the degenerate cases FIRST.  sigma-calibration brackets by probing
        # extreme sigma, where mu0 is enormous and the mechanism is simply not
        # (eps, delta)-private for any finite eps; that must return +inf, not trip a
        # numerical guard.
        if pld.delta(eps_hi) > target_delta:
            return float("inf")
        if pld.delta(0.0) <= target_delta:
            return 0.0

        # Only now is the answer a finite eps that we are actually going to report.
        # The composed delta carries ~noise_floor of FFT round-off: below ~10x the
        # floor the answer IS the round-off and must not be reported; between 10x and
        # 100x it is real but accurate to only a few percent -- which matters for a
        # calibrated sigma but not for a comparison figure, so warn rather than
        # refuse.  (PriRFed's Thm-7 per-round delta splitting lands in that band.)
        floor = self.noise_floor(n_steps)
        if target_delta < 10.0 * floor:
            raise ValueError(
                f"target_delta={target_delta:.2e} is below 10x this accountant's "
                f"numerical noise floor ({floor:.2e}) at n_steps={n_steps}: the FFT "
                "composition cannot resolve it in double precision, so the returned "
                "eps would be round-off. Raise delta, reduce n_steps, or move to an "
                "arbitrary-precision PLD.")
        if target_delta < 100.0 * floor and not SubsampledGaussianAccountant._warned:
            import warnings
            SubsampledGaussianAccountant._warned = True
            warnings.warn(
                f"target_delta={target_delta:.2e} is within 100x of the accountant's "
                f"numerical noise floor ({floor:.2e}) at n_steps={n_steps}: the "
                "reported eps is a valid upper bound but is accurate to only a few "
                "percent.", RuntimeWarning)
        return float(brentq(lambda e: pld.delta(e) - target_delta,
                            0.0, eps_hi, xtol=1e-6))

    # -- self-checks -------------------------------------------------------- #
    def certify(self, n_probe: int = 4001) -> Dict[str, float]:
        """Check that the per-step PLD DOMINATES the exact profile off-lattice.

        Property (b) of the module docstring is a theorem given convexity of delta
        in x = e^eps; this verifies it numerically on a dense probe grid, which
        also catches lattice-offset or back-substitution bugs.

        Returns diagnostics; raises if domination fails by more than round-off.
        """
        pld = self._step()
        lo = pld.eps0
        hi = pld.eps0 + (pld.mass.size - 1) * pld.h
        probe = np.linspace(lo, hi, n_probe)
        exact = step_profile(probe, self.mu0, self.q)
        got = np.array([pld.delta(float(e)) for e in probe])
        gap = got - exact                       # must be >= 0
        worst = float(gap.min())
        if worst < -1e-11:
            raise AssertionError(
                f"per-step PLD does NOT dominate the exact profile "
                f"(min gap {worst:.3e}); the composed bound is not certified.")
        return {
            "min_gap": worst,
            "max_gap": float(gap.max()),
            "mean_gap": float(gap.mean()),
            "p_inf": float(pld.p_inf),
            "mass_at_eps_lo": float(pld.mass[0]),
            "total_mass": float(pld.total),
            "support": int(pld.mass.size),
        }

    def verify(self, n_steps: int, eps_grid=(0.5, 1.0, 2.0, 5.0)) -> Dict[str, float]:
        """Cross-check against the analytic identity valid at q = 1:
        G_mu0^{otimes n} = G_{mu0*sqrt(n)}.  Only meaningful when q == 1.
        """
        if abs(self.q - 1.0) > 1e-12:
            raise ValueError("verify() is the q == 1 analytic check; got q=%r" % self.q)
        mu_c = self.mu0 * math.sqrt(n_steps)
        out = {}
        for e in eps_grid:
            got = self.delta(e, n_steps)
            ref = gaussian_profile(e, mu_c)
            out[f"eps={e}"] = got - ref         # >= 0 (upper bound), small
        return out


# --------------------------------------------------------------------------- #
#  sigma calibration (root-finding on the accountant)
# --------------------------------------------------------------------------- #
def calibrate_sigma(*, C: float, B: int, m_star: int, n_steps: int,
                    target_eps: float, target_delta: float,
                    sigma_lo: float = 1e-3, sigma_hi: float = 1e4,
                    tol: float = 1e-4, **acc_kw) -> Tuple[float, float]:
    """Smallest sigma meeting (target_eps, target_delta) after n_steps.

    Monotone: larger sigma -> smaller mu0 -> smaller eps at fixed delta.  Returns
    (sigma, realized_eps), with realized_eps the CERTIFIED upper bound at that
    sigma (hence <= target_eps).  Root-finds in log-sigma (better conditioned).

    Deprecated kwargs (n_alpha, n_alpha_bracket, bound, target_eps_hint, n_hint)
    are accepted and dropped: the per-step profile is closed form, so there is no
    coarse/fine alpha grid to trade off.
    """
    for dead in ("n_alpha", "n_alpha_bracket", "bound", "target_eps_hint", "n_hint"):
        acc_kw.pop(dead, None)
    q = subsampling_rate(B, m_star)

    def eps_at(sigma: float) -> float:
        acc = SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma), q, **acc_kw)
        return acc.epsilon(target_delta, n_steps)

    # Analytic warm start: the un-subsampled composition mu_c = mu0*sqrt(n)
    # OVER-states the loss (subsampling amplifies), so sigma_est sits just above
    # the answer.  mu_target solves gaussian_profile(target_eps, mu) = target_delta.
    try:
        mu_target = brentq(lambda mu: gaussian_profile(target_eps, mu) - target_delta,
                           1e-6, 1e3, xtol=1e-8)
        sigma_est = 2.0 * C * math.sqrt(max(n_steps, 1)) / (B * mu_target)
        sigma_est = min(max(sigma_est, sigma_lo * 1.001), sigma_hi * 0.999)
    except Exception:
        sigma_est = math.sqrt(sigma_lo * sigma_hi)

    if eps_at(sigma_est) > target_eps:                 # too little noise -> grow
        lo, hi = sigma_est, sigma_est
        while eps_at(hi) > target_eps and hi < sigma_hi:
            lo, hi = hi, min(hi * 2.0, sigma_hi)
        if eps_at(hi) > target_eps:
            raise ValueError(f"target_eps={target_eps} infeasible at sigma_hi="
                             f"{sigma_hi}; raise sigma_hi.")
    else:                                              # enough noise -> shrink
        lo, hi = sigma_est, sigma_est
        while eps_at(lo) <= target_eps and lo > sigma_lo:
            lo, hi = max(lo * 0.5, sigma_lo), lo
        if eps_at(lo) <= target_eps:
            return lo, eps_at(lo)

    u = float(brentq(lambda uu: eps_at(math.exp(uu)) - target_eps,
                     math.log(lo), math.log(hi), xtol=tol))
    sigma = math.exp(u)

    # brentq lands within xtol of the root and may sit a hair on the infeasible
    # side; bump sigma up until the CERTIFIED eps honours the target.
    realized = eps_at(sigma)
    guard = 0
    while realized > target_eps and guard < 128:
        sigma *= 1.0 + 4.0 * tol
        realized = eps_at(sigma)
        guard += 1
    return sigma, realized