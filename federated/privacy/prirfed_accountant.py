# file: federated/privacy/prirfed_accountant.py
"""
PriRFed-native privacy accounting (Huang et al. 2026, Theorem 7) as a COMPARISON
baseline for DP-RFedProj, at full client participation (rho = s/N = 1).

This module is additive: it never touches the DP-RFedProj accountant
(`accountant.py`).  It reuses that accountant's exact per-step / per-round
primitives where -- and only where -- the units genuinely match, and adds the one
piece that is structurally PriRFed's: the Theorem-7 outer wrapper over rounds.

WHAT IS BEING COMPARED (and what is held identical)
---------------------------------------------------
The two frameworks black-box DIFFERENT objects that, under a matched mechanism,
carry the SAME trade-off function:

  * DP-RFedProj  releases the gradient stream and composes ALL T*tau local steps as
    one exact tensor power   C_q(G_mu0)^{otimes (T*tau)} ,  converted to (eps,delta)
    ONCE at the very end.

  * PriRFed (Thm 7) black-boxes each client's WHOLE local run as a single
    (eps, delta) output, then composes T such outputs across rounds.  Under the
    matched mechanism the per-round per-client object is exactly our own
    C_q(G_mu0)^{otimes tau}  (its iterate is a deterministic post-processing of that
    round's privatised gradients, so the geometry-free reduction transfers the
    budget).  Theorem 7's *machinery*, however, cannot consume a trade-off
    function: it needs a scalar (eps_r, delta_r) point per round, advanced-composed
    over T rounds (Dong/Dwork advanced composition).

So the inner mechanism, units and per-round budget are IDENTICAL by construction;
the ONLY residual difference is the outer wrapper -- scalarise-per-round-then-
advanced-compose (PriRFed) vs one exact T*tau-fold tensor (ours).  That residual is
the "accounting tax" this module measures.

STEELMANNED, NOT LITERAL
------------------------
Literal as-published PriRFed would obtain the inner (eps_r, delta_r) from the
Han et al. closed-form Gaussian + its own composition, which is LOOSER than
C_q(G_mu0)^{otimes tau}.  We instead feed PriRFed our exact per-round accountant
(best case for PriRFed), so the measured gap is attributable to the ONE structural
choice that distinguishes the two analyses, not to inner-accountant slack.  Report
this as "PriRFed accounting (Thm 7), best-cased with our per-round accountant",
NOT as "PriRFed's published budget".

FULL PARTICIPATION (rho = 1)
----------------------------
At rho = s/N = 1 the client-subsampling amplification vanishes:
  eps_tilde = log(1 + rho(e^{eps_r} - 1)) = eps_r ,   delta_tilde = rho*delta_r = delta_r.
Theorem 7's T-round bound then reads, for any split delta' = dhat + T*delta_r <= target,
  eps' = min( T*eps_r ,  sqrt(2T log(1/dhat))*eps_r + T*eps_r(e^{eps_r}-1) ).
We minimise eps' over the (dhat, delta_r) split, i.e. give PriRFed its tightest
admissible epsilon.

CO-INCIDENCE CHECK (built-in correctness test)
----------------------------------------------
At T = 1 there is no outer composition, so the basic branch with dhat -> 0 gives
eps' = epsilon(target_delta, tau), which is EXACTLY DP-RFedProj's budget at
n_steps = tau.  Hence sigma_A == sigma_B at T = 1, and sigma_A >= sigma_B grows
monotonically with T.  (`test_prirfed_accountant.py` pins this down.)

Torch-free (numpy/scipy only), like `accountant.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from federated.privacy.accountant import (
    SubsampledGaussianAccountant, mu0_from_clip, subsampling_rate,
)

__all__ = [
    "prirfed_theorem7_epsilon",
    "calibrate_sigma_prirfed",
    "compare_accountants",
    "PriRFedBudget",
]


# --------------------------------------------------------------------------- #
#  Theorem-7 outer wrapper at rho = 1
# --------------------------------------------------------------------------- #
def _amplify(eps_r: float, rho: float) -> float:
    """Client-subsampling amplification (Thm 7 / Subsampling Lemma 1):
    eps_tilde = log(1 + rho*(e^{eps_r} - 1)).  rho=1 -> eps_tilde = eps_r.

    NOTE (threat model): this amplification is only SOUND when the participation
    pattern is hidden from the adversary.  Under an honest-but-curious server with
    observable participation (our setting, and arguably PriRFed's own eavesdropping
    adversary), rho MUST be 1.  rho < 1 is provided ONLY to report PriRFed under its
    paper-native accounting as an a-fortiori comparison.
    """
    if rho >= 1.0:
        return eps_r
    if not math.isfinite(eps_r):
        return math.inf
    return math.log1p(rho * math.expm1(eps_r))


def prirfed_theorem7_epsilon(
    acc: SubsampledGaussianAccountant,
    tau: int,
    T: int,
    target_delta: float,
    *,
    rho: float = 1.0,
    n_dhat: int = 96,
) -> Tuple[float, Dict[str, float]]:
    """PriRFed Theorem-7 epsilon for a given mechanism, at client sampling rate rho.

    The per-round per-client inner budget is the EXACT C_q(G_mu0)^{otimes tau} read
    off `acc` (the same accountant DP-RFedProj uses, with n_steps = tau), giving a
    per-round (eps_r, delta_r).  Theorem 7 then:
      1. amplifies by client subsampling:  eps_tilde = log(1 + rho(e^{eps_r}-1)),
         delta_tilde = rho*delta_r ;
      2. composes T rounds, delta' = dhat + T*delta_tilde <= target_delta,
         eps' = min( T*eps_tilde ,
                     sqrt(2T log(1/dhat))*eps_tilde + T*eps_tilde(e^{eps_tilde}-1) ).
    minimised over the dhat split.  rho = 1 recovers the full-participation bound
    exactly (eps_tilde = eps_r, delta_tilde = delta_r).

    Args:
        acc:   a SubsampledGaussianAccountant carrying the mechanism (mu0, q).
        tau:   local steps per round (inner composition count).
        T:     communication rounds (outer composition count).
        target_delta: global delta' budget.
        rho:   client sampling rate s/N in (0, 1].  1.0 = full participation
               (sound under observable participation); < 1 = paper-native
               amplified accounting (see _amplify docstring / threat-model note).
        n_dhat: grid resolution for the dhat split search.

    Returns:
        (eps_prime, info) with the tight branch, the split, and the per-round
        (eps_r, eps_tilde, delta_r, delta_tilde) for transparency.
    """
    if T < 1 or tau < 1:
        raise ValueError("T and tau must be >= 1")
    if not (0.0 < target_delta < 1.0):
        raise ValueError("target_delta must be in (0, 1)")
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"rho = s/N must be in (0, 1]; got {rho}")

    # Total delta' = dhat + T*delta_tilde = dhat + T*rho*delta_r.  So the per-round
    # delta_r available from a given (dhat, budget) split is (target-dhat)/(T*rho).

    # --- basic (linear) branch: dhat = 0 -> T*rho*delta_r = target_delta
    dr_basic = target_delta / (T * rho)
    er_basic = et_basic = eps_basic = math.inf
    if 0.0 < dr_basic < 1.0:
        try:
            er_basic = acc.epsilon(dr_basic, tau)
            et_basic = _amplify(er_basic, rho)
            eps_basic = T * et_basic if math.isfinite(et_basic) else math.inf
        except ValueError:
            # delta_r below the accountant's numerical noise floor -> unusable split.
            pass

    best_eps = eps_basic
    best = {"branch": "basic", "dhat": 0.0, "rho": float(rho),
            "delta_r": float(dr_basic), "delta_tilde": float(rho * dr_basic),
            "eps_r": float(er_basic), "eps_tilde": float(et_basic)}

    # --- advanced (Thm 3) branch: optimise dhat in (0, target_delta)
    for dhat in np.logspace(np.log10(target_delta) - 6.0,
                            np.log10(target_delta) - 1e-6, n_dhat):
        delta_r = (target_delta - dhat) / (T * rho)
        if not (0.0 < delta_r < 1.0):
            continue
        try:
            er = acc.epsilon(delta_r, tau)
        except ValueError:
            # delta_r below the accountant's numerical noise floor: as dhat -> target
            # the per-round delta collapses, and the composed profile can no longer
            # resolve it in double precision.  Skip the split rather than abort the
            # whole Theorem-7 search (one bad grid point must not kill the comparison).
            continue
        if not math.isfinite(er) or er <= 0.0:
            continue
        et = _amplify(er, rho)
        if not math.isfinite(et) or et <= 0.0:
            continue
        eps_adv = (math.sqrt(2.0 * T * math.log(1.0 / dhat)) * et
                   + T * et * (math.exp(et) - 1.0))
        if eps_adv < best_eps:
            best_eps = eps_adv
            best = {"branch": "advanced", "dhat": float(dhat), "rho": float(rho),
                    "delta_r": float(delta_r), "delta_tilde": float(rho * delta_r),
                    "eps_r": float(er), "eps_tilde": float(et)}

    best["eps_prime"] = float(best_eps)
    return float(best_eps), best


# --------------------------------------------------------------------------- #
#  sigma calibration under the PriRFed-native accountant
# --------------------------------------------------------------------------- #
def calibrate_sigma_prirfed(
    *,
    C: float, B: int, m_star: int, tau: int, T: int,
    target_eps: float, target_delta: float,
    rho: float = 1.0,
    sigma_lo: float = 1e-3, sigma_hi: float = 1e4,
    sigma_hi_cap: float = 1e9,
    tol: float = 1e-3, n_dhat: int = 96,
    **acc_kw,
) -> Tuple[float, float, Dict[str, float]]:
    """Smallest sigma meeting (target_eps, target_delta) under PriRFed Theorem 7.

    Same monotonicity as DP-RFedProj's calibrate_sigma: larger sigma -> smaller mu0
    -> smaller per-round eps_r -> smaller eps'.  Returns (sigma, realized_eps,
    info).  The mechanism (mu0, q) is the SAME as DP-RFedProj's; only the outer
    accounting differs, so any sigma gap vs DP-RFedProj is purely the accounting tax.

    Note: at large T the Theorem-7 round-composition is very loose, so the noise
    needed can be orders of magnitude above DP-RFedProj's.  `sigma_hi` is therefore
    raised ADAPTIVELY (x4 until feasible, capped at `sigma_hi_cap`) rather than
    failing -- the tax is the quantity of interest precisely when it is large.
    """
    q = subsampling_rate(B, m_star)

    def eps_at(sigma: float) -> float:
        acc = SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma), q, **acc_kw)
        e, _ = prirfed_theorem7_epsilon(acc, tau, T, target_delta,
                                        rho=rho, n_dhat=n_dhat)
        return e

    # adaptively raise the ceiling until the target is bracketed (eps_hi <= target)
    e_hi = eps_at(sigma_hi)
    while e_hi > target_eps and sigma_hi < sigma_hi_cap:
        sigma_hi = min(sigma_hi * 4.0, sigma_hi_cap)
        e_hi = eps_at(sigma_hi)
    if e_hi > target_eps:
        raise ValueError(
            f"target_eps={target_eps} infeasible even at sigma_hi={sigma_hi:.3g} "
            f"(eps={e_hi:.3f}); PriRFed Theorem-7 round-composition is astronomically "
            f"loose at T={T}, rho={rho} (raise sigma_hi_cap if you really want this point).")
    e_lo = eps_at(sigma_lo)
    if e_lo <= target_eps:
        info = prirfed_theorem7_epsilon(
            SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma_lo), q, **acc_kw),
            tau, T, target_delta, rho=rho, n_dhat=n_dhat)[1]
        return sigma_lo, e_lo, info

    sigma = float(brentq(lambda s: eps_at(s) - target_eps,
                         sigma_lo, sigma_hi, xtol=tol))
    # round sigma UP until the target is honoured exactly (same guard as the
    # DP-RFedProj calibrator, so the reported budget is never optimistic).
    realized = eps_at(sigma)
    guard = 0
    while realized > target_eps and guard < 64:
        sigma *= 1.0 + 4.0 * tol
        realized = eps_at(sigma)
        guard += 1
    info = prirfed_theorem7_epsilon(
        SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma), q, **acc_kw),
        tau, T, target_delta, rho=rho, n_dhat=n_dhat)[1]
    return sigma, realized, info


# --------------------------------------------------------------------------- #
#  Side-by-side: DP-RFedProj (shared) vs PriRFed-native, same target
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PriRFedBudget:
    """One (dataset, model) row's two-accountant comparison at full participation."""
    # shared mechanism / inputs
    C: float
    B: int
    m_star: int
    tau: int
    T: int
    n_steps: int            # T * tau
    q: float
    target_eps: float
    target_delta: float
    # DP-RFedProj (Option B, the shared accountant): one exact T*tau tensor
    sigma_ours: float       # == sigma_B
    mu0_ours: float
    realized_eps_ours: float
    # PriRFed-native (Thm 7, steelmanned inner box): scalarise-then-advanced-compose.
    # rho = 1 branch (sound under observable participation; our HEADLINE comparison):
    sigma_prirfed: float    # == sigma_A at rho=1
    mu0_prirfed: float
    realized_eps_prirfed: float
    prirfed_branch: str     # 'basic' | 'advanced' (which Thm-7 term was tight)
    # the headline: accounting tax at rho=1
    sigma_ratio: float      # sigma_A(rho=1) / sigma_B  (>= 1; == 1 at T=1)
    # client participation (for the rho<1, paper-native amplified comparison)
    n_clients: int          # N
    s_clients: int          # s = ceil(N * client_fraction)
    rho: float              # s / N  (1.0 when full participation)
    # rho<1 branch: PriRFed's PAPER-NATIVE accounting WITH client amplification.
    # SOUND ONLY if participation is hidden -> reported as an a-fortiori comparison,
    # NOT as the primary number.  None/NaN when rho == 1 (identical to the rho=1 row).
    sigma_prirfed_rho: Optional[float]        # sigma_A at rho=s/N (amplified)
    realized_eps_prirfed_rho: Optional[float]
    prirfed_branch_rho: Optional[str]
    sigma_ratio_rho: Optional[float]          # sigma_A(rho) / sigma_B


def compare_accountants(
    *,
    C: float, B: int, m_star: int, m_max: int,
    T: int, local_epochs: int,
    target_eps: float, target_delta: float,
    n_clients: int = 1, client_fraction: float = 1.0,
    h: float = 0.01, n_dhat: int = 96,
) -> PriRFedBudget:
    """Calibrate sigma under BOTH accountants at the SAME target, full participation.

    DP-RFedProj side reuses the exact calibrator (`calibrate_sigma`) with the full
    n_steps = T*tau tensor (Option B / shared accountant -> sigma_B).  PriRFed side
    uses `calibrate_sigma_prirfed` (Thm 7 over T rounds -> sigma_A).  The mechanism
    (C, B, q, tau) is held identical; only the outer accounting differs.

    tau = local_epochs * ceil(m_max/B) and q = B/m_star, matching the DP-RFedProj
    convention exactly (largest client for composition, smallest for subsampling).

    C enters BOTH calibrators only through mu0 = 2C/(B*sigma), so sigma_A and sigma_B
    are both LINEAR in C and the reported tax sigma_A/sigma_B is C-invariant.  The
    comparison therefore isolates the ACCOUNTING and says nothing about the clip.
    """
    from federated.privacy.accountant import (
        calibrate_sigma, n_steps_conservative,
    )

    tau = local_epochs * int(math.ceil(m_max / float(B)))
    n_steps = n_steps_conservative(T, local_epochs, m_max, B)   # == T * tau
    q = subsampling_rate(B, m_star)

    # --- DP-RFedProj (shared accountant, sigma_B) ---
    sigma_b, eps_b = calibrate_sigma(
        C=C, B=B, m_star=m_star, n_steps=n_steps,
        target_eps=target_eps, target_delta=target_delta, h=h)
    mu0_b = mu0_from_clip(C, B, sigma_b)

    # --- PriRFed-native, rho = 1 (HEADLINE, sound under observable participation) ---
    sigma_a, eps_a, info = calibrate_sigma_prirfed(
        C=C, B=B, m_star=m_star, tau=tau, T=T,
        target_eps=target_eps, target_delta=target_delta,
        rho=1.0, h=h, n_dhat=n_dhat)
    mu0_a = mu0_from_clip(C, B, sigma_a)

    # --- client participation rho = s/N (ceil to match the server's selection) ---
    N = max(1, int(n_clients))
    s_sel = max(1, int(math.ceil(N * float(client_fraction))))
    rho = s_sel / float(N)

    # --- PriRFed-native, rho < 1 (PAPER-NATIVE amplified; a-fortiori only) ---
    # Only compute when genuinely partial; at rho == 1 it equals the headline row.
    sigma_a_rho = eps_a_rho = branch_rho = ratio_rho = None
    if rho < 1.0:
        try:
            sigma_a_rho, eps_a_rho, info_rho = calibrate_sigma_prirfed(
                C=C, B=B, m_star=m_star, tau=tau, T=T,
                target_eps=target_eps, target_delta=target_delta,
                rho=rho, h=h, n_dhat=n_dhat)
            branch_rho = info_rho["branch"]
            ratio_rho = (sigma_a_rho / sigma_b) if sigma_b > 0 else float("inf")
        except ValueError:
            # infeasible even at the sigma cap under the amplified accounting
            sigma_a_rho = float("inf"); eps_a_rho = float("inf")
            branch_rho = "infeasible"; ratio_rho = float("inf")

    return PriRFedBudget(
        C=C, B=B, m_star=m_star, tau=tau, T=T, n_steps=n_steps, q=q,
        target_eps=target_eps, target_delta=target_delta,
        sigma_ours=sigma_b, mu0_ours=mu0_b, realized_eps_ours=eps_b,
        sigma_prirfed=sigma_a, mu0_prirfed=mu0_a, realized_eps_prirfed=eps_a,
        prirfed_branch=info["branch"],
        sigma_ratio=(sigma_a / sigma_b if sigma_b > 0 else float("inf")),
        n_clients=N, s_clients=s_sel, rho=rho,
        sigma_prirfed_rho=sigma_a_rho, realized_eps_prirfed_rho=eps_a_rho,
        prirfed_branch_rho=branch_rho, sigma_ratio_rho=ratio_rho,
    )