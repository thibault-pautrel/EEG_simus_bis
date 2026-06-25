# file: federated/privacy/prirfed_accountant.py
"""
PriRFed-native privacy accounting (Huang et al. 2026, Theorem 7) as a COMPARISON
baseline for DP-FedRie, at full client participation (rho = s/N = 1).

This module is additive: it never touches the DP-FedRie accountant
(`accountant.py`).  It reuses that accountant's exact per-step / per-round
primitives where -- and only where -- the units genuinely match, and adds the one
piece that is structurally PriRFed's: the Theorem-7 outer wrapper over rounds.

WHAT IS BEING COMPARED (and what is held identical)
---------------------------------------------------
The two frameworks black-box DIFFERENT objects that, under a matched mechanism,
carry the SAME trade-off function:

  * DP-FedRie  releases the gradient stream and composes ALL T*tau local steps as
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
eps' = epsilon(target_delta, tau), which is EXACTLY DP-FedRie's budget at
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
def prirfed_theorem7_epsilon(
    acc: SubsampledGaussianAccountant,
    tau: int,
    T: int,
    target_delta: float,
    *,
    n_dhat: int = 96,
) -> Tuple[float, Dict[str, float]]:
    """PriRFed Theorem-7 epsilon at full participation, for a given mechanism.

    The per-round per-client inner budget is the EXACT C_q(G_mu0)^{otimes tau} read
    off `acc` (the same accountant DP-FedRie uses, with n_steps = tau).  The outer
    bound composes T such rounds by Theorem 7 at rho = 1, minimised over the
    delta-budget split.

    Args:
        acc:   a SubsampledGaussianAccountant carrying the mechanism (mu0, q).
        tau:   local steps per round (the inner composition count).
        T:     number of communication rounds (the outer composition count).
        target_delta: global delta' budget.
        n_dhat: grid resolution for the dhat split search.

    Returns:
        (eps_prime, info) where info records which branch (basic / advanced) was
        tight and the chosen split, for transparency in the report.
    """
    if T < 1 or tau < 1:
        raise ValueError("T and tau must be >= 1")
    if not (0.0 < target_delta < 1.0):
        raise ValueError("target_delta must be in (0, 1)")

    # --- basic (linear) branch: spend ALL delta on the per-round budget (dhat=0)
    dr_basic = target_delta / T
    er_basic = acc.epsilon(dr_basic, tau)
    eps_basic = T * er_basic if math.isfinite(er_basic) else math.inf

    best_eps = eps_basic
    best = {"branch": "basic", "dhat": 0.0,
            "delta_r": dr_basic, "eps_r": er_basic}

    # --- advanced (Thm 3) branch: optimise the split dhat in (0, target_delta)
    # log-spaced so the slack term sqrt(2T log(1/dhat)) is sampled where it bites.
    for dhat in np.logspace(np.log10(target_delta) - 6.0,
                            np.log10(target_delta) - 1e-6, n_dhat):
        delta_r = (target_delta - dhat) / T
        if delta_r <= 0.0:
            continue
        er = acc.epsilon(delta_r, tau)
        if not math.isfinite(er) or er <= 0.0:
            continue
        eps_adv = (math.sqrt(2.0 * T * math.log(1.0 / dhat)) * er
                   + T * er * (math.exp(er) - 1.0))
        if eps_adv < best_eps:
            best_eps = eps_adv
            best = {"branch": "advanced", "dhat": float(dhat),
                    "delta_r": float(delta_r), "eps_r": float(er)}

    best["eps_prime"] = float(best_eps)
    return float(best_eps), best


# --------------------------------------------------------------------------- #
#  sigma calibration under the PriRFed-native accountant
# --------------------------------------------------------------------------- #
def calibrate_sigma_prirfed(
    *,
    C: float, B: int, m_star: int, tau: int, T: int,
    target_eps: float, target_delta: float,
    sigma_lo: float = 1e-3, sigma_hi: float = 1e4,
    sigma_hi_cap: float = 1e9,
    tol: float = 1e-3, n_dhat: int = 96,
    **acc_kw,
) -> Tuple[float, float, Dict[str, float]]:
    """Smallest sigma meeting (target_eps, target_delta) under PriRFed Theorem 7.

    Same monotonicity as DP-FedRie's calibrate_sigma: larger sigma -> smaller mu0
    -> smaller per-round eps_r -> smaller eps'.  Returns (sigma, realized_eps,
    info).  The mechanism (mu0, q) is the SAME as DP-FedRie's; only the outer
    accounting differs, so any sigma gap vs DP-FedRie is purely the accounting tax.

    Note: at large T the Theorem-7 round-composition is very loose, so the noise
    needed can be orders of magnitude above DP-FedRie's.  `sigma_hi` is therefore
    raised ADAPTIVELY (x4 until feasible, capped at `sigma_hi_cap`) rather than
    failing -- the tax is the quantity of interest precisely when it is large.
    """
    q = subsampling_rate(B, m_star)

    def eps_at(sigma: float) -> float:
        acc = SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma), q, **acc_kw)
        e, _ = prirfed_theorem7_epsilon(acc, tau, T, target_delta, n_dhat=n_dhat)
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
            f"loose at T={T} (raise sigma_hi_cap if you really want this point).")
    e_lo = eps_at(sigma_lo)
    if e_lo <= target_eps:
        info = prirfed_theorem7_epsilon(
            SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma_lo), q, **acc_kw),
            tau, T, target_delta, n_dhat=n_dhat)[1]
        return sigma_lo, e_lo, info

    sigma = float(brentq(lambda s: eps_at(s) - target_eps,
                         sigma_lo, sigma_hi, xtol=tol))
    # round sigma UP until the target is honoured exactly (same guard as the
    # DP-FedRie calibrator, so the reported budget is never optimistic).
    realized = eps_at(sigma)
    guard = 0
    while realized > target_eps and guard < 64:
        sigma *= 1.0 + 4.0 * tol
        realized = eps_at(sigma)
        guard += 1
    info = prirfed_theorem7_epsilon(
        SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma), q, **acc_kw),
        tau, T, target_delta, n_dhat=n_dhat)[1]
    return sigma, realized, info


# --------------------------------------------------------------------------- #
#  Side-by-side: DP-FedRie (shared) vs PriRFed-native, same target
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
    # DP-FedRie (Option B, the shared accountant): one exact T*tau tensor
    sigma_ours: float       # == sigma_B
    mu0_ours: float
    realized_eps_ours: float
    # PriRFed-native (Thm 7, steelmanned inner box): scalarise-then-advanced-compose
    sigma_prirfed: float    # == sigma_A
    mu0_prirfed: float
    realized_eps_prirfed: float
    prirfed_branch: str     # 'basic' | 'advanced' (which Thm-7 term was tight)
    # the headline: accounting tax
    sigma_ratio: float      # sigma_A / sigma_B  (>= 1; == 1 at T=1)


def compare_accountants(
    *,
    C: float, B: int, m_star: int, m_max: int,
    T: int, local_epochs: int,
    target_eps: float, target_delta: float,
    bound: str = "upper", h: float = 0.01, n_dhat: int = 96,
) -> PriRFedBudget:
    """Calibrate sigma under BOTH accountants at the SAME target, full participation.

    DP-FedRie side reuses the exact calibrator (`calibrate_sigma`) with the full
    n_steps = T*tau tensor (Option B / shared accountant -> sigma_B).  PriRFed side
    uses `calibrate_sigma_prirfed` (Thm 7 over T rounds -> sigma_A).  The mechanism
    (C, B, q, tau) is held identical; only the outer accounting differs.

    tau = local_epochs * ceil(m_max/B) and q = B/m_star, matching the DP-FedRie
    convention exactly (largest client for composition, smallest for subsampling).
    """
    from federated.privacy.accountant import (
        calibrate_sigma, n_steps_conservative,
    )

    tau = local_epochs * int(math.ceil(m_max / float(B)))
    n_steps = n_steps_conservative(T, local_epochs, m_max, B)   # == T * tau
    q = subsampling_rate(B, m_star)

    # --- DP-FedRie (shared accountant, sigma_B) ---
    sigma_b, eps_b = calibrate_sigma(
        C=C, B=B, m_star=m_star, n_steps=n_steps,
        target_eps=target_eps, target_delta=target_delta, h=h, bound=bound)
    mu0_b = mu0_from_clip(C, B, sigma_b)

    # --- PriRFed-native (Thm 7, sigma_A) ---
    sigma_a, eps_a, info = calibrate_sigma_prirfed(
        C=C, B=B, m_star=m_star, tau=tau, T=T,
        target_eps=target_eps, target_delta=target_delta,
        h=h, bound=bound, n_dhat=n_dhat)
    mu0_a = mu0_from_clip(C, B, sigma_a)

    return PriRFedBudget(
        C=C, B=B, m_star=m_star, tau=tau, T=T, n_steps=n_steps, q=q,
        target_eps=target_eps, target_delta=target_delta,
        sigma_ours=sigma_b, mu0_ours=mu0_b, realized_eps_ours=eps_b,
        sigma_prirfed=sigma_a, mu0_prirfed=mu0_a, realized_eps_prirfed=eps_a,
        prirfed_branch=info["branch"],
        sigma_ratio=(sigma_a / sigma_b if sigma_b > 0 else float("inf")),
    )