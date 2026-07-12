# file: federated/privacy/orchestration.py
"""
DP run setup for DP-FedRie: derive the accounting inputs from the constructed
clients, set the global clip C and the noise scale sigma, and log the realized
budget.  Called once by the federated runner before the DP rounds.

Pipeline (matches the paper's accounting inputs (C, B, m_star, sigma, T, tau)):
  1. m_star = min_i m_i,  m_max = max_i m_i   (read off client.n_samples;
     data-independent: sizes are fixed under substitution adjacency).
  2. n_steps = T * tau,  tau = local_epochs * ceil(m_max / B)  (conservative).
  3. Clip constants: one per BLOCK (config.dp_per_block_clip -> {trunk, head}) or a
     single joint C, by the median heuristic over federated params (once, on the
     current global model; source configurable).  Skipped if config.dp_clip_C is
     preset (joint mode only).
  4. sigma calibrated by root-finding on the exact accountant to hit
     (target_eps, target_delta) at q = B/m_star.
  5. Write the clips / noise scales onto config; return a budget dict to log.

PER-BLOCK CLIPPING AND THE ACCOUNTANT
-------------------------------------
With per-block clips C_g and per-block noise sigma_g the release is an ANISOTROPIC
Gaussian mechanism, covariance Sigma = diag(sigma_g^2 I_{d_g}), whose GDP parameter
is the sensitivity in the Sigma-metric:

    mu0 = (2/B) * sqrt( sum_g (C_g / sigma_g)^2 ).

Blockwise clipping bounds each block by C_g, so sensitivities add IN QUADRATURE (a
sqrt(G) surcharge relative to a joint clip of the same per-block magnitudes).
Setting

    sigma_g = C_g * s

collapses every term to 1/s^2, so

    mu0 = 2 sqrt(G) / (B s)  ==  mu0_from_clip(C_eff = sqrt(G), B, s).

=> we calibrate s with the EXISTING calibrate_sigma at C_eff = sqrt(G) and set
sigma_g = C_g * s.  accountant.py, prirfed_accountant.py and verify_accountant.py
are NOT touched, and the composed (eps, delta) is exactly what it always was.

The PriRFed comparison is likewise unaffected: C enters BOTH calibrators only via
mu0_from_clip, so sigma_A and sigma_B are both proportional to C and the tax
sigma_A/sigma_B is C-invariant (verified empirically across all six clip_report
cells).  Passing C_eff to compare_accountants therefore isolates the ACCOUNTING, as
intended.  (Per-block clipping is orthogonal to the accounting and available to
either method; a *utility* comparison against PriRFed must grant it to PriRFed too.)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from federated.privacy.accountant import (
    SubsampledGaussianAccountant, calibrate_sigma, mu0_from_clip,
    subsampling_rate, n_steps_conservative,
)
from federated.privacy.clipping import (
    estimate_global_clip_median, estimate_block_clip_medians,
)

__all__ = ["client_dataset_sizes", "setup_dp"]


def client_dataset_sizes(clients: Sequence[Any]) -> Tuple[int, int]:
    """(m_star, m_max) = (min, max) client train-set sizes."""
    sizes = [int(c.n_samples) for c in clients]
    if not sizes:
        raise ValueError("No clients to size for DP accounting.")
    return min(sizes), max(sizes)


def setup_dp(config: Any, clients: Sequence[Any], model: nn.Module,
             criterion: nn.Module, device: torch.device,
             verbose: bool = True) -> Dict[str, Any]:
    """Configure C and sigma; return the realized budget (also stored on config)."""
    B = int(config.batch_size)
    m_star, m_max = client_dataset_sizes(clients)
    if B > m_star:
        raise ValueError(f"batch_size B={B} > m_star={m_star}; need B <= m_star "
                         "for q = B/m_star in (0,1].")
    q = subsampling_rate(B, m_star)

    T = int(config.fl_rounds)
    local_epochs = int(config.fl_local_epochs)
    n_steps = n_steps_conservative(T, local_epochs, m_max, B)

    federate_classifier = not bool(getattr(config, "fl_local_fc", False))
    per_block = bool(getattr(config, "dp_per_block_clip", False))

    # --- clip constants: one per block (fixed a priori; no recalibration) ------
    C_blocks = getattr(config, "dp_clip_C_blocks", None)
    if C_blocks is None:
        C_pre = float(getattr(config, "dp_clip_C", math.nan))
        if math.isfinite(C_pre) and not per_block:
            C_blocks = {"all": C_pre}                 # pinned by --dp-clip-C
        else:
            # dropout MUST match DP training: dropout fattens the per-sample
            # gradient-norm distribution (~+40% on EEGNet), so a C measured on a
            # deterministic forward would under-set the clip and over-clip every
            # sample.  No-op when the dropout probability is 0 (SPDNet).
            C_blocks = estimate_block_clip_medians(
                clients, model, criterion, device,
                federate_classifier=federate_classifier, per_block=per_block,
                source=getattr(config, "dp_warmup_source", "val"),
                max_per_client=int(getattr(config, "dp_warmup_max_per_client", 512)),
                dropout=bool(getattr(config, "dp_dropout_active", True)))
            if verbose:
                pretty = "  ".join(f"C[{k}]={v:.4g}" for k, v in sorted(C_blocks.items()))
                print(f"[DP] median clip, {len(C_blocks)} block(s): {pretty} "
                      f"(source={getattr(config, 'dp_warmup_source', 'val')}, "
                      f"federate_fc={federate_classifier})")
    C_blocks = {str(k): float(v) for k, v in C_blocks.items()}
    G = len(C_blocks)

    # --- the whitened pair fed to the accountant ------------------------------
    # sigma_g = C_g * s  =>  mu0 = (2/B) sqrt(sum_g (C_g/sigma_g)^2) = 2 sqrt(G)/(B s)
    #                            = mu0_from_clip(sqrt(G), B, s).
    # G == 1 gives C_eff = 1 and mu0 = 2/(B s), i.e. sigma = C * s: the joint clip,
    # unchanged.
    C_eff = math.sqrt(float(G))

    # --- sigma: either an external override (PriRFed-native run) or calibrate ---
    target_eps = float(config.dp_target_eps)
    target_delta = float(getattr(config, "dp_target_delta", 1e-5))
    h = float(getattr(config, "dp_accountant_h", 0.01))
    override = getattr(config, "dp_sigma_override", None)
    if override is not None and math.isfinite(float(override)):
        # Train at exactly this sigma (e.g. PriRFed Theorem-7 sigma_A from
        # clip_report).  No calibration: report the DP-FedRie realized eps at this
        # sigma for reference (it will be << target, since sigma_A >> sigma_B; the
        # PriRFed-native (eps,delta) is the target by construction of sigma_A).
        s = float(override)
        realized_eps = SubsampledGaussianAccountant(
            mu0_from_clip(C_eff, B, s), q, h=h).epsilon(target_delta, n_steps)
        sigma_source = "override"
        if verbose:
            print(f"[DP] sigma OVERRIDE s = {s:.4f} (PriRFed-native run); "
                  f"DP-FedRie realized eps at this s = {realized_eps:.4g} "
                  f"(<< target {target_eps}, as expected)")
    else:
        s, realized_eps = calibrate_sigma(
            C=C_eff, B=B, m_star=m_star, n_steps=n_steps,
            target_eps=target_eps, target_delta=target_delta, h=h)
        sigma_source = "calibrated"

    sigma_blocks = {k: C_blocks[k] * s for k in C_blocks}

    # Guard: the identity the whole privacy argument rests on.  If this ever fails,
    # the reported (eps, delta) is WRONG -- do not train.
    mu0 = mu0_from_clip(C_eff, B, s)
    mu0_direct = (2.0 / B) * math.sqrt(
        sum((C_blocks[k] / sigma_blocks[k]) ** 2 for k in C_blocks))
    if not abs(mu0 - mu0_direct) <= 1e-9 * max(1.0, abs(mu0)):
        raise AssertionError(
            f"per-block mu0 identity violated: (2/B)*sqrt(sum (C_g/sigma_g)^2) = "
            f"{mu0_direct!r} != mu0_from_clip(sqrt(G), B, s) = {mu0!r}")

    # What DPFLClient reads each round:
    config.dp_clip_C_blocks = C_blocks         # {block: C_g}
    config.dp_sigma_blocks = sigma_blocks      # {block: sigma_g = C_g * s}
    config.dp_per_block_clip = per_block
    # What the ACCOUNTANT reads (the whitened pair): mu0 = 2*C_eff/(B*s)
    config.dp_clip_C = C_eff
    config.dp_sigma = s

    # The accountant no longer has an 'exact' vs 'upper' mode: the per-step profile
    # is closed form and the composed PLD provably dominates it, so the reported eps
    # is ALWAYS a certified upper bound.  `dp_accountant_bound` is accepted and
    # ignored, kept only so old configs / run hashes still load.
    acc = SubsampledGaussianAccountant(mu0, q, h=h)
    certificate = acc.certify()          # min_gap >= 0  <=>  per-step PLD dominates
    budget = {
        "dp_enabled": True,
        # "C" / "sigma" are the WHITENED pair actually fed to the accountant:
        # C = C_eff = sqrt(G), sigma = s.  In joint mode (G=1) C_eff = 1 and the
        # per-block dicts below carry the single real clip, so nothing is lost.
        "C": C_eff, "B": B, "m_star": m_star, "m_max": m_max,
        "q": q, "T": T, "local_epochs": local_epochs,
        "tau": local_epochs * int(math.ceil(m_max / B)), "n_steps": n_steps,
        "sigma": s, "mu0": mu0,
        "per_block_clip": per_block, "n_blocks": G,
        "C_blocks": C_blocks, "sigma_blocks": sigma_blocks,
        "target_eps": target_eps, "delta": target_delta,
        "realized_eps": realized_eps,
        "sigma_source": sigma_source,
        "dropout_active": bool(getattr(config, "dp_dropout_active", True)),
        "accounting": "f-DP / C_q(G_mu0)^{otimes n}, substitution adjacency, WOR "
                      "minibatch; closed-form per-step profile + dominating PLD, "
                      "FFT composition; certified upper bound"
                      + ("; per-block clip -> anisotropic Gaussian, "
                         "mu0 = (2/B) sqrt(sum_g (C_g/sigma_g)^2) = 2 sqrt(G)/(B s)"
                         if per_block else ""),
        # Machine-checkable evidence that the reported eps really is an upper bound.
        "certify": certificate,                    # min_gap >= 0 <=> PLD dominates
        "noise_floor": acc.noise_floor(n_steps),   # smallest RESOLVABLE delta
        "h_requested": h,
        "h_effective": acc.h,                      # < h when mu0 is small
    }
    # The composed budget is only meaningful above the FFT round-off plateau.
    if target_delta < 100.0 * budget["noise_floor"]:
        raise ValueError(
            f"target_delta={target_delta:.2e} is within 100x of the accountant's "
            f"numerical noise floor ({budget['noise_floor']:.2e}) at n_steps={n_steps}: "
            "the composed delta cannot be resolved in double precision.")

    # --- PriRFed comparison (BOTH rho=1 and rho=s/N), comparison-only ----------
    # Does NOT affect the trained sigma (that stays DP-FedRie's sigma_B above).
    # rho=1  : sound under observable participation (HBC) -> HEADLINE comparison.
    # rho=s/N: PriRFed's paper-native client-subsampling amplification -> reported
    #          as an a-fortiori "even granting their amplification" comparison.
    # Skip on a sigma-override run (that run trains at PriRFed's sigma_A already).
    if sigma_source != "override":
        try:
            from federated.privacy.prirfed_accountant import compare_accountants
            n_clients = int(len(clients))
            client_fraction = float(getattr(config, "fl_client_fraction", 1.0))
            # C_eff (not the per-block C_g): C enters BOTH calibrators only via
            # mu0_from_clip, so sigma_A and sigma_B are both linear in C and the tax
            # sigma_A/sigma_B is C-invariant.  The comparison isolates the
            # ACCOUNTING and is unchanged by the clipping scheme.
            cmp = compare_accountants(
                C=C_eff, B=B, m_star=m_star, m_max=m_max,
                T=T, local_epochs=local_epochs,
                target_eps=target_eps, target_delta=target_delta,
                n_clients=n_clients, client_fraction=client_fraction, h=h)
            budget["prirfed"] = {
                "n_clients": cmp.n_clients, "s_clients": cmp.s_clients, "rho": cmp.rho,
                # rho = 1 (headline, sound under observable participation)
                "sigma_A_rho1": cmp.sigma_prirfed,
                "realized_eps_A_rho1": cmp.realized_eps_prirfed,
                "branch_rho1": cmp.prirfed_branch,
                "sigma_ratio_rho1": cmp.sigma_ratio,          # sigma_A(1)/sigma_B
                # rho = s/N (paper-native amplified; a-fortiori only; null if full)
                "sigma_A_rho": cmp.sigma_prirfed_rho,
                "realized_eps_A_rho": cmp.realized_eps_prirfed_rho,
                "branch_rho": cmp.prirfed_branch_rho,
                "sigma_ratio_rho": cmp.sigma_ratio_rho,       # sigma_A(rho)/sigma_B
                "note": ("rho<1 amplification (Thm 7) is sound only if participation "
                         "is hidden; under observable participation rho=1 is the "
                         "primary comparison."),
            }
            if verbose:
                r1 = cmp.sigma_ratio
                rr = cmp.sigma_ratio_rho
                print(f"[DP][PriRFed] rho={cmp.rho:.3f} (s={cmp.s_clients}/{cmp.n_clients})  "
                      f"sigma_A(rho1)={cmp.sigma_prirfed:.4f} (tax x{r1:.2f})"
                      + (f"  sigma_A(rho)={cmp.sigma_prirfed_rho:.4f} (tax x{rr:.2f})"
                         if cmp.sigma_prirfed_rho is not None else "  [full: no rho-row]"))
        except Exception as e:
            budget["prirfed"] = {"error": f"{type(e).__name__}: {e}"}
            if verbose:
                print(f"[DP][PriRFed] comparison skipped: {type(e).__name__}: {e}")

    if verbose:
        print(f"[DP] m_star={m_star} m_max={m_max} q={q:.4f} n_steps={n_steps}")
        tag = " [certified upper bound]"
        if per_block:
            pretty = "  ".join(f"sigma[{k}]={v:.4g}" for k, v in sorted(sigma_blocks.items()))
            print(f"[DP] per-block: {pretty}   (s={s:.4f}, C_eff=sqrt({G})={C_eff:.4f})")
        print(f"[DP] sigma={s:.4f} mu0={budget['mu0']:.5g} -> "
              f"(eps={realized_eps:.4f}, delta={target_delta:.0e}){tag}")
    return budget