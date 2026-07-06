# file: federated/privacy/orchestration.py
"""
DP run setup for DP-FedRie: derive the accounting inputs from the constructed
clients, set the global clip C and the noise scale sigma, and log the realized
budget.  Called once by the federated runner before the DP rounds.

Pipeline (matches the paper's accounting inputs (C, B, m_star, sigma, T, tau)):
  1. m_star = min_i m_i,  m_max = max_i m_i   (read off client.n_samples;
     data-independent: sizes are fixed under substitution adjacency).
  2. n_steps = T * tau,  tau = local_epochs * ceil(m_max / B)  (conservative).
  3. C = global median-heuristic clip over federated params (once, on the current
     global model; source configurable).  Skipped if config.dp_clip_C is preset.
  4. sigma calibrated by root-finding on the exact accountant to hit
     (target_eps, target_delta) at q = B/m_star.
  5. Write config.dp_clip_C / config.dp_sigma; return a budget dict to log.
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
from federated.privacy.clipping import estimate_global_clip_median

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

    # --- clip constant C (median heuristic, global) ---
    C = float(getattr(config, "dp_clip_C", math.nan))
    if not math.isfinite(C):
        C = estimate_global_clip_median(
            clients, model, criterion, device,
            federate_classifier=federate_classifier,
            source=getattr(config, "dp_warmup_source", "train"),
            max_per_client=int(getattr(config, "dp_warmup_max_per_client", 512)))
        if verbose:
            print(f"[DP] global median clip C = {C:.4g} "
                  f"(source={getattr(config, 'dp_warmup_source', 'train')}, "
                  f"federate_fc={federate_classifier})")
    config.dp_clip_C = C

    # --- sigma: either an external override (PriRFed-native run) or calibrate ---
    target_eps = float(config.dp_target_eps)
    target_delta = float(getattr(config, "dp_target_delta", 1e-5))
    h = float(getattr(config, "dp_accountant_h", 0.01))
    bound = str(getattr(config, "dp_accountant_bound", "upper"))
    override = getattr(config, "dp_sigma_override", None)
    if override is not None and math.isfinite(float(override)):
        # Train at exactly this sigma (e.g. PriRFed Theorem-7 sigma_A from
        # clip_report).  No calibration: report the DP-FedRie realized eps at this
        # sigma for reference (it will be << target, since sigma_A >> sigma_B; the
        # PriRFed-native (eps,delta) is the target by construction of sigma_A).
        sigma = float(override)
        acc = SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma), q,
                                           h=h, bound=bound)
        realized_eps = acc.epsilon(target_delta, n_steps)
        sigma_source = "override"
        if verbose:
            print(f"[DP] sigma OVERRIDE = {sigma:.4f} (PriRFed-native run); "
                  f"DP-FedRie realized eps at this sigma = {realized_eps:.4g} "
                  f"(<< target {target_eps}, as expected)")
    else:
        sigma, realized_eps = calibrate_sigma(
            C=C, B=B, m_star=m_star, n_steps=n_steps,
            target_eps=target_eps, target_delta=target_delta,
            h=h, bound=bound)
        sigma_source = "calibrated"
    config.dp_sigma = sigma

    bound = str(getattr(config, "dp_accountant_bound", "upper"))
    budget = {
        "dp_enabled": True,
        "C": C, "B": B, "m_star": m_star, "m_max": m_max,
        "q": q, "T": T, "local_epochs": local_epochs,
        "tau": local_epochs * int(math.ceil(m_max / B)), "n_steps": n_steps,
        "sigma": sigma, "mu0": mu0_from_clip(C, B, sigma),
        "target_eps": target_eps, "delta": target_delta,
        "realized_eps": realized_eps, "accountant_bound": bound,
        "sigma_source": sigma_source,
        "accounting": "substitution + WOR, exact C_q(G_mu0)^{otimes n}, no CLT"
                      + ("; certified upper bound" if bound == "upper" else ""),
    }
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
            cmp = compare_accountants(
                C=C, B=B, m_star=m_star, m_max=m_max,
                T=T, local_epochs=local_epochs,
                target_eps=target_eps, target_delta=target_delta,
                n_clients=n_clients, client_fraction=client_fraction,
                bound=bound, h=h)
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
        tag = " (certified upper bound)" if bound == "upper" else ""
        print(f"[DP] sigma={sigma:.4f} mu0={budget['mu0']:.5g} -> "
              f"(eps={realized_eps:.4f}, delta={target_delta:.0e}){tag}")
    return budget