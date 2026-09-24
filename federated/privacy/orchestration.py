# file: federated/privacy/orchestration.py
"""
DP run setup: fix the clip constant, calibrate the noise, report the realized budget.

Called once by the runner, BEFORE any training.

    1. m_star = min_i m_i,  m_max = max_i m_i.  Read off the client sizes, which are
       fixed under substitution adjacency and therefore data-independent.
    2. q = B / m_star.  The record-level subsampling rate, taken at the SMALLEST client:
       q is the largest rate any record faces, and C_q is non-increasing in q.
    3. n_steps = T * tau,  tau = local_epochs * ceil(m_max / B).  The composition count,
       taken at the LARGEST client: the most local steps any record is composed over.
       (max q, max n) is a single uniform upper bound over the heterogeneous cohort;
       every client actually runs floor(m_i / B) <= ceil(m_max / B) steps per epoch.
    4. C = median of the pooled per-sample tangent gradient norms, measured once on the
       public split of the initial global model (privacy/clipping.py), unless pinned by
       config.dp_clip_C.
    5. sigma = smallest noise std meeting (target_eps, target_delta) after those n_steps,
       by root-finding on the accountant at THIS C.
    6. Write (C, sigma) onto the config and return the budget.

WHAT THE ACCOUNTANT SEES.  Exactly the pair that is applied:

    mu0 = 2C / (B * sigma),      transcript is C_q(G_mu0)^{otimes n_steps}-DP,

converted to (eps, delta) by f-DP duality.  There is no separate 'whitened' pair: what
DPFLClient clips to and what the accountant is called at are the same two numbers, so
they cannot drift apart.  sigma is linear in C (mu0 depends on them only through C/sigma),
so calibrating at the real C and calibrating at a rescaled one give the same mechanism --
the real C is simply the one that cannot be misread as the clip.

WHAT THE BUDGET DOES NOT COVER.  The clip constant and the frozen BatchNorm statistics
are measured on the held-out split, which is treated as PUBLIC; the guarantee is over the
training records only.  Client participation is observable to an honest-but-curious
server, so client subsampling contributes NO amplification and none is claimed.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn

from federated.privacy.accountant import (
    SubsampledGaussianAccountant,
    calibrate_sigma,
    mu0_from_clip,
    n_steps_conservative,
    subsampling_rate,
)
from federated.privacy.clipping import estimate_global_clip_median

__all__ = ["client_dataset_sizes", "setup_dp"]


def client_dataset_sizes(clients: Sequence[Any]) -> Tuple[int, int]:
    """(m_star, m_max) = (smallest, largest) client training-set size."""
    sizes = [int(c.n_samples) for c in clients]
    if not sizes:
        raise ValueError("No clients to size for DP accounting.")
    return min(sizes), max(sizes)


def setup_dp(config: Any, clients: Sequence[Any], model: nn.Module,
             criterion: nn.Module, device: torch.device,
             verbose: bool = True) -> Dict[str, Any]:
    """Set config.dp_clip_C and config.dp_sigma; return the realized budget."""
    # ---- accounting inputs ---------------------------------------------------
    B = int(config.batch_size)
    m_star, m_max = client_dataset_sizes(clients)
    if B > m_star:
        raise ValueError(
            f"batch_size B={B} > m_star={m_star} (the smallest client). A DP step "
            "consumes exactly B records and the subsampling rate is q = B/m_star, so B "
            "must not exceed the smallest client's training set.")
    q = subsampling_rate(B, m_star)

    T = int(config.fl_rounds)
    local_epochs = int(config.fl_local_epochs)
    tau = local_epochs * int(math.ceil(m_max / B))
    n_steps = n_steps_conservative(T, local_epochs, m_max, B)

    target_eps = float(config.dp_target_eps)
    target_delta = float(config.dp_target_delta)
    h = float(getattr(config, "dp_accountant_h", 0.01))
    warmup_source = str(getattr(config, "dp_warmup_source", "val"))
    # 'dp_trained' keeps the head local (never uploaded) but inside the DP scope, so the
    # clip estimate must cover it -- the scope C is measured on has to be the scope the
    # mechanism actually clips.  Inert when C is pinned, which it is in the reported runs.
    local_fc_mode = str(getattr(config, "local_fc_mode", "trained"))
    federate_classifier = ((not bool(getattr(config, "fl_local_fc", False)))
                           or local_fc_mode == "dp_trained")

    # ---- 1. the clip constant ------------------------------------------------
    # Capture the pin flag NOW: config.dp_clip_C is overwritten below, after which
    # "was it pinned?" is unanswerable and clip_source would always read "fixed".
    C = getattr(config, "dp_clip_C", None)
    C_pinned = C is not None
    if C is None:
        C = estimate_global_clip_median(
            clients, model, criterion, device,
            federate_classifier=federate_classifier,
            source=str(getattr(config, "dp_warmup_source", "val")),
            max_per_client=int(getattr(config, "dp_warmup_max_per_client", 512)),
            dropout=True,                      # matches the DP pass; no-op for SPDNet
        )
        if verbose:
            print(f"[DP] clip C = {C:.4g} (pooled median per-sample gradient norm, "
                  f"source={getattr(config, 'dp_warmup_source', 'val')}, "
                  f"federated head={federate_classifier})")
    C = float(C)

    realized_eps_ours = None            # set only on a PriRFed-accounted run
    override = getattr(config, "dp_sigma_override", None)
    override = None if override is None else float(override)

    # ---- 2. the noise --------------------------------------------------------
    if not math.isfinite(C):
        # Clipping disabled: the sensitivity is unbounded, so NO (eps, delta) holds.
        # Kept as a debug escape hatch, never as a private run.
        warnings.warn(
            "dp_clip_C = inf disables clipping: the per-sample sensitivity is unbounded "
            "and NO (eps, delta) guarantee holds. This run is not private.",
            stacklevel=2)
        sigma = 0.0 if override is None else override
        realized_eps = float("inf")
        sigma_source = "clipping disabled (not private)"
    elif override is not None:
        # Train at an externally supplied sigma -- e.g. PriRFed's Theorem-7 sigma_A, to
        # run their mechanism under their own budget.  No calibration; we simply report
        # what THIS accountant certifies at that sigma.
        sigma = override
        realized_eps = SubsampledGaussianAccountant(
            mu0_from_clip(C, B, sigma), q, h=h).epsilon(target_delta, n_steps)
        sigma_source = "override"
        if verbose:
            print(f"[DP] sigma OVERRIDE = {sigma:.4g}; realized eps at this sigma = "
                  f"{realized_eps:.4g} (target was {target_eps})")
    elif str(getattr(config, "dp_accounting", "ours")) == "prirfed":
        # PriRFed baseline: the SAME mechanism (C, B, q, tau, T), with sigma set by
        # PriRFed's Theorem 7 at rho = 1.  realized_eps is the budget PriRFed claims.
        # realized_eps_ours is what our accountant certifies at that sigma.
        from federated.privacy.prirfed_accountant import calibrate_sigma_prirfed
        sigma, realized_eps, _info = calibrate_sigma_prirfed(
            C=C, B=B, m_star=m_star, tau=tau, T=T,
            target_eps=target_eps, target_delta=target_delta, rho=1.0, h=h)
        realized_eps_ours = SubsampledGaussianAccountant(
            mu0_from_clip(C, B, sigma), q, h=h).epsilon(target_delta, n_steps)
        sigma_source = "prirfed_thm7"
        if verbose:
            print(f"[DP] PriRFed accounting: sigma = {sigma:.4g} for eps = "
                  f"{realized_eps:.4g}; our accountant certifies eps = "
                  f"{realized_eps_ours:.4g} at this sigma")
    else:
        sigma, realized_eps = calibrate_sigma(
            C=C, B=B, m_star=m_star, n_steps=n_steps,
            target_eps=target_eps, target_delta=target_delta, h=h)
        sigma_source = "calibrated"

    # ---- 3. publish ----------------------------------------------------------
    # These two numbers ARE the mechanism: DPFLClient clips to C and adds N(0, sigma^2).
    config.dp_clip_C = C
    config.dp_sigma = sigma

    mu0 = mu0_from_clip(C, B, sigma)

    # BatchNorm handling in the private phase, read off the model rather than assumed.
    # DPFLClient calls calibrate_and_freeze_bn(): the running statistics are RESET and
    # recomputed EVERY round on the client's held-out split (treated as public), then
    # frozen at momentum 0; the affine is frozen at its initial (1, 0) via
    # requires_grad=False and is therefore never trained under DP.  freeze_bn_at_init()
    # exists but is NOT called by any code path.  Models carrying no torch BatchNorm --
    # SPDNet -- have nothing to freeze and touch no public data for normalisation.
    _BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    n_bn_layers = sum(1 for m in model.modules() if isinstance(m, _BN_TYPES))
    bn_mode = str(getattr(config, "dp_bn_mode", "public_frozen"))
    n_gn_layers = sum(1 for m in model.modules() if isinstance(m, nn.GroupNorm))
    if n_bn_layers == 0 and n_gn_layers > 0:
        # Per-sample normalisation: statistics are recomputed inside each forward from
        # that sample alone, so the forward stays a per-record map and NO public split is
        # needed.  Whether the affine is federated (in the DP scope, trainable) or local
        # (frozen at init by freeze_local_norm_at_init) is set by the module names; see
        # models/eegnet.py.
        bn_source, bn_affine_trained = "per_sample:groupnorm", False
    elif n_bn_layers == 0:
        bn_source, bn_affine_trained = "none", False
    elif bn_mode == "init_frozen":
        # No public data at all: statistics at (0, 1), affine at (1, 0).
        bn_source, bn_affine_trained = "frozen_init", False
    elif bn_mode == "public_trainable":
        # Statistics public+frozen; affine inside the DP scope, so it trains from
        # clipped-and-noised gradients (post-processing of private quantities).
        bn_source, bn_affine_trained = f"public:{warmup_source}", True
    else:
        bn_source, bn_affine_trained = f"public:{warmup_source}", False

    budget: Dict[str, Any] = {
        "dp_enabled": True,
        "C": C, "sigma": sigma, "mu0": mu0,
        "B": B, "m_star": m_star, "m_max": m_max, "q": q,
        "T": T, "local_epochs": local_epochs, "tau": tau, "n_steps": n_steps,
        "target_eps": target_eps, "delta": target_delta,
        "realized_eps": realized_eps,
        "sigma_source": sigma_source,
        "dp_accounting": str(getattr(config, "dp_accounting", "ours")),
        "realized_eps_ours": realized_eps_ours,
        "federate_classifier": federate_classifier,
        "local_fc": bool(getattr(config, "fl_local_fc", False)),
        "local_fc_mode": local_fc_mode,
        # How the clip constant was obtained: "fixed" when --dp-clip-C pins it (no data
        # touched), else the held-out split the median was measured on (public data).
        "clip_source": "fixed" if C_pinned else warmup_source,
        # BatchNorm handling (see dp_grad.calibrate_and_freeze_bn):
        #   "none"        the model has no torch BatchNorm (SPDNet) -- nothing frozen,
        #                 and no public data used for normalisation at all.
        #   "public:<s>"  statistics recomputed each round on split <s>, treated as
        #                 public, then frozen; affine frozen at its initial (1, 0).
        "bn_source": bn_source,
        "n_bn_layers": n_bn_layers,
        "n_groupnorm_layers": n_gn_layers,
        # The affine is NEVER trained under DP in either case: calibrate_and_freeze_bn
        # sets requires_grad=False on round 1 and nothing restores it, so gamma=1,
        # beta=0 for the whole run. Recorded explicitly because it is a real utility
        # cost that the (eps, delta) alone does not convey.
        "bn_affine_trained": bn_affine_trained,
        "bn_mode": bn_mode,
        "accounting": (
            "record-level f-DP, substitution adjacency; per-step subsampled Gaussian "
            "C_q(G_mu0) with q = B/m_star and mu0 = 2C/(B*sigma), composed over "
            "n_steps = T * local_epochs * ceil(m_max/B) by a dominating PLD (FFT); "
            "certified upper bound. Where the model has BatchNorm, its running "
            "statistics are recomputed each round on a held-out split treated as PUBLIC "
            "and then frozen, and its affine is frozen at initialisation and never "
            "trained (see bn_source); the clip constant is either fixed a priori or "
            "measured on the same public split (see clip_source); the private phase "
            "otherwise touches only training records. Client participation is observable, "
            "so no client-subsampling amplification is claimed."),
    }

    if math.isfinite(mu0) and mu0 > 0:
        acc = SubsampledGaussianAccountant(mu0, q, h=h)
        # certify(): the per-step PLD dominates the exact profile (min_gap >= 0), which is
        # what makes the composed eps an upper bound rather than an estimate.
        budget["certify"] = acc.certify()
        budget["noise_floor"] = acc.noise_floor(n_steps)
        budget["h_requested"] = h
        budget["h_effective"] = acc.h

        # The composed delta is only meaningful above the FFT round-off plateau.
        if target_delta < 100.0 * budget["noise_floor"]:
            raise ValueError(
                f"target_delta={target_delta:.2e} is within 100x of the accountant's "
                f"numerical noise floor ({budget['noise_floor']:.2e}) at "
                f"n_steps={n_steps}: the composed delta cannot be resolved in double "
                "precision. Raise delta, or reduce n_steps.")

    # ---- 4. PriRFed comparison (reporting only; does not touch the trained sigma) ---
    # rho = 1  : sound under observable participation (HBC) -- the HEADLINE comparison.
    # rho = s/N: PriRFed's paper-native client-subsampling amplification -- reported as an
    #            a-fortiori "even granting their amplification" row.
    # Skipped on an override run, which is already training at PriRFed's sigma_A.
    if sigma_source == "calibrated":
        try:
            from federated.privacy.prirfed_accountant import compare_accountants
            cmp = compare_accountants(
                C=C, B=B, m_star=m_star, m_max=m_max,
                T=T, local_epochs=local_epochs,
                target_eps=target_eps, target_delta=target_delta,
                n_clients=len(clients),
                client_fraction=float(getattr(config, "fl_client_fraction", 1.0)),
                h=h)
            budget["prirfed"] = {
                "n_clients": cmp.n_clients, "s_clients": cmp.s_clients, "rho": cmp.rho,
                "sigma_A_rho1": cmp.sigma_prirfed,
                "realized_eps_A_rho1": cmp.realized_eps_prirfed,
                "branch_rho1": cmp.prirfed_branch,
                "sigma_ratio_rho1": cmp.sigma_ratio,        # sigma_A(1) / sigma_B
                "sigma_A_rho": cmp.sigma_prirfed_rho,
                "realized_eps_A_rho": cmp.realized_eps_prirfed_rho,
                "branch_rho": cmp.prirfed_branch_rho,
                "sigma_ratio_rho": cmp.sigma_ratio_rho,     # sigma_A(rho) / sigma_B
                "note": ("rho < 1 amplification (their Thm 7) is sound only if "
                         "participation is hidden; under an observable-participation "
                         "threat model rho = 1 is the primary comparison."),
            }
            if verbose:
                print(f"[DP][PriRFed] rho={cmp.rho:.3f} "
                      f"(s={cmp.s_clients}/{cmp.n_clients})  "
                      f"sigma_A(rho=1)={cmp.sigma_prirfed:.4g} "
                      f"(noise tax x{cmp.sigma_ratio:.2f})"
                      + (f"  sigma_A(rho)={cmp.sigma_prirfed_rho:.4g} "
                         f"(x{cmp.sigma_ratio_rho:.2f})"
                         if cmp.sigma_prirfed_rho is not None
                         else "  [full participation: no rho row]"))
        except Exception as e:
            budget["prirfed"] = {"error": f"{type(e).__name__}: {e}"}
            if verbose:
                print(f"[DP][PriRFed] comparison skipped: {type(e).__name__}: {e}")

    if verbose:
        print(f"[DP] m_star={m_star} m_max={m_max} B={B} q={q:.4f} "
              f"tau={tau} n_steps={n_steps}")
        print(f"[DP] C={C:.4g}  sigma={sigma:.4g}  mu0={mu0:.4g}  ->  "
              f"(eps={realized_eps:.4g}, delta={target_delta:.0e}) "
              f"[certified upper bound]")

    return budget