# file: experiments/clip_report.py
"""
Per-dataset clipping-constant report for the DP-RFedProj pipeline.

For each (dataset, model) it builds the real federation (create_fl_clients, same
path as the runner) and reports, for BOTH federation modes:

    full       : classifier head federated + in DP scope  (federate_classifier=True)
    local-fc   : classifier head kept local, excluded from DP (federate_classifier=False)

the global clip constant C = median per-sample federated-grad norm (computed in the
tangent space for the BiMap), plus the downstream privacy quantities that C feeds:

    sigma      : noise std calibrated to (target_eps, target_delta) for that C/n_steps.
                 sigma is linear in C, so sigma_full/sigma_local == C_full/C_local;
                 reporting it gives the ABSOLUTE noise level, not just the ratio.
    mu0        : per-step GDP parameter at the target budget (same for both modes).
    accounting : n_clients, m_star (smallest train size), m_max (largest), q=B/m_star,
                 steps/epoch=ceil(m_max/B), n_steps=epoch_budget*steps/epoch.

C itself is budget-independent; sigma/mu0/n_steps depend on --epoch-budget (set it to
the per-dataset p75 centralized epoch count for a faithful number).  Use
--warmup-source val to compute C off a held-out split (keeps it outside the formal
budget).

Outputs a CSV (clip_report.csv) + a printed table.  One row per (dataset, model, mode).

Example:
  python -m experiments.clip_report \
    --datasets BNCI2014_001 Cho2017 Schirrmeister2017 Weibo2014 PhysionetMI \
    --models spdnet eegnet --batch-size 64 --target-eps 3.0 --epoch-budget 180 \
    --device cpu --output-dir sweeps/clip_report
"""
import argparse
import csv
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from federated.fl_config import FLConfig
from federated.server import create_fl_clients
from federated.privacy.clipping import (
    estimate_global_clip_median, estimate_block_clip_medians,
)
from federated.privacy.accountant import (
    calibrate_sigma, mu0_from_clip, subsampling_rate,
)
from federated.privacy.prirfed_accountant import compare_accountants
from federated.aggregation import (
    projavg_aggregate, rlavg_aggregate, retavg_aggregate, fedavg_aggregate,
    extract_stiefel_matrices_from_model,
)
from geometry.stiefel import retraction, tangent_projection
from models.eegnet import create_eegnet
from models.spdnet import create_spdnet, fix_batch_norm_dtype, SPDNET_AVAILABLE
from data.registry import get_subjects
from utils.reproducibility import set_seed

CRIT = torch.nn.CrossEntropyLoss()


# --------------------------------------------------------------------------- #
def _config(dataset, model, batch_size, subjects, resample, hidden_dim,
            spc, seed, device, epsilon) -> FLConfig:
    data_type = "raw" if model == "eegnet" else "covariance"
    return FLConfig(
        experiment_name="clip_report", run_name=f"{model}_{dataset}",
        dataset=dataset, subjects=subjects, data_type=data_type, task="all_classes",
        cov_estimator="scm", cov_shrinkage=0.0, cov_regularization=0.0,
        model_type=model, spdnet_hidden_dim=hidden_dim, spdnet_dropout=0.0,
        # match run_federated's model build EXACTLY so C (hence sigma) coincide:
        # epsilon is the ReEig floor (--epsilon in run_federated); the other two
        # are run_federated's defaults when --use-batch-norm / --no-trace-normalize
        # are not passed.
        spdnet_epsilon=epsilon, spdnet_use_batch_norm=False,
        spdnet_trace_normalize=True,
        batch_size=batch_size, seed=seed, data_split_seed=seed, device=str(device),
        fl_subjects_per_client=spc, resample=resample,
    )


def _global_model(config, clients, device):
    info = clients[0].info
    seen = set()
    for c in clients:
        seen.update(c.info.get("classes") or range(c.info["n_classes"]))
    n_classes = (max(seen) + 1) if seen else info["n_classes"]
    if config.model_type.lower() == "spdnet":
        gm = create_spdnet(n_classes=n_classes, n_channels=info["n_channels"],
                           seed=config.seed, **config.get_model_params())
        gm.to(device); fix_batch_norm_dtype(gm, device)
    else:
        gm = create_eegnet(n_classes=n_classes, n_channels=info["n_channels"],
                           n_timepoints=info["n_timepoints"],
                           sampling_rate=info["sampling_rate"],
                           **config.get_model_params())
        gm.to(device)
    return gm, info["n_channels"]


def _time_aggregations(model, clients, is_spdnet: bool, *, n_repeat: int = 7,
                       perturb: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Median per-aggregation wall-clock (ms) for each rule, at full participation.

    SPDNet: times projavg / rlavg / retavg on k client BiMap weights placed at a
    small on-Stiefel perturbation of the global weight (so RetAvg's inverse polar
    retraction does representative work rather than the trivial inv(W,W)=0).
    EEGNet: times fedavg on the client state dicts (reported for uniformity; on the
    flat manifold all rules coincide with fedavg, so only this cell is meaningful).

    Returns a dict of {rule: median_ms}; missing rules are omitted.
    """
    import time
    torch.manual_seed(seed)
    k = len(clients)
    state_dicts = [model.state_dict() for _ in range(k)]   # identical is fine for fedavg timing
    weights = [1.0 / k] * k
    out: Dict[str, float] = {}

    def _median_ms(fn) -> float:
        ts = []
        for _ in range(n_repeat):
            t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(ts))

    if not is_spdnet:
        out["fedavg"] = _median_ms(lambda: fedavg_aggregate(state_dicts, weights))
        return out

    # SPDNet: build k perturbed on-Stiefel client matrices around the global W_t.
    base = extract_stiefel_matrices_from_model(model)        # {key: W_t}
    csm = []
    for _ in range(k):
        cm = {}
        for key, W in base.items():
            W = W.detach()
            xi = tangent_projection(W, torch.randn_like(W))
            nrm = xi.norm()
            if float(nrm) > 0:
                xi = xi / nrm
            cm[key] = retraction(W, perturb * xi)
        csm.append(cm)

    out["projavg"] = _median_ms(lambda: projavg_aggregate(csm, state_dicts, weights))
    out["rlavg"] = _median_ms(lambda: rlavg_aggregate(csm, state_dicts, model, weights))
    try:
        out["retavg"] = _median_ms(lambda: retavg_aggregate(csm, state_dicts, model, weights))
    except ValueError:
        out["retavg"] = float("nan")     # perturbation outside well-posed nbhd (rare)
    return out


def _build_and_estimate(dataset, model, args, device, seed):
    """One seed: build the real federation, return (C_full, C_local, gm, clients,
    n_channels, sizes).  C is the median per-sample federated-grad norm on the
    warmup split (val by default), full vs local-FC scope.
    """
    subjects = args.subjects or get_subjects(dataset)
    if args.max_subjects:
        subjects = subjects[: args.max_subjects]
    cfg = _config(dataset, model, args.batch_size, subjects, args.resample,
                  args.hidden_dim, args.subjects_per_client, seed, device, args.epsilon)
    set_seed(seed)
    clients = create_fl_clients(dataset_name=dataset, all_subjects=subjects,
                                subjects_per_client=args.subjects_per_client,
                                config=cfg, device=device, verbose=False)
    gm, n_channels = _global_model(cfg, clients, device)
    for c in clients:
        c.set_model(gm)
    # `dropout` MUST match DP training (config.dp_dropout_active, default True).
    # eval() silently turns nn.Dropout into the identity, so a C measured without it
    # is ~40% BELOW the per-sample gradient norms EEGNet actually produces during the
    # DP pass -- every sample would then be over-clipped.  A no-op for SPDNet
    # (spdnet_dropout=0.0 above), so this only moves the EEGNet rows.
    drop = bool(args.dp_dropout)
    C_full = estimate_global_clip_median(clients, gm, CRIT, device,
                                         federate_classifier=True,
                                         source=args.warmup_source, dropout=drop)
    C_local = estimate_global_clip_median(clients, gm, CRIT, device,
                                          federate_classifier=False,
                                          source=args.warmup_source, dropout=drop)
    # Per-block ({trunk, head}) clips: what setup_dp ACTUALLY applies when
    # config.dp_per_block_clip is on.  Reported alongside the joint C so the preview
    # is faithful to the sweep; sigma is then calibrated at C_eff = sqrt(G), not at C.
    blocks_full = blocks_local = None
    if args.dp_per_block:
        blocks_full = estimate_block_clip_medians(
            clients, gm, CRIT, device, federate_classifier=True, per_block=True,
            source=args.warmup_source, dropout=drop)
        blocks_local = estimate_block_clip_medians(
            clients, gm, CRIT, device, federate_classifier=False, per_block=True,
            source=args.warmup_source, dropout=drop)
    sizes = [c.n_samples for c in clients]
    return C_full, C_local, gm, clients, n_channels, sizes, blocks_full, blocks_local


def _rows_for(dataset, model, args, device) -> List[Dict[str, Any]]:
    seeds = args.seeds if args.seeds else [args.seed]
    print(f"\n### {dataset} / {model}: seeds={seeds}, warmup={args.warmup_source}")

    # --- estimate C PER SEED (both modes); calibrate sigma PER SEED from that
    #     single-seed C_s, exactly as setup_dp does inside each run_federated run.
    #     We then report mean+-std over seeds (NOT C-averaged-then-calibrated), so
    #     clip_report predicts the per-seed dp_budget of the actual FL runs. ---
    per_seed = []                       # list of (seed, C_full, C_local, blk_f, blk_l)
    gm0 = clients0 = None
    n_channels = sizes = None
    for i, s in enumerate(seeds):
        (Cf, Cl, gm, clients, nch, szs,
         bf, bl) = _build_and_estimate(dataset, model, args, device, s)
        if i == 0:                      # timing + sizes are seed-invariant in what matters
            gm0, clients0, n_channels, sizes = gm, clients, nch, szs
        per_seed.append((s, Cf, Cl, bf, bl))
        extra = ""
        if bf:
            extra = "  blocks_full={" + " ".join(f"{k}={v:.4f}" for k, v in sorted(bf.items())) + "}"
        print(f"    seed {s}: C_full={Cf:.4f}  C_local={Cl:.4f}{extra}")

    B = args.batch_size
    m_star, m_max = min(sizes), max(sizes)
    q = subsampling_rate(B, m_star)
    steps_per_epoch = int(math.ceil(m_max / B))
    n_steps = args.epoch_budget * steps_per_epoch

    # PriRFed's Theorem-7 tax depends on the number of ROUNDS T (not just the
    # product T*E_local = epoch_budget), so split epoch_budget into (T, E_local).
    T_rounds = args.fl_rounds
    if args.epoch_budget % T_rounds != 0:
        raise ValueError(
            f"--epoch-budget ({args.epoch_budget}) must be divisible by --fl-rounds "
            f"({T_rounds}) so local_epochs = epoch_budget/T is an integer.")
    local_epochs = args.epoch_budget // T_rounds

    # per-aggregation wall-clock (sub-task 3), once per (dataset, model); seed-invariant
    is_spd = (model == "spdnet")
    agg_ms = _time_aggregations(gm0, clients0, is_spd, seed=seeds[0])

    rows = []
    for mode, ci in (("full", 1), ("local-fc", 2)):
        # PER-SEED calibration: one compare_accountants per seed at that seed's C_s.
        Cs, sigB, sigA, epsB, taxes = [], [], [], [], []
        sigA_rho, taxes_rho = [], []          # rho<1 (paper-native amplified)
        branch = ""; branch_rho = ""; rho_val = 1.0; s_sel = len(clients0)
        blk_seed = []
        for (s, Cf, Cl, bf, bl) in per_seed:
            C_s = Cf if ci == 1 else Cl
            blk = (bf if ci == 1 else bl) if args.dp_per_block else None
            # In per-block mode the accountant is fed the WHITENED pair: sigma_g = C_g*s
            # collapses mu0 = (2/B) sqrt(sum_g (C_g/sigma_g)^2) to 2*sqrt(G)/(B*s), i.e.
            # mu0_from_clip(C_eff = sqrt(G), B, s).  So calibrate at C_eff, NOT at C_s --
            # otherwise the previewed sigma is not the s the run will use.
            C_acc = math.sqrt(len(blk)) if blk else C_s
            blk_seed.append(blk)
            cmp = compare_accountants(
                C=C_acc, B=B, m_star=m_star, m_max=m_max,
                T=T_rounds, local_epochs=local_epochs,
                target_eps=args.target_eps, target_delta=args.target_delta,
                n_clients=len(clients0), client_fraction=args.client_fraction,
                h=args.dp_accountant_h)
            Cs.append(C_s); sigB.append(cmp.sigma_ours); sigA.append(cmp.sigma_prirfed)
            epsB.append(cmp.realized_eps_ours); taxes.append(cmp.sigma_ratio)
            branch = cmp.prirfed_branch
            rho_val = cmp.rho; s_sel = cmp.s_clients
            if cmp.sigma_prirfed_rho is not None:
                sigA_rho.append(cmp.sigma_prirfed_rho); taxes_rho.append(cmp.sigma_ratio_rho)
                branch_rho = cmp.prirfed_branch_rho

        C_mean, C_std = float(np.mean(Cs)), float(np.std(Cs))
        sigB_mean, sigB_std = float(np.mean(sigB)), float(np.std(sigB))
        sigA_mean, sigA_std = float(np.mean(sigA)), float(np.std(sigA))
        eps_mean = float(np.mean(epsB))
        tax_mean = float(np.mean(taxes))        # ~constant across seeds (cancels C)
        mu0_mean = mu0_from_clip(C_mean, B, sigB_mean)
        # rho<1 (paper-native amplified) aggregates; empty at full participation
        has_rho = len(sigA_rho) > 0
        sigA_rho_mean = float(np.mean(sigA_rho)) if has_rho else float("nan")
        sigA_rho_std  = float(np.std(sigA_rho))  if has_rho else float("nan")
        tax_rho_mean  = float(np.mean(taxes_rho)) if has_rho else float("nan")

        # sigma_g = C_g * s : the noise ACTUALLY added to block g.
        blk_row: Dict[str, Any] = {}
        if args.dp_per_block and blk_seed and blk_seed[0]:
            keys = sorted(blk_seed[0])
            for k in keys:
                cg = float(np.mean([b[k] for b in blk_seed]))
                blk_row[f"C_{k}"] = round(cg, 4)
                blk_row[f"sigma_{k}"] = round(cg * sigB_mean, 4)
            blk_row["n_blocks"] = len(keys)
            blk_row["C_eff"] = round(math.sqrt(len(keys)), 4)

        rows.append({
            "dataset": dataset, "model": model, "mode": mode,
            "per_block": int(bool(args.dp_per_block)),
            "dp_dropout": int(bool(args.dp_dropout)),
            **blk_row,
            "n_clients": len(clients0), "n_channels": n_channels,
            "hidden_dim": getattr(gm0, "hidden_dim", ""),
            "n_seeds": len(seeds), "seeds": ",".join(str(s) for s in seeds),
            # mean +- std over PER-SEED calibrations (matches run_federated dp_budget)
            "C": round(C_mean, 4), "C_std": round(C_std, 4),
            "sigma": round(sigB_mean, 4), "sigma_std": round(sigB_std, 4),
            "mu0": round(mu0_mean, 5),
            "realized_eps": round(eps_mean, 4), "delta": args.target_delta,
            # --- PriRFed-native comparison columns (full participation) ---
            "sigma_prirfed": round(sigA_mean, 4),
            "sigma_prirfed_std": round(sigA_std, 4),
            "sigma_ratio": round(tax_mean, 4),    # accounting tax at rho=1 (>=1; ==1 at T=1)
            "prirfed_branch": branch,
            # --- PriRFed rho<1 (paper-native amplified; a-fortiori; NaN if full) ---
            "rho": round(rho_val, 4), "s_clients": s_sel, "N_clients": len(clients0),
            "sigma_prirfed_rho": round(sigA_rho_mean, 4),
            "sigma_prirfed_rho_std": round(sigA_rho_std, 4),
            "sigma_ratio_rho": round(tax_rho_mean, 4),   # tax at rho=s/N
            "prirfed_branch_rho": branch_rho,
            # per-seed detail, to line up against individual fl_results.json budgets
            "C_per_seed": ",".join(f"{c:.4f}" for c in Cs),
            "sigma_per_seed": ",".join(f"{x:.4f}" for x in sigB),
            "sigma_prirfed_per_seed": ",".join(f"{x:.4f}" for x in sigA),
            "sigma_prirfed_rho_per_seed": ",".join(f"{x:.4f}" for x in sigA_rho),
            # --- aggregation wall-clock (ms), separable geometry tax ---
            "agg_projavg_ms": round(agg_ms.get("projavg", float("nan")), 4),
            "agg_rlavg_ms": round(agg_ms.get("rlavg", float("nan")), 4),
            "agg_retavg_ms": round(agg_ms.get("retavg", float("nan")), 4),
            "agg_fedavg_ms": round(agg_ms.get("fedavg", float("nan")), 4),
            "m_star": m_star, "m_max": m_max, "q": round(q, 4),
            "steps_per_epoch": steps_per_epoch, "n_steps": n_steps,
            "epoch_budget": args.epoch_budget, "T_rounds": T_rounds,
            "local_epochs": local_epochs, "batch_size": B,
            "warmup_source": args.warmup_source,
        })
    # ratio line for the log
    Cf = rows[0]["C"]; Cl = rows[1]["C"]
    print(f"    {dataset}/{model}: C_full={Cf:.3f}+-{rows[0]['C_std']:.3f}  "
          f"C_local={Cl:.3f}+-{rows[1]['C_std']:.3f}  "
          f"ratio={Cf/max(Cl,1e-12):.2f}x  | sigma(full) {rows[0]['sigma']:.3f}+-{rows[0]['sigma_std']:.3f} "
          f"(m*={m_star}, q={q:.3f}, n_steps={n_steps})")
    print(f"      PriRFed tax (full mode): sigma_ours={rows[0]['sigma']:.3f}+-{rows[0]['sigma_std']:.3f} "
          f"sigma_prirfed(rho=1)={rows[0]['sigma_prirfed']:.3f}+-{rows[0]['sigma_prirfed_std']:.3f} "
          f"ratio={rows[0]['sigma_ratio']:.2f}x [{rows[0]['prirfed_branch']}] "
          f"(T={T_rounds}, E_local={local_epochs})")
    if rows[0].get("rho", 1.0) < 1.0:
        import math as _m
        _sr = rows[0]["sigma_prirfed_rho"]
        _extra = ("" if (_sr is None or (isinstance(_sr, float) and _m.isnan(_sr)))
                  else f"sigma_prirfed(rho={rows[0]['rho']:.3f})={_sr:.3f} "
                       f"ratio={rows[0]['sigma_ratio_rho']:.2f}x [{rows[0]['prirfed_branch_rho']}]")
        print(f"      PriRFed amplified (paper-native, a-fortiori): "
              f"s={rows[0]['s_clients']}/{rows[0]['N_clients']}  {_extra}")
    print(f"      per-seed sigma (full): {rows[0]['sigma_per_seed']}  "
          f"(match these against each run's dp_budget)")
    if is_spd:
        print(f"      aggregation ms: projavg={agg_ms.get('projavg', float('nan')):.3f} "
              f"rlavg={agg_ms.get('rlavg', float('nan')):.3f} "
              f"retavg={agg_ms.get('retavg', float('nan')):.3f}  "
              f"(inverse-retraction overhead)")
    else:
        print(f"      aggregation ms: fedavg={agg_ms.get('fedavg', float('nan')):.3f} "
              f"(flat manifold: all rules == fedavg)")
    return rows


# --------------------------------------------------------------------------- #
def _tax_vs_T_rows(dataset, model, args, device) -> List[Dict[str, Any]]:
    """Sweep T and record the PriRFed/DP-FedRie noise tax sigma_A/sigma_B.

    Computed at BOTH clips (C_full and C_local): the tax is C-invariant (C cancels
    in sigma_A/sigma_B), so tax_full == tax_local is a built-in correctness check;
    the ABSOLUTE sigmas differ and are emitted too (local-FC's smaller C lowers
    both methods' noise equally).  Default 'fixed-total' holds T*tau = n_total so
    DP-FedRie's sigma_B is constant across the curve (it composes all n_total steps
    identically) and only sigma_A moves -- isolating round-composition granularity.
    """
    from federated.privacy.accountant import calibrate_sigma
    from federated.privacy.prirfed_accountant import calibrate_sigma_prirfed

    seeds = args.seeds if args.seeds else [args.seed]
    # seed-averaged clips (tax is C-invariant; absolute sigma uses the mean clip)
    Cf_s, Cl_s, sizes = [], [], None
    for i, s in enumerate(seeds):
        Cf, Cl, _gm, _cl, _nch, szs, _bf, _bl = _build_and_estimate(
            dataset, model, args, device, s)
        Cf_s.append(Cf); Cl_s.append(Cl)
        if i == 0:
            sizes = szs
    C_full = float(np.mean(Cf_s)); C_local = float(np.mean(Cl_s))
    B = args.batch_size
    m_star, m_max = min(sizes), max(sizes)
    steps_per_epoch = int(math.ceil(m_max / B))
    n_total = args.epoch_budget * steps_per_epoch     # fixed-total budget
    h = args.dp_accountant_h
    print(f"\n### tax-vs-T {dataset}/{model}: C_full={C_full:.3f} C_local={C_local:.3f} "
          f"mode={args.tax_vs_t_mode} n_total={n_total} (m*={m_star})")

    rows = []
    # In fixed-total mode sigma_B depends only on n_steps=n_total (const) -> cache.
    sigB_cache: Dict[Tuple[int, float], float] = {}
    for T in args.tax_t_grid:
        if args.tax_vs_t_mode == "fixed-total":
            tau = max(1, int(round(n_total / T)))
            n_steps = T * tau
        else:                                          # fixed-tau: tau pinned, n grows
            tau = max(1, int(round(n_total / args.fl_rounds)))   # tau from the real run
            n_steps = T * tau
        for clip_name, C in (("full", C_full), ("local", C_local)):
            key = (n_steps, C)
            if key not in sigB_cache:
                sB, _ = calibrate_sigma(
                    C=C, B=B, m_star=m_star, n_steps=n_steps,
                    target_eps=args.target_eps, target_delta=args.target_delta,
                    h=h)
                sigB_cache[key] = sB
            sigB = sigB_cache[key]
            try:
                sigA, _eA, info = calibrate_sigma_prirfed(
                    C=C, B=B, m_star=m_star, tau=tau, T=T,
                    target_eps=args.target_eps, target_delta=args.target_delta,
                    h=h)
                branch = info["branch"]
            except ValueError:
                # Thm-7 tax exceeds the sigma_hi_cap (1e9): noise required is
                # astronomically large -> record as off-chart rather than crash.
                sigA, branch = float("inf"), "off-chart"
            tax = sigA / sigB if (sigB > 0 and math.isfinite(sigA)) else float("inf")
            rows.append({
                "dataset": dataset, "model": model, "clip": clip_name,
                "T": T, "tau": tau, "n_steps": n_steps,
                "C": round(C, 4), "sigma_B": round(sigB, 4),
                "sigma_A": (round(sigA, 4) if math.isfinite(sigA) else "inf"),
                "tax": (round(tax, 4) if math.isfinite(tax) else "inf"),
                "branch": branch, "mode": args.tax_vs_t_mode,
                "target_eps": args.target_eps, "target_delta": args.target_delta,
                "m_star": m_star, "batch_size": B,
            })
        rf = rows[-2]; rl = rows[-1]   # full, local for this T
        _tf = rf['tax'] if isinstance(rf['tax'], float) else float('inf')
        _tl = rl['tax'] if isinstance(rl['tax'], float) else float('inf')
        _match = (math.isinf(_tf) and math.isinf(_tl)) or abs(_tf - _tl) < 1e-2
        print(f"  T={T:<4} tau={rf['tau']:<4} | full: sigma_B={rf['sigma_B']:.2f} "
              f"sigma_A={rf['sigma_A']} tax={rf['tax']} | "
              f"local: tax={rl['tax']} [{rf['branch']}] "
              f"{'(tax match OK)' if _match else '(TAX MISMATCH!)'}")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+",
                   default=["BNCI2014_001", "Cho2017", "Schirrmeister2017",
                            "Weibo2014", "PhysionetMI"])
    p.add_argument("--models", nargs="+", default=["spdnet", "eegnet"],
                   choices=["spdnet", "eegnet"])
    p.add_argument("--subjects", type=int, nargs="+", default=None,
                   help="override subjects (applied to every dataset); default = all")
    p.add_argument("--max-subjects", type=int, default=None,
                   help="cap subjects per dataset (speeds up Cho2017/PhysionetMI)")
    p.add_argument("--subjects-per-client", type=int, default=1)
    p.add_argument("--client-fraction", type=float, default=1.0,
                   help="s/N participation for the PriRFed rho<1 (paper-native, "
                        "amplified) comparison column. 1.0 = full participation "
                        "(rho=1 only). Must match the federated run's fraction.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--resample", type=float, default=128.0)
    p.add_argument("--hidden-dim", type=int, default=None,
                   help="SPDNet BiMap dim; default = create_spdnet default (n_channels//2)")
    p.add_argument("--epsilon", type=float, default=1e-4,
                   help="SPDNet ReEig floor; MUST match run_federated's --epsilon "
                        "(e.g. 8e-5) so C and sigma coincide. Default 1e-4 = create_spdnet default.")
    p.add_argument("--target-eps", type=float, default=3.0)
    p.add_argument("--target-delta", type=float, default=1e-5)
    p.add_argument("--epoch-budget", type=int, default=180,
                   help="T*E_local for n_steps -> sigma (set to the per-dataset "
                        "median centralized epoch count for a faithful sigma)")
    p.add_argument("--fl-rounds", type=int, default=30,
                   help="number of communication rounds T (PriRFed's Theorem-7 tax "
                        "depends on T, not just epoch_budget=T*E_local). Must divide "
                        "epoch_budget; local_epochs = epoch_budget // fl_rounds.")
    p.add_argument("--dp-accountant-bound", type=str, default="upper",
                   choices=["upper", "exact"],
                   help="DEPRECATED, accepted and IGNORED. The per-step profile is now "
                        "closed form and the composed PLD provably dominates it, so the "
                        "reported eps is ALWAYS a certified upper bound.")
    p.add_argument("--dp-accountant-h", type=float, default=0.01,
                   help="accountant privacy-loss lattice spacing. Refined internally to "
                        "min(h, mu0/40) -- the slack is O(h) PER STEP and accumulates over "
                        "the composition, so it must scale with mu0. Leave at 0.01.")
    p.add_argument("--dp-per-block", action="store_true",
                   help="report the per-block {trunk, head} clips C_g and the noise "
                        "sigma_g = C_g*s that setup_dp actually applies, calibrating s at "
                        "C_eff=sqrt(G). MUST match federated.sh DP_PER_BLOCK, or the "
                        "previewed sigma is not the sigma you train with.")
    p.add_argument("--no-dp-dropout", dest="dp_dropout", action="store_false",
                   help="measure C with dropout DISABLED (the pre-fix behaviour). Only for "
                        "reproducing old reports: C would then be ~40%% below the per-sample "
                        "norms EEGNet actually produces during the DP pass.")
    p.set_defaults(dp_dropout=True)
    p.add_argument("--warmup-source", type=str, default="train",
                   choices=["train", "val", "test"])
    p.add_argument("--seed", type=int, default=42,
                   help="single-seed fallback when --seeds is not given")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="estimate C over these seeds and average the median clip, "
                        "then calibrate sigma ONCE from C_bar (e.g. --seeds 42 7 123). "
                        "Falls back to [--seed] if omitted (single-seed, fast).")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--output-dir", type=str, default="sweeps/clip_report")
    # --- tax-vs-T sweep (PriRFed Theorem-7 noise tax as a function of rounds) ---
    p.add_argument("--tax-vs-t", action="store_true",
                   help="instead of the per-mode report, sweep T and emit the "
                        "sigma_A/sigma_B tax curve (at both C_full and C_local).")
    p.add_argument("--tax-t-grid", type=int, nargs="+",
                   default=[1, 2, 4, 8, 16, 32, 64, 100, 150, 200, 252, 300, 400],
                   help="T values for the tax curve (covers PriRFed's 100-400 regime).")
    p.add_argument("--tax-vs-t-mode", type=str, default="fixed-total",
                   choices=["fixed-total", "fixed-tau"],
                   help="'fixed-total': hold T*tau=n_total (isolates round-composition; "
                        "sigma_B constant). 'fixed-tau': pin tau, n_steps grows with T.")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    csv_name = "tax_vs_T.csv" if args.tax_vs_t else "clip_report.csv"
    csv_path = os.path.join(args.output_dir, csv_name)
    rows_fn = _tax_vs_T_rows if args.tax_vs_t else _rows_for

    all_rows: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        for model in args.models:
            if model == "spdnet" and not SPDNET_AVAILABLE:
                print(f"[skip] {dataset}/spdnet: yetanotherspdnet not importable")
                continue
            try:
                all_rows.extend(rows_fn(dataset, model, args, device))
            except Exception as e:  # record and continue the report
                import traceback; traceback.print_exc()
                print(f"[FAILED] {dataset}/{model}: {e}")
            # checkpoint after each (dataset, model) so a crash keeps progress
            if all_rows:
                with open(csv_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
                    w.writeheader(); w.writerows(all_rows)

    # final table
    if args.tax_vs_t:
        print("\n" + "=" * 96)
        print(f"  PriRFed Theorem-7 NOISE TAX vs T  (target eps={args.target_eps}, "
              f"delta={args.target_delta}, mode={args.tax_vs_t_mode})")
        print("  tax = sigma_A(PriRFed Thm7) / sigma_B(DP-FedRie exact f-DP); ==1 at T=1; "
              "C-invariant (full==local)")
        print("-" * 96)
        print(f"  {'dataset':16}{'model':7}{'clip':7}{'T':>5}{'tau':>5}{'sigma_B':>9}"
              f"{'sigma_A':>10}{'tax':>9}{'branch':>10}")
        for r in all_rows:
            _sa = f"{r['sigma_A']:.2f}" if isinstance(r['sigma_A'], float) else str(r['sigma_A'])
            _tx = f"{r['tax']:.2f}" if isinstance(r['tax'], float) else str(r['tax'])
            print(f"  {r['dataset']:16}{r['model']:7}{r['clip']:7}{r['T']:>5}{r['tau']:>5}"
                  f"{r['sigma_B']:>9.2f}{_sa:>10}{_tx:>9}{r['branch']:>10}")
        print("=" * 96)
        print(f"CSV: {csv_path}")
        return

    print("\n" + "=" * 128)
    print(f"  CLIP-CONSTANT + PriRFed COMPARISON  (target eps={args.target_eps}, "
          f"delta={args.target_delta}, B={args.batch_size}, "
          f"epoch_budget={args.epoch_budget}, T={args.fl_rounds}, bound={args.dp_accountant_bound})")
    print("  sigma = DP-FedRie (shared accountant, sigma_B);  sigma_P = PriRFed Thm 7 "
          "(sigma_A);  tax = sigma_A/sigma_B (==1 at T=1)")
    print("-" * 128)
    print(f"  {'dataset':16}{'model':7}{'mode':9}{'C':>8}{'C_std':>7}{'sigma':>8}{'s_std':>7}{'sigma_P':>9}"
          f"{'tax':>6}{'eps':>6}{'q':>7}{'agg_proj':>9}{'agg_rl':>8}{'agg_ret':>8}{'agg_fed':>8}")
    for r in all_rows:
        print(f"  {r['dataset']:16}{r['model']:7}{r['mode']:9}{r['C']:>8.3f}{r.get('C_std',0.0):>7.3f}"
              f"{r['sigma']:>8.3f}{r.get('sigma_std',0.0):>7.3f}{r['sigma_prirfed']:>9.3f}{r['sigma_ratio']:>6.2f}"
              f"{r['realized_eps']:>6.2f}{r['q']:>7.3f}"
              f"{r['agg_projavg_ms']:>9.3f}{r['agg_rlavg_ms']:>8.3f}"
              f"{r['agg_retavg_ms']:>8.3f}{r['agg_fedavg_ms']:>8.3f}")
    print("=" * 128)
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()