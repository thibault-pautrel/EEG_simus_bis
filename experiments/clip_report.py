# file: experiments/clip_report.py
"""
Clip-constant and privacy-budget preview for the DP-RFedProj sweep.

For each (dataset, model) this builds the REAL federation -- same create_fl_clients path
as the runner -- and reports, for both federation scopes:

    full       classifier head federated and inside the DP scope
    local-fc   classifier head kept local and excluded from DP

the clip constant C (the pooled median per-sample federated gradient norm, computed in
the TANGENT space for the BiMap), and everything C feeds:

    sigma        noise std calibrated to (target_eps, target_delta) at that C and n_steps.
                 sigma is LINEAR in C, so sigma_full / sigma_local == C_full / C_local;
                 reporting it gives the absolute noise level, not just the ratio.
    mu0          per-step GDP parameter 2C/(B*sigma) at the target budget.
    sigma_P, tax PriRFed's Theorem-7 sigma_A and the accounting tax sigma_A / sigma_B.
                 The tax is C-INVARIANT (C cancels), so tax_full == tax_local is a
                 built-in correctness check on the whole pipeline.
    agg_*_ms     per-aggregation wall-clock, isolating RetAvg's inverse-retraction cost.

C is budget-independent; sigma, mu0 and n_steps depend on --epoch-budget and --fl-rounds.
Set --epoch-budget to the per-dataset centralized epoch count for a faithful sigma, and
--fl-rounds to the T you will actually run (PriRFed's tax depends on the number of ROUNDS,
not just on T * local_epochs).

USE --warmup-source val.  C is data-dependent, so measuring it on the training records
would be an unaccounted release; the held-out split is treated as public calibration data,
which is what keeps C outside the formal budget.  This mirrors setup_dp's default.

The reported sigma is the sigma the run will actually train with: setup_dp calibrates at
the real C, exactly as this script does.  If you intend to run --dp-sigma-override, take
sigma_P from here -- it is a real sigma, on the same scale as C.

Example:
  python -m experiments.clip_report \
    --datasets BNCI2014_001 Cho2017 Schirrmeister2017 Weibo2014 \
    --models spdnet eegnet --batch-size 64 --target-eps 3.0 \
    --epoch-budget 180 --fl-rounds 30 --warmup-source val \
    --device cpu --output-dir sweeps/clip_report
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from data.registry import get_subjects
from federated.aggregation import (
    extract_stiefel_matrices_from_model,
    fedavg_aggregate,
    projavg_aggregate,
    retavg_aggregate,
    rlavg_aggregate,
)
from federated.fl_config import FLConfig
from federated.privacy.accountant import (
    calibrate_sigma, mu0_from_clip, subsampling_rate,
)
from federated.privacy.clipping import estimate_global_clip_median
from federated.privacy.prirfed_accountant import (
    calibrate_sigma_prirfed, compare_accountants,
)
from federated.server import create_fl_clients
from geometry.stiefel import retraction, tangent_projection
from models.eegnet import create_eegnet
from models.spdnet import SPDNET_AVAILABLE, create_spdnet, fix_batch_norm_dtype
from utils.reproducibility import set_seed

CRIT = torch.nn.CrossEntropyLoss()


# --------------------------------------------------------------------------- #
#  Federation, built exactly as the runner builds it
# --------------------------------------------------------------------------- #
def _config(dataset, model, args, subjects, seed, device) -> FLConfig:
    """An FLConfig matching run_federated_experiment's model build EXACTLY.

    If any of these drift from the runner's defaults, the previewed C -- and hence the
    previewed sigma -- is not the one the run will use.
    """
    return FLConfig(
        experiment_name="clip_report", run_name=f"{model}_{dataset}",
        dataset=dataset, subjects=subjects, task="all_classes",
        data_type=("raw" if model == "eegnet" else "covariance"),
        cov_estimator="scm", cov_shrinkage=0.0, cov_regularization=0.0,
        model_type=model,
        spdnet_hidden_dim=args.hidden_dim,
        spdnet_epsilon=args.epsilon,
        spdnet_use_batch_norm=False,
        spdnet_trace_normalize=True,
        batch_size=args.batch_size,
        seed=seed, data_split_seed=seed, device=str(device),
        fl_subjects_per_client=args.subjects_per_client,
        resample=args.resample,
    )


def _global_model(config: FLConfig, clients, device) -> Tuple[torch.nn.Module, int]:
    info = clients[0].info
    seen = set()
    for c in clients:
        seen.update(c.info.get("classes") or range(c.info["n_classes"]))
    n_classes = (max(seen) + 1) if seen else info["n_classes"]

    if config.model_type.lower() == "spdnet":
        model = create_spdnet(n_classes=n_classes, n_channels=info["n_channels"],
                              seed=config.seed, **config.get_model_params())
        model.to(device)
        fix_batch_norm_dtype(model, device)
    else:
        model = create_eegnet(n_classes=n_classes, n_channels=info["n_channels"],
                              n_timepoints=info["n_timepoints"],
                              sampling_rate=info["sampling_rate"],
                              **config.get_model_params())
        model.to(device)
    return model, info["n_channels"]


def _build_and_estimate(dataset, model, args, device, seed):
    """One seed: build the federation and measure C in both scopes.

    Dropout is left ACTIVE while measuring, matching the DP pass: eval() would turn
    nn.Dropout into the identity, and dropout fattens the per-sample gradient-norm
    distribution, so a C measured without it sits well below the norms EEGNet actually
    produces during training and would over-clip nearly every sample.  A no-op for
    SPDNet, which has no dropout at all.
    """
    subjects = args.subjects or get_subjects(dataset)
    if args.max_subjects:
        subjects = subjects[:args.max_subjects]

    config = _config(dataset, model, args, subjects, seed, device)
    set_seed(seed)
    clients = create_fl_clients(dataset_name=dataset, all_subjects=subjects,
                                subjects_per_client=args.subjects_per_client,
                                config=config, device=device, verbose=False)
    global_model, n_channels = _global_model(config, clients, device)
    for c in clients:
        c.set_model(global_model)

    C_full = estimate_global_clip_median(
        clients, global_model, CRIT, device, federate_classifier=True,
        source=args.warmup_source, dropout=True)
    C_local = estimate_global_clip_median(
        clients, global_model, CRIT, device, federate_classifier=False,
        source=args.warmup_source, dropout=True)

    sizes = [c.n_samples for c in clients]
    return C_full, C_local, global_model, clients, n_channels, sizes


# --------------------------------------------------------------------------- #
#  Aggregation wall-clock
# --------------------------------------------------------------------------- #
def _time_aggregations(model, clients, is_spdnet: bool, *, n_repeat: int = 7,
                       perturb: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Median per-aggregation wall-clock (ms) per rule, at full participation.

    SPDNet: the client BiMap weights are placed at a small ON-Stiefel perturbation of the
    global weight, so RetAvg's inverse polar retraction does representative work rather
    than the trivial R^-1(W, W) = 0.
    EEGNet: only fedavg is meaningful (on a flat manifold the rules coincide).
    """
    import time

    torch.manual_seed(seed)
    k = len(clients)
    state_dicts = [model.state_dict() for _ in range(k)]
    weights = [1.0 / k] * k
    out: Dict[str, float] = {}

    def _median_ms(fn) -> float:
        times = []
        for _ in range(n_repeat):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(times))

    if not is_spdnet:
        out["fedavg"] = _median_ms(lambda: fedavg_aggregate(state_dicts, weights))
        return out

    base = extract_stiefel_matrices_from_model(model)
    client_matrices = []
    for _ in range(k):
        cm = {}
        for key, W in base.items():
            W = W.detach()
            xi = tangent_projection(W, torch.randn_like(W))
            norm = xi.norm()
            if float(norm) > 0:
                xi = xi / norm
            cm[key] = retraction(W, perturb * xi)
        client_matrices.append(cm)

    out["projavg"] = _median_ms(
        lambda: projavg_aggregate(client_matrices, state_dicts, weights))
    out["rlavg"] = _median_ms(
        lambda: rlavg_aggregate(client_matrices, state_dicts, model, weights))
    try:
        out["retavg"] = _median_ms(
            lambda: retavg_aggregate(client_matrices, state_dicts, model, weights))
    except ValueError:
        out["retavg"] = float("nan")     # perturbation outside the well-posed neighbourhood
    return out


# --------------------------------------------------------------------------- #
#  Main report: one row per (dataset, model, scope)
# --------------------------------------------------------------------------- #
def _rows_for(dataset, model, args, device) -> List[Dict[str, Any]]:
    seeds = args.seeds or [args.seed]
    print(f"\n### {dataset} / {model}: seeds={seeds}, warmup={args.warmup_source}")

    # C is estimated PER SEED and sigma calibrated PER SEED from that seed's C, exactly
    # as setup_dp does inside each federated run.  We then report mean +- std over seeds,
    # NOT the sigma of the averaged C -- so these numbers predict the per-seed dp_budget
    # of the actual runs and can be diffed against them.
    per_seed = []
    model0 = clients0 = None
    n_channels = sizes = None
    for i, seed in enumerate(seeds):
        C_full, C_local, gm, clients, nch, szs = _build_and_estimate(
            dataset, model, args, device, seed)
        if i == 0:
            model0, clients0, n_channels, sizes = gm, clients, nch, szs
        per_seed.append((seed, C_full, C_local))
        print(f"    seed {seed}: C_full={C_full:.4f}  C_local={C_local:.4f}")

    B = args.batch_size
    m_star, m_max = min(sizes), max(sizes)
    q = subsampling_rate(B, m_star)
    steps_per_epoch = int(math.ceil(m_max / B))
    n_steps = args.epoch_budget * steps_per_epoch

    T_rounds = args.fl_rounds
    if args.epoch_budget % T_rounds != 0:
        raise ValueError(
            f"--epoch-budget ({args.epoch_budget}) must be divisible by --fl-rounds "
            f"({T_rounds}) so local_epochs = epoch_budget / T is an integer.")
    local_epochs = args.epoch_budget // T_rounds

    is_spdnet = (model == "spdnet")
    agg_ms = _time_aggregations(model0, clients0, is_spdnet, seed=seeds[0])

    rows: List[Dict[str, Any]] = []
    for scope, index in (("full", 1), ("local-fc", 2)):
        Cs, sigma_B, sigma_A, eps_B, taxes = [], [], [], [], []
        sigma_A_rho, taxes_rho = [], []
        branch = branch_rho = ""
        rho = 1.0
        s_clients = len(clients0)

        for (seed, C_full, C_local) in per_seed:
            C = C_full if index == 1 else C_local
            # Calibrated at the REAL C -- the same call setup_dp makes -- so the sigma
            # printed here is the sigma the run trains with.
            cmp = compare_accountants(
                C=C, B=B, m_star=m_star, m_max=m_max,
                T=T_rounds, local_epochs=local_epochs,
                target_eps=args.target_eps, target_delta=args.target_delta,
                n_clients=len(clients0), client_fraction=args.client_fraction,
                h=args.dp_accountant_h)

            Cs.append(C)
            sigma_B.append(cmp.sigma_ours)
            sigma_A.append(cmp.sigma_prirfed)
            eps_B.append(cmp.realized_eps_ours)
            taxes.append(cmp.sigma_ratio)
            branch = cmp.prirfed_branch
            rho, s_clients = cmp.rho, cmp.s_clients
            if cmp.sigma_prirfed_rho is not None:
                sigma_A_rho.append(cmp.sigma_prirfed_rho)
                taxes_rho.append(cmp.sigma_ratio_rho)
                branch_rho = cmp.prirfed_branch_rho

        C_mean, C_std = float(np.mean(Cs)), float(np.std(Cs))
        sB_mean, sB_std = float(np.mean(sigma_B)), float(np.std(sigma_B))
        sA_mean, sA_std = float(np.mean(sigma_A)), float(np.std(sigma_A))
        has_rho = bool(sigma_A_rho)

        rows.append({
            "dataset": dataset, "model": model, "scope": scope,
            "n_clients": len(clients0), "n_channels": n_channels,
            "hidden_dim": getattr(model0, "hidden_dim", ""),
            "n_seeds": len(seeds), "seeds": ",".join(str(s) for s in seeds),
            # mean +- std over PER-SEED calibrations (matches each run's dp_budget)
            "C": round(C_mean, 4), "C_std": round(C_std, 4),
            "sigma": round(sB_mean, 4), "sigma_std": round(sB_std, 4),
            "mu0": round(mu0_from_clip(C_mean, B, sB_mean), 5),
            "realized_eps": round(float(np.mean(eps_B)), 4), "delta": args.target_delta,
            # PriRFed, rho = 1: sound under observable participation -- the headline
            "sigma_prirfed": round(sA_mean, 4),
            "sigma_prirfed_std": round(sA_std, 4),
            "sigma_ratio": round(float(np.mean(taxes)), 4),
            "prirfed_branch": branch,
            # PriRFed, rho = s/N: their paper-native amplification; a-fortiori only
            "rho": round(rho, 4), "s_clients": s_clients, "N_clients": len(clients0),
            "sigma_prirfed_rho": round(float(np.mean(sigma_A_rho)), 4) if has_rho else float("nan"),
            "sigma_ratio_rho": round(float(np.mean(taxes_rho)), 4) if has_rho else float("nan"),
            "prirfed_branch_rho": branch_rho,
            # per-seed detail, to line up against the individual fl_results.json budgets
            "C_per_seed": ",".join(f"{c:.4f}" for c in Cs),
            "sigma_per_seed": ",".join(f"{s:.4f}" for s in sigma_B),
            "sigma_prirfed_per_seed": ",".join(f"{s:.4f}" for s in sigma_A),
            # aggregation wall-clock (ms): the separable geometry cost
            "agg_projavg_ms": round(agg_ms.get("projavg", float("nan")), 4),
            "agg_rlavg_ms": round(agg_ms.get("rlavg", float("nan")), 4),
            "agg_retavg_ms": round(agg_ms.get("retavg", float("nan")), 4),
            "agg_fedavg_ms": round(agg_ms.get("fedavg", float("nan")), 4),
            # accounting inputs
            "m_star": m_star, "m_max": m_max, "q": round(q, 4),
            "steps_per_epoch": steps_per_epoch, "n_steps": n_steps,
            "epoch_budget": args.epoch_budget, "T_rounds": T_rounds,
            "local_epochs": local_epochs, "batch_size": B,
            "target_eps": args.target_eps, "warmup_source": args.warmup_source,
        })

    full, local = rows[0], rows[1]
    print(f"    C_full={full['C']:.3f}+-{full['C_std']:.3f}  "
          f"C_local={local['C']:.3f}+-{local['C_std']:.3f}  "
          f"ratio={full['C'] / max(local['C'], 1e-12):.2f}x")
    print(f"    sigma(full)={full['sigma']:.3f}+-{full['sigma_std']:.3f}  "
          f"mu0={full['mu0']:.4g}  (m*={m_star}, q={q:.3f}, n_steps={n_steps})")
    print(f"    PriRFed tax: sigma_A={full['sigma_prirfed']:.3f} / "
          f"sigma_B={full['sigma']:.3f} = {full['sigma_ratio']:.2f}x "
          f"[{full['prirfed_branch']}]  (T={T_rounds}, E_local={local_epochs})")
    # The tax is C-invariant, so the two scopes must agree: a mismatch means the
    # calibration is picking up C somewhere it should have cancelled.
    if abs(full["sigma_ratio"] - local["sigma_ratio"]) > 1e-2:
        print(f"    [WARNING] tax mismatch full={full['sigma_ratio']:.3f} vs "
              f"local={local['sigma_ratio']:.3f}: the tax should be C-invariant.")
    if is_spdnet:
        print(f"    aggregation ms: projavg={agg_ms.get('projavg', float('nan')):.3f}  "
              f"rlavg={agg_ms.get('rlavg', float('nan')):.3f}  "
              f"retavg={agg_ms.get('retavg', float('nan')):.3f}  "
              f"(RetAvg pays for the inverse retraction)")
    else:
        print(f"    aggregation ms: fedavg={agg_ms.get('fedavg', float('nan')):.3f} "
              f"(flat manifold: every rule reduces to fedavg)")
    return rows


# --------------------------------------------------------------------------- #
#  Tax-vs-T sweep
# --------------------------------------------------------------------------- #
def _tax_vs_T_rows(dataset, model, args, device) -> List[Dict[str, Any]]:
    """Sweep T and record the PriRFed noise tax sigma_A / sigma_B.

    Computed at BOTH clips: the tax is C-invariant (C cancels in the ratio), so
    tax_full == tax_local is a built-in correctness check; the absolute sigmas differ.

    'fixed-total' (default) holds T * tau = n_total, so DP-RFedProj's sigma_B is CONSTANT
    across the curve -- it composes the same n_total steps however they are grouped -- and
    only sigma_A moves.  That isolates exactly what the comparison is about: the
    granularity of the round composition.  'fixed-tau' instead pins tau, so n_steps grows
    with T and both sigmas move.
    """
    seeds = args.seeds or [args.seed]
    C_fulls, C_locals, sizes = [], [], None
    for i, seed in enumerate(seeds):
        C_full, C_local, _gm, _cl, _nch, szs = _build_and_estimate(
            dataset, model, args, device, seed)
        C_fulls.append(C_full)
        C_locals.append(C_local)
        if i == 0:
            sizes = szs

    C_full, C_local = float(np.mean(C_fulls)), float(np.mean(C_locals))
    B = args.batch_size
    m_star, m_max = min(sizes), max(sizes)
    steps_per_epoch = int(math.ceil(m_max / B))
    n_total = args.epoch_budget * steps_per_epoch
    h = args.dp_accountant_h

    print(f"\n### tax-vs-T {dataset}/{model}: C_full={C_full:.3f} C_local={C_local:.3f} "
          f"mode={args.tax_vs_t_mode} n_total={n_total} (m*={m_star})")

    rows: List[Dict[str, Any]] = []
    sigma_B_cache: Dict[Tuple[int, float], float] = {}

    for T in args.tax_t_grid:
        if args.tax_vs_t_mode == "fixed-total":
            tau = max(1, int(round(n_total / T)))
        else:                                       # fixed-tau: tau pinned, n_steps grows
            tau = max(1, int(round(n_total / args.fl_rounds)))
        n_steps = T * tau

        for clip_name, C in (("full", C_full), ("local", C_local)):
            key = (n_steps, C)
            if key not in sigma_B_cache:
                sigma_B_cache[key], _ = calibrate_sigma(
                    C=C, B=B, m_star=m_star, n_steps=n_steps,
                    target_eps=args.target_eps, target_delta=args.target_delta, h=h)
            sigma_B = sigma_B_cache[key]

            try:
                sigma_A, _eps, info = calibrate_sigma_prirfed(
                    C=C, B=B, m_star=m_star, tau=tau, T=T,
                    target_eps=args.target_eps, target_delta=args.target_delta, h=h)
                branch = info["branch"]
            except ValueError:
                # Theorem-7's round composition needs more noise than the sigma cap:
                # record as off-chart rather than crashing the sweep.
                sigma_A, branch = float("inf"), "off-chart"

            tax = sigma_A / sigma_B if (sigma_B > 0 and math.isfinite(sigma_A)) else float("inf")
            rows.append({
                "dataset": dataset, "model": model, "clip": clip_name,
                "T": T, "tau": tau, "n_steps": n_steps,
                "C": round(C, 4), "sigma_B": round(sigma_B, 4),
                "sigma_A": (round(sigma_A, 4) if math.isfinite(sigma_A) else "inf"),
                "tax": (round(tax, 4) if math.isfinite(tax) else "inf"),
                "branch": branch, "mode": args.tax_vs_t_mode,
                "target_eps": args.target_eps, "target_delta": args.target_delta,
                "m_star": m_star, "batch_size": B,
            })

        full_row, local_row = rows[-2], rows[-1]
        tf = full_row["tax"] if isinstance(full_row["tax"], float) else float("inf")
        tl = local_row["tax"] if isinstance(local_row["tax"], float) else float("inf")
        agree = (math.isinf(tf) and math.isinf(tl)) or abs(tf - tl) < 1e-2
        print(f"  T={T:<4} tau={tau:<5} sigma_B={full_row['sigma_B']:>8.2f}  "
              f"sigma_A={full_row['sigma_A']:>10}  tax={full_row['tax']:>8}  "
              f"[{full_row['branch']}] {'' if agree else '  <-- TAX MISMATCH'}")
    return rows


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def _build_arg_parser():
    p = argparse.ArgumentParser(
        description="Clip constant and privacy-budget preview for the DP sweep.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    p.add_argument("--datasets", nargs="+",
                   default=["BNCI2014_001", "Cho2017", "Schirrmeister2017", "Weibo2014"])
    p.add_argument("--models", nargs="+", default=["spdnet", "eegnet"],
                   choices=["spdnet", "eegnet"])
    p.add_argument("--subjects", type=int, nargs="+", default=None,
                   help="Override the subject list (applied to every dataset).")
    p.add_argument("--max-subjects", type=int, default=None,
                   help="Cap the subjects per dataset (speeds up Cho2017 / PhysionetMI).")
    p.add_argument("--subjects-per-client", type=int, default=1)
    p.add_argument("--client-fraction", type=float, default=1.0,
                   help="s/N participation, for PriRFed's rho < 1 (paper-native, "
                        "amplified) column. Must match the federated run's fraction.")

    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--resample", type=float, default=128.0)
    p.add_argument("--hidden-dim", type=int, default=None,
                   help="SPDNet BiMap dim; default = n_channels // 2, as in the runner.")
    p.add_argument("--epsilon", type=float, default=1e-4,
                   help="SPDNet ReEig floor. MUST match the runner's --epsilon, or the "
                        "previewed C (and hence sigma) is not the one the run will use.")

    p.add_argument("--target-eps", type=float, default=3.0)
    p.add_argument("--target-delta", type=float, default=1e-5)
    p.add_argument("--epoch-budget", type=int, default=180,
                   help="T * local_epochs, used for n_steps -> sigma. Set it to the "
                        "per-dataset centralized epoch count for a faithful sigma.")
    p.add_argument("--fl-rounds", type=int, default=30,
                   help="Communication rounds T. PriRFed's tax depends on T, not just on "
                        "the product T * local_epochs, so this must match the real run. "
                        "Must divide --epoch-budget.")
    p.add_argument("--dp-accountant-h", type=float, default=0.01,
                   help="Privacy-loss lattice spacing; refined internally to min(h, mu0/40).")

    p.add_argument("--warmup-source", type=str, default="val",
                   choices=["train", "val", "test"],
                   help="Split C is measured on. 'val' keeps it off the private training "
                        "records, which is what keeps it outside the formal budget.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="Estimate C and calibrate sigma per seed, then report mean +- std "
                        "(e.g. --seeds 42 7 123). Defaults to [--seed].")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--output-dir", type=str, default="sweeps/clip_report")

    p.add_argument("--tax-vs-t", action="store_true",
                   help="Emit the sigma_A / sigma_B tax curve over T instead of the "
                        "per-scope report.")
    p.add_argument("--tax-t-grid", type=int, nargs="+",
                   default=[1, 2, 4, 8, 16, 32, 64, 100, 150, 200, 252, 300, 400])
    p.add_argument("--tax-vs-t-mode", type=str, default="fixed-total",
                   choices=["fixed-total", "fixed-tau"],
                   help="'fixed-total' holds T*tau = n_total, so sigma_B is constant and "
                        "only the round-composition granularity moves. 'fixed-tau' pins "
                        "tau, so n_steps grows with T.")
    return p


def main():
    args = _build_arg_parser().parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(
        args.output_dir, "tax_vs_T.csv" if args.tax_vs_t else "clip_report.csv")
    rows_fn = _tax_vs_T_rows if args.tax_vs_t else _rows_for

    if args.warmup_source == "train":
        print("[WARNING] --warmup-source train: C would be measured on the PRIVATE "
              "training records, which puts it inside the budget. Use 'val'.")

    all_rows: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        for model in args.models:
            if model == "spdnet" and not SPDNET_AVAILABLE:
                print(f"[skip] {dataset}/spdnet: yetanotherspdnet is not importable")
                continue
            try:
                all_rows.extend(rows_fn(dataset, model, args, device))
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[FAILED] {dataset}/{model}: {e}")
            if all_rows:      # checkpoint after each cell, so a crash keeps progress
                with open(csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(all_rows)

    if args.tax_vs_t:
        print("\n" + "=" * 96)
        print(f"  PriRFed Theorem-7 NOISE TAX vs T  (eps={args.target_eps}, "
              f"delta={args.target_delta}, mode={args.tax_vs_t_mode})")
        print("  tax = sigma_A (PriRFed Thm 7) / sigma_B (DP-RFedProj exact f-DP); "
              "== 1 at T = 1; C-invariant")
        print("-" * 96)
        print(f"  {'dataset':16}{'model':8}{'clip':7}{'T':>5}{'tau':>6}"
              f"{'sigma_B':>10}{'sigma_A':>11}{'tax':>9}{'branch':>11}")
        for r in all_rows:
            sa = f"{r['sigma_A']:.2f}" if isinstance(r['sigma_A'], float) else str(r['sigma_A'])
            tx = f"{r['tax']:.2f}" if isinstance(r['tax'], float) else str(r['tax'])
            print(f"  {r['dataset']:16}{r['model']:8}{r['clip']:7}{r['T']:>5}{r['tau']:>6}"
                  f"{r['sigma_B']:>10.2f}{sa:>11}{tx:>9}{r['branch']:>11}")
        print("=" * 96)
        print(f"CSV: {csv_path}")
        return

    print("\n" + "=" * 120)
    print(f"  CLIP CONSTANT + PriRFed COMPARISON  (eps={args.target_eps}, "
          f"delta={args.target_delta}, B={args.batch_size}, "
          f"epoch_budget={args.epoch_budget}, T={args.fl_rounds})")
    print("  sigma = DP-RFedProj (sigma_B);  sigma_P = PriRFed Thm 7 (sigma_A);  "
          "tax = sigma_A / sigma_B  (== 1 at T = 1)")
    print("-" * 120)
    print(f"  {'dataset':16}{'model':8}{'scope':10}{'C':>9}{'C_std':>8}{'sigma':>9}"
          f"{'s_std':>7}{'sigma_P':>10}{'tax':>7}{'eps':>6}{'q':>7}"
          f"{'proj_ms':>9}{'rl_ms':>8}{'ret_ms':>8}")
    for r in all_rows:
        print(f"  {r['dataset']:16}{r['model']:8}{r['scope']:10}"
              f"{r['C']:>9.3f}{r['C_std']:>8.3f}{r['sigma']:>9.3f}{r['sigma_std']:>7.3f}"
              f"{r['sigma_prirfed']:>10.3f}{r['sigma_ratio']:>7.2f}"
              f"{r['realized_eps']:>6.2f}{r['q']:>7.3f}"
              f"{r['agg_projavg_ms']:>9.3f}{r['agg_rlavg_ms']:>8.3f}"
              f"{r['agg_retavg_ms']:>8.3f}")
    print("=" * 120)
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()