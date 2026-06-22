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
the per-dataset median centralized epoch count for a faithful number).  Use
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

import torch

from federated.fl_config import FLConfig
from federated.server import create_fl_clients
from federated.privacy.clipping import estimate_global_clip_median
from federated.privacy.accountant import (
    calibrate_sigma, mu0_from_clip, subsampling_rate,
)
from models.eegnet import create_eegnet
from models.spdnet import create_spdnet, fix_batch_norm_dtype, SPDNET_AVAILABLE
from data.registry import get_subjects
from utils.reproducibility import set_seed

CRIT = torch.nn.CrossEntropyLoss()


# --------------------------------------------------------------------------- #
def _config(dataset, model, batch_size, subjects, resample, hidden_dim,
            spc, seed, device) -> FLConfig:
    data_type = "raw" if model == "eegnet" else "covariance"
    return FLConfig(
        experiment_name="clip_report", run_name=f"{model}_{dataset}",
        dataset=dataset, subjects=subjects, data_type=data_type, task="all_classes",
        cov_estimator="scm", cov_shrinkage=0.0, cov_regularization=0.0,
        model_type=model, spdnet_hidden_dim=hidden_dim, spdnet_dropout=0.0,
        batch_size=batch_size, seed=seed, data_split_seed=seed, device=device,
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


def _rows_for(dataset, model, args, device) -> List[Dict[str, Any]]:
    subjects = args.subjects or get_subjects(dataset)
    if args.max_subjects:
        subjects = subjects[: args.max_subjects]
    cfg = _config(dataset, model, args.batch_size, subjects, args.resample,
                  args.hidden_dim, args.subjects_per_client, args.seed, device)
    set_seed(args.seed)
    print(f"\n### {dataset} / {model}: loading {len(subjects)} subjects ...")
    clients = create_fl_clients(dataset_name=dataset, all_subjects=subjects,
                                subjects_per_client=args.subjects_per_client,
                                config=cfg, device=device, verbose=False)
    gm, n_channels = _global_model(cfg, clients, device)
    for c in clients:
        c.set_model(gm)

    B = args.batch_size
    sizes = [c.n_samples for c in clients]
    m_star, m_max = min(sizes), max(sizes)
    q = subsampling_rate(B, m_star)
    steps_per_epoch = int(math.ceil(m_max / B))
    n_steps = args.epoch_budget * steps_per_epoch

    rows = []
    for mode, fed_fc in (("full", True), ("local-fc", False)):
        C = estimate_global_clip_median(clients, gm, CRIT, device,
                                        federate_classifier=fed_fc,
                                        source=args.warmup_source)
        sigma, eps = calibrate_sigma(
            C=C, B=B, m_star=m_star, n_steps=n_steps,
            target_eps=args.target_eps, target_delta=args.target_delta,
            bound=args.dp_accountant_bound)
        mu0 = mu0_from_clip(C, B, sigma)
        rows.append({
            "dataset": dataset, "model": model, "mode": mode,
            "n_clients": len(clients), "n_channels": n_channels,
            "hidden_dim": getattr(gm, "hidden_dim", ""),
            "C": round(C, 4), "sigma": round(sigma, 4), "mu0": round(mu0, 5),
            "realized_eps": round(eps, 4), "delta": args.target_delta,
            "m_star": m_star, "m_max": m_max, "q": round(q, 4),
            "steps_per_epoch": steps_per_epoch, "n_steps": n_steps,
            "epoch_budget": args.epoch_budget, "batch_size": B,
            "warmup_source": args.warmup_source,
        })
    # ratio line for the log
    Cf = rows[0]["C"]; Cl = rows[1]["C"]
    print(f"    {dataset}/{model}: C_full={Cf:.3f}  C_local={Cl:.3f}  "
          f"ratio={Cf/max(Cl,1e-12):.2f}x  | sigma {rows[0]['sigma']:.3f} -> "
          f"{rows[1]['sigma']:.3f}  (m*={m_star}, q={q:.3f}, n_steps={n_steps})")
    return rows


# --------------------------------------------------------------------------- #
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
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--resample", type=float, default=128.0)
    p.add_argument("--hidden-dim", type=int, default=None,
                   help="SPDNet BiMap dim; default = create_spdnet default (n_channels//2)")
    p.add_argument("--target-eps", type=float, default=3.0)
    p.add_argument("--target-delta", type=float, default=1e-5)
    p.add_argument("--epoch-budget", type=int, default=180,
                   help="T*E_local for n_steps -> sigma (set to the per-dataset "
                        "median centralized epoch count for a faithful sigma)")
    p.add_argument("--dp-accountant-bound", type=str, default="upper",
                   choices=["upper", "exact"])
    p.add_argument("--warmup-source", type=str, default="train",
                   choices=["train", "val", "test"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--output-dir", type=str, default="sweeps/clip_report")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "clip_report.csv")

    all_rows: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        for model in args.models:
            if model == "spdnet" and not SPDNET_AVAILABLE:
                print(f"[skip] {dataset}/spdnet: yetanotherspdnet not importable")
                continue
            try:
                all_rows.extend(_rows_for(dataset, model, args, device))
            except Exception as e:  # record and continue the report
                import traceback; traceback.print_exc()
                print(f"[FAILED] {dataset}/{model}: {e}")
            # checkpoint after each (dataset, model) so a crash keeps progress
            if all_rows:
                with open(csv_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
                    w.writeheader(); w.writerows(all_rows)

    # final table
    print("\n" + "=" * 100)
    print(f"  CLIP-CONSTANT REPORT  (target eps={args.target_eps}, delta={args.target_delta}, "
          f"B={args.batch_size}, epoch_budget={args.epoch_budget}, bound={args.dp_accountant_bound})")
    print("-" * 100)
    print(f"  {'dataset':18}{'model':8}{'mode':9}{'C':>9}{'sigma':>9}{'mu0':>9}"
          f"{'eps':>7}{'m*':>6}{'q':>7}{'n_steps':>8}")
    for r in all_rows:
        print(f"  {r['dataset']:18}{r['model']:8}{r['mode']:9}{r['C']:>9.3f}"
              f"{r['sigma']:>9.3f}{r['mu0']:>9.4f}{r['realized_eps']:>7.3f}"
              f"{r['m_star']:>6}{r['q']:>7.3f}{r['n_steps']:>8}")
    print("=" * 100)
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
