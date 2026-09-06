#!/usr/bin/env python3
# file: analysis/refit_heads.py
"""
Re-fit the client-local heads of finished local-FC runs, WITHOUT re-training.

WHY THIS EXISTS.  The post-training head fit runs to a relative-loss criterion under a
cap.  When the cap is reached the head is under-fitted and the reported accuracy is an
underestimate -- and because it is the EEGNet arms that hit the cap, the bias runs in the
direction that flatters SPDNet, which is exactly the direction a reviewer will probe.

WHY IT IS SOUND TO REDO IT.  The fit is post-processing of an already-released model:
nothing is published, so nothing is spent.  Re-running it with a larger cap changes no
privacy claim.  The trunk is loaded from global_model_final.pt and never touched; only
the head moves, and with the trunk frozen the fit is convex, so the optimum does not
depend on where the head starts.

WHAT IT REWRITES.  `personalized_metrics` in fl_results.json, with the previous value
preserved under `personalized_metrics_prev`.  Nothing else in the file is modified.

    python3 analysis/refit_heads.py --root fl_final --only-capped --max-epochs 2000
    python3 analysis/refit_heads.py --root fl_final --dry-run
    python3 analysis/refit_heads.py --run fl_final/Cho2017/eegnet_localfc/eps20.0/fedavg/seed7
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from federated.fl_config import FLConfig
from federated.personalization import parse_weight_decays, personalize_and_evaluate
from federated.server import create_fl_clients
from utils.reproducibility import set_seed

# _build_global_model is the runner's, so the architecture is built exactly as it was.
from experiments.run_federated_experiment import _build_global_model, _global_n_classes


def _config_from(results: Dict[str, Any]) -> FLConfig:
    """Rebuild the FLConfig from the stored dict, keeping only real dataclass fields."""
    known = {f.name for f in fields(FLConfig)}
    return FLConfig(**{k: v for k, v in results["config"].items() if k in known})


def refit_one(run_dir: str, *, max_epochs: int, tol: float, patience: int,
              weight_decays, dry_run: bool, verbose: bool) -> str:
    rpath = os.path.join(run_dir, "fl_results.json")
    ckpt_path = os.path.join(run_dir, "global_model_final.pt")
    if not (os.path.exists(rpath) and os.path.exists(ckpt_path)):
        return "skip: missing fl_results.json or global_model_final.pt"

    results = json.load(open(rpath))
    cfg_raw = results.get("config", {})
    if not cfg_raw.get("fl_local_fc"):
        return "skip: not a local-FC run"
    if str(cfg_raw.get("local_fc_mode")) != "frozen_init":
        return "skip: head was trained during the rounds"

    if dry_run:
        pm = results.get("personalized_metrics") or {}
        return (f"would refit (was converged={pm.get('personalized_all_converged')}, "
                f"acc={pm.get('personalized_test_acc')})")

    config = _config_from(results)
    dataset_name = results.get("dataset") or cfg_raw.get("dataset")
    subjects: List[int] = [s for grp in results["fl_info"]["client_subjects"] for s in grp]

    # Same order of operations as the runner, so the splits are the ones the run used.
    set_seed(config.seed, deterministic=config.deterministic)
    device = torch.device("cpu")
    clients = create_fl_clients(
        dataset_name=dataset_name, all_subjects=subjects,
        subjects_per_client=config.fl_subjects_per_client,
        config=config, device=device, verbose=False)
    n_classes = _global_n_classes(clients, verbose=False)
    global_model = _build_global_model(config, clients[0].info, n_classes, device, False)
    for c in clients:
        c.set_model(global_model)

    state = torch.load(ckpt_path, map_location=device)["model_state_dict"]
    criterion = nn.CrossEntropyLoss()

    new = personalize_and_evaluate(
        clients, state, criterion, device,
        lr=float(config.learning_rate),
        weight_decays=weight_decays,
        max_epochs=max_epochs, tol=tol, patience=patience,
        verbose=verbose)

    old = results.get("personalized_metrics")
    if old is not None and "personalized_metrics_prev" not in results:
        results["personalized_metrics_prev"] = old
    results["personalized_metrics"] = new
    with open(rpath, "w") as f:
        json.dump(results, f, indent=2)

    before = (old or {}).get("personalized_test_acc")
    delta = "" if before is None else f"  ({100 * (new['personalized_test_acc'] - before):+.2f} pp)"
    return (f"refit: acc {100 * new['personalized_test_acc']:.2f}%"
            f"{delta}  converged={new['personalized_all_converged']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="fl_final")
    ap.add_argument("--run", default=None, help="a single run directory")
    ap.add_argument("--max-epochs", type=int, default=2000)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--weight-decays", default="0,1e-4,1e-3,1e-2,1e-1")
    ap.add_argument("--only-capped", action="store_true",
                    help="only runs whose stored fit hit the cap")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.run:
        dirs = [args.run]
    else:
        dirs = sorted(os.path.dirname(p) for p in glob.glob(
            os.path.join(args.root, "*", "*_localfc", "*", "*", "seed*",
                         "fl_results.json")))

    if args.only_capped:
        keep = []
        for d in dirs:
            try:
                pm = json.load(open(os.path.join(d, "fl_results.json"))) \
                    .get("personalized_metrics") or {}
            except Exception:
                continue
            if not pm.get("personalized_all_converged", True):
                keep.append(d)
        dirs = keep

    print(f"{len(dirs)} run(s) selected")
    for i, d in enumerate(dirs, 1):
        try:
            msg = refit_one(d, max_epochs=args.max_epochs, tol=args.tol,
                            patience=args.patience,
                            weight_decays=parse_weight_decays(args.weight_decays),
                            dry_run=args.dry_run, verbose=args.verbose)
        except Exception as e:
            msg = f"ERROR {type(e).__name__}: {e}"
        print(f"[{i}/{len(dirs)}] {d}\n      {msg}")


if __name__ == "__main__":
    main()