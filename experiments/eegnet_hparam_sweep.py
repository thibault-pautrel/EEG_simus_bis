#!/usr/bin/env python3
# file: experiments/eegnet_hparam_sweep.py
"""
EEGNet centralized hyperparameter sweep (batch_size x learning_rate).

Mirror of spdnet_hparam_sweep.py for the EEGNet baseline, so the baseline is
tuned with the same protocol as SPDNet: each grid cell is a centralized run via
experiments.run_centralized_experiment, metrics are aggregated over seeds, and
the best configuration is chosen **by validation accuracy** (model selection
never touches the test set). Writes the same sweep_results.json / sweep_runs.csv
layout as the SPDNet sweep.

EEGNet uses raw EEG input (data_type='raw'); its architecture (F1=8, D=2,
dropout=0.5) is held at the standard configuration — batch_size and learning_rate
are swept, the two knobs most likely to matter for a fair baseline. Add more
knobs by extending the grid below if you later want F1/D/dropout symmetry.

Examples
--------
    python eegnet_hparam_sweep.py --dataset BNCI2014_001 --subjects 1 2 3 \
        --batch-sizes 16 32 64 --learning-rates 3e-4 1e-3 3e-3 --seeds 42 7 123

    python eegnet_hparam_sweep.py --dataset BNCI2014_001 --batch-sizes 16 64 --dry-run
"""

import os
import sys
import argparse
import json
import itertools
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

# Lightweight imports only (no torch / moabb) so --dry-run is fast and testable.
from utils.config import ExperimentConfig
from data.registry import DATASET_CONFIGS, get_subjects


# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #
def build_config(*, dataset_name, subjects, batch_size, learning_rate, seed, epochs,
                 resample, task, save_root, run_name) -> ExperimentConfig:
    """One ExperimentConfig for a single grid cell (standard EEGNet, raw input)."""
    return ExperimentConfig(
        experiment_name=f"eegnet_sweep_{dataset_name}",
        run_name=run_name,
        dataset=dataset_name,
        subjects=subjects,
        data_type="raw",                 # EEGNet consumes raw EEG (not covariance)
        task=task,
        split_type="random",
        model_type="eegnet",
        # EEGNet architecture left at standard defaults (F1=8, D=2, dropout=0.5).
        resample=resample,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=0.0,
        early_stopping_patience=75,
        val_size=0.1,
        test_size=0.15,
        seed=seed,
        data_split_seed=seed,
        deterministic=True,
        device="cuda",
        save_root=save_root,
    )


# --------------------------------------------------------------------------- #
#  Single run
# --------------------------------------------------------------------------- #
def run_one(*, dataset_name, subjects, batch_size, learning_rate, seed, epochs,
            resample, task, output_dir) -> Dict[str, Any]:
    """Run one centralized EEGNet experiment; return a flat metrics record."""
    from experiments.run_centralized_experiment import run_centralized_experiment

    run_name = f"bs{batch_size}_lr{learning_rate:g}_seed{seed}"
    save_dir = os.path.join(output_dir, "runs", run_name)
    cell = dict(batch_size=batch_size, learning_rate=learning_rate, seed=seed)
    print(f"\n{'#'*70}\n# {run_name}\n{'#'*70}")

    cfg = build_config(
        dataset_name=dataset_name, subjects=subjects,
        batch_size=batch_size, learning_rate=learning_rate, seed=seed, epochs=epochs,
        resample=resample, task=task, save_root=output_dir, run_name=run_name,
    )

    try:
        results = run_centralized_experiment(
            config=cfg, dataset_name=dataset_name, subjects=subjects,
            save_dir=save_dir, synthetic_dataset=None,
        )
        return {
            **cell,
            "val_acc": results["training"]["best_val_acc"],     # validation (selection metric)
            "val_loss": results["training"]["best_val_loss"],
            "test_acc": results["test_metrics"]["accuracy"],
            "test_f1": results["test_metrics"]["f1_macro"],
            "test_precision": results["test_metrics"]["precision_macro"],
            "test_recall": results["test_metrics"]["recall_macro"],
            "n_parameters": results["model"]["n_parameters"],
            "final_epoch": results["training"]["final_epoch"],
            "save_dir": save_dir,
            "success": True,
            "error": None,
        }
    except Exception as e:  # noqa: BLE001 - record and continue the sweep
        import traceback
        traceback.print_exc()
        print(f"\n[FAILED] {run_name}: {e}")
        return {**cell, "success": False, "error": str(e),
                "val_acc": np.nan, "test_acc": np.nan, "test_f1": np.nan}


# --------------------------------------------------------------------------- #
#  Aggregation / reporting
# --------------------------------------------------------------------------- #
def _config_key(r: Dict[str, Any]) -> tuple:
    return (r["batch_size"], r["learning_rate"])


def summarize(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate per (batch_size, learning_rate) over seeds, ranked by val_acc."""
    ok = [r for r in results if r.get("success")]
    summaries: List[Dict[str, Any]] = []
    for key in sorted({_config_key(r) for r in ok}):
        cell = [r for r in ok if _config_key(r) == key]
        va = [r["val_acc"] for r in cell]
        tf = [r["test_f1"] for r in cell]
        ta = [r["test_acc"] for r in cell]
        bs, lr = key
        summaries.append({
            "batch_size": bs, "learning_rate": lr,
            "n_seeds": len(cell),
            "val_acc_mean": float(np.mean(va)), "val_acc_std": float(np.std(va)),
            "test_f1_mean": float(np.mean(tf)), "test_f1_std": float(np.std(tf)),
            "test_acc_mean": float(np.mean(ta)), "test_acc_std": float(np.std(ta)),
            "n_parameters": int(cell[0]["n_parameters"]),
        })
    summaries.sort(key=lambda s: s["val_acc_mean"], reverse=True)
    return summaries


def save_and_report(results, summaries, meta, output_dir) -> None:
    os.makedirs(output_dir, exist_ok=True)
    best = summaries[0] if summaries else None
    payload = {
        "experiment": {"name": "EEGNet centralized hyperparameter sweep",
                       "timestamp": datetime.now().isoformat(), **meta},
        "best_config": best,
        "summary": summaries,           # ranked by val_acc_mean
        "all_runs": results,
    }
    with open(os.path.join(output_dir, "sweep_results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    cols = ["batch_size", "learning_rate", "seed", "val_acc", "val_loss",
            "test_acc", "test_f1", "n_parameters", "final_epoch", "success"]
    with open(os.path.join(output_dir, "sweep_runs.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in results:
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")

    print(f"\n{'='*72}\nEEGNet SWEEP SUMMARY (ranked by validation accuracy)\n{'='*72}")
    print(f"{'batch':>7}{'lr':>9}{'val_acc':>14}{'test_f1':>14}{'test_acc':>14}{'params':>10}")
    for s in summaries:
        print(f"{s['batch_size']:>7}{s['learning_rate']:>9.0e}"
              f"{s['val_acc_mean']:>10.3f}±{s['val_acc_std']:.2f}"
              f"{s['test_f1_mean']:>10.3f}±{s['test_f1_std']:.2f}"
              f"{s['test_acc_mean']:>10.3f}±{s['test_acc_std']:.2f}"
              f"{s['n_parameters']:>10}")
    if best:
        print(f"\nBest (by val_acc): batch_size={best['batch_size']}, "
              f"learning_rate={best['learning_rate']:g}  "
              f"-> test_f1={best['test_f1_mean']:.3f}±{best['test_f1_std']:.2f}, "
              f"test_acc={best['test_acc_mean']:.3f}")
    print(f"{'='*72}")
    print(f"Results written to {output_dir}/sweep_results.json and sweep_runs.csv")


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(
        description="EEGNet centralized hyperparameter sweep (batch_size x learning_rate)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", type=str, required=True, choices=sorted(DATASET_CONFIGS),
                   help="MOABB dataset (raw EEG input).")
    p.add_argument("--subjects", type=int, nargs="+", default=None,
                   help="Subject IDs. Defaults to all subjects of the dataset.")
    p.add_argument("--task", type=str, default="all_classes",
                   choices=["binary", "all_classes", "no_rest"])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    p.add_argument("--learning-rates", type=float, nargs="+", default=[1e-3],
                   help="Adam base learning rate(s) to sweep.")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--resample", type=float, default=128.0,
                   help="Target sampling rate (Hz); 0 keeps native. Never upsamples.")
    p.add_argument("--output-dir", type=str, default="./eegnet_sweep_results")
    p.add_argument("--dry-run", action="store_true",
                   help="Build and print the grid without running any experiment.")
    args = p.parse_args()

    if args.subjects is None:
        args.subjects = get_subjects(args.dataset)
        print(f"Using all {len(args.subjects)} subjects for {args.dataset}")
    subjects = args.subjects

    grid = list(itertools.product(args.batch_sizes, args.learning_rates, args.seeds))
    print(f"\nGrid: {len(args.batch_sizes)} batch x {len(args.learning_rates)} lr x "
          f"{len(args.seeds)} seeds = {len(grid)} runs")
    print(f"  batch_sizes    = {args.batch_sizes}")
    print(f"  learning_rates = {args.learning_rates}")
    print(f"  seeds          = {args.seeds}")

    if args.dry_run:
        for bs, lr, sd in grid:
            print(f"    bs{bs}_lr{lr:g}_seed{sd}")
        print("\n[dry-run] no experiments executed.")
        return

    meta = {"dataset": args.dataset, "subjects": subjects, "task": args.task,
            "epochs": args.epochs, "learning_rates": args.learning_rates,
            "seeds": args.seeds, "model": "eegnet (F1=8, D=2, dropout=0.5)"}

    all_results: List[Dict[str, Any]] = []
    for i, (bs, lr, sd) in enumerate(grid, 1):
        print(f"\n>>> run {i}/{len(grid)}")
        all_results.append(run_one(
            dataset_name=args.dataset, subjects=subjects,
            batch_size=bs, learning_rate=lr, seed=sd, epochs=args.epochs,
            resample=args.resample, task=args.task, output_dir=args.output_dir,
        ))
        save_and_report(all_results, summarize(all_results), meta, args.output_dir)

    print("\nAll runs complete.")


if __name__ == "__main__":
    main()