#!/usr/bin/env python3
# file: experiments/spdnet_hparam_sweep.py
"""
SPDNet centralized hyperparameter sweep.

Grid-searches the single-layer SPDNet over four knobs:

    hidden_dim     (BiMap output dimension; must be <= n_channels)
    batch_size
    epsilon        (ReEig eigenvalue floor)
    learning_rate  (Adam base LR; ReduceLROnPlateau schedules it during training)

optionally repeated over several seeds, on either a real MOABB dataset
(covariance input) or a precomputed synthetic SPD dataset.  Each cell of the
grid is a centralized run via experiments.run_centralized_experiment; the script
collects validation/test metrics, aggregates over seeds, and reports the best
configuration **by validation accuracy** (model selection never touches the test
set).

This is centralized-only — it does not touch the federated stack.

Examples
--------
Real EEG (covariance), small grid, 2 seeds:
    python spdnet_hparam_sweep.py --dataset BNCI2014_001 --subjects 1 2 3 \
        --hidden-dims 8 12 16 --batch-sizes 32 64 --epsilons 1e-4 1e-3 \
        --learning-rates 3e-4 1e-3 3e-3 --seeds 42 7

Synthetic SPD (generate with data/synthetic.py first):
    python spdnet_hparam_sweep.py --synthetic synthetic_spd.npz \
        --hidden-dims 8 11 --batch-sizes 64 --epsilons 1e-4 1e-3

Preview the grid without running anything:
    python spdnet_hparam_sweep.py --dataset BNCI2014_001 --hidden-dims 8 16 --dry-run
"""

import os
import sys
import argparse
import json
import itertools
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Lightweight imports only (no torch / moabb) so --dry-run is fast and testable.
from utils.config import ExperimentConfig
from data.registry import DATASET_CONFIGS, get_subjects


# --------------------------------------------------------------------------- #
#  Dataset dimensions
# --------------------------------------------------------------------------- #
def get_dataset_info(
    dataset_name: Optional[str],
    subjects: Optional[List[int]],
    synthetic_path: Optional[str],
    task: str = "all_classes",
) -> Dict[str, int]:
    """Return {'n_channels', 'n_classes'} for the real or synthetic source."""
    if synthetic_path is not None:
        from data.synthetic import load_dataset
        meta = load_dataset(synthetic_path)["metadata"]
        info = {"n_channels": int(meta["n_channels"]), "n_classes": int(meta["n_classes"])}
        print(f"[synthetic] {synthetic_path}: d={info['n_channels']}, "
              f"K={info['n_classes']}, clients={meta['n_clients']}")
        return info

    # Real EEG: load minimally to read dimensions.
    from data.data_utils import load_moabb_dataset, filter_binary_task
    X, y, meta = load_moabb_dataset(
        dataset_name=dataset_name, subjects=subjects,
        resample=None, fmin=8.0, fmax=32.0, verbose=False)
    X, y, meta = filter_binary_task(X=X, y=y, meta=meta, task=task,
                                    dataset_name=dataset_name, verbose=False)
    info = {"n_channels": int(X.shape[1]), "n_classes": int(len(np.unique(y)))}
    print(f"[{dataset_name}] d={info['n_channels']}, K={info['n_classes']}, "
          f"n_samples={X.shape[0]}")
    return info


# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #
def build_config(
    *,
    dataset_name: str,
    subjects: List[int],
    is_synthetic: bool,
    hidden_dim: int,
    batch_size: int,
    epsilon: float,
    seed: int,
    epochs: int,
    learning_rate: float,
    dropout: float,
    trace_normalize: bool,
    resample: float,
    task: str,
    save_root: str,
    run_name: str,
) -> ExperimentConfig:
    """One ExperimentConfig for a single grid cell (single-layer SPDNet)."""
    return ExperimentConfig(
        experiment_name=f"spdnet_sweep_{'synthetic' if is_synthetic else dataset_name}",
        run_name=run_name,
        dataset=dataset_name,
        subjects=subjects,
        data_type="spd" if is_synthetic else "covariance",
        task=task,
        split_type="random",
        cov_estimator="scm",
        cov_shrinkage=0.0,
        cov_regularization=0.0,
        model_type="SPDNet",
        spdnet_hidden_dim=hidden_dim,
        spdnet_use_batch_norm=False,
        spdnet_epsilon=epsilon,
        spdnet_dropout=dropout,
        spdnet_trace_normalize=trace_normalize,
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
def run_one(
    *,
    dataset_name: str,
    subjects: List[int],
    synthetic_path: Optional[str],
    hidden_dim: int,
    batch_size: int,
    epsilon: float,
    learning_rate: float,
    seed: int,
    epochs: int,
    dropout: float,
    trace_normalize: bool,
    resample: float,
    task: str,
    output_dir: str,
) -> Dict[str, Any]:
    """Run one centralized SPDNet experiment; return a flat metrics record."""
    from experiments.run_centralized_experiment import run_centralized_experiment

    is_synthetic = synthetic_path is not None
    run_name = f"h{hidden_dim}_bs{batch_size}_eps{epsilon:g}_lr{learning_rate:g}_seed{seed}"
    save_dir = os.path.join(output_dir, "runs", run_name)

    cell = dict(hidden_dim=hidden_dim, batch_size=batch_size, epsilon=epsilon,
                learning_rate=learning_rate, seed=seed)
    print(f"\n{'#'*70}\n# {run_name}\n{'#'*70}")

    cfg = build_config(
        dataset_name=dataset_name if not is_synthetic else "synthetic",
        subjects=subjects, is_synthetic=is_synthetic,
        hidden_dim=hidden_dim, batch_size=batch_size, epsilon=epsilon, seed=seed,
        epochs=epochs, learning_rate=learning_rate, dropout=dropout,
        trace_normalize=trace_normalize, resample=resample, task=task, save_root=output_dir,
        run_name=run_name,
    )

    try:
        results = run_centralized_experiment(
            config=cfg,
            dataset_name=dataset_name if not is_synthetic else "synthetic",
            subjects=subjects,
            save_dir=save_dir,
            synthetic_dataset=synthetic_path,   # None for real EEG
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
    return (r["hidden_dim"], r["batch_size"], r["epsilon"], r["learning_rate"])


def summarize(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate per (hidden_dim, batch_size, epsilon, learning_rate) over seeds,
    ranked by val_acc."""
    ok = [r for r in results if r.get("success")]
    summaries: List[Dict[str, Any]] = []
    for key in sorted({_config_key(r) for r in ok}):
        cell = [r for r in ok if _config_key(r) == key]
        va = [r["val_acc"] for r in cell]
        tf = [r["test_f1"] for r in cell]
        ta = [r["test_acc"] for r in cell]
        h, bs, eps, lr = key
        summaries.append({
            "hidden_dim": h, "batch_size": bs, "epsilon": eps, "learning_rate": lr,
            "n_seeds": len(cell),
            "val_acc_mean": float(np.mean(va)), "val_acc_std": float(np.std(va)),
            "test_f1_mean": float(np.mean(tf)), "test_f1_std": float(np.std(tf)),
            "test_acc_mean": float(np.mean(ta)), "test_acc_std": float(np.std(ta)),
            "n_parameters": int(cell[0]["n_parameters"]),
        })
    # Rank by validation accuracy (model selection is validation-based, not test).
    summaries.sort(key=lambda s: s["val_acc_mean"], reverse=True)
    return summaries


def save_and_report(
    results: List[Dict[str, Any]],
    summaries: List[Dict[str, Any]],
    dataset_info: Dict[str, int],
    meta: Dict[str, Any],
    output_dir: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    best = summaries[0] if summaries else None
    payload = {
        "experiment": {"name": "SPDNet centralized hyperparameter sweep",
                       "timestamp": datetime.now().isoformat(), **meta},
        "dataset_info": dataset_info,
        "best_config": best,
        "summary": summaries,           # ranked by val_acc_mean
        "all_runs": results,
    }
    with open(os.path.join(output_dir, "sweep_results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    # CSV of raw runs (one row per cell+seed).
    cols = ["hidden_dim", "batch_size", "epsilon", "learning_rate", "seed",
            "val_acc", "val_loss", "test_acc", "test_f1", "n_parameters",
            "final_epoch", "success"]
    with open(os.path.join(output_dir, "sweep_runs.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in results:
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")

    print(f"\n{'='*88}\nSWEEP SUMMARY (ranked by validation accuracy)\n{'='*88}")
    print(f"{'hidden':>7}{'batch':>7}{'epsilon':>10}{'lr':>9}{'val_acc':>12}"
          f"{'test_f1':>12}{'test_acc':>12}{'params':>9}")
    for s in summaries:
        print(f"{s['hidden_dim']:>7}{s['batch_size']:>7}{s['epsilon']:>10.0e}"
              f"{s['learning_rate']:>9.0e}"
              f"{s['val_acc_mean']:>9.3f}±{s['val_acc_std']:.2f}"
              f"{s['test_f1_mean']:>9.3f}±{s['test_f1_std']:.2f}"
              f"{s['test_acc_mean']:>9.3f}±{s['test_acc_std']:.2f}"
              f"{s['n_parameters']:>9}")
    if best:
        print(f"\nBest (by val_acc): hidden_dim={best['hidden_dim']}, "
              f"batch_size={best['batch_size']}, epsilon={best['epsilon']:g}, "
              f"learning_rate={best['learning_rate']:g}  "
              f"-> test_f1={best['test_f1_mean']:.3f}±{best['test_f1_std']:.2f}, "
              f"test_acc={best['test_acc_mean']:.3f}")
    print(f"{'='*88}")
    print(f"Results written to {output_dir}/sweep_results.json and sweep_runs.csv")


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(
        description="SPDNet centralized hyperparameter sweep "
                    "(hidden_dim x batch_size x epsilon x learning_rate)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Data source (exactly one of --dataset / --synthetic)
    p.add_argument("--dataset", type=str, default=None,
                   choices=sorted(DATASET_CONFIGS), help="MOABB dataset (covariance input).")
    p.add_argument("--synthetic", type=str, default=None,
                   help="Path to a synthetic SPD .npz (from data/synthetic.py). "
                        "Mutually exclusive with --dataset.")
    p.add_argument("--subjects", type=int, nargs="+", default=None,
                   help="Subject IDs (real EEG). Defaults to all subjects of the dataset.")
    p.add_argument("--task", type=str, default="all_classes",
                   choices=["binary", "all_classes", "no_rest"])

    # Grid
    p.add_argument("--hidden-dims", type=int, nargs="+", required=True,
                   help="Hidden dimensions to sweep (each must be <= n_channels).")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 64])
    p.add_argument("--epsilons", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    p.add_argument("--learning-rates", type=float, nargs="+", default=[1e-3],
                   help="Adam base learning rate(s) to sweep.")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])

    # Training
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--dropout", type=float, default=0.0)
    trace = p.add_mutually_exclusive_group()
    trace.add_argument("--trace-normalize", dest="trace_normalize", action="store_true")
    trace.add_argument("--no-trace-normalize", dest="trace_normalize", action="store_false")
    p.set_defaults(trace_normalize=True)
    p.add_argument("--resample", type=float, default=128.0,
                   help="Target sampling rate (Hz) for real EEG; 0 keeps native. "
                        "Never upsamples. Ignored for synthetic.")

    p.add_argument("--output-dir", type=str, default="./spdnet_sweep_results")
    p.add_argument("--dry-run", action="store_true",
                   help="Build and print the grid without running any experiment.")
    args = p.parse_args()

    # ---- validate data source ----
    if (args.dataset is None) == (args.synthetic is None):
        p.error("provide exactly one of --dataset or --synthetic")
    is_synthetic = args.synthetic is not None
    if not is_synthetic and args.subjects is None:
        args.subjects = get_subjects(args.dataset)
        print(f"Using all {len(args.subjects)} subjects for {args.dataset}")
    subjects = [] if is_synthetic else args.subjects

    # ---- dataset dimensions + hidden-dim validation ----
    info = get_dataset_info(args.dataset, subjects, args.synthetic, args.task)
    n_channels, n_classes = info["n_channels"], info["n_classes"]
    hidden_dims = []
    for h in args.hidden_dims:
        if h > n_channels:
            print(f"  [skip] hidden_dim={h} > n_channels={n_channels} (BiMap needs n_out<=n_in)")
        elif h < n_classes:
            print(f"  [warn] hidden_dim={h} < n_classes={n_classes} (very small bottleneck) — kept")
            hidden_dims.append(h)
        else:
            hidden_dims.append(h)
    if not hidden_dims:
        p.error(f"no valid hidden dims (n_channels={n_channels}); all exceeded n_channels")

    grid = list(itertools.product(hidden_dims, args.batch_sizes, args.epsilons,
                                  args.learning_rates, args.seeds))
    n_cells = (len(hidden_dims) * len(args.batch_sizes) * len(args.epsilons)
               * len(args.learning_rates))
    print(f"\nGrid: {len(hidden_dims)} hidden x {len(args.batch_sizes)} batch x "
          f"{len(args.epsilons)} eps x {len(args.learning_rates)} lr = {n_cells} configs "
          f"x {len(args.seeds)} seeds = {len(grid)} runs")
    print(f"  hidden_dims    = {hidden_dims}")
    print(f"  batch_sizes    = {args.batch_sizes}")
    print(f"  epsilons       = {args.epsilons}")
    print(f"  learning_rates = {args.learning_rates}")
    print(f"  seeds          = {args.seeds}")

    if args.dry_run:
        for h, bs, eps, lr, sd in grid:
            print(f"    h{h}_bs{bs}_eps{eps:g}_lr{lr:g}_seed{sd}")
        print("\n[dry-run] no experiments executed.")
        return

    meta = {"dataset": args.dataset, "synthetic": args.synthetic,
            "subjects": subjects, "task": args.task, "epochs": args.epochs,
            "learning_rates": args.learning_rates, "dropout": args.dropout,
            "trace_normalize": args.trace_normalize, "seeds": args.seeds}

    all_results: List[Dict[str, Any]] = []
    for i, (h, bs, eps, lr, sd) in enumerate(grid, 1):
        print(f"\n>>> run {i}/{len(grid)}")
        all_results.append(run_one(
            dataset_name=args.dataset, subjects=subjects, synthetic_path=args.synthetic,
            hidden_dim=h, batch_size=bs, epsilon=eps, learning_rate=lr, seed=sd,
            epochs=args.epochs, dropout=args.dropout,
            trace_normalize=args.trace_normalize, resample=args.resample,
            task=args.task, output_dir=args.output_dir,
        ))
        # checkpoint after every run so a crash doesn't lose progress
        save_and_report(all_results, summarize(all_results), info, meta, args.output_dir)

    print("\nAll runs complete.")


if __name__ == "__main__":
    main()