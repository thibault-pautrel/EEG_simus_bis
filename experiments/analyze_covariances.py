#!/usr/bin/env python3
# file: experiments/analyze_covariances.py
"""
Covariance spectrum analysis for the real MOABB datasets, to calibrate the
SPDNet ReEig floor:

  * epsilon    -- the ReEig eigenvalue floor (lambda -> max(lambda, epsilon)).
                  Should sit just above the noise floor of the spectrum.

For each dataset it estimates covariances exactly as the training pipeline does
(build_dataset(..., 'covariance')), then reports the raw spectrum, the
calibration-frame spectrum (trace-normalized by default, matching the model),
and an epsilon-clamping table so you can pick the floor with the clamped
fraction in view. Nothing is mutated -- the recommended epsilon is printed/saved
for you to copy into the sweep (--epsilons).

Numerical scaling is handled entirely by trace-normalization inside SPDNet, so
there is no covariance scale to tune.

This is a diagnostic; it never trains.

Examples
--------
All considered datasets, 5 subjects each, default caps:
    python analyze_covariances.py

A subset, more subjects, custom epsilon grid:
    python analyze_covariances.py --datasets Weibo2014 PhysionetMI Cho2017 \
        --max-subjects 8 --epsilon-candidates 1e-1 1e-2 1e-3 1e-4 1e-5
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

# Lightweight imports only; moabb / data_utils are imported lazily in load_covariances.
from data.registry import DATASET_CONFIGS, get_subjects, get_sampling_rate


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


# --------------------------------------------------------------------------- #
#  Pure analysis (no moabb) -- unit-testable
# --------------------------------------------------------------------------- #
def spectrum_stats(eigs: np.ndarray) -> Dict[str, Any]:
    """Summarise an (N, C) array of per-matrix ascending eigenvalues."""
    N, C = eigs.shape
    flat = eigs.reshape(-1)
    per_min = eigs[:, 0]
    per_max = eigs[:, -1]
    pos = np.clip(per_min, 1e-30, None)
    cond = per_max / pos
    pcts = [0.1, 1, 5, 50, 95, 99, 99.9]
    return {
        "n_matrices": int(N), "dim": int(C),
        "eig_mean": float(flat.mean()), "eig_median": float(np.median(flat)),
        "eig_percentiles": {f"p{p}": float(np.percentile(flat, p)) for p in pcts},
        "min_eig_mean": float(per_min.mean()),
        "min_eig_p1": float(np.percentile(per_min, 1)),
        "min_eig_min": float(per_min.min()),
        "max_eig_mean": float(per_max.mean()), "max_eig_max": float(per_max.max()),
        "log10_cond_mean": float(np.log10(cond).mean()),
        "log10_cond_p99": float(np.percentile(np.log10(cond), 99)),
        "spd_percentage": float(100.0 * np.mean(per_min > 0)),
        "effective_rank_mean": float(np.mean(np.sum(eigs > 1e-6 * per_max[:, None], axis=1))),
    }


def epsilon_clamp_table(eigs_scaled: np.ndarray, candidates: List[float]) -> List[Dict[str, float]]:
    """For each candidate epsilon, fraction of eigenvalues and of matrices clamped."""
    flat = eigs_scaled.reshape(-1)
    table = []
    for eps in sorted(candidates):
        below = eigs_scaled < eps
        table.append({
            "epsilon": float(eps),
            "frac_eigenvalues_clamped": float(np.mean(flat < eps)),
            "frac_matrices_clamped": float(np.mean(below.any(axis=1))),
        })
    return table


def _round_1sig(x: float) -> float:
    """Round to 1 significant figure for a clean hyperparameter value."""
    if not np.isfinite(x) or x <= 0:
        return float(x)
    from math import floor, log10
    return float(round(x, -int(floor(log10(x)))))


def recommend_epsilon(eigs_cal: np.ndarray, percentile: float) -> float:
    """ReEig floor that clamps ~`percentile`% of the eigenvalues.

    ReEig is treated as a rectifying nonlinearity, so epsilon is set to the
    `percentile`-th percentile of the calibration-frame spectrum (the spectrum
    the model actually feeds ReEig): eigenvalues below it get lifted to epsilon.
    Calibrate on the trace-normalized spectrum when the model trace-normalizes,
    since that is what ReEig sees and it makes epsilon transferable across
    datasets (the scale is fixed at trace = 1).
    """
    return float(np.percentile(eigs_cal.reshape(-1), percentile))


# --------------------------------------------------------------------------- #
#  Loading (needs moabb) -- isolated for testability
# --------------------------------------------------------------------------- #
def load_covariances(
    dataset_name: str, subjects: List[int], task: str, estimator: str,
    shrinkage: float, regularization: float, resample: Optional[float],
    max_samples: Optional[int], seed: int = 0,
) -> Dict[str, Any]:
    """Estimate covariances the same way the training pipeline does."""
    from data.data_utils import load_moabb_dataset, filter_binary_task, resolve_resample
    from data.datasets import build_dataset

    target = resolve_resample(resample, get_sampling_rate(dataset_name))
    X, y, meta = load_moabb_dataset(dataset_name, subjects, resample=target,
                                    fmin=8.0, fmax=32.0, verbose=False)
    X, y, meta = filter_binary_task(X=X, y=y, meta=meta, task=task,
                                    dataset_name=dataset_name, verbose=False)
    ds = build_dataset(X, y, "covariance", estimator=estimator, shrinkage=shrinkage,
                       regularization=regularization)
    covs = np.asarray(ds.covs, dtype=np.float64)            # (N, C, C)
    if max_samples is not None and covs.shape[0] > max_samples:
        idx = np.random.RandomState(seed).choice(covs.shape[0], max_samples, replace=False)
        covs = covs[idx]
    return {"covs": covs, "n_channels": int(X.shape[1]),
            "n_timepoints": int(X.shape[2]), "n_classes": int(len(np.unique(y)))}


def analyze_one(dataset_name: str, args) -> Optional[Dict[str, Any]]:
    subjects = get_subjects(dataset_name)
    if args.max_subjects is not None:
        subjects = subjects[: args.max_subjects]
    print(f"\n{'='*78}\n{dataset_name}  (subjects: {subjects})\n{'='*78}")
    try:
        loaded = load_covariances(
            dataset_name, subjects, args.task, args.estimator, args.shrinkage,
            args.regularization, args.resample, args.max_samples)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc()
        print(f"[skip] {dataset_name}: {e}")
        return None

    covs = loaded["covs"]
    eigs = np.linalg.eigvalsh(covs)                          # (N, C) ascending
    eigs = np.clip(eigs, 0.0, None)                          # tiny negatives -> 0 (numerical)
    raw = spectrum_stats(eigs)

    # Calibration frame = the spectrum the model actually feeds ReEig.
    # With trace-normalization each matrix is divided by its trace (eigenvalues
    # sum to 1), which is what ReEig sees and makes epsilon transferable across
    # datasets. Without trace-normalization the model feeds raw covariances to
    # ReEig (there is no covariance pre-scaling any more), so epsilon is
    # calibrated directly on the raw spectrum.
    if args.trace_normalize:
        cal = eigs / eigs.sum(axis=1, keepdims=True)
        frame = "trace-normalized"
    else:
        cal = eigs
        frame = "raw (no trace-normalization)"
    cal_stats = spectrum_stats(cal)

    pct = args.epsilon_clamp_percentile
    eps_exact = recommend_epsilon(cal, pct)
    eps = _round_1sig(eps_exact)
    table = epsilon_clamp_table(cal, args.epsilon_candidates)

    C, T = loaded["n_channels"], loaded["n_timepoints"]
    res = {
        "dataset": dataset_name, "n_channels": C, "n_timepoints": T,
        "n_classes": loaded["n_classes"], "tc_ratio": float(T / C),
        "sampling_rate": get_sampling_rate(dataset_name),
        "estimator": args.estimator, "regularization": args.regularization,
        "trace_normalize": args.trace_normalize, "calibration_frame": frame,
        "raw_spectrum": raw,
        "calibration_spectrum": cal_stats,
        "epsilon_clamp_percentile": pct,
        "recommended_epsilon": eps,
        "recommended_epsilon_exact": eps_exact,
        "epsilon_clamp_table": table,
    }
    _print_one(res)
    return res


def _print_one(r: Dict[str, Any]) -> None:
    raw, cal = r["raw_spectrum"], r["calibration_spectrum"]
    print(f"  dim={r['n_channels']}  T/C={r['tc_ratio']:.1f}  SPD={raw['spd_percentage']:.1f}%  "
          f"log10(cond) mean={raw['log10_cond_mean']:.1f} p99={raw['log10_cond_p99']:.1f}")
    print(f"  raw   eig: mean={raw['eig_mean']:.2e} median={raw['eig_median']:.2e} "
          f"max={raw['max_eig_mean']:.2e} min(p1)={raw['min_eig_p1']:.2e}")
    if r["tc_ratio"] < 4:
        print("  [warn] T/C < 4: covariances likely rank-deficient -> consider lwf shrinkage")
    elif r["tc_ratio"] < 10:
        print("  [note] T/C < 10: mild ill-conditioning; lwf shrinkage may help")
    print(f"  calibration frame: {r['calibration_frame']}  "
          f"-> eig mean={cal['eig_mean']:.2e} median={cal['eig_median']:.2e}")
    print(f"  recommended epsilon = {r['recommended_epsilon']:g} "
          f"(exact {r['recommended_epsilon_exact']:.2e}; clamps ~{r['epsilon_clamp_percentile']:g}% "
          f"of eigenvalues, ReEig as rectifier)")
    print(f"  {'epsilon':>10}{'%eig clamped':>16}{'%matrices clamped':>20}")
    for row in r["epsilon_clamp_table"]:
        print(f"  {row['epsilon']:>10.0e}{100*row['frac_eigenvalues_clamped']:>15.2f}%"
              f"{100*row['frac_matrices_clamped']:>19.2f}%")


def write_outputs(results: List[Dict[str, Any]], output_dir: str, meta: Dict[str, Any]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "covariance_analysis.json"), "w") as f:
        json.dump({"meta": meta, "datasets": results}, f, indent=2, cls=NumpyEncoder)

    lines = ["COVARIANCE ANALYSIS — epsilon calibration",
             f"generated {datetime.now().isoformat()}",
             f"frame: {'trace-normalized' if meta.get('trace_normalize') else 'raw'};  "
             f"epsilon clamps ~{meta.get('epsilon_clamp_percentile')}% of eigenvalues (ReEig as rectifier)",
             "=" * 92,
             f"{'dataset':<20}{'dim':>5}{'T/C':>7}{'SPD%':>7}{'log10cond':>11}"
             f"{'mean_eig':>12}{'max_eig':>12}{'rec_eps':>11}",
             "-" * 92]
    for r in results:
        raw = r["raw_spectrum"]
        lines.append(
            f"{r['dataset']:<20}{r['n_channels']:>5}{r['tc_ratio']:>7.1f}"
            f"{raw['spd_percentage']:>7.1f}{raw['log10_cond_mean']:>11.1f}"
            f"{raw['eig_mean']:>12.2e}{raw['max_eig_mean']:>12.2e}"
            f"{r['recommended_epsilon']:>11g}")
    lines += ["=" * 92,
              "Apply: pass the chosen epsilon(s) to spdnet_hparam_sweep.py via --epsilons.",
              "Epsilon is set so ReEig rectifies the bottom ~P% of the spectrum (the frame the",
              "model feeds ReEig). With trace-normalization epsilon is transferable across",
              "datasets (the scale is fixed at trace = 1).",
              "Use the clamp table in covariance_analysis.json to pick a softer/harder floor."]
    report = "\n".join(lines)
    with open(os.path.join(output_dir, "covariance_analysis.txt"), "w") as f:
        f.write(report + "\n")
    print("\n" + report)
    print(f"\nWritten: {output_dir}/covariance_analysis.json and .txt")


def main():
    p = argparse.ArgumentParser(
        description="Covariance spectrum analysis -> epsilon calibration",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--datasets", type=str, nargs="+", default=sorted(DATASET_CONFIGS),
                   choices=sorted(DATASET_CONFIGS), help="Datasets to analyze.")
    p.add_argument("--max-subjects", type=int, default=5,
                   help="Cap subjects per dataset (None-like large value to use all).")
    p.add_argument("--max-samples", type=int, default=2000,
                   help="Cap covariance matrices analyzed per dataset (random subsample).")
    p.add_argument("--task", type=str, default="all_classes",
                   choices=["binary", "all_classes", "no_rest"])
    p.add_argument("--estimator", type=str, default="scm", choices=["scm", "lwf"])
    p.add_argument("--shrinkage", type=float, default=0.0, help="lwf shrinkage intensity.")
    p.add_argument("--regularization", type=float, default=0.0,
                   help="Diagonal floor added before analysis (training default is 0.0).")
    p.add_argument("--resample", type=float, default=128.0,
                   help="Target sampling rate (Hz) to analyze at; 0 keeps native. Never "
                        "upsamples. Default 128 matches the training default so the spectrum "
                        "(and epsilon) reflect what the model will actually see.")
    tn = p.add_mutually_exclusive_group()
    tn.add_argument("--trace-normalize", dest="trace_normalize", action="store_true",
                    help="Calibrate on the trace-normalized spectrum (matches SPDNet "
                         "trace_normalize=True; epsilon transferable across datasets).")
    tn.add_argument("--no-trace-normalize", dest="trace_normalize", action="store_false",
                    help="Calibrate on the raw (un-normalized) spectrum instead.")
    p.set_defaults(trace_normalize=True)
    p.add_argument("--epsilon-clamp-percentile", type=float, default=15.0,
                   help="Target ReEig clamp fraction: epsilon = this percentile of the "
                        "calibration spectrum (rectifies the bottom ~P%%). Try 10-25.")
    p.add_argument("--epsilon-candidates", type=float, nargs="+",
                   default=[1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
                   help="Round epsilons to tabulate clamp fractions for.")
    p.add_argument("--output-dir", type=str, default="./covariance_analysis")
    args = p.parse_args()

    print(f"Analyzing {len(args.datasets)} dataset(s): {args.datasets}  "
          f"(frame: {'trace-normalized' if args.trace_normalize else 'raw'}, "
          f"epsilon clamp ~{args.epsilon_clamp_percentile:g}%)")
    results = [r for r in (analyze_one(d, args) for d in args.datasets) if r is not None]
    if not results:
        print("No datasets analyzed successfully.")
        return
    meta = {"task": args.task, "estimator": args.estimator, "shrinkage": args.shrinkage,
            "regularization": args.regularization, "resample": args.resample,
            "max_subjects": args.max_subjects, "max_samples": args.max_samples,
            "trace_normalize": args.trace_normalize,
            "epsilon_clamp_percentile": args.epsilon_clamp_percentile}
    write_outputs(results, args.output_dir, meta)


if __name__ == "__main__":
    main()