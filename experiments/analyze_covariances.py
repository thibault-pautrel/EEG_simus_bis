#!/usr/bin/env python3
# file: experiments/analyze_covariances.py
"""
Covariance spectrum analysis for the real MOABB datasets, to calibrate the two
SPDNet pre-processing knobs:

  * cov_scale  -- a global divisor applied to every covariance (CovarianceDataset
                  divides by it). Brings eigenvalues into a numerically
                  comfortable range for LogEig/ReEig.
  * epsilon    -- the ReEig eigenvalue floor (lambda -> max(lambda, epsilon)).
                  Should sit just above the noise floor of the spectrum.

For each dataset it estimates covariances exactly as the training pipeline does
(build_dataset(..., 'covariance')), at scale=1.0, then reports the raw spectrum,
a recommended power-of-ten cov_scale, the resulting post-scale spectrum, and an
epsilon-clamping table so you can pick the floor with the clamped fraction in
view. Nothing is mutated -- recommendations are printed/saved for you to copy
into the registry (data/registry.py: cov_scale) and the sweep (--epsilons).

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
from data.registry import DATASET_CONFIGS, get_subjects, get_cov_scale, get_sampling_rate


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
def _pow10(x: float) -> float:
    """Nearest power of ten to a positive number (1.0 for non-positive)."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    return float(10.0 ** round(np.log10(x)))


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


def recommend_scale(stats: Dict[str, Any], target: str) -> float:
    """Power-of-ten cov_scale that brings the chosen eigenvalue stat near 1."""
    ref = stats["max_eig_mean"] if target == "max" else stats["eig_mean"]
    return _pow10(ref)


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
    """Estimate covariances (scale=1.0) the same way the training pipeline does."""
    from data.data_utils import load_moabb_dataset, filter_binary_task, resolve_resample
    from data.datasets import build_dataset

    target = resolve_resample(resample, get_sampling_rate(dataset_name))
    X, y, meta = load_moabb_dataset(dataset_name, subjects, resample=target,
                                    fmin=8.0, fmax=32.0, verbose=False)
    X, y, meta = filter_binary_task(X=X, y=y, meta=meta, task=task,
                                    dataset_name=dataset_name, verbose=False)
    ds = build_dataset(X, y, "covariance", estimator=estimator, shrinkage=shrinkage,
                       regularization=regularization, scale=1.0)
    covs = np.asarray(ds.covs, dtype=np.float64)            # (N, C, C), scale=1.0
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
    # sum to 1), so cov_scale is irrelevant; otherwise we apply the recommended
    # power-of-ten cov_scale.
    if args.trace_normalize:
        cal = eigs / eigs.sum(axis=1, keepdims=True)
        scale = 1.0
        frame = "trace-normalized"
    else:
        scale = recommend_scale(raw, args.scale_target)
        cal = eigs / scale
        frame = f"cov_scale={scale:g}"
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
        "recommended_cov_scale": scale,
        "cov_scale_needed": (not args.trace_normalize),
        "current_registry_cov_scale": get_cov_scale(dataset_name, 1.0),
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
    if r["cov_scale_needed"]:
        print(f"  recommended cov_scale = {r['recommended_cov_scale']:g}  "
              f"(registry currently {r['current_registry_cov_scale']:g})")
    else:
        print(f"  cov_scale: not needed (trace-normalized; registry "
              f"{r['current_registry_cov_scale']:g} is ignored by the model)")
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

    lines = ["COVARIANCE ANALYSIS — scale & epsilon calibration",
             f"generated {datetime.now().isoformat()}",
             f"frame: {'trace-normalized' if meta.get('trace_normalize') else 'cov_scale'};  "
             f"epsilon clamps ~{meta.get('epsilon_clamp_percentile')}% of eigenvalues (ReEig as rectifier)",
             "=" * 110,
             f"{'dataset':<20}{'dim':>5}{'T/C':>7}{'SPD%':>7}{'log10cond':>11}"
             f"{'mean_eig':>12}{'max_eig':>12}{'rec_scale':>11}{'cur_scale':>11}{'rec_eps':>11}",
             "-" * 110]
    for r in results:
        raw = r["raw_spectrum"]
        scale_col = f"{r['recommended_cov_scale']:g}" if r["cov_scale_needed"] else "n/a"
        lines.append(
            f"{r['dataset']:<20}{r['n_channels']:>5}{r['tc_ratio']:>7.1f}"
            f"{raw['spd_percentage']:>7.1f}{raw['log10_cond_mean']:>11.1f}"
            f"{raw['eig_mean']:>12.2e}{raw['max_eig_mean']:>12.2e}"
            f"{scale_col:>11}{r['current_registry_cov_scale']:>11g}"
            f"{r['recommended_epsilon']:>11g}")
    lines += ["=" * 110,
              "Apply: pass the chosen epsilon(s) to spdnet_hparam_sweep.py via --epsilons.",
              "Epsilon is set so ReEig rectifies the bottom ~P% of the spectrum (the frame the",
              "model feeds ReEig). With trace-normalization cov_scale is not needed and epsilon",
              "is transferable across datasets; without it, also set cov_scale in data/registry.py.",
              "Use the clamp table in covariance_analysis.json to pick a softer/harder floor."]
    report = "\n".join(lines)
    with open(os.path.join(output_dir, "covariance_analysis.txt"), "w") as f:
        f.write(report + "\n")
    print("\n" + report)
    print(f"\nWritten: {output_dir}/covariance_analysis.json and .txt")


def main():
    p = argparse.ArgumentParser(
        description="Covariance spectrum analysis -> cov_scale & epsilon calibration",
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
    p.add_argument("--scale-target", type=str, default="mean", choices=["mean", "max"],
                   help="Bring this eigenvalue stat near 1 when recommending cov_scale "
                        "(only used without trace-normalization).")
    tn = p.add_mutually_exclusive_group()
    tn.add_argument("--trace-normalize", dest="trace_normalize", action="store_true",
                    help="Calibrate on the trace-normalized spectrum (matches SPDNet "
                         "trace_normalize=True; cov_scale then irrelevant).")
    tn.add_argument("--no-trace-normalize", dest="trace_normalize", action="store_false",
                    help="Calibrate on the cov_scale-scaled spectrum instead.")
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
          f"(frame: {'trace-normalized' if args.trace_normalize else 'cov_scale'}, "
          f"epsilon clamp ~{args.epsilon_clamp_percentile:g}%)")
    results = [r for r in (analyze_one(d, args) for d in args.datasets) if r is not None]
    if not results:
        print("No datasets analyzed successfully.")
        return
    meta = {"task": args.task, "estimator": args.estimator, "shrinkage": args.shrinkage,
            "regularization": args.regularization, "resample": args.resample,
            "max_subjects": args.max_subjects, "max_samples": args.max_samples,
            "scale_target": args.scale_target, "trace_normalize": args.trace_normalize,
            "epsilon_clamp_percentile": args.epsilon_clamp_percentile}
    write_outputs(results, args.output_dir, meta)


if __name__ == "__main__":
    main()