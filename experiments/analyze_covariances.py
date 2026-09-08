#!/usr/bin/env python3
# file: experiments/analyze_covariances.py
"""
Covariance spectrum analysis for the real MOABB datasets, to calibrate the SPDNet ReEig
floors:

  * epsilon_1 -- the ReEig floor of the FIRST block (lambda -> max(lambda, eps)).
  * epsilon_2 -- the floor of the SECOND block, for a two-block SPDNet.

WHY epsilon_2 NEEDS ITS OWN CALIBRATION.  ReEig is the identity on [eps, inf) and its
image lies in that interval, so after block 1 every eigenvalue is >= eps_1.  Poincare's
separation theorem says a congruence by a SEMI-ORTHOGONAL matrix cannot leave the
spectral interval, so the eigenvalues entering the second ReEig are still >= eps_1.  If
eps_2 <= eps_1 that ReEig is the identity and the two blocks collapse into one, whatever
the depth (Oswald & Massart, arXiv:2606.02490, Prop. 2 and Cor. 2).  eps_2 > eps_1 is
therefore NECESSARY -- and not sufficient: eigenvalues must actually fall in
[eps_1, eps_2) for the nonlinearity to bite.

AND WHY THE PERCENTILE MUST BE CONDITIONAL.  The first ReEig has already lifted its
bottom tail to exactly eps_1, so if eps_1 clamps 15% of the spectrum, the 15th percentile
of the post-block spectrum IS eps_1 -- and eps_2 = eps_1 is precisely the degenerate case.
epsilon_2 is therefore taken at the requested percentile of the eigenvalues left STRICTLY
FREE by eps_1, which keeps eps_2 > eps_1 by construction.

For each dataset the script estimates covariances exactly as the training pipeline does
(build_dataset(..., 'covariance')), reports the raw spectrum, the calibration-frame
spectrum (trace-normalized by default, matching the model), an epsilon-clamping table,
and -- with --hidden-dim-block1 -- the post-block spectrum and epsilon_2.

Numerical scaling is handled entirely by trace-normalization inside SPDNet, so there is
no covariance scale to tune.  This is a diagnostic; it never trains.

Examples
--------
Single-block calibration, all datasets:
    python analyze_covariances.py

Two-block calibration for a 22 -> 16 -> 8 SPDNet:
    python analyze_covariances.py --datasets BNCI2014_001 --hidden-dim-block1 16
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
    pcts = [0.1, 1, 5, 15, 50, 95, 99, 99.9]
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
    `percentile`-th percentile of the calibration-frame spectrum (the spectrum the model
    actually feeds ReEig): eigenvalues below it get lifted to epsilon.  Calibrate on the
    trace-normalized spectrum when the model trace-normalizes, since that is what ReEig
    sees and it makes epsilon transferable across datasets (scale fixed at trace = 1).
    """
    return float(np.percentile(eigs_cal.reshape(-1), percentile))


def post_block_spectrum(covs: np.ndarray, h: int, eps1: float, seed: int = 0,
                        trace_normalize: bool = True) -> Dict[str, Any]:
    """Spectrum entering the SECOND ReEig, given a first block (BiMap -> ReEig).

    W is drawn as a random point of the Stiefel manifold St(d, h).  The question here is
    the ORDER OF MAGNITUDE eps_2 needs to have for the second nonlinearity to bite, and by
    Poincare's separation theorem the spectral interval after a semi-orthogonal congruence
    is contained in the one before it whatever W is -- so a random W is representative
    enough to fix a hyperparameter.  A trained W will shift the spectrum somewhat, and the
    realised clamp fraction will drift during training; that is a known and acceptable
    approximation, stated here rather than hidden.

    Returns the post-block eigenvalues (after the eps_1 floor) together with the fraction
    the FIRST ReEig actually clamped -- the direct measurement of whether that first
    nonlinearity does anything at all on this data.
    """
    x = np.asarray(covs, dtype=np.float64)
    if trace_normalize:
        x = x / np.trace(x, axis1=-2, axis2=-1)[:, None, None]
    d = x.shape[-1]
    if h > d:
        raise ValueError(f"hidden dim {h} > input dim {d}")
    W, _ = np.linalg.qr(np.random.RandomState(seed).normal(size=(d, h)))
    lam = np.linalg.eigvalsh(np.einsum('ij,njk,kl->nil', W.T, x, W))
    lam = np.sort(lam, axis=1)
    clamped = float(np.mean(lam < eps1))
    return {"eigs": np.clip(lam, eps1, None), "eigs_prefloor": lam,
            "frac_clamped_by_eps1": clamped}


def recommend_epsilon2(post_eigs: np.ndarray, eps1: float, percentile: float) -> float:
    """eps_2 at `percentile` of the post-block spectrum, ABOVE the eps_1 floor.

    Conditioning on the strictly-free eigenvalues is what keeps eps_2 > eps_1: the raw
    percentile would return eps_1 itself whenever eps_1 clamped more than `percentile`% of
    the spectrum, and eps_2 = eps_1 makes the second ReEig the identity.
    """
    free = post_eigs.reshape(-1)
    free = free[free > eps1]
    if free.size == 0:
        raise ValueError(
            f"every eigenvalue sits at the eps_1 floor {eps1:g}: the first ReEig "
            "saturates the spectrum, and a second block cannot add anything.")
    return float(np.percentile(free, percentile))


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
    eigs = np.clip(eigs, 0.0, None)                          # tiny negatives -> 0
    raw = spectrum_stats(eigs)

    # Calibration frame = the spectrum the model actually feeds ReEig.  With
    # trace-normalization each matrix is divided by its trace (eigenvalues sum to 1),
    # which makes epsilon transferable across datasets.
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

    block2 = None
    if args.hidden_dim_block1:
        try:
            h1 = args.hidden_dim_block1
            # THE FRAME THE FIRST ReEig ACTUALLY SEES.  Calibrating eps_1 on the INPUT
            # spectrum is wrong whenever the BiMap reduces dimension: by Poincare
            # interlacing the eigenvalues of W^T X W satisfy mu_i >= lambda_{i+d-h}, so
            # the congruence removes exactly the bottom tail eps_1 was set to rectify.
            # Measured here: an input-frame eps_1 clamps a few percent at best, and
            # nothing at all when d >> h.  eps_1 is therefore RE-calibrated on the
            # post-congruence spectrum, which is what makes the nonlinearity do anything.
            pre = post_block_spectrum(covs, h1, 0.0,
                                      trace_normalize=args.trace_normalize)
            frac_input_frame = float(np.mean(pre["eigs_prefloor"] < eps))
            eps1_post_exact = recommend_epsilon(pre["eigs_prefloor"], pct)
            eps1_post = _round_1sig(eps1_post_exact)

            pb = post_block_spectrum(covs, h1, eps1_post,
                                     trace_normalize=args.trace_normalize)
            eps2_exact = recommend_epsilon2(pb["eigs"], eps1_post, pct)
            # Rounding must never undo the strict inequality: eps_2 == eps_1 is exactly
            # the degenerate schedule, so fall back to more significant figures on BOTH
            # thresholds rather than emit a pair that collapses the second block.
            eps2 = _round_1sig(eps2_exact)
            if eps2 <= eps1_post:
                eps1_post = float(f"{eps1_post_exact:.3g}")
                eps2 = float(f"{eps2_exact:.3g}")
            if eps2 <= eps1_post:
                raise ValueError(
                    f"eps_2 ({eps2_exact:.4g}) is not separated from eps_1 "
                    f"({eps1_post_exact:.4g}) at this percentile: the post-block spectrum "
                    "is too concentrated for a second ReEig to bite. Lower "
                    "--epsilon-clamp-percentile, or take the second block as pointless.")
            block2 = {
                "hidden_dim_block1": h1,
                "frac_clamped_by_input_frame_epsilon1": frac_input_frame,
                "recommended_epsilon1_post": eps1_post,
                "recommended_epsilon1_post_exact": eps1_post_exact,
                "frac_clamped_by_epsilon1": pb["frac_clamped_by_eps1"],
                "post_congruence_spectrum": spectrum_stats(pre["eigs_prefloor"]),
                "post_block_spectrum": spectrum_stats(pb["eigs"]),
                "recommended_epsilon2": eps2,
                "recommended_epsilon2_exact": eps2_exact,
                "epsilon2_clamp_table": epsilon_clamp_table(pb["eigs"],
                                                            args.epsilon_candidates),
            }
        except ValueError as e:
            print(f"  [block2] {e}")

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
        "block2": block2,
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
    print(f"  recommended epsilon_1 = {r['recommended_epsilon']:g} "
          f"(exact {r['recommended_epsilon_exact']:.2e}; clamps ~{r['epsilon_clamp_percentile']:g}% "
          f"of eigenvalues, ReEig as rectifier)")
    print(f"  {'epsilon':>10}{'%eig clamped':>16}{'%matrices clamped':>20}")
    for row in r["epsilon_clamp_table"]:
        print(f"  {row['epsilon']:>10.0e}{100*row['frac_eigenvalues_clamped']:>15.2f}%"
              f"{100*row['frac_matrices_clamped']:>19.2f}%")

    b = r.get("block2")
    if b:
        print(f"  -- after the block-1 congruence ({r['n_channels']} -> "
              f"{b['hidden_dim_block1']}, random Stiefel W) --")
        print(f"  the INPUT-frame epsilon_1 = {r['recommended_epsilon']:g} clamps only "
              f"{100*b['frac_clamped_by_input_frame_epsilon1']:.2f}% here: the congruence "
              "already removed the bottom tail (Poincare interlacing), so a threshold "
              "calibrated before it is largely inert.")
        print(f"  RE-calibrated epsilon_1 = {b['recommended_epsilon1_post']:g} "
              f"(exact {b['recommended_epsilon1_post_exact']:.2e}) -> clamps "
              f"{100*b['frac_clamped_by_epsilon1']:.2f}%")
        print(f"  recommended epsilon_2 = {b['recommended_epsilon2']:g} "
              f"(exact {b['recommended_epsilon2_exact']:.2e}; "
              f"{r['epsilon_clamp_percentile']:g}th percentile of the eigenvalues left "
              "FREE by epsilon_1)")
        print(f"  --hidden-dims {b['hidden_dim_block1']},<h2>  "
              f"--epsilons {b['recommended_epsilon1_post']:g},{b['recommended_epsilon2']:g}")


def write_outputs(results: List[Dict[str, Any]], output_dir: str, meta: Dict[str, Any]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "covariance_analysis.json"), "w") as f:
        json.dump({"meta": meta, "datasets": results}, f, indent=2, cls=NumpyEncoder)

    lines = ["COVARIANCE ANALYSIS — ReEig calibration",
             f"generated {datetime.now().isoformat()}",
             f"frame: {'trace-normalized' if meta.get('trace_normalize') else 'raw'};  "
             f"epsilon clamps ~{meta.get('epsilon_clamp_percentile')}% of eigenvalues "
             "(ReEig as rectifier)",
             "=" * 104,
             f"{'dataset':<20}{'dim':>5}{'T/C':>7}{'SPD%':>7}{'log10cond':>11}"
             f"{'eps_in':>10}{'%clamp_in':>11}{'eps_1':>11}{'eps_2':>11}{'%clamp1':>9}",
             "-" * 104]
    for r in results:
        b = r.get("block2") or {}
        e1 = f"{b['recommended_epsilon1_post']:g}" if b else "-"
        e2 = f"{b['recommended_epsilon2']:g}" if b else "-"
        cin = f"{100*b['frac_clamped_by_input_frame_epsilon1']:.1f}" if b else "-"
        c1 = f"{100*b['frac_clamped_by_epsilon1']:.1f}" if b else "-"
        lines.append(
            f"{r['dataset']:<20}{r['n_channels']:>5}{r['tc_ratio']:>7.1f}"
            f"{r['recommended_epsilon']:>10g}{cin:>11}{e1:>11}{e2:>11}{c1:>9}")
    lines += ["=" * 104,
              "Apply: --epsilons eps_1[,eps_2] together with --hidden-dims.",
              "epsilon_2 MUST strictly exceed epsilon_1: with semi-orthogonal BiMap",
              "weights the spectrum after a block is contained in the spectrum before it",
              "(Poincare separation), so a non-increasing threshold leaves the second ReEig",
              "acting as the identity and the two blocks collapse into one.",
              "eps_in is epsilon calibrated on the INPUT covariance spectrum, and %clamp_in",
              "what it clamps once the BiMap congruence has been applied. When the BiMap",
              "reduces dimension this is near zero: by Poincare interlacing the congruence",
              "already removes the bottom tail that eps_in was set to rectify, so the ReEig",
              "is inert and the block is a congruence followed by LogEig. eps_1 is the same",
              "percentile taken in the POST-CONGRUENCE frame, which is the one the ReEig",
              "actually sees, and %clamp1 confirms it clamps the intended fraction."]
    report = "\n".join(lines)
    with open(os.path.join(output_dir, "covariance_analysis.txt"), "w") as f:
        f.write(report + "\n")
    print("\n" + report)
    print(f"\nWritten: {output_dir}/covariance_analysis.json and .txt")


def main():
    p = argparse.ArgumentParser(
        description="Covariance spectrum analysis -> ReEig epsilon calibration",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--datasets", type=str, nargs="+", default=sorted(DATASET_CONFIGS),
                   choices=sorted(DATASET_CONFIGS), help="Datasets to analyze.")
    p.add_argument("--max-subjects", type=int, default=5,
                   help="Cap subjects per dataset.")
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
                        "upsamples. Default 128 matches the training default.")
    tn = p.add_mutually_exclusive_group()
    tn.add_argument("--trace-normalize", dest="trace_normalize", action="store_true",
                    help="Calibrate on the trace-normalized spectrum (matches SPDNet).")
    tn.add_argument("--no-trace-normalize", dest="trace_normalize", action="store_false",
                    help="Calibrate on the raw (un-normalized) spectrum instead.")
    p.set_defaults(trace_normalize=True)
    p.add_argument("--epsilon-clamp-percentile", type=float, default=15.0,
                   help="Target ReEig clamp fraction: epsilon = this percentile of the "
                        "calibration spectrum. Try 10-25.")
    p.add_argument("--hidden-dim-block1", type=int, default=None,
                   help="If set, also calibrate the SECOND ReEig: simulate BiMap "
                        "(d -> this) with a random Stiefel W followed by ReEig at the "
                        "recommended epsilon_1, and report epsilon_2. Required for a "
                        "two-block SPDNet, where epsilon_2 must strictly exceed "
                        "epsilon_1 or the second ReEig is the identity.")
    p.add_argument("--epsilon-candidates", type=float, nargs="+",
                   default=[1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
                   help="Round epsilons to tabulate clamp fractions for.")
    p.add_argument("--output-dir", type=str, default="./covariance_analysis")
    args = p.parse_args()

    print(f"Analyzing {len(args.datasets)} dataset(s): {args.datasets}  "
          f"(frame: {'trace-normalized' if args.trace_normalize else 'raw'}, "
          f"epsilon clamp ~{args.epsilon_clamp_percentile:g}%"
          + (f", block-1 hidden dim {args.hidden_dim_block1}"
             if args.hidden_dim_block1 else "") + ")")
    results = [r for r in (analyze_one(d, args) for d in args.datasets) if r is not None]
    if not results:
        print("No datasets analyzed successfully.")
        return
    meta = {"task": args.task, "estimator": args.estimator, "shrinkage": args.shrinkage,
            "regularization": args.regularization, "resample": args.resample,
            "max_subjects": args.max_subjects, "max_samples": args.max_samples,
            "trace_normalize": args.trace_normalize,
            "hidden_dim_block1": args.hidden_dim_block1,
            "epsilon_clamp_percentile": args.epsilon_clamp_percentile}
    write_outputs(results, args.output_dir, meta)


if __name__ == "__main__":
    main()
