#!/usr/bin/env python3
# file: analysis/tangent_baseline.py
"""
The no-network baseline: log-Euclidean tangent features + logistic regression.

WHY IT DECIDES HOW THE PAPER READS.  The campaign shows that a RANDOM BiMap followed by a
personalised linear probe matches -- and on two datasets beats -- the fully trained
federated SPDNet.  The first question a reader asks is then: does the network contribute
anything at all, or would half-vectorised log-covariances and a per-subject logistic
regression do as well?  Without that number the result is "the learned BiMap adds little";
with it, the claim becomes the sharper and more useful "on cross-subject EEG the shared
representation adds little against a personalised decision layer".

WHAT IT COMPUTES.  Exactly SPDNet with the BiMap removed:

    Sigma -> [trace-normalise] -> logm -> vech -> linear classifier

so the only thing dropped between this and the random-trunk arm is the random Stiefel
projection, and the only thing dropped against the trained arm is the projection AND its
training.  Two head scopes, mirroring the federated design:

    personalised  one logistic regression per client, fitted on its own training split.
                  The counterpart of the local-FC arm.
    pooled        one logistic regression fitted on every client's training data at once.
                  The counterpart of the federated head -- and an UPPER bound on it, since
                  a central fit sees the pooled data directly rather than through rounds
                  of averaging.  If the federated arm does not beat this, federation is
                  buying nothing here.

The clients, splits and seeds are rebuilt exactly as the federated runs build them, so the
numbers sit in the same table as the rest.

    python3 analysis/tangent_baseline.py --dataset BNCI2014_001 --seed 7
    python3 analysis/tangent_baseline.py --all            # every dataset x seed
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# torch, the project modules and sklearn are imported LAZILY, inside the compute path.
# --summary only reads JSON, and it has to work from a shell where the venv is not
# activated -- which is exactly where one looks at results.
sys.path.insert(0, str(Path(__file__).parent.parent))

DATASETS = {
    # dataset      : (subjects_per_client, batch_size)
    "BNCI2014_001": (3, 96),
    "Cho2017":      (2, 32),
    "Weibo2014":    (2, 96),
    "Schirrmeister2017": (1, 32),
}
SEEDS = (7, 42, 123, 400, 800, 1200, 1600, 2000, 2400, 2800)


def _tangent(x: np.ndarray, trace_normalize: bool = True) -> np.ndarray:  # noqa: D401
    """(n, d, d) SPD -> (n, d(d+1)/2) half-vectorised matrix logarithm.

    Trace normalisation and the sqrt(2) weighting of the off-diagonal entries match
    SPDNet's own forward, so the feature space is the one the network sees after LogEig
    and Vech -- with the BiMap taken out.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != x.shape[-2]:
        raise ValueError(
            f"expected SPD matrices (n, d, d), got {x.shape}. The loaders are returning "
            "raw epochs: set data_type='covariance' on the config.")
    if trace_normalize:
        tr = np.trace(x, axis1=-2, axis2=-1)[:, None, None]
        x = x / np.clip(tr, 1e-8, None)
    w, v = np.linalg.eigh(x)
    w = np.clip(w, 1e-10, None)
    logx = (v * np.log(w)[:, None, :]) @ np.transpose(v, (0, 2, 1))
    d = logx.shape[-1]
    iu = np.triu_indices(d, k=1)
    diag = logx[:, np.arange(d), np.arange(d)]
    off = logx[:, iu[0], iu[1]] * np.sqrt(2.0)
    return np.concatenate([diag, off], axis=1)


def _riemann_tangent(fit: np.ndarray, xs: List[np.ndarray]) -> List[np.ndarray]:
    """Tangent space at the Riemannian (affine-invariant) mean of `fit`, the classical
    TS+LR features (pyriemann), after the same trace normalisation as SPDNet."""
    from pyriemann.tangentspace import TangentSpace

    def tn(x):
        x = np.asarray(x, dtype=np.float64)
        return x / np.clip(np.trace(x, axis1=-2, axis2=-1)[:, None, None], 1e-8, None)
    ts = TangentSpace(metric="riemann").fit(tn(fit))
    return [ts.transform(tn(x)) for x in xs]


def _dump(loader) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for x, y in loader:
        xs.append(x.detach().cpu().numpy())
        ys.append(y.detach().cpu().numpy())
    if not xs:
        return np.zeros((0, 1, 1)), np.zeros((0,), dtype=int)
    return np.concatenate(xs), np.concatenate(ys)


def _fit_predict(xtr, ytr, xte, C: float, standardize: bool = True) -> np.ndarray:
    """Multinomial logistic regression, optionally standardised on the TRAIN split.

    THE TRADE-OFF, measured rather than assumed.  The tangent features mix log-eigenvalues
    on the diagonal with sqrt(2)-weighted off-diagonal terms, so their scales differ by
    orders of magnitude and lbfgs hits its iteration cap at the weakly regularised end of
    the grid: an early-stopped fit is an uncontrolled, unreported regularisation.
    Standardising fixes the conditioning -- but it also removes the RELATIVE MAGNITUDES of
    the log-eigenvalues, which are discriminative in their own right (they are the power
    along each direction), and on this campaign it cost 6 points on Cho2017 and 13 on
    Weibo2014.

    So the scaler is a flag, not a default assumption, and the two variants are reported
    side by side.  Either way max_iter is large enough that lbfgs converges, which is what
    makes the comparison about the transformation rather than about the optimiser.  The
    scaler sees only the training rows, so nothing leaks from validation or test.

    No multi_class= : removed in scikit-learn 1.7, and lbfgs is multinomial by default.
    """
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=C, max_iter=200000)
    if not standardize:
        lr.fit(xtr, ytr)
        return lr.predict(xte)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), lr)
    clf.fit(xtr, ytr)
    return clf.predict(xte)


# Twelve decades, and every one of them is needed.  The tangent features are d(d+1)/2 wide
# -- 253 on BNCI but 2080 on Cho and 1830 on Weibo -- against as few as ten trials per
# client in the scarce-data regime, so the useful penalty sits far into the strong end.  At
# the other extreme, subjects whose classes separate cleanly select the weakest penalty on
# offer.  A narrower grid clips one side or the other, and a selection sitting at an edge
# is not a selection: pick_lr-style edge warnings do not exist here, so the grid is made
# wide enough that the optimum is interior on every dataset and every regime.
_C_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5)


def run_one(dataset: str, seed: int, *, device=None,
            grid=_C_GRID, standardize: bool = True,
            max_train_per_client: int = 0,
            subjects_per_client: int = 0,
            reference: str = "identity") -> Dict[str, Any]:
    import torch
    from sklearn.metrics import f1_score
    from data.registry import get_subjects
    from federated.fl_config import FLConfig
    from federated.server import create_fl_clients
    from utils.reproducibility import set_seed

    device = device or torch.device("cpu")
    spc, batch = DATASETS[dataset]
    # The per-client fit must group subjects exactly as the federated arms do, or the
    # "local reference" is not the reference for the arms it is compared against.
    if int(subjects_per_client) > 0:
        spc = int(subjects_per_client)
    known = {f.name for f in fields(FLConfig)}
    # data_type MUST be set: without it the loaders hand back raw epochs
    # (n_channels x n_times) instead of covariance matrices, and eigh fails on a
    # non-square input.  run_federated_experiment.py derives it the same way.
    cfg = FLConfig(**{k: v for k, v in dict(
        model_type="spdnet", data_type="covariance",
        dataset=dataset, subjects=None, batch_size=batch, seed=seed,
        data_split_seed=seed,            # the split of the federated runs at this seed
        fl_subjects_per_client=spc, resample=128, task="all_classes",
    ).items() if k in known})

    # The subject list is NOT resolved by create_fl_clients: the runner looks it up in the
    # registry first (run_federated_experiment.py does the same), and passing None here
    # fails inside create_client_subject_mapping.
    subjects = get_subjects(dataset)
    if "subjects" in known:
        cfg.subjects = subjects

    set_seed(seed, deterministic=getattr(cfg, "deterministic", True))
    clients = create_fl_clients(dataset_name=dataset, all_subjects=subjects,
                                subjects_per_client=spc, config=cfg,
                                device=device, verbose=False)
    # Same cap, same seed, same client order as the federated runs, so the local
    # reference is fitted on exactly the trials the federated arms saw.
    if int(max_train_per_client) > 0:
        from federated.subsample import cap_client_train
        cap_client_train(clients, int(max_train_per_client), seed, verbose=False)

    raw = [(_dump(c.train_loader), _dump(c.val_loader), _dump(c.test_loader))
           for c in clients]
    tr, va, te = [], [], []
    for (xt, yt), (xv, yv), (xs, ys) in raw:
        if reference == "riemann":       # each subject at its own Riemannian mean
            ft, fv, fs = _riemann_tangent(xt, [xt, xv, xs])
        else:
            ft, fv, fs = _tangent(xt), _tangent(xv), _tangent(xs)
        tr.append((ft, yt)); va.append((fv, yv)); te.append((fs, ys))

    out: Dict[str, Any] = {"dataset": dataset, "seed": seed,
                           "n_clients": len(clients),
                           "standardize": bool(standardize),
                           "max_train_per_client": int(max_train_per_client),
                           "subjects_per_client": int(spc),
                           "reference": reference,
                           "n_features": tr[0][0].shape[1]}

    # ---- personalised: one classifier per client, C chosen on its own val split ----
    preds, labs, per_client, chosen = [], [], [], []
    for (xt, yt), (xv, yv), (xs, ys) in zip(tr, va, te):
        best = max(grid, key=lambda C: (_fit_predict(xt, yt, xv, C, standardize) == yv).mean())
        chosen.append(float(best))
        p = _fit_predict(xt, yt, xs, best, standardize)
        per_client.append(float((p == ys).mean()))
        preds.extend(p.tolist()); labs.extend(ys.tolist())
    out["personalised_acc"] = float(np.mean([(np.array(preds) == np.array(labs)).mean()]))
    out["personalised_f1"] = float(f1_score(labs, preds, average="macro", zero_division=0))
    out["personalised_per_client"] = per_client
    out["personalised_C"] = chosen
    out["C_grid"] = [float(c) for c in grid]

    # ---- pooled: one classifier on everyone's training data ------------------------
    if reference == "riemann":           # one common reference point, the pooled mean
        fit = np.concatenate([x for (x, _), _, _ in raw])
        tr = [(f, y) for f, (_, y) in zip(
            _riemann_tangent(fit, [x for (x, _), _, _ in raw]), tr)]
        va = [(f, y) for f, (_, y) in zip(
            _riemann_tangent(fit, [x for _, (x, _), _ in raw]), va)]
        te = [(f, y) for f, (_, y) in zip(
            _riemann_tangent(fit, [x for _, _, (x, _) in raw]), te)]
    Xt = np.concatenate([x for x, _ in tr]); Yt = np.concatenate([y for _, y in tr])
    Xv = np.concatenate([x for x, _ in va]); Yv = np.concatenate([y for _, y in va])
    Xs = np.concatenate([x for x, _ in te]); Ys = np.concatenate([y for _, y in te])
    best = max(grid, key=lambda C: (_fit_predict(Xt, Yt, Xv, C, standardize) == Yv).mean())
    p = _fit_predict(Xt, Yt, Xs, best, standardize)
    out["pooled_C"] = float(best)
    out["pooled_acc"] = float((p == Ys).mean())
    out["pooled_f1"] = float(f1_score(Ys, p, average="macro", zero_division=0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, choices=sorted(DATASETS))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default="fl_final/tangent_baseline.json",
                    help="Where this job writes its result. Under condor give each job a "
                         "UNIQUE path -- the file is rewritten whole, so concurrent jobs "
                         "sharing one path would lose each other's rows.")
    ap.add_argument("--subjects-per-client", type=int, default=0,
                    help="Subjects grouped into one client (0 = the dataset default). "
                         "Must match the federated campaign it is compared against.")
    ap.add_argument("--max-train-per-client", type=int, default=0,
                    help="Keep at most this many training trials per client (0 = all), "
                         "with the same subsets the federated runs use at this seed.")
    sc = ap.add_mutually_exclusive_group()
    sc.add_argument("--standardize", dest="standardize", action="store_true",
                    help="Centre and scale the tangent features on the train split "
                         "(default). Fixes the conditioning; also removes the relative "
                         "magnitudes of the log-eigenvalues, which are discriminative.")
    sc.add_argument("--no-standardize", dest="standardize", action="store_false",
                    help="Fit on the raw tangent features. max_iter is large enough that "
                         "lbfgs still converges, so the comparison isolates the "
                         "transformation rather than the optimiser.")
    ap.set_defaults(standardize=True)
    ap.add_argument("--reference", default="identity", choices=["identity", "riemann"],
                    help="Tangent space at the identity after trace normalisation (SPDNet "
                         "without its BiMap), or at the Riemannian mean of the training "
                         "covariances (classical TS+LR, per subject for the personalised "
                         "fit, pooled for the pooled fit).")
    ap.add_argument("--summary", default=None,
                    help="Glob of result files to aggregate and print; nothing is "
                         "computed. e.g. 'fl_final/*/tangent/seed*/tangent.json'")
    args = ap.parse_args()

    if args.summary:
        rows = []
        for f in sorted(glob.glob(args.summary)):
            r = json.load(open(f))
            rows.extend(r if isinstance(r, list) else [r])
        by: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by.setdefault(r["dataset"], []).append(r)
        for d, rs in sorted(by.items()):
            pa = [100*r["personalised_acc"] for r in rs]
            po = [100*r["pooled_acc"] for r in rs]
            sc = {r.get("standardize", True) for r in rs}
            tag = ("std" if sc == {True} else "raw" if sc == {False} else "MIXED")
            print(f"{d:<14} [{tag}] personalised {np.mean(pa):6.2f} +/- "
                  f"{np.std(pa, ddof=1) if len(pa) > 1 else 0:4.2f}"
                  f"   pooled {np.mean(po):6.2f} +/- "
                  f"{np.std(po, ddof=1) if len(po) > 1 else 0:4.2f}   (n={len(rs)})")
            if tag == "MIXED":
                print("      WARNING: standardised and raw runs pooled together -- "
                      "separate them before reading these numbers.")
        return

    jobs = ([(d, s) for d in DATASETS for s in SEEDS] if args.all
            else [(args.dataset, args.seed)])
    if any(d is None or s is None for d, s in jobs):
        ap.error("give --dataset and --seed, or --all")

    rows: List[Dict[str, Any]] = []
    if os.path.exists(args.out):
        rows = json.load(open(args.out))
    done = {(r["dataset"], r["seed"]) for r in rows}
    for d, s in jobs:
        if (d, s) in done:
            print(f"SKIP {d} seed={s}"); continue
        r = run_one(d, s, standardize=args.standardize,
                    max_train_per_client=args.max_train_per_client,
                    subjects_per_client=args.subjects_per_client,
                    reference=args.reference)
        rows.append(r)
        print(f"{d:<14} seed={s:<5} personalised {100*r['personalised_acc']:6.2f}%   "
              f"pooled {100*r['pooled_acc']:6.2f}%   ({r['n_features']} features)")
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(rows, open(args.out, "w"), indent=2)

    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r)
    print()
    for d, rs in sorted(by.items()):
        pa = [100*r["personalised_acc"] for r in rs]
        po = [100*r["pooled_acc"] for r in rs]
        print(f"{d:<14} personalised {np.mean(pa):6.2f} +/- {np.std(pa, ddof=1):4.2f}   "
              f"pooled {np.mean(po):6.2f} +/- {np.std(po, ddof=1):4.2f}   (n={len(rs)})")


if __name__ == "__main__":
    main()
