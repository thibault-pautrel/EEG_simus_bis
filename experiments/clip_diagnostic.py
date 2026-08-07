#!/usr/bin/env python
# file: experiments/clip_diagnostic.py
"""
Is C = 1.0 the right clip constant -- and is it the right one for BOTH architectures?

WHY THIS EXISTS
---------------
The final campaign pins --dp-clip-C 1.0 for every dataset, every model and every epsilon,
so federated/privacy/clipping.estimate_global_clip_median never runs and the per-sample
gradient norm distribution was never inspected.  That matters because sigma is calibrated
LINEARLY in C at fixed epsilon (mu0 = 2C/(B*sigma), so sigma = 2C/(B*mu0) and mu0 is
fixed by the budget).  Therefore:

    the noise ACTUALLY INJECTED, relative to the signal, scales as  C / ||g||typical.

If SPDNet's median per-sample tangent gradient norm is ~0.05 and EEGNet's is ~5, then at a
shared C = 1 one architecture is barely clipped and drowning in noise while the other is
clipped to a twentieth of its gradient and receives comparatively little.  The headline
claim -- that SPDNet degrades more gracefully under DP -- would then be partly an artefact
of clip calibration rather than of geometry.  This script measures that ratio.  Nothing
else in the audit is worth acting on until this number is known.

WHAT IT MEASURES
----------------
Exactly the quantity the mechanism clips: the JOINT flat norm, across all federated
parameters, of the per-sample gradients AFTER tangent projection
(dp_grad.per_sample_fed_norms), on the public split of the INITIAL global model -- the
same state, the same split and the same dropout setting that estimate_global_clip_median
would have used.

Setup is replicated from experiments/run_federated_experiment.py rather than
reimplemented: same set_seed, same create_fl_clients, same _build_global_model, same
client.set_model.  So the clients, the split and the initial weights are bit-identical to
the corresponding real run at that seed.

THE BATCHNORM VARIANTS (EEGNet only)
------------------------------------
estimate_global_clip_median measures at the initial global model, where BatchNorm still
carries its INITIAL statistics (0, 1) -- i.e. approximately the identity.  But DP training
runs with statistics calibrated on the client's public split
(dp_grad.calibrate_and_freeze_bn), which is a genuinely different transform.  So the clip
constant is calibrated in a regime the mechanism never actually operates in.  This script
reports EEGNet under BOTH states:

    bn=init        what the median heuristic would have seen
    bn=calibrated  what DP training actually runs with

If those two distributions differ materially, that is a second finding, independent of the
SPDNet-vs-EEGNet comparison: the median heuristic is calibrated against the wrong forward.

SPDNet has no BatchNorm, so it is reported once.

USAGE
-----
    python experiments/clip_diagnostic.py                       # all 3 datasets, seed 7
    python experiments/clip_diagnostic.py --seeds 7 42 123      # check seed stability
    python experiments/clip_diagnostic.py --datasets Cho2017 --models spdnet
    python experiments/clip_diagnostic.py --out clip_report.json

No training, no writes outside --out.  Minutes, not hours.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

# torch and the project modules are imported LAZILY, inside the functions that measure.
# --merge only pools JSON and prints, so it runs on a submit node with nothing but numpy
# -- the same principle as the `--list` mode of the real_*.sh scripts.

# The SETTLED configs, copied from condor/federated/real_{bnci,cho,weibo}.sh.  Only the
# knobs that can move the per-sample gradient norms matter here: the architecture, the
# client partition and the public split.  Batch size does not (the norms are per sample),
# but it is carried so FLConfig validates and so the printout matches the real runs.
CONFIGS: Dict[str, Dict[str, Any]] = {
    "BNCI2014_001": {
        "subjects_per_client": 3,
        "spdnet": {"batch_size": 96, "learning_rate": 6e-2,
                   "hidden_dim": 16, "epsilon": 8e-5, "rounds": 154},
        "eegnet": {"batch_size": 96, "learning_rate": 3e-3, "rounds": 236},
    },
    "Cho2017": {
        "subjects_per_client": 2,
        "spdnet": {"batch_size": 32, "learning_rate": 1e-1,
                   "hidden_dim": 16, "epsilon": 6e-5, "rounds": 106},
        "eegnet": {"batch_size": 32, "learning_rate": 3e-3, "rounds": 207},
    },
    "Weibo2014": {
        "subjects_per_client": 2,
        "spdnet": {"batch_size": 96, "learning_rate": 3e-2,
                   "hidden_dim": 20, "epsilon": 2e-5, "rounds": 172},
        "eegnet": {"batch_size": 64, "learning_rate": 3e-3, "rounds": 202},
    },
}

QUANTILES = (1, 5, 25, 50, 75, 95, 99)


# --------------------------------------------------------------------------- #
#  Statistics
# --------------------------------------------------------------------------- #
def summarize(norms: List[float], C: float) -> Dict[str, Any]:
    """Distribution summary plus what a clip at `C` would do to it.

    `frac_clipped`  share of samples whose gradient is shrunk at all.
    `mean_scale`    average multiplier min(1, C/||g||) applied to a per-sample gradient:
                    1.0 means the clip is inert, 0.1 means the average sample keeps a
                    tenth of its gradient.
    `C_over_median` the headline ratio.  sigma is linear in C at fixed (eps, delta), so
                    this IS the relative noise burden: a model whose C/median is 20x
                    another's receives ~20x the noise per unit of signal.
    """
    a = np.asarray(norms, dtype=np.float64)
    q = np.percentile(a, QUANTILES)
    med = float(np.median(a))
    scale = np.minimum(1.0, C / np.maximum(a, 1e-30))
    return {
        "n": int(a.size),
        "min": float(a.min()), "max": float(a.max()),
        "mean": float(a.mean()), "std": float(a.std()),
        **{f"p{p}": float(v) for p, v in zip(QUANTILES, q)},
        "median": med,
        "C": float(C),
        "C_over_median": float(C / med) if med > 0 else float("inf"),
        "frac_clipped": float((a > C).mean()),
        "mean_scale": float(scale.mean()),
    }


def collect_norms(clients, model, criterion, device, *, source: str,
                  max_per_client: int, vectorized: bool,
                  verbose: bool) -> Dict[str, List[float]]:
    """Per-sample federated tangent gradient norms, per client, on the public split.

    The model is shared and untouched: per_sample_fed_norms leaves p.grad alone and
    restores every module's training flag, so the clients are measured against the same
    initial weights in the same state.
    """
    from federated.privacy.dp_grad import federated_param_groups, per_sample_fed_norms

    groups = federated_param_groups(model, federate_classifier=True)
    if verbose:
        n_scalars = sum(p.numel() for _, p, _ in groups)
        print(f"    DP scope: {len(groups)} tensors, {n_scalars:,} scalars "
              f"({', '.join(n for n, _, _ in groups[:4])}"
              f"{', ...' if len(groups) > 4 else ''})")

    out: Dict[str, List[float]] = {}
    for client in clients:
        loader = {"train": client.train_loader, "val": client.val_loader,
                  "test": client.test_loader}[source]
        norms: List[float] = []
        for x, y in loader:
            if len(norms) >= max_per_client:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            norms.extend(per_sample_fed_norms(model, x, y, criterion, groups,
                                              vectorized=vectorized, dropout=True))
        out[f"client{client.client_id}"] = norms[:max_per_client]
    return out


# --------------------------------------------------------------------------- #
#  One (dataset, model, seed) cell
# --------------------------------------------------------------------------- #
def run_cell(dataset: str, model_type: str, seed: int, args) -> Dict[str, Any]:
    import torch
    import torch.nn as nn

    from data.registry import get_subjects
    from experiments.run_federated_experiment import (
        _build_global_model, _global_n_classes,
    )
    from federated.fl_config import FLConfig
    from federated.privacy.dp_grad import calibrate_and_freeze_bn
    from federated.server import create_fl_clients
    from utils.reproducibility import set_seed

    spec = CONFIGS[dataset]
    mspec = spec[model_type]
    subjects = get_subjects(dataset)

    config = FLConfig(
        experiment_name="clip_diagnostic",
        run_name=f"{model_type}_{dataset}_seed{seed}",
        dataset=dataset, subjects=subjects,
        data_type="raw" if model_type == "eegnet" else "covariance",
        task="all_classes",
        model_type=model_type,
        spdnet_hidden_dim=mspec.get("hidden_dim"),
        spdnet_epsilon=mspec.get("epsilon", 1e-4),
        batch_size=mspec["batch_size"],
        learning_rate=mspec["learning_rate"],
        resample=128.0,
        seed=seed, data_split_seed=seed,
        val_size=args.val_size, test_size=args.test_size,
        fl_aggregation="fedavg",
        fl_subjects_per_client=spec["subjects_per_client"],
        fl_rounds=mspec["rounds"], fl_local_epochs=1,
        fl_client_fraction=1.0,
        device=args.device, save_root="/tmp/clip_diagnostic",
    )

    # Identical to the runner's opening sequence, so the clients, the split and the
    # initial weights match the real run at this seed exactly.
    set_seed(config.seed, deterministic=config.deterministic)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    clients = create_fl_clients(
        dataset_name=dataset, all_subjects=subjects,
        subjects_per_client=config.fl_subjects_per_client,
        config=config, device=device, verbose=False)
    if not clients:
        raise ValueError(f"No clients created for {dataset}")

    n_classes = _global_n_classes(clients, verbose=False)
    model = _build_global_model(config, clients[0].info, n_classes, device, verbose=False)
    for client in clients:
        client.set_model(model)

    criterion = nn.CrossEntropyLoss()
    # SPDNet's custom autograd (ReEig / LogEig / BiMap) does not compose with vmap, so it
    # always uses the microbatch loop -- the same rule DPFLClient applies.
    vectorized = bool(args.vectorized) and model_type == "eegnet"

    cell: Dict[str, Any] = {
        "dataset": dataset, "model": model_type, "seed": seed,
        "n_clients": len(clients), "n_classes": n_classes,
        "client_train_sizes": [int(c.n_samples) for c in clients],
        "client_val_sizes": [int(len(c.val_loader.dataset)) for c in clients],
        "source": args.source, "clip_C": args.clip_C,
        "variants": {},
    }

    # ---- variant 1: BN at init (what the median heuristic would have seen) ----
    if args.verbose:
        print(f"  [{dataset}/{model_type}/seed{seed}] bn=init ...")
    per_client = collect_norms(clients, model, criterion, device,
                               source=args.source, max_per_client=args.max_per_client,
                               vectorized=vectorized, verbose=args.verbose)
    pooled = [v for vals in per_client.values() for v in vals]
    cell["variants"]["bn_init"] = {
        "pooled": summarize(pooled, args.clip_C),
        "per_client": {k: summarize(v, args.clip_C) for k, v in per_client.items()},
    }

    # ---- variant 2: BN calibrated on the public split (what DP training runs) --
    # Only meaningful where the model has torch BatchNorm; a no-op for SPDNet, which is
    # why the variant is skipped there rather than reported as a duplicate.
    has_bn = any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
                 for m in model.modules())
    if has_bn and not args.skip_bn_calibrated:
        if args.verbose:
            print(f"  [{dataset}/{model_type}/seed{seed}] bn=calibrated ...")
        # Calibrate on client 0's public split, mirroring what that client would do in
        # round 1.  The clients share the same initial weights here, so one calibration
        # is representative; per-client calibration is measured by the per_client block.
        n_bn = calibrate_and_freeze_bn(model, clients[0].val_loader, device)
        # The freeze sets requires_grad=False on the affine, so the DP scope shrinks by
        # exactly those parameters -- as it does in a real DP round.  Rebuild it.
        per_client_c = collect_norms(
            clients, model, criterion, device, source=args.source,
            max_per_client=args.max_per_client, vectorized=vectorized,
            verbose=args.verbose)
        pooled_c = [v for vals in per_client_c.values() for v in vals]
        cell["variants"]["bn_calibrated"] = {
            "n_bn_frozen": int(n_bn),
            "pooled": summarize(pooled_c, args.clip_C),
            "per_client": {k: summarize(v, args.clip_C) for k, v in per_client_c.items()},
        }

    return cell


# --------------------------------------------------------------------------- #
#  Reporting
# --------------------------------------------------------------------------- #
def print_table(cells: List[Dict[str, Any]], C: float):
    print("\n" + "=" * 100)
    print(f"PER-SAMPLE FEDERATED TANGENT GRADIENT NORMS   (clip C = {C})")
    print("=" * 100)
    hdr = (f"{'dataset':<14}{'model':<8}{'bn':<12}{'seed':>5}{'n':>7}"
           f"{'p25':>10}{'median':>10}{'p75':>10}{'p95':>10}"
           f"{'C/med':>9}{'%clip':>8}{'scale':>8}")
    print(hdr)
    print("-" * 100)
    for cell in cells:
        for vname, v in cell["variants"].items():
            s = v["pooled"]
            print(f"{cell['dataset']:<14}{cell['model']:<8}"
                  f"{vname.replace('bn_', ''):<12}{cell['seed']:>5}{s['n']:>7}"
                  f"{s['p25']:>10.4g}{s['median']:>10.4g}{s['p75']:>10.4g}"
                  f"{s['p95']:>10.4g}{s['C_over_median']:>9.2f}"
                  f"{100 * s['frac_clipped']:>7.1f}%{s['mean_scale']:>8.3f}")
    print("-" * 100)


def print_verdict(cells: List[Dict[str, Any]], C: float):
    """The two comparisons the campaign's conclusions actually rest on."""
    print("\n" + "=" * 100)
    print("VERDICT")
    print("=" * 100)

    def med(ds, model, variant):
        vals = [c["variants"][variant]["pooled"]["median"] for c in cells
                if c["dataset"] == ds and c["model"] == model
                and variant in c["variants"]]
        return float(np.median(vals)) if vals else None

    print("\n1. SPDNet vs EEGNet at a SHARED C -- is the noise burden comparable?")
    print("   sigma is linear in C at fixed (eps, delta), so the ratio of C/median")
    print("   between the two models IS the ratio of noise-to-signal they receive.\n")
    print(f"   {'dataset':<16}{'spdnet med':>13}{'eegnet med':>13}"
          f"{'burden ratio':>15}")
    worst = 1.0
    for ds in sorted({c["dataset"] for c in cells}):
        ms = med(ds, "spdnet", "bn_init")
        # EEGNet is compared in the state DP training actually uses, when available.
        me = med(ds, "eegnet", "bn_calibrated") or med(ds, "eegnet", "bn_init")
        if ms is None or me is None:
            continue
        ratio = (C / ms) / (C / me)          # = me / ms
        worst = max(worst, ratio, 1.0 / ratio)
        print(f"   {ds:<16}{ms:>13.4g}{me:>13.4g}{ratio:>14.1f}x")
    print(f"\n   Largest imbalance: {worst:.1f}x.")
    if worst < 2:
        print("   -> Under ~2x. C = 1 is defensible as a shared constant; report the")
        print("      medians in the appendix and move on.")
    elif worst < 5:
        print("   -> 2-5x. Report the medians, and state explicitly that C was shared")
        print("      rather than tuned per model. A reviewer may ask for per-model C.")
    else:
        print("   -> ABOVE 5x. The two architectures are NOT receiving comparable noise")
        print("      at C = 1. The SPDNet-vs-EEGNet degradation comparison is confounded")
        print("      by clip calibration. Re-tune C per model (C = pooled median is the")
        print("      documented heuristic) before drawing the geometry conclusion.")

    print("\n2. EEGNet only -- was C calibrated against the right forward?")
    print("   estimate_global_clip_median measures at BN=init; DP training runs at")
    print("   BN=calibrated. If these differ, the heuristic targets a regime the")
    print("   mechanism never operates in.\n")
    for ds in sorted({c["dataset"] for c in cells}):
        mi, mc = med(ds, "eegnet", "bn_init"), med(ds, "eegnet", "bn_calibrated")
        if mi is None or mc is None:
            continue
        r = mc / mi if mi > 0 else float("inf")
        flag = "  <-- differs by >2x" if (r > 2 or r < 0.5) else ""
        print(f"   {ds:<16}init={mi:>10.4g}   calibrated={mc:>10.4g}   "
              f"ratio={r:>6.2f}x{flag}")
    print("\n" + "=" * 100)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(
        description="Per-sample gradient norm diagnostic for the pinned clip C.")
    p.add_argument("--datasets", nargs="+", default=list(CONFIGS),
                   choices=list(CONFIGS))
    p.add_argument("--models", nargs="+", default=["spdnet", "eegnet"],
                   choices=["spdnet", "eegnet"])
    p.add_argument("--seeds", nargs="+", type=int, default=[7],
                   help="More than one checks that the medians are seed-stable.")
    p.add_argument("--clip-C", type=float, default=1.0, dest="clip_C",
                   help="The clip the campaign pinned; the ratios are reported against it.")
    p.add_argument("--source", type=str, default="val", choices=["train", "val", "test"],
                   help="Split to measure on. 'val' matches --dp-warmup-source.")
    p.add_argument("--max-per-client", type=int, default=512, dest="max_per_client",
                   help="Matches dp_warmup_max_per_client.")
    p.add_argument("--vectorized", action="store_true",
                   help="vmap per-sample grads for EEGNet (faster; SPDNet always loops).")
    p.add_argument("--skip-bn-calibrated", action="store_true",
                   help="Only measure at BN=init (the median heuristic's own regime).")
    p.add_argument("--val-size", type=float, default=0.10, dest="val_size")
    p.add_argument("--test-size", type=float, default=0.15, dest="test_size")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=str, default="clip_diagnostic.json")
    p.add_argument("--merge", type=str, default=None, metavar="DIR",
                   help="Do not measure anything: read every *.json in DIR (one per "
                        "condor job), pool their cells, and print the table and the "
                        "verdict over the whole grid. This is the step that answers "
                        "the question -- a single cell cannot, since the verdict is a "
                        "COMPARISON across models and datasets.")
    p.add_argument("--quiet", dest="verbose", action="store_false")
    args = p.parse_args()

    # ---- merge mode: pool the per-job JSONs and report ----------------------
    if args.merge:
        cells: List[Dict[str, Any]] = []
        files = sorted(Path(args.merge).glob("*.json"))
        if not files:
            print(f"No *.json found in {args.merge}")
            return 1
        for path in files:
            if os.path.abspath(str(path)) == os.path.abspath(args.out):
                continue                       # never re-ingest our own output
            try:
                with open(path) as f:
                    payload = json.load(f)
                cells.extend(payload.get("cells", []))
            except Exception as e:
                print(f"  skipping {path.name}: {type(e).__name__}: {e}")
        if not cells:
            print(f"No cells found in {len(files)} file(s) under {args.merge}")
            return 1
        got = sorted({(c["dataset"], c["model"]) for c in cells})
        print(f"Merged {len(cells)} cell(s) from {len(files)} file(s): "
              + ", ".join(f"{d}/{m}" for d, m in got))
        missing = [(d, m) for d in CONFIGS for m in ("spdnet", "eegnet")
                   if (d, m) not in got]
        if missing:
            print("  INCOMPLETE -- missing: "
                  + ", ".join(f"{d}/{m}" for d, m in missing)
                  + "\n  The verdict below covers only what is present.")
        C = float(cells[0].get("clip_C", args.clip_C))
        print_table(cells, C)
        print_verdict(cells, C)
        with open(args.out, "w") as f:
            json.dump({"clip_C": C, "merged_from": [str(p) for p in files],
                       "cells": cells}, f, indent=2)
        print(f"\nCombined report written to {os.path.abspath(args.out)}")
        return 0

    cells: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        for model_type in args.models:
            for seed in args.seeds:
                if args.verbose:
                    print(f"\n=== {dataset} / {model_type} / seed {seed} ===")
                try:
                    cells.append(run_cell(dataset, model_type, seed, args))
                except Exception as e:      # one bad cell must not lose the rest
                    print(f"  FAILED {dataset}/{model_type}/seed{seed}: "
                          f"{type(e).__name__}: {e}")

    if not cells:
        print("No cells completed.")
        return 1

    print_table(cells, args.clip_C)
    print_verdict(cells, args.clip_C)

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({"clip_C": args.clip_C, "source": args.source,
                   "max_per_client": args.max_per_client, "cells": cells},
                  f, indent=2)
    print(f"\nFull distributions (all quantiles, per client) written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())