#!/usr/bin/env python3
# file: analysis/pick_lr.py
"""
Pick the federated learning rate per (dataset, model), on the POOLED VALIDATION LOSS.

WHY A SWEEP AT ALL.  The centralised rate cannot simply be reused: centralised SPDNet
trains at 3e-3 while federated SPDNet needs one to two orders of magnitude more, because
one local epoch followed by averaging dilutes the effective step.  Reusing the
centralised rate federated would make the model collapse for a tuning reason and
manufacture a negative result.  So the rate -- and only the rate -- is selected in the
configuration it will be used in.

WHAT IS AND IS NOT SWEPT.  Only eta.  The architecture and the batch size come from the
centralised table, so the federated and centralised runs differ in the federation and in
nothing else.  The rate is chosen for the learned-trunk, shared-head arm and every other
arm inherits it, so no arm is tuned for itself and the comparisons the paper rests on are
measured at identical settings.

THE SELECTION METRIC IS THE VALIDATION LOSS, not the validation accuracy.  It is the same
metric that drives the plateau schedule, the stopping rule and the choice of the reported
round, on both sides of the federation (utils/config.py: selection_metric).  Ranking rates
on one quantity while the runs themselves were scheduled, stopped and reported on another
would select the rate that suits a criterion nobody reports.

MODELS.  A "model" here is a directory name, which encodes the architecture AND its
normalisation arm, because those are different optimisation problems with different
rates:
    spdnet          SPDNet, projavg
    eegnet          EEGNet with BatchNorm AGGREGATED -- the standard federated treatment
    eegnet_nonorm   EEGNet with no normalisation layer at all
    eegnet_fedbn    EEGNet with BatchNorm kept LOCAL (FedBN), i.e. personalised
                    normalisation, an ablation against `eegnet`

    python3 analysis/pick_lr.py --root fl_final_v3
    python3 analysis/pick_lr.py --root fl_final_v3 --arm local --emit-sh
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from typing import Dict, List, Optional, Tuple

DATASETS = ("BNCI2014_001", "Cho2017", "Weibo2014", "Schirrmeister2017", "PhysionetMI")

# directory name -> aggregation subdirectory
MODELS = {
    "spdnet": "projavg",
    "eegnet": "fedavg",
    "eegnet_nonorm": "fedavg",
    "eegnet_fedbn": "fedavg",
}


def _load(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def val_loss(path: str) -> Optional[float]:
    """Best pooled validation loss over the run -- the selection metric."""
    d = _load(path)
    if d is None:
        return None
    sel = d.get("selection") or {}
    if sel.get("metric") == "global_val_loss" and isinstance(sel.get("score"), (int, float)):
        return float(sel["score"])
    v = (d.get("round_history") or {}).get("global_val_loss")
    if isinstance(v, list) and v:
        return float(min(v))
    fm = d.get("final_metrics") or {}
    if isinstance(fm.get("global_val_loss"), (int, float)):
        return float(fm["global_val_loss"])
    return None


def test_acc(path: str) -> Optional[float]:
    """Test accuracy AT THE REPORTED ROUND, in percent.  Shown, never selected on."""
    d = _load(path)
    if d is None:
        return None
    fm = d.get("final_metrics") or {}
    a = fm.get("global_test_acc")
    return 100.0 * float(a) if isinstance(a, (int, float)) else None


def hit_budget(path: str) -> bool:
    """True when the round budget ran out before the stopping rule fired."""
    d = _load(path)
    if d is None:
        return False
    return bool((d.get("selection") or {}).get("hit_budget", False))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final_v3")
    p.add_argument("--arm", default="shared", choices=["shared", "local"],
                   help="Which protocol's sweep to read. Federated and purely local are "
                        "different optimisation problems and get one rate each.")
    p.add_argument("--models", nargs="+", default=sorted(MODELS),
                   help="Model directories to read.")
    p.add_argument("--emit-sh", action="store_true",
                   help="print the case block to paste into lr_of() in federated_v3.sh")
    a = p.parse_args()

    chosen: Dict[Tuple[str, str], float] = {}
    for ds in DATASETS:
        for model in a.models:
            agg = MODELS.get(model)
            if agg is None:
                print(f"skipping unknown model directory {model!r}")
                continue
            rows: List[Tuple[float, float, float, int, int]] = []
            prefix = "sweep_lr" if a.arm == "shared" else "sweep_local_lr"
            for d in sorted(glob.glob(f"{a.root}/{ds}/{model}/{prefix}*/{agg}")):
                lr = float(d.rsplit(prefix, 1)[1].split("/")[0])
                paths = sorted(glob.glob(f"{d}/seed*/fl_results.json"))
                v = [x for x in (val_loss(q) for q in paths) if x is not None]
                t = [x for x in (test_acc(q) for q in paths) if x is not None]
                if v:
                    rows.append((lr, st.mean(v), st.mean(t) if t else float("nan"),
                                 len(v), sum(1 for q in paths if hit_budget(q))))
            if not rows:
                continue
            print(f"\n=== {ds} / {model} / {a.arm} ===")
            print(f"{'lr':>10}{'val loss':>11}{'test acc':>10}{'seeds':>7}{'unconv':>8}")
            best = min(rows, key=lambda r: r[1])          # LOWEST validation loss
            for lr, v, t, n, nb in sorted(rows):
                mark = "  <- selected" if lr == best[0] else ""
                print(f"{lr:>10g}{v:>11.4f}{t:>10.2f}{n:>7}{nb:>8}{mark}")
            if best[0] in (min(r[0] for r in rows), max(r[0] for r in rows)):
                print("   WARNING: the selected rate sits at an EDGE of the grid. Widen "
                      "the grid and rerun rather than accepting it.")
            if best[4]:
                print(f"   WARNING: {best[4]} seed(s) of the selected cell exhausted the "
                      "round budget without plateauing. Raise ROUNDS; comparing rates is "
                      "not fair while some cells are still improving.")
            chosen[(ds, model)] = best[0]

    if a.emit_sh and chosen:
        target = "lr_of()" if a.arm == "shared" else "lr_local_of()"
        print(f"\n# paste into {target} in federated_v3.sh")
        for model in a.models:
            print(f"# {model}")
            for ds in DATASETS:
                lr = chosen.get((ds, model))
                if lr is not None:
                    print(f"#   {ds}/{model}) echo \"{lr:g}\" ;;")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
