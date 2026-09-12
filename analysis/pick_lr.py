#!/usr/bin/env python3
# file: analysis/pick_lr.py
"""
Pick the federated learning rate per (dataset, model), on validation accuracy.

WHY A SWEEP AT ALL.  The learning rates used so far were selected by a grid search run
under differential privacy at eps = 20, with two or three subjects per client.  Carrying
them into a non-private study with one subject per client is an inheritance nobody can
defend in review.  But the centralised rate cannot simply be reused either: centralised
SPDNet trains at 3e-3 while federated SPDNet needed 6e-2 to 1e-1, twenty to thirty times
more, because one local epoch followed by averaging dilutes the effective step.  Reusing
3e-3 federated would make SPDNet collapse for a tuning reason and manufacture the very
negative result the paper reports.  So the rate -- and only the rate -- is re-selected in
the new configuration.

WHAT IS AND IS NOT SWEPT.  Only eta.  The architecture (d, eps_R) and the batch size are
taken from the centralised table, so the federated and centralised runs differ in the
federation and nothing else.  The rate is chosen on the pooled VALIDATION accuracy of the
learned-trunk, shared-head arm; every other arm then inherits it, so no arm gets a rate
tuned for itself and the learned-vs-random contrast is measured at identical settings.

    python3 analysis/pick_lr.py --root fl_final_v2
    python3 analysis/pick_lr.py --root fl_final_v2 --emit-sh
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from typing import Dict, List, Optional, Tuple

DATASETS = ("BNCI2014_001", "Cho2017", "Weibo2014", "Schirrmeister2017")
MODELS = {"spdnet": "projavg", "eegnet": "fedavg"}


def val_acc(path: str) -> Optional[float]:
    """Best pooled validation accuracy over the run, in percent."""
    try:
        d = json.load(open(path))
    except Exception:
        return None
    rh = d.get("round_history", {})
    v = rh.get("global_val_acc")
    if isinstance(v, list) and v:
        return 100.0 * max(v)
    fm = d.get("final_metrics") or {}
    for k in ("global_val_acc", "val_acc"):
        if isinstance(fm.get(k), (int, float)):
            return 100.0 * float(fm[k])
    return None


def test_acc(path: str) -> Optional[float]:
    try:
        d = json.load(open(path))
    except Exception:
        return None
    fm = d.get("final_metrics") or {}
    a = fm.get("global_test_acc")
    return 100.0 * float(a) if isinstance(a, (int, float)) else None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final_v2")
    p.add_argument("--arm", default="shared", choices=["shared", "local"],
                   help="Which protocol's sweep to read. Federated and purely local are "
                        "different optimisation problems and get one rate each.")
    p.add_argument("--emit-sh", action="store_true",
                   help="print the lr_of() case block to paste into federated_v2.sh")
    a = p.parse_args()

    chosen: Dict[Tuple[str, str], float] = {}
    for ds in DATASETS:
        for model, agg in MODELS.items():
            rows: List[Tuple[float, float, float, int]] = []
            prefix = "sweep_lr" if a.arm == "shared" else "sweep_local_lr"
            for d in sorted(glob.glob(f"{a.root}/{ds}/{model}/{prefix}*/{agg}")):
                lr = float(d.rsplit(prefix, 1)[1].split("/")[0])
                paths = sorted(glob.glob(f"{d}/seed*/fl_results.json"))
                v = [x for x in (val_acc(q) for q in paths) if x is not None]
                t = [x for x in (test_acc(q) for q in paths) if x is not None]
                if v:
                    rows.append((lr, st.mean(v), st.mean(t) if t else float("nan"),
                                 len(v)))
            if not rows:
                continue
            print(f"\n=== {ds} / {model} / {a.arm} ===")
            print(f"{'lr':>10}{'val':>9}{'test':>9}{'seeds':>7}")
            best = max(rows, key=lambda r: r[1])
            for lr, v, t, n in sorted(rows):
                mark = "  <- selected" if lr == best[0] else ""
                print(f"{lr:>10g}{v:>9.2f}{t:>9.2f}{n:>7}{mark}")
            if best[0] == min(r[0] for r in rows) or best[0] == max(r[0] for r in rows):
                print("   WARNING: the selected rate is at the edge of the grid; widen it "
                      "before trusting this choice.")
            chosen[(ds, model)] = best[0]

    if a.emit_sh and chosen:
        target = "lr_of()" if a.arm == "shared" else "lr_local_of()"
        print(f"\n# paste into {target} in federated_v2.sh")
        for model in MODELS:
            print(f"# {model}")
            for ds in DATASETS:
                lr = chosen.get((ds, model))
                if lr is not None:
                    print(f"#   {ds}) echo \"{lr:g}\" ;;")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())