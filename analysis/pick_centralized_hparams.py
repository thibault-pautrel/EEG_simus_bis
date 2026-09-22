#!/usr/bin/env python3
# file: analysis/pick_centralized_hparams.py
"""
Pick the centralised (batch size, learning rate) per (dataset, model), on VALIDATION LOSS.

WHY BOTH KNOBS, AND WHY HERE.  EEGNet without a normalisation layer is a different
optimisation problem from the published EEGNet: nothing rescales the activations between
the convolutions, so the usable rate and the batch size both move, and inheriting either
from the BatchNorm configuration would make the ablation measure tuning rather than
normalisation.  Both are therefore selected centrally, once, and the federated runs then
take the batch size from here and sweep only the rate (analysis/pick_lr.py) -- which is
what keeps the federated and centralised runs differing in the federation and in nothing
else.

THE SELECTION METRIC IS THE VALIDATION LOSS.  Same metric as the plateau schedule, the
stopping rule and the checkpoint the test evaluation reloads (utils/config.py:
selection_metric).  Ranking cells on the accuracy while the runs themselves were
scheduled, stopped and reported on the loss would pick the cell that suits a criterion
nobody reports.  Neither figure ever touches the test split: the test accuracy is printed
for information and is not what the ranking uses.

Reads the tree written by condor/centralized/centralized_grid.sh:
    <root>/<dataset>/<model>/bs<B>_lr<LR>/seed<S>/centralized_results.json

    python3 analysis/pick_centralized_hparams.py --root centralized_v3
    python3 analysis/pick_centralized_hparams.py --root centralized_v3 --emit-sh
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st
from typing import Dict, List, Optional, Tuple

DATASETS = ("BNCI2014_001", "Cho2017", "Weibo2014", "Schirrmeister2017", "PhysionetMI")
CELL = re.compile(r"bs(?P<bs>\d+)_lr(?P<lr>[0-9.eE+-]+)$")


def _load(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def cell_metrics(path: str) -> Optional[Tuple[float, float, bool]]:
    """(validation loss at the selected epoch, test accuracy in percent, hit_budget)."""
    d = _load(path)
    if d is None:
        return None
    tr = d.get("training") or {}
    vl = tr.get("best_val_loss")
    if not isinstance(vl, (int, float)):
        return None
    ta = (d.get("test_metrics") or {}).get("accuracy")
    return (float(vl),
            100.0 * float(ta) if isinstance(ta, (int, float)) else float("nan"),
            bool(tr.get("hit_budget", False)))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="centralized_v3")
    p.add_argument("--models", nargs="+",
                   default=["spdnet", "eegnet", "eegnet_nonorm"],
                   help="Model directories to read. There is no centralised "
                        "eegnet_fedbn: the federation scope of BatchNorm has no meaning "
                        "without federation, so centrally that arm IS eegnet.")
    p.add_argument("--emit-sh", action="store_true",
                   help="print the cfg() rows to paste into the campaign scripts")
    a = p.parse_args()

    chosen: Dict[Tuple[str, str], Tuple[int, float]] = {}
    for ds in DATASETS:
        for model in a.models:
            rows: List[Tuple[int, float, float, float, int, int]] = []
            for d in sorted(glob.glob(f"{a.root}/{ds}/{model}/bs*_lr*")):
                m = CELL.search(os.path.basename(d))
                if not m:
                    continue
                bs, lr = int(m.group("bs")), float(m.group("lr"))
                vals = [cell_metrics(q) for q in
                        sorted(glob.glob(f"{d}/seed*/centralized_results.json"))]
                vals = [v for v in vals if v is not None]
                if not vals:
                    continue
                rows.append((bs, lr,
                             st.mean(v[0] for v in vals),
                             st.mean(v[1] for v in vals),
                             len(vals),
                             sum(1 for v in vals if v[2])))
            if not rows:
                continue
            print(f"\n=== {ds} / {model} ===")
            print(f"{'batch':>7}{'lr':>10}{'val loss':>11}{'test acc':>10}"
                  f"{'seeds':>7}{'unconv':>8}")
            best = min(rows, key=lambda r: r[2])          # LOWEST validation loss
            for bs, lr, vl, ta, n, nb in sorted(rows):
                mark = "  <- selected" if (bs, lr) == (best[0], best[1]) else ""
                print(f"{bs:>7}{lr:>10g}{vl:>11.4f}{ta:>10.2f}{n:>7}{nb:>8}{mark}")
            if best[1] in (min(r[1] for r in rows), max(r[1] for r in rows)):
                print("   WARNING: the selected rate sits at an EDGE of the grid. Widen "
                      "it and rerun rather than accepting it.")
            if best[0] in (min(r[0] for r in rows), max(r[0] for r in rows)):
                print("   WARNING: the selected batch size sits at an EDGE of the grid.")
            if best[5]:
                print(f"   WARNING: {best[5]} seed(s) of the selected cell exhausted the "
                      "epoch budget without plateauing. Raise EPOCHS before using this.")
            chosen[(ds, model)] = (best[0], best[1])

    if a.emit_sh and chosen:
        print("\n# paste into the cfg row of the campaign script: B and lr per dataset")
        for model in a.models:
            print(f"# {model}")
            for ds in DATASETS:
                got = chosen.get((ds, model))
                if got is not None:
                    print(f"#   {ds}) B={got[0]}  lr={got[1]:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
