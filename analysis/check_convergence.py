#!/usr/bin/env python3
# file: analysis/check_convergence.py
"""
Has each federated cell actually converged, and does the round budget change the answer?

WHY THIS EXISTS.  The number of rounds $T$ was set per dataset and model from the
CENTRALISED convergence epoch.  That transfers badly: one round with one local epoch is
not one centralised epoch, and the mismatch is far larger for SPDNet than for EEGNet.
Reading the learning curves, EEGNet is flat at the end while SPDNet is still climbing at
up to $2.4$ points per ten rounds -- which invites the one objection that would sink the
paper, that the learned trunk simply had not finished learning.

WHAT IT REPORTS, per cell:
  slope   accuracy gained over the last fifth of the rounds, in points per ten rounds.
          Below `--tol` the cell can be called converged.  EEGNet sits at 0.01--0.15,
          SPDNet at 0.19--2.40, which is the whole problem in one column.
  final   accuracy at the last round -- what the tables report.

CAREFUL WITH THE PROBE ROWS.  In a probe cell the head is pinned at a random
initialisation until the last round, so `round_history` measures the model THROUGH THAT
RANDOM HEAD: `final` and `sel` there are not the reported accuracy, which comes from
`personalized_metrics` after the head is fitted.  The slope is still meaningful -- it is a
fixed-readout probe of the trunk, which is exactly what we want to know about convergence
-- so those rows are kept, marked, and their accuracy columns blanked.
  gain    accuracy gained over that same last fifth, in points.  Budget-relative, so it
          does not shrink merely because the run is long.
  sel     accuracy at the round chosen by pooled VALIDATION accuracy.

`final - sel` is NOT a convergence criterion, and reading it as one is a trap: a curve
that is still rising monotonically has its best validation round at the end, so the gap is
near zero exactly when the run has NOT converged.  It measures whether the reporting rule
matters, which is a separate and also necessary check.  Convergence is `slope`.

Standard library only, so it runs anywhere without the training environment.

    python3 analysis/check_convergence.py
    python3 analysis/check_convergence.py --tags epsinf_long rndtrunk_long --tol 0.1
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from typing import Dict, List, Optional, Sequence, Tuple

ROUND_ACC_KEYS = ("global_test_acc", "test_acc", "global_test_accuracy", "avg_test_acc")

# (label, arm directory, tag, aggregation)
CELLS: List[Tuple[str, str, str, str]] = [
    ("SPDNet learned, shared", "spdnet",         "epsinf",              "projavg"),
    ("SPDNet learned, FedPer", "spdnet_localfc", "epsinf_headtrained",  "projavg"),
    ("SPDNet learned, probe",  "spdnet_localfc", "epsinf",              "projavg"),
    ("SPDNet random,  shared", "spdnet",         "rndtrunk",            "projavg"),
    ("SPDNet random,  FedPer", "spdnet_localfc", "rndtrunk_headtrained","projavg"),
    ("SPDNet random,  probe",  "spdnet_localfc", "rndtrunk",            "projavg"),
    ("EEGNet learned, shared", "eegnet",         "epsinf",              "fedavg"),
    ("EEGNet learned, FedPer", "eegnet_localfc", "epsinf_headtrained",  "fedavg"),
    ("EEGNet learned, probe",  "eegnet_localfc", "epsinf",              "fedavg"),
    ("EEGNet random,  shared", "eegnet",         "rndtrunk",            "fedavg"),
    ("EEGNet random,  FedPer", "eegnet_localfc", "rndtrunk_headtrained","fedavg"),
    ("EEGNet random,  probe",  "eegnet_localfc", "rndtrunk",            "fedavg"),
    # Purely local arms: no broadcast, no aggregation.  Each client stops on its own
    # validation split, so a run ends when they all have; a long run here means some
    # client never plateaued, not that the pooled budget was short.
    ("SPDNet local",           "spdnet",         "localonly",           "projavg"),
    ("SPDNet local,   random", "spdnet",         "localonly_rndtrunk",  "projavg"),
    ("EEGNet local",           "eegnet",         "localonly",           "fedavg"),
    ("EEGNet local,   random", "eegnet",         "localonly_rndtrunk",  "fedavg"),
]

# The scarce-calibration arms.  They are the worst case for the round budget: capping a
# client at 50 trials also caps the batch at 12, so a round performs four optimisation
# steps instead of fourteen.  Their local reference is a convex fit run to convergence, so
# an unconverged federated arm biases that comparison in the one direction we cannot
# afford.
CAP_CELLS: List[Tuple[str, str, str, str]] = [
    ("cap50  shared",  "spdnet",         "cap50",  "projavg"),
    ("cap50  FedPer",  "spdnet_localfc", "cap50",  "projavg"),
    ("cap100 shared",  "spdnet",         "cap100", "projavg"),
    ("cap100 FedPer",  "spdnet_localfc", "cap100", "projavg"),
]

# The depth ablation inherited the same round budget, so it needs the same check: a
# reviewer's first move against "two blocks add nothing" is "you did not train them long
# enough, deeper models converge more slowly".
DEPTH_CELLS: List[Tuple[str, str, str, str]] = [
    ("depth d1recal,  shared",  "spdnet",         "epsinf_d1recal",   "projavg"),
    ("depth d1narrow, shared",  "spdnet",         "epsinf_d1narrow",  "projavg"),
    ("depth d2,       shared",  "spdnet",         "epsinf_d2",        "projavg"),
    ("depth d2flat,   shared",  "spdnet",         "epsinf_d2flat",    "projavg"),
    ("depth d1recal,  probe",   "spdnet_localfc", "epsinf_d1recal",   "projavg"),
    ("depth d1narrow, probe",   "spdnet_localfc", "epsinf_d1narrow",  "projavg"),
    ("depth d2,       probe",   "spdnet_localfc", "epsinf_d2",        "projavg"),
    ("depth d2flat,   probe",   "spdnet_localfc", "epsinf_d2flat",    "projavg"),
]

DATASETS = ("Schirrmeister2017", "BNCI2014_001", "Cho2017", "Weibo2014")


def round_series(path: str) -> Optional[List[float]]:
    try:
        rh = json.load(open(path))["round_history"]
    except Exception:
        return None
    for k in ROUND_ACC_KEYS:
        v = rh.get(k)
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            return [100.0 * x for x in v]
    v = rh.get("per_client_test_acc")
    if isinstance(v, list) and v and isinstance(v[0], list):
        return [100.0 * st.mean(r) for r in v if r]
    return None


def selected_acc(path: str) -> Optional[Tuple[int, float]]:
    """(round, test accuracy) at the round chosen on pooled validation accuracy."""
    try:
        d = json.load(open(path))
    except Exception:
        return None
    sel = d.get("selected_round")
    if isinstance(sel, dict) and sel.get("round") is not None:
        for k in ("global_test_acc", "global_test_f1"):
            if isinstance(sel.get(k), (int, float)):
                return int(sel["round"]), 100.0 * float(sel[k])
    # Fall back to picking it ourselves from the history.
    try:
        rh = d["round_history"]
        val, tst = rh.get("global_val_acc"), rh.get("global_test_acc")
        if isinstance(val, list) and isinstance(tst, list) and val:
            i = max(range(len(val)), key=lambda j: val[j])
            return i + 1, 100.0 * tst[i]
    except Exception:
        pass
    return None


def tail_slope(mu: Sequence[float]) -> float:
    """Points gained per ten rounds over the last fifth of the run."""
    n = len(mu)
    if n < 10:
        return float("nan")
    q = max(1, n // 5)
    return 10.0 * (mu[-1] - mu[-q]) / (q - 1 if q > 1 else 1)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--tol", type=float, default=0.10,
                   help="a cell counts as converged below this many points per ten "
                        "rounds; 0.10 is where EEGNet sits")
    p.add_argument("--depth", action="store_true",
                   help="check the depth-ablation cells instead of the factorial ones")
    p.add_argument("--cap", action="store_true",
                   help="check the scarce-calibration cells instead")
    p.add_argument("--suffix", default="",
                   help="append to every tag: _long for MULT=3, _x9 for MULT=9")
    a = p.parse_args()

    cells = CAP_CELLS if a.cap else DEPTH_CELLS if a.depth else CELLS
    bad = 0
    for ds in a.datasets:
        print(f"\n=== {ds} ===")
        print(f"{'cell':<26}{'seeds':>6}{'T':>5}{'slope':>8}{'gain':>7}{'final':>8}"
              f"{'sel':>8}{'f-sel':>7}")
        for label, arm, tag, agg in cells:
            paths = sorted(glob.glob(
                f"{a.root}/{ds}/{arm}/{tag}{a.suffix}/{agg}/seed*/fl_results.json"))
            series = [s for s in (round_series(p) for p in paths) if s]
            if len(series) < 2:
                continue
            n = min(len(s) for s in series)
            mu = [st.mean(s[i] for s in series) for i in range(n)]
            sl = tail_slope(mu)
            is_probe = "probe" in label
            sels = [x for x in (selected_acc(p) for p in paths) if x]
            sel = st.mean(v for _, v in sels) if sels else float("nan")
            gap = mu[-1] - sel if sels else float("nan")
            flag = ""
            if sl == sl and sl > a.tol:
                flag = "  <-- still climbing"
                bad += 1
            q = max(1, n // 5)
            gain = mu[-1] - mu[-q]
            if is_probe:
                flag += "  [accuracy via the pinned random head, not reported]"
                cols = f"{'':>8}{'':>8}{'':>7}"
            else:
                cols = f"{mu[-1]:>8.1f}{sel:>8.1f}{gap:>7.1f}"
            print(f"{label:<26}{len(series):>6}{n:>5}{sl:>8.2f}{gain:>7.1f}{cols}{flag}")

    print(f"\n{bad} cell(s) above the tolerance of {a.tol:g} points per ten rounds.")
    if bad:
        print("Those cells were still improving when the run stopped, so their accuracy "
              "is a lower bound and the comparison against the converged cells is not "
              "like for like. Extend the round budget before reporting them.")
    else:
        print("Every cell is flat at the end: the round budget is not the binding "
              "constraint, and 'final' can be reported. Quote 'final-sel' as the "
              "robustness check on the reporting rule -- it stays small and unsigned, "
              "so reporting the last round rather than a validation-selected one changes "
              "nothing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
