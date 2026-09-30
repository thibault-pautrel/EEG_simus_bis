#!/usr/bin/env python3
# file: experiments/sweeps/report_final.py
"""
Summarise a final stage: test metrics of the last iterate over the 10 final seeds.

    python experiments/sweeps/report_final.py --stage final_central

One line per (tier, eps, dataset, arm, participation):
  acc, f1      mean +/- std (ddof = 1) of the test accuracy and macro F1
  anneal_gain  mean over seeds of mean(test acc over the last 20 % of the horizon)
               - mean(test acc over the 20 % before).  INFORMATIONAL ONLY.  Under a
               cosine schedule this window is the annealing phase, where accuracy
               rises at ANY horizon.  It is not a convergence test.  Convergence is
               judged by the T sweep: a longer horizon no longer lowers the final
               validation loss (select_stage.py, stages central_T and fed_T).
  ok/n         finished runs over expected runs

The table is also written to <ROOT>/reports/<stage>.csv.  Pending or failed runs are
listed and excluded from the means.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.sweeps.protocol import ROOT, STAGES, selector  # noqa: E402

RESULT_FILE = {"central": "centralized_results.json", "fed": "fl_results.json"}
TAIL_FRACTION = 0.2


def read(job):
    """(status, acc, f1, curve) of one run."""
    path = os.path.join(job.out, RESULT_FILE[job.entry])
    if not os.path.exists(path):
        failed = os.path.exists(os.path.join(job.out, "exit_code"))
        return ("failed" if failed else "pending"), None, None, None
    with open(path) as f:
        r = json.load(f)
    if job.entry == "central":
        if r["training"].get("report_rule") != "last":
            return "bad", None, None, None
        m = r["test_metrics"]
        acc, f1 = m.get("accuracy"), m.get("f1_macro")
        curve = r["training"].get("test_acc_history")
    else:
        if r.get("report_rule") != "last":
            return "bad", None, None, None
        m = r.get("final_metrics") or {}
        acc, f1 = m.get("global_test_acc"), m.get("global_test_f1")
        curve = (r.get("round_history") or {}).get("global_test_acc")
    return "ok", acc, f1, curve


def tail_gain(curve):
    if not curve or len(curve) < 10:
        return float("nan")
    c = np.asarray(curve, dtype=float)
    q = max(1, int(round(TAIL_FRACTION * len(c))))
    return float(c[-q:].mean() - c[-2 * q:-q].mean())


def ms(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True,
                   choices=[s for s, (_, r) in STAGES.items() if r is None])
    args = p.parse_args()

    gen, _ = STAGES[args.stage]
    jobs = list(gen(selector()))

    groups = defaultdict(list)
    problems = []
    for j in jobs:
        key = (j.eps if j.eps is not None else "-", j.accounting, j.ds, j.arm, j.part,
               j.lr, j.B, j.T)
        status, acc, f1, curve = read(j)
        if status != "ok":
            problems.append((status, j.out))
            groups[key].append(None)
            continue
        groups[key].append((acc, f1, tail_gain(curve)))

    rows = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        eps, acct, ds, arm, part, lr, B, T = key
        runs = [r for r in groups[key] if r is not None]
        acc_m, acc_s = ms([r[0] for r in runs])
        f1_m, f1_s = ms([r[1] for r in runs])
        tg, _ = ms([r[2] for r in runs if math.isfinite(r[2])])
        rows.append(dict(eps=eps, accounting=acct, dataset=ds, arm=arm, part=part,
                         lr=lr, B=B, T=T, n_ok=len(runs), n=len(groups[key]),
                         acc_mean=acc_m, acc_std=acc_s, f1_mean=f1_m, f1_std=f1_s,
                         anneal_gain=tg))

    print(f"{args.stage}: {len(jobs)} runs, "
          f"{sum(r['n_ok'] for r in rows)} finished\n")
    hdr = (f"{'eps':>5} {'dataset':<13} {'arm':<20} {'part':<5} {'T':>5} "
           f"{'acc':>15} {'f1':>15} {'anneal_gain':>11} {'ok/n':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        flag = ""
        eps = r["eps"] if r["accounting"] == "ours" else f"{r['eps']}P"
        print(f"{str(eps):>5} {r['dataset']:<13} {r['arm']:<20} {r['part']:<5} "
              f"{r['T']:>5} {r['acc_mean']:>8.4f}±{r['acc_std']:.4f} "
              f"{r['f1_mean']:>8.4f}±{r['f1_std']:.4f} {r['anneal_gain']:>+11.4f} "
              f"{r['n_ok']:>3}/{r['n']}{flag}")
    if any(r["accounting"] == "prirfed" for r in rows):
        print("\n'P' after eps: sigma set by PriRFed accounting.")

    if problems:
        print(f"\n{len(problems)} runs not finished:")
        for status, out in problems[:15]:
            print(f"  {status.upper():<8} {out}")

    out_dir = os.path.join(ROOT, "reports")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{args.stage}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nTable written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())