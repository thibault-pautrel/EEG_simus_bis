#!/usr/bin/env python3
# file: experiments/sweeps/select_stage.py
"""
Named select_stage.py, not select.py: a script named select.py shadows the standard
library module `select` (its directory comes first on sys.path), and numpy fails to
import.

Read the results of one stage and write its selection to <ROOT>/selected/<stage>.json.

Score of a run: the validation loss of the LAST epoch (centralised) or of the LAST
round (federated, pooled over the clients).  Score of a cell: its mean over the sweep
seeds.

  grid    argmin of the mean over (lr, B), per dataset and arm.
  T       smallest horizon whose mean is within one standard error of the best mean.
  retavg  argmin of the mean over lr, per dataset and participation level.

A cell with a failed seed is infeasible and excluded.  For RetAvg this is expected: the
rate drove a client out of the domain of the inverse retraction.  Elsewhere it is
listed with the tail of its log, so an infrastructure failure is not mistaken for a
numerical one.  A pending run stops the script: a stage is selected once, complete.

    python experiments/sweeps/select_stage.py --stage central_sweep
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.sweeps.protocol import SELECTED_DIR, STAGES, selector  # noqa: E402

RESULT_FILE = {"central": "centralized_results.json", "fed": "fl_results.json"}


def read_run(job):
    """('ok', val_loss) | ('failed', None) | ('pending', None) | ('bad', reason)."""
    path = os.path.join(job.out, RESULT_FILE[job.entry])
    if os.path.exists(path):
        with open(path) as f:
            r = json.load(f)
        if job.entry == "central":
            rule = r["training"].get("report_rule")
            v = r["training"].get("final_val_loss")
        else:
            rule = r.get("report_rule")
            v = (r.get("last_round_metrics") or {}).get("global_val_loss")
        if rule != "last":
            return "bad", f"report_rule={rule!r}, expected 'last'"
        if v is None or not math.isfinite(float(v)):
            return "failed", None
        return "ok", float(v)
    if os.path.exists(os.path.join(job.out, "exit_code")):
        return "failed", None
    return "pending", None


def keys(job, rule):
    """(group, cell) of a job under a selection rule."""
    if rule == "retavg":
        return (job.ds, job.part), job.lr
    if rule == "T":
        return (job.ds, job.arm), job.T
    return (job.ds, job.arm), (job.lr, job.B)


def log_tail(out, n=4):
    path = os.path.join(out, "run.log")
    if not os.path.exists(path):
        return "    (no run.log)"
    with open(path, errors="replace") as f:
        return "\n".join("    " + line.rstrip() for line in f.readlines()[-n:])


def stats(values, n_seeds):
    v = np.asarray(values, dtype=float)
    return {
        "n_ok": int(len(v)), "n_seeds": int(n_seeds),
        "feasible": len(v) == n_seeds,
        "mean": float(v.mean()) if len(v) else float("nan"),
        "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0,
    }


def pick(cells, rule):
    """Selected cell among the feasible ones, or None."""
    feas = {c: s for c, s in cells.items() if s["feasible"]}
    if not feas:
        return None
    best = min(feas, key=lambda c: feas[c]["mean"])
    if rule != "T":
        return best
    threshold = feas[best]["mean"] + feas[best]["se"]
    return min(c for c in feas if feas[c]["mean"] <= threshold)


def edge_warnings(choice, cells, rule):
    """The selected value sits at the edge of its grid.

    Each warning gives the gap between the selected cell and the best cell that does NOT
    share the edge value, in standard errors of the selected cell.  Below 1 SE the
    surface is flat along that axis and the edge is harmless.  Above 1 SE the loss
    still decreases toward the edge: extend the grid.
    """
    out = []
    sel = cells[choice]
    se = sel["se"] if sel["se"] > 0 else float("nan")

    def verdict(others):
        feas = [cells[c]["mean"] for c in others if cells[c]["feasible"]]
        if not feas:
            return "no feasible interior cell: extend the grid"
        gap = (min(feas) - sel["mean"]) / se
        tag = "real trend, extend the grid" if gap > 1 else "flat, harmless"
        return f"gap to best interior cell = {gap:.1f} SE ({tag})"

    if rule == "grid":
        lrs = sorted({c[0] for c in cells})
        bs = sorted({c[1] for c in cells})
        if choice[0] in (lrs[0], lrs[-1]):
            out.append(f"lr={choice[0]:g} at the edge of {lrs}: "
                       + verdict([c for c in cells if c[0] != choice[0]]))
        if choice[1] in (bs[0], bs[-1]):
            out.append(f"B={choice[1]} at the edge of {bs}: "
                       + verdict([c for c in cells if c[1] != choice[1]]))
    elif rule == "T":
        if choice == max(cells):
            out.append(f"T={choice} is the largest horizon: extend the grid")
    elif rule == "retavg":
        lrs = sorted(cells)
        if choice in (lrs[0], lrs[-1]):
            out.append(f"lr={choice:g} at the edge of {lrs}: "
                       + verdict([c for c in cells if c != choice]))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True,
                   choices=[s for s, (_, r) in STAGES.items() if r is not None])
    args = p.parse_args()

    gen, rule = STAGES[args.stage]
    jobs = list(gen(selector()))

    runs = defaultdict(lambda: defaultdict(list))      # group -> cell -> [(job, status, v)]
    counts = defaultdict(int)
    for job in jobs:
        status, v = read_run(job)
        counts[status] += 1
        g, c = keys(job, rule)
        runs[g][c].append((job, status, v))
    print(f"{args.stage}: {len(jobs)} runs  " +
          "  ".join(f"{k}={n}" for k, n in sorted(counts.items())))

    bad = [(j, v) for g in runs.values() for c in g.values()
           for j, s, v in c if s == "bad"]
    if bad:
        for j, why in bad[:10]:
            print(f"  BAD  {j.out}: {why}")
        print("Runs from another protocol are in this stage's directories. Stop.")
        return 1
    if counts["pending"]:
        pend = [j.out for g in runs.values() for c in g.values()
                for j, s, _ in c if s == "pending"]
        for out in pend[:10]:
            print(f"  PENDING  {out}")
        print(f"{len(pend)} runs pending: the stage is not complete. Nothing written.")
        return 1

    selected, table, warnings = {}, [], []
    for g in sorted(runs):
        cells = {}
        for c, entries in runs[g].items():
            ok = [v for _, s, v in entries if s == "ok"]
            cells[c] = stats(ok, len(entries))
            for j, s, _ in entries:
                if s == "failed" and rule != "retavg":
                    warnings.append(f"FAILED {j.out}\n{log_tail(j.out)}")
        choice = pick(cells, rule)
        if choice is None:
            warnings.append(f"{g}: no feasible cell")
            continue
        warnings += [f"{g}: {w}" for w in edge_warnings(choice, cells, rule)]

        first, second = g
        s = cells[choice]
        if rule == "grid":
            entry = {"lr": choice[0], "B": choice[1]}
        elif rule == "T":
            entry = {"T": choice}
        else:
            entry = {"lr": choice}
        entry.update(val_loss_mean=s["mean"], val_loss_se=s["se"], n_seeds=s["n_seeds"])
        selected.setdefault(first, {})[second] = entry

        print(f"\n[{first} | {second}]")
        for c in sorted(cells):
            st = cells[c]
            mark = "  <== selected" if c == choice else ""
            flag = "" if st["feasible"] else f"  infeasible ({st['n_ok']}/{st['n_seeds']})"
            print(f"  {str(c):>22}  val_loss {st['mean']:.4f} +/- {st['se']:.4f}"
                  f"{flag}{mark}")
            table.append({"group": list(g), "cell": list(c) if isinstance(c, tuple) else c,
                          **st})

    for w in warnings:
        print("WARNING " + w)

    os.makedirs(SELECTED_DIR, exist_ok=True)
    path = os.path.join(SELECTED_DIR, f"{args.stage}.json")
    with open(path, "w") as f:
        json.dump({"stage": args.stage, "rule": rule,
                   "timestamp": datetime.now().isoformat(),
                   "selected": selected, "cells": table, "warnings": warnings},
                  f, indent=2)
    print(f"\nSelection written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())