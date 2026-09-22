#!/usr/bin/env python3
# file: analysis/monitor_frac.py
"""
Live status of the data-fraction sweep, read from the output directories.

Status of a job, from its directory:
    done      fl_results.json exists
    failed    run.log contains a Traceback or FATAL, and no results
    running   run.log modified less than --stale-min minutes ago
    stale     run.log older than that, no results (held, evicted or killed)
    pending   no run.log yet

Usage:
    python3 analysis/monitor_frac.py
    watch -n 60 python3 analysis/monitor_frac.py            # refresh every minute
    python3 analysis/monitor_frac.py --show running failed  # list those jobs
"""
from __future__ import annotations

import argparse
import os
import re
import time
from collections import Counter, defaultdict

BASE = "/uds_data/listic/thibaultp/EEG_simus_bis"
AGG = {"spdnet": "projavg"}          # every EEGNet variant uses fedavg

ROUND_RE = re.compile(r"^\[Round (\d+)\]")
TEST_RE = re.compile(r"test\s+acc=([0-9.]+)")
CLIENT_STOP_RE = re.compile(r"\[early stop\] client")


def frac_suffix(f: str) -> str:
    return f"_frac{int(float(f) * 100 + 0.5)}"


def run_dir(root, d, m, a, s, f):
    return os.path.join(root, d, m, a + frac_suffix(f), AGG.get(m, "fedavg"), f"seed{s}")


def tail_info(log_path: str, max_bytes: int = 200_000):
    """Last round, last pooled test accuracy, and frozen-client count from run.log."""
    with open(log_path, "rb") as fh:
        size = fh.seek(0, os.SEEK_END)
        fh.seek(max(0, size - max_bytes))
        text = fh.read().decode("utf-8", errors="replace")
    last_round, last_acc = None, None
    for line in text.splitlines():
        mr = ROUND_RE.match(line.strip())
        if mr:
            last_round = int(mr.group(1))
        mt = TEST_RE.search(line)
        if mt:
            last_acc = float(mt.group(1))
    # Frozen clients (local arm): count over the whole file, the lines are rare.
    with open(log_path, "r", errors="replace") as fh:
        full = fh.read()
    n_frozen = len(CLIENT_STOP_RE.findall(full))
    failed = ("Traceback" in full) or ("FATAL" in full)
    return last_round, last_acc, n_frozen, failed


def status_of(path: str, stale_min: float):
    if os.path.isfile(os.path.join(path, "fl_results.json")):
        return "done", None
    log = os.path.join(path, "run.log")
    if not os.path.isfile(log):
        return "pending", None
    info = tail_info(log)
    if info[3]:
        return "failed", info
    age_min = (time.time() - os.path.getmtime(log)) / 60.0
    return ("running" if age_min < stale_min else "stale"), info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(BASE, "fl_final_v3"))
    p.add_argument("--combos", nargs="+",
                   default=[os.path.join(BASE, "condor/dp_fed/frac_combos.txt"),
                            os.path.join(BASE, "condor/dp_fed/frac10_combos.txt")])
    p.add_argument("--stale-min", type=float, default=30.0,
                   help="Minutes without a write to run.log before a job counts as stale.")
    p.add_argument("--show", nargs="*", default=["running", "failed", "stale"],
                   help="Statuses whose jobs are listed one by one.")
    args = p.parse_args()

    combos, seen = [], set()
    for path in args.combos:
        if not os.path.isfile(path):
            continue
        with open(path) as fh:
            for line in fh:
                parts = tuple(line.split())
                if len(parts) == 5 and parts not in seen:
                    seen.add(parts)
                    combos.append(parts)

    groups = defaultdict(Counter)
    total = Counter()
    listed = defaultdict(list)
    for d, m, a, s, f in combos:
        st, info = status_of(run_dir(args.root, d, m, a, s, f), args.stale_min)
        groups[(d, m, a, f)][st] += 1
        total[st] += 1
        if st in args.show:
            listed[st].append((d, m, a, f, s, info))

    cols = ["done", "running", "pending", "stale", "failed"]
    print(time.strftime("%Y-%m-%d %H:%M:%S"), f"  {len(combos)} jobs  " +
          "  ".join(f"{c}={total[c]}" for c in cols))
    n = len(combos) or 1
    bar = int(40 * total["done"] / n)
    print("[" + "#" * bar + "." * (40 - bar) + f"] {100 * total['done'] / n:.0f}% done\n")

    print(f"{'dataset':<14}{'model':<15}{'arm':<8}{'frac':>5}  " +
          "".join(f"{c:>9}" for c in cols))
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], float(k[3]))):
        d, m, a, f = key
        c = groups[key]
        print(f"{d:<14}{m:<15}{a:<8}{float(f):>5.2f}  " +
              "".join(f"{c[x]:>9}" for x in cols))

    for st in args.show:
        if not listed[st]:
            continue
        print(f"\n--- {st} ({len(listed[st])}) ---")
        for d, m, a, f, s, info in sorted(listed[st]):
            if info is None:
                print(f"  {d} {m} {a} frac={f} seed={s}")
                continue
            r, acc, frozen, _ = info
            acc_s = f"{acc:.3f}" if acc is not None else "-"
            extra = f"  frozen clients={frozen}" if a == "local" else ""
            print(f"  {d} {m} {a} frac={f} seed={s}  round={r}  test_acc={acc_s}{extra}")


if __name__ == "__main__":
    main()
