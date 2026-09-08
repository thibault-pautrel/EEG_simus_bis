#!/usr/bin/env python3
# file: analysis/inspect_icassp.py
"""
Campaign inspector for the ICASSP local-FC runs.

Reads the same combo file the condor jobs were queued from, maps each line to the run
directory the shell script writes to, and reports what is missing, what failed, and
whether the runs that DID finish are internally consistent.

    python3 analysis/inspect_icassp.py                      # from combos_icassp.txt
    python3 analysis/inspect_icassp.py --combos other.txt
    python3 analysis/inspect_icassp.py --missing             # just the gaps, one per line
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

BASE = os.environ.get("BASE", "/uds_data/listic/thibaultp/EEG_simus_bis")
ROOT = os.path.join(BASE, "fl_final")

ARMDIR = {"spdnet": "spdnet", "eegnet_bna": "eegnet", "eegnet_bnb": "eegnet_bnaffine"}
SUFFIX = {"fullfc": "", "localfc": "_localfc", "localfc_dpt": "_localfcdpt"}
AGG = {"spdnet": "projavg", "eegnet_bna": "fedavg", "eegnet_bnb": "fedavg"}


def tag_of(mode: str) -> str:
    if mode in ("inf", "none", "None"):
        return "epsinf"
    if mode == "inftrained":
        return "epsinf_headtrained"
    if mode == "dp0":
        return "epsinf_dp0"
    return f"eps{mode}"


def path_of(ds, arm, fc, mode, seed) -> str:
    return os.path.join(ROOT, ds, ARMDIR[arm] + SUFFIX[fc], tag_of(mode),
                        AGG[arm], f"seed{seed}", "fl_results.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", default="combos_icassp.txt")
    ap.add_argument("--missing", action="store_true", help="print only the gaps")
    args = ap.parse_args()

    combos = [l.split() for l in open(args.combos) if l.strip()]
    done, missing, broken = [], [], []
    for ds, arm, fc, mode, seed in combos:
        p = path_of(ds, arm, fc, mode, seed)
        if not os.path.exists(p):
            missing.append((ds, arm, fc, mode, seed, p))
            continue
        try:
            done.append((ds, arm, fc, mode, seed, json.load(open(p))))
        except Exception as e:
            broken.append((p, f"{type(e).__name__}: {e}"))

    if args.missing:
        for ds, arm, fc, mode, seed, _ in missing:
            print(ds, arm, fc, mode, seed)
        return

    n = len(combos)
    print(f"combos {n}  done {len(done)}  missing {len(missing)}  unreadable {len(broken)}")

    if missing:
        by = Counter((ds, ARMDIR[arm] + SUFFIX[fc], tag_of(mode))
                     for ds, arm, fc, mode, _, _ in missing)
        print("\nMISSING, by cell (10 seeds per cell):")
        for (ds, a, t), c in sorted(by.items()):
            print(f"  {ds:<14} {a:<26} {t:<20} {c}/10")
    for p, e in broken:
        print("  UNREADABLE", p, e)

    # ---- consistency of the finished runs ----------------------------------
    problems = defaultdict(list)
    caps, wds, budgets = [], Counter(), defaultdict(set)
    for ds, arm, fc, mode, seed, r in done:
        cfg, dpb = r.get("config", {}), r.get("dp_budget") or {}
        pm = r.get("personalized_metrics")
        key = f"{ds}/{ARMDIR[arm]+SUFFIX[fc]}/{tag_of(mode)}"

        want_mode = {"localfc": "trained" if mode == "inftrained" else "frozen_init",
                     "localfc_dpt": "dp_trained"}.get(fc)
        if want_mode and cfg.get("local_fc_mode") != want_mode:
            problems[key].append(f"local_fc_mode={cfg.get('local_fc_mode')} (want {want_mode})")
        if fc != "fullfc" and not cfg.get("fl_local_fc"):
            problems[key].append("fl_local_fc is false")
        # Only meaningful when the head is local: in fullfc the head is federated and
        # federate_classifier is legitimately True.
        if dpb and "federate_classifier" in dpb and fc != "fullfc":
            want_fed = (fc == "localfc_dpt")
            if bool(dpb["federate_classifier"]) != want_fed:
                problems[key].append(f"federate_classifier={dpb['federate_classifier']}")

        pinned = (fc == "localfc" and mode != "inftrained")
        if pinned and pm is None:
            problems[key].append("personalized_metrics is null (heads never fitted)")
        if not pinned and pm is not None:
            problems[key].append("personalized_metrics present but head trained in-round")
        if pm:
            if not pm.get("personalized_all_converged", True):
                problems[key].append("head fit hit the epoch cap")
            for f in pm.get("personalized_fits", []):
                if f.get("n_params"):
                    # 'epoch' since the selected-epoch rewrite; 'epochs' in older files.
                    caps.append(f.get("epoch", f.get("epochs")))
                    wds[f["weight_decay"]] += 1

        # The mechanism must match ACROSS HEAD SCOPES at a fixed (ds, arm, eps, SEED).
        # It legitimately differs across seeds: q = B/m_star and n_steps = T*ceil(m_max/B)
        # both depend on the client split, which the seed decides.  Comparing across
        # seeds would flag every cell for nothing.
        if dpb:
            budgets[(ds, arm, tag_of(mode), seed)].add(
                (round(float(dpb.get("C", 0)), 6), dpb.get("n_steps"),
                 round(float(dpb.get("q", 0)), 9)))

    if problems:
        print("\nINCONSISTENCIES:")
        for k, v in sorted(problems.items()):
            for msg in sorted(set(v)):
                print(f"  {k:<58} {msg}")
    else:
        print("\nno inconsistency in the finished runs")

    diffs = {k: v for k, v in budgets.items() if len(v) > 1}
    if diffs:
        print("\nMECHANISM DIFFERS across head scopes (same dataset, arm, eps and seed):")
        for k, v in sorted(diffs.items()):
            print(f"  {k}: {sorted(v)}")
    elif budgets:
        print(f"mechanism consistent across head scopes in {len(budgets)} "
              "(dataset, arm, eps, seed) cells")

    if caps:
        caps.sort()
        print(f"\nhead fit: {len(caps)} fits, epochs min/median/max "
              f"{caps[0]}/{caps[len(caps)//2]}/{caps[-1]}")
        print("weight decay chosen:",
              ", ".join(f"{w:g}:{c}" for w, c in sorted(wds.items())))
        lo, hi = min(wds), max(wds)
        if wds[lo] > 0.6 * sum(wds.values()):
            print(f"  NOTE: {lo:g} dominates -- extend the grid downward")
        if wds[hi] > 0.6 * sum(wds.values()):
            print(f"  NOTE: {hi:g} dominates -- extend the grid upward")

    # ---- what the runs actually say ----------------------------------------
    acc = defaultdict(list)
    for ds, arm, fc, mode, seed, r in done:
        pm = r.get("personalized_metrics")
        a = (pm["personalized_test_acc"] if pm and pm.get("personalized_test_acc") is not None
             else (r.get("final_metrics") or {}).get("global_test_acc"))
        if a is not None:
            acc[(ds, ARMDIR[arm] + SUFFIX[fc], tag_of(mode))].append(100.0 * a)
    print("\ntest accuracy (%), mean +/- sd over seeds:")
    for k in sorted(acc):
        v = acc[k]
        m = sum(v) / len(v)
        sd = (sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1)) ** 0.5
        print(f"  {k[0]:<14} {k[1]:<26} {k[2]:<20} {m:6.2f} +/- {sd:4.2f}  (n={len(v)})")


if __name__ == "__main__":
    main()
