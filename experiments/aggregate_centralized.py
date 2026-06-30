#!/usr/bin/env python3
# file: experiments/aggregate_centralized.py
"""
Aggregate centralized baseline runs across seeds, per (dataset, model).

Walks  <root>/<dataset>/<model>/seed*/centralized_results.json  and reports:
  * test performance:   accuracy, macro-F1  (mean +/- std over seeds)
  * stopping behaviour: final_epoch distribution (mean/median/std/min/max/p25/p75/p90)
  * convergence proxy:  best_epoch_est = final_epoch - early_stopping_patience
                        (the epoch the model actually peaked; final_epoch overcounts
                         by `patience` because of the early-stopping tail)
  * a suggested FL round budget T per (dataset, model) and per dataset, taken as a
    chosen percentile (default 75th) of best_epoch_est. Valid as `--rounds` ONLY
    when fl_local_epochs == 1 (then 1 round ~ 1 centralized epoch of data exposure);
    otherwise use T = ceil(best_epoch_percentile / local_epochs).

Ceiling runs (final_epoch == config.epochs) never early-stopped: their best epoch
may lie past final_epoch - patience, so best_epoch_est is a LOWER bound there and
those rows are flagged (ceiling=k/n). If many runs hit the ceiling, the centralized
budget itself was too short and calibrating down from it is unsafe.

Outputs: a printed table, plus
  summary CSV  (one row per dataset,model)
  per-seed CSV (one row per dataset,model,seed; for plotting the epoch distribution)

Usage:
  python aggregate_centralized.py --root /uds_data/listic/thibaultp/EEG_simus_bis/centralized
  python aggregate_centralized.py --root ./centralized --percentile 75 --out-dir ./summaries
"""
import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np


def _get(d: Dict[str, Any], *path, default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _load(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:  # unreadable / malformed -> skip, but tell the user
        print(f"  [warn] could not read {path}: {e}")
        return None


def _stats(xs: List[float]) -> Dict[str, float]:
    a = np.asarray([x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))],
                   dtype=float)
    if a.size == 0:
        return {k: float("nan") for k in
                ("mean", "std", "median", "min", "max", "p25", "p75", "p90")}
    return {
        "mean": float(a.mean()), "std": float(a.std(ddof=0)),
        "median": float(np.median(a)),
        "min": float(a.min()), "max": float(a.max()),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
    }


def collect(root: str, datasets: Optional[List[str]], models: Optional[List[str]]):
    # discover datasets = immediate subdirs of root (unless filtered)
    if datasets:
        ds_dirs = [(d, os.path.join(root, d)) for d in datasets]
    else:
        ds_dirs = sorted((os.path.basename(p.rstrip("/")), p)
                         for p in glob.glob(os.path.join(root, "*"))
                         if os.path.isdir(p))
    rows = []          # per (dataset, model) aggregate
    per_seed_rows = [] # per (dataset, model, seed) raw
    for ds_name, ds_path in ds_dirs:
        model_dirs = sorted((os.path.basename(p.rstrip("/")), p)
                            for p in glob.glob(os.path.join(ds_path, "*"))
                            if os.path.isdir(p))
        for mdl_name, mdl_path in model_dirs:
            if models and mdl_name not in models:
                continue
            files = sorted(glob.glob(os.path.join(mdl_path, "seed*",
                                                  "centralized_results.json")))
            if not files:
                continue
            acc, f1, fin_epoch, best_epoch, bval = [], [], [], [], []
            ceiling = 0
            patience_seen, epochs_seen = set(), set()
            for fp in files:
                r = _load(fp)
                if r is None:
                    continue
                seed = _get(r, "config", "seed")
                a = _get(r, "test_metrics", "accuracy")
                f = _get(r, "test_metrics", "f1_macro")
                fe = _get(r, "training", "final_epoch")
                pat = _get(r, "config", "early_stopping_patience", default=0) or 0
                emax = _get(r, "config", "epochs")
                bv = _get(r, "training", "best_val_acc")
                patience_seen.add(pat); 
                if emax is not None: epochs_seen.add(emax)
                hit_ceiling = (emax is not None and fe is not None and fe >= emax)
                if hit_ceiling:
                    ceiling += 1
                be = None
                if fe is not None:
                    be = max(1, fe - pat)
                acc.append(a); f1.append(f); fin_epoch.append(fe)
                best_epoch.append(be); bval.append(bv)
                per_seed_rows.append({
                    "dataset": ds_name, "model": mdl_name, "seed": seed,
                    "test_acc": a, "test_f1_macro": f,
                    "final_epoch": fe, "best_epoch_est": be,
                    "early_stopping_patience": pat, "epochs_max": emax,
                    "hit_ceiling": int(bool(hit_ceiling)),
                    "best_val_acc": bv,
                })
            n = len(acc)
            if n == 0:
                continue
            acc_s, f1_s = _stats(acc), _stats(f1)
            fe_s, be_s = _stats(fin_epoch), _stats(best_epoch)
            rows.append({
                "dataset": ds_name, "model": mdl_name, "n_seeds": n,
                "ceiling": ceiling,
                "patience": sorted(patience_seen),
                "epochs_max": sorted(epochs_seen),
                "acc_mean": acc_s["mean"], "acc_std": acc_s["std"],
                "f1_mean": f1_s["mean"], "f1_std": f1_s["std"],
                "final_epoch": fe_s, "best_epoch_est": be_s,
                "final_epoch_values": sorted(int(x) for x in fin_epoch if x is not None),
            })
    return rows, per_seed_rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True,
                   help="centralized results root: <root>/<dataset>/<model>/seed*/centralized_results.json")
    p.add_argument("--datasets", nargs="+", default=None,
                   help="restrict to these dataset dirs (default: all under --root)")
    p.add_argument("--models", nargs="+", default=None,
                   help="restrict to these model dirs (default: all)")
    p.add_argument("--percentile", type=float, default=75.0,
                   help="percentile of best_epoch_est used for the suggested FL T (default 75)")
    p.add_argument("--local-epochs", type=int, default=1,
                   help="planned fl_local_epochs; T = ceil(best_epoch_pctl / local_epochs)")
    p.add_argument("--out-dir", type=str, default=".")
    args = p.parse_args()

    rows, per_seed = collect(args.root, args.datasets, args.models)
    if not rows:
        print(f"No centralized_results.json found under {args.root}")
        return
    os.makedirs(args.out_dir, exist_ok=True)

    def pctl(stats_list_key, row):  # percentile of best_epoch_est from the raw values
        vals = [r["best_epoch_est"] for r in per_seed
                if r["dataset"] == row["dataset"] and r["model"] == row["model"]
                and r["best_epoch_est"] is not None]
        return float(np.percentile(vals, args.percentile)) if vals else float("nan")

    # per-cell suggested T, and per-dataset T = max over models (one budget per dataset)
    ds_T = defaultdict(float)
    for r in rows:
        t_cell = pctl(None, r)
        r["best_epoch_pctl"] = t_cell
        r["T_suggest_cell"] = (math.ceil(t_cell / max(1, args.local_epochs))
                               if not math.isnan(t_cell) else float("nan"))
        if not math.isnan(r["T_suggest_cell"]):
            ds_T[r["dataset"]] = max(ds_T[r["dataset"]], r["T_suggest_cell"])

    # ---- printed table ----
    print("\n" + "=" * 118)
    print(f"  CENTRALIZED AGGREGATE  (mean +/- std over seeds;  best_epoch_est = final_epoch - patience)")
    print(f"  suggested T = ceil( p{int(args.percentile)}(best_epoch_est) / local_epochs={args.local_epochs} )")
    print("-" * 118)
    print(f"  {'dataset':18}{'model':8}{'n':>3}  {'acc':>13} {'f1':>13}   "
          f"{'final_ep med(p75)':>18}  {'best_ep med(p75)':>17}  {'ceil':>5}  {'T*':>4}")
    print("-" * 118)
    last_ds = None
    for r in sorted(rows, key=lambda x: (x["dataset"], x["model"])):
        if last_ds and r["dataset"] != last_ds:
            print(f"  {'':18}{'':8}     {'':13} {'':13}   {'':18}  {'':17}        "
                  f"-> dataset T = {int(ds_T[last_ds])}")
        last_ds = r["dataset"]
        fe, be = r["final_epoch"], r["best_epoch_est"]
        acc = f"{r['acc_mean']:.3f}+/-{r['acc_std']:.3f}"
        f1 = f"{r['f1_mean']:.3f}+/-{r['f1_std']:.3f}"
        fe_s = f"{fe['median']:.0f} ({fe['p75']:.0f})"
        be_s = f"{be['median']:.0f} ({be['p75']:.0f})"
        ceil = f"{r['ceiling']}/{r['n_seeds']}"
        print(f"  {r['dataset']:18}{r['model']:8}{r['n_seeds']:>3}  {acc:>13} {f1:>13}   "
              f"{fe_s:>18}  {be_s:>17}  {ceil:>5}  {int(r['T_suggest_cell']):>4}")
    if last_ds:
        print(f"  {'':18}{'':8}     {'':13} {'':13}   {'':18}  {'':17}        "
              f"-> dataset T = {int(ds_T[last_ds])}")
    print("=" * 118)
    print("  Per-dataset T (max over models; use as --rounds in federated.sh):")
    for ds in sorted(ds_T):
        print(f"    {ds:20} T = {int(ds_T[ds])}")
    # warnings
    flagged = [r for r in rows if r["ceiling"] > 0]
    if flagged:
        print("\n  [!] ceiling runs detected (final_epoch == epochs): best_epoch_est is a LOWER bound there.")
        for r in flagged:
            print(f"      {r['dataset']}/{r['model']}: {r['ceiling']}/{r['n_seeds']} hit "
                  f"epochs={r['epochs_max']}. If many, the centralized budget was too short "
                  f"-> don't calibrate T down from it for this cell.")
    print("  Note: final_epoch sorted values per cell are in the summary CSV; raw per-seed in the per-seed CSV.")

    # ---- CSVs ----
    summary_path = os.path.join(args.out_dir, "centralized_summary.csv")
    flat = []
    for r in rows:
        fe, be = r["final_epoch"], r["best_epoch_est"]
        flat.append({
            "dataset": r["dataset"], "model": r["model"], "n_seeds": r["n_seeds"],
            "ceiling": r["ceiling"],
            "patience": ";".join(map(str, r["patience"])),
            "epochs_max": ";".join(map(str, r["epochs_max"])),
            "acc_mean": round(r["acc_mean"], 5), "acc_std": round(r["acc_std"], 5),
            "f1_mean": round(r["f1_mean"], 5), "f1_std": round(r["f1_std"], 5),
            "final_ep_mean": round(fe["mean"], 2), "final_ep_median": round(fe["median"], 1),
            "final_ep_std": round(fe["std"], 2), "final_ep_min": fe["min"], "final_ep_max": fe["max"],
            "final_ep_p25": round(fe["p25"], 1), "final_ep_p75": round(fe["p75"], 1),
            "final_ep_p90": round(fe["p90"], 1),
            "best_ep_median": round(be["median"], 1), "best_ep_p75": round(be["p75"], 1),
            "best_ep_p90": round(be["p90"], 1),
            f"best_ep_p{int(args.percentile)}": round(r["best_epoch_pctl"], 1),
            "T_suggest_cell": int(r["T_suggest_cell"]),
            "T_suggest_dataset": int(ds_T[r["dataset"]]),
            "final_epoch_values": ";".join(map(str, r["final_epoch_values"])),
        })
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader(); w.writerows(flat)

    per_seed_path = os.path.join(args.out_dir, "centralized_per_seed.csv")
    with open(per_seed_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed[0].keys()))
        w.writeheader(); w.writerows(per_seed)

    print(f"\n  summary CSV : {summary_path}")
    print(f"  per-seed CSV: {per_seed_path}")


if __name__ == "__main__":
    main()
