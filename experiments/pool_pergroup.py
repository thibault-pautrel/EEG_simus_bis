#!/usr/bin/env python3
# file: experiments/pool_pergroup.py
"""
Pool per-client-group centralized runs into the matched local-FC upper bound.

For each (dataset, model, seed): sample-weighted average of the per-group test
accuracies (weight = that group's test_samples) reproduces the FL server's
pooled global_test_acc. Then mean+-std over seeds, per (dataset, model).

This is the "fully local, no collaboration" ceiling: each 2-subject group trained
independently and scored on its own test split. local-FC (which federates the
trunk across groups) is bounded above by this -> if local-FC <= this, the
"local-FC > standard-centralized" result is explained as a personalization gap,
not a bug.

Reads centralized_pergroup/<dataset>/<model>/seed*/group*/centralized_results.json.
Uses test_metrics.accuracy + dataset.test_samples from each group.

  python experiments/pool_pergroup.py --root $BASE/centralized_pergroup
"""
import argparse, glob, json, os, csv
from collections import defaultdict
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--out-dir", default=None, help="default: <root>/summary")
    ap.add_argument("--expect-groups", type=int, default=None,
                    help="flag seeds whose #groups != this")
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(args.root, "summary")
    os.makedirs(out_dir, exist_ok=True)

    # (ds, model, seed) -> list of (acc, n_test) per group
    per_seed = defaultdict(list)
    for path in glob.glob(os.path.join(args.root, "**", "centralized_results.json"), recursive=True):
        try:
            r = json.load(open(path))
        except Exception as e:
            print(f"[warn] {path}: {e}"); continue
        cfg = r.get("config", {})
        ds = cfg.get("dataset"); model = cfg.get("model_type")
        seed = cfg.get("seed", cfg.get("data_split_seed"))
        if args.datasets and ds not in args.datasets: continue
        if args.models and model not in args.models: continue
        acc = r["test_metrics"]["accuracy"]
        n = r["dataset"]["test_samples"]
        per_seed[(ds, model, seed)].append((acc, n))

    # pool per seed (sample-weighted), then mean+-std over seeds
    by_cell = defaultdict(list)   # (ds,model) -> list of (seed, pooled_acc, n_groups)
    incomplete = []
    for (ds, model, seed), groups in sorted(per_seed.items()):
        accs = np.array([a for a, _ in groups])
        ns = np.array([n for _, n in groups], dtype=float)
        pooled = float(np.average(accs, weights=ns))   # sample-weighted = pooled global_test_acc
        if args.expect_groups and len(groups) != args.expect_groups:
            incomplete.append((ds, model, seed, len(groups)))
        by_cell[(ds, model)].append((seed, pooled, len(groups)))

    rows = []
    for (ds, model), lst in sorted(by_cell.items()):
        lst.sort()
        pooled = np.array([p for _, p, _ in lst])
        rows.append(dict(
            dataset=ds, model=model, n_seeds=len(lst),
            seeds=";".join(str(s) for s, _, _ in lst),
            n_groups=lst[0][2],
            pergroup_pooled_acc_mean=round(float(pooled.mean()), 4),
            pergroup_pooled_acc_std=round(float(pooled.std()), 4),
        ))

    csv_path = os.path.join(out_dir, "pergroup_upperbound.csv")
    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"[write] {csv_path}")
        print(f"\n{'dataset':13}{'model':7}{'n_seeds':>8}{'n_grp':>6}{'pooled_acc':>12}{'std':>8}")
        for r in rows:
            print(f"{r['dataset']:13}{r['model']:7}{r['n_seeds']:>8}{r['n_groups']:>6}"
                  f"{r['pergroup_pooled_acc_mean']:>12.4f}{r['pergroup_pooled_acc_std']:>8.4f}")
    if incomplete:
        print("\n[warn] seeds with unexpected #groups:")
        for ds, model, seed, k in incomplete:
            print(f"   {ds}/{model} seed={seed}: {k} groups")
    print("\nCompare pergroup_pooled_acc_mean against your local-FC global_test_acc_mean:")
    print("  local-FC should be <= this (per-group is the no-collaboration ceiling).")


if __name__ == "__main__":
    main()
