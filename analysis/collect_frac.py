#!/usr/bin/env python3
# file: analysis/collect_frac.py
"""
Collect the data-fraction sweep and show performance against the fraction of data.

Reads   fl_final_v3/<dataset>/<model>/<arm>[_fracNN]/<agg>/seed<S>/fl_results.json
The directory without suffix is the 100% point (the existing full-data runs).

Writes, in --out:
    runs.csv        one row per finished run
    summary.csv     mean, std and n per (dataset, model, arm, frac)
    gap.csv         fedper - local, PAIRED by seed, per (dataset, model, frac)
    acc_vs_frac.pdf/png   accuracy against the fraction, one panel per dataset x model
    gap_vs_frac.pdf/png   the paired gap against the fraction

Metric: `global_test_acc` by default, the pooled test accuracy of the LAST round's model
(`last_round_metrics`).  --round selected reads the selected round instead
(`final_metrics`).  --metric avg_test_acc uses the mean per-client accuracy.
Partial campaigns are fine: only finished runs are read, and n is reported everywhere.

Usage:
    python3 analysis/collect_frac.py
    python3 analysis/collect_frac.py --metric avg_test_acc --out results_frac_perclient
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

BASE = "/uds_data/listic/thibaultp/EEG_simus_bis"
ARM_RE = re.compile(r"^(local|fedper)(?:_frac(\d+))?$")


def read_run(path: str, metric: str, which: str = "last"):
    with open(path) as fh:
        r = json.load(fh)
    sel = r.get("selection", {}) or {}
    key = "last_round_metrics" if which == "last" else "final_metrics"
    src = r.get(key, {}) or {}
    return {
        "acc": src.get(metric),
        "f1": src.get("global_test_f1"),
        "sel_round": sel.get("round"),
        "n_rounds": sel.get("n_rounds_run"),
        "hit_budget": sel.get("hit_budget"),
        "n_train": sum((r.get("fl_info", {}) or {}).get("client_train_samples", []) or [0]),
    }


def collect(root: str, datasets, models, metric: str, which: str = "last") -> pd.DataFrame:
    rows = []
    for d in datasets:
        for m in models:
            for arm_dir in sorted(glob.glob(os.path.join(root, d, m, "*"))):
                mt = ARM_RE.match(os.path.basename(arm_dir))
                if not mt:
                    continue
                arm = mt.group(1)
                frac = int(mt.group(2)) / 100 if mt.group(2) else 1.0
                for res in glob.glob(os.path.join(arm_dir, "*", "seed*", "fl_results.json")):
                    seed = int(re.search(r"seed(\d+)", res).group(1))
                    try:
                        info = read_run(res, metric, which)
                    except (json.JSONDecodeError, OSError):
                        continue            # file being written right now
                    rows.append({"dataset": d, "model": m, "arm": arm, "frac": frac,
                                 "seed": seed, **info})
    return pd.DataFrame(rows)


def paired_gap(df: pd.DataFrame) -> pd.DataFrame:
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    piv = df.pivot_table(index=["dataset", "model", "frac", "seed"],
                         columns="arm", values="acc").dropna(subset=["local", "fedper"])
    piv["gap"] = piv["fedper"] - piv["local"]
    out = []
    for (d, m, f), g in piv.groupby(level=[0, 1, 2]):
        p = np.nan
        if wilcoxon is not None and len(g) >= 5 and (g["gap"] != 0).any():
            p = float(wilcoxon(g["gap"]).pvalue)
        out.append({"dataset": d, "model": m, "frac": f, "n_pairs": len(g),
                    "gap_mean": g["gap"].mean(), "gap_std": g["gap"].std(ddof=1),
                    "fedper_wins": int((g["gap"] > 0).sum()), "wilcoxon_p": p})
    return pd.DataFrame(out)


def plot(summary: pd.DataFrame, gap: pd.DataFrame, out: str, metric: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = sorted(summary["dataset"].unique())
    models = sorted(summary["model"].unique())
    style = {"local": dict(color="tab:gray", marker="s"),
             "fedper": dict(color="tab:blue", marker="o")}

    fig, axes = plt.subplots(len(models), len(datasets), squeeze=False,
                             figsize=(4 * len(datasets), 3.2 * len(models)), sharex=True)
    for i, m in enumerate(models):
        for j, d in enumerate(datasets):
            ax = axes[i][j]
            for arm in ("local", "fedper"):
                s = summary[(summary.dataset == d) & (summary.model == m)
                            & (summary.arm == arm)].sort_values("frac")
                if s.empty:
                    continue
                ax.errorbar(s["frac"], s["mean"], yerr=s["std"], capsize=3,
                            label=arm, **style[arm])
            ax.set_title(f"{d} / {m}", fontsize=10)
            ax.set_xticks(sorted(summary["frac"].unique()))
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(metric)
            if i == len(models) - 1:
                ax.set_xlabel("fraction of training data per client")
    axes[0][0].legend()
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"acc_vs_frac.{ext}"), dpi=150)
    plt.close(fig)

    if gap.empty:
        return
    fig, axes = plt.subplots(1, len(datasets), squeeze=False,
                             figsize=(4 * len(datasets), 3.2), sharey=True)
    for j, d in enumerate(datasets):
        ax = axes[0][j]
        for m in models:
            g = gap[(gap.dataset == d) & (gap.model == m)].sort_values("frac")
            if not g.empty:
                ax.errorbar(g["frac"], g["gap_mean"], yerr=g["gap_std"], capsize=3,
                            marker="o", label=m)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(d, fontsize=10)
        ax.set_xticks(sorted(gap["frac"].unique()))
        ax.set_xlabel("fraction of training data per client")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("fedper - local (paired by seed)")
    axes[0][0].legend()
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"gap_vs_frac.{ext}"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(BASE, "fl_final_v3"))
    p.add_argument("--datasets", default="BNCI2014_001 Cho2017 Weibo2014")
    p.add_argument("--models", default="spdnet eegnet")
    p.add_argument("--metric", default="global_test_acc",
                   help="global_test_acc (pooled, headline) or avg_test_acc (per client).")
    p.add_argument("--round", dest="which", choices=["last", "selected"], default="last",
                   help="last: model of the last round (default). selected: round with "
                        "the best pooled validation loss.")
    p.add_argument("--out", default=os.path.join(BASE, "results_frac"))
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = collect(args.root, args.datasets.split(), args.models.split(), args.metric,
                 args.which)
    if df.empty:
        print("No finished run found.")
        return
    df = df.dropna(subset=["acc"])
    df.sort_values(["dataset", "model", "arm", "frac", "seed"]).to_csv(
        os.path.join(args.out, "runs.csv"), index=False)

    summary = (df.groupby(["dataset", "model", "arm", "frac"])["acc"]
               .agg(mean="mean", std="std", n="count").reset_index())
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    gap = paired_gap(df)
    gap.to_csv(os.path.join(args.out, "gap.csv"), index=False)

    pd.set_option("display.width", 160)
    wide = summary.assign(cell=summary.apply(
        lambda r: f"{r['mean']:.3f}±{r['std']:.3f} ({int(r['n'])})", axis=1))
    print(f"\n{args.metric}, {args.which} round: mean ± std (n seeds)\n")
    print(wide.pivot_table(index=["dataset", "model", "arm"], columns="frac",
                           values="cell", aggfunc="first").to_string())
    if not gap.empty:
        print("\nfedper - local, paired by seed\n")
        print(gap.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    budget = df[df["hit_budget"] == True]  # noqa: E712
    if len(budget):
        print(f"\nWARNING: {len(budget)} runs hit the round budget without stopping.")

    if not args.no_plot:
        plot(summary, gap, args.out, args.metric)
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
