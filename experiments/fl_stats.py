#!/usr/bin/env python3
# file: experiments/fl_stats.py
"""
Paired statistical tests for the DP-RFedProj aggregator comparison.

Reads every fl_results.json under a results root, extracts one row per run
(dataset, model, phase, eps, fc, aggregation, seed) -> best_test_acc /
best_test_f1 (the val-SELECTED test metrics), and runs, WITHIN each
(dataset, model, phase, eps, fc) cell:

  * pairwise Wilcoxon signed-rank tests across aggregators, PAIRED by seed
    (only seeds present for both aggregators are used), with Holm-Bonferroni
    correction over the pairwise family in each cell, plus effect sizes
    (median paired difference, win rate, matched-pairs rank-biserial r);
  * an optional Friedman omnibus across >=3 aggregators on the seeds common to
    all of them, with a Nemenyi post-hoc if scikit-posthocs is installed.

The pairing is the whole point: within a seed every aggregator shares the same
data split and initialisation, so differences are paired and Wilcoxon on the
per-seed differences is both valid (no normality assumption at n=10) and more
powerful than an unpaired test.

Usage
-----
    python -m experiments.fl_stats --root fl_runs_dp \
        --metrics best_test_acc best_test_f1 \
        --baseline retavg \
        --out-dir summaries/stats

Outputs (per metric): a tidy pairwise CSV and a Friedman CSV, and a readable
console summary. If you already have a tidy DataFrame, call `paired_pairwise`
and `friedman_omnibus` directly (schema documented below).

DataFrame schema expected by the test functions
------------------------------------------------
columns: dataset, model, phase, eps, fc, aggregation, seed, <metric...>
one row per run; <metric> is a float (higher = better).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare

# ----------------------------------------------------------------------------- #
#  Collection
# ----------------------------------------------------------------------------- #
_GROUP_COLS = ["dataset", "model", "phase", "eps", "fc"]


def _extract_row(results: dict, path: str) -> Optional[dict]:
    """One tidy row from a parsed fl_results.json (config-driven, layout-agnostic)."""
    cfg = results.get("config", {}) or {}
    train = results.get("training", {}) or {}

    def cfg_get(*keys, default=None):
        for k in keys:
            if k in cfg and cfg[k] is not None:
                return cfg[k]
        return default

    dp_enabled = bool(cfg_get("dp_enabled", default=False))
    eps = cfg_get("dp_target_eps") if dp_enabled else None
    fc = "localfc" if bool(cfg_get("fl_local_fc", default=False)) else "fullfc"

    budget = results.get("dp_budget") or {}
    realized_eps = budget.get("realized_eps") if isinstance(budget, dict) else None

    row = {
        "dataset": cfg_get("dataset", default="?"),
        "model": (cfg_get("model_type", "model", default="?") or "?").lower(),
        "phase": "dp" if dp_enabled else "nondp",
        "eps": float(eps) if eps is not None else np.nan,
        "fc": fc,
        "aggregation": (cfg_get("fl_aggregation", default="?") or "?").lower(),
        "seed": int(cfg_get("seed", default=-1)),
        "best_test_acc": train.get("best_test_acc", np.nan),
        "best_test_f1": train.get("best_test_f1", np.nan),
        "realized_eps": float(realized_eps) if realized_eps is not None else np.nan,
        "path": path,
    }
    # numeric coercion for the metrics we might test on
    for m in ("best_test_acc", "best_test_f1"):
        try:
            row[m] = float(row[m])
        except (TypeError, ValueError):
            row[m] = np.nan
    return row


def collect_runs(root: str) -> pd.DataFrame:
    """Walk `root` for fl_results.json files and return a tidy DataFrame."""
    rows: List[dict] = []
    for dirpath, _dirs, files in os.walk(root):
        if "fl_results.json" not in files:
            continue
        fp = os.path.join(dirpath, "fl_results.json")
        try:
            with open(fp) as f:
                results = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[warn] skip unreadable {fp}: {e}")
            continue
        row = _extract_row(results, fp)
        if row is not None:
            rows.append(row)
    if not rows:
        raise SystemExit(f"No fl_results.json found under {root!r}.")
    df = pd.DataFrame(rows)
    # de-duplicate: if a run was rerun, keep the last by path
    df = df.drop_duplicates(subset=_GROUP_COLS + ["aggregation", "seed"], keep="last")
    return df


# ----------------------------------------------------------------------------- #
#  Multiple-comparison correction (Holm-Bonferroni; dependency-free)
# ----------------------------------------------------------------------------- #
def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values, order preserved."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)                       # ascending
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)                 # enforce monotone non-decreasing
        adj[idx] = min(running, 1.0)
    return adj.tolist()


# ----------------------------------------------------------------------------- #
#  Paired Wilcoxon with effect sizes
# ----------------------------------------------------------------------------- #
def _paired(a: pd.DataFrame, b: pd.DataFrame, metric: str
            ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Align two aggregators on their common seeds; return (va, vb, seeds)."""
    ma = a.set_index("seed")[metric]
    mb = b.set_index("seed")[metric]
    seeds = sorted(set(ma.index) & set(mb.index))
    seeds = [s for s in seeds if np.isfinite(ma[s]) and np.isfinite(mb[s])]
    return ma.loc[seeds].to_numpy(), mb.loc[seeds].to_numpy(), seeds


def _rank_biserial(diff: np.ndarray) -> float:
    """Matched-pairs rank-biserial r = (W+ - W-)/(W+ + W-) on nonzero diffs."""
    nz = diff[diff != 0]
    if nz.size == 0:
        return 0.0
    ranks = pd.Series(np.abs(nz)).rank().to_numpy()
    w_plus = ranks[nz > 0].sum()
    w_minus = ranks[nz < 0].sum()
    tot = w_plus + w_minus
    return float((w_plus - w_minus) / tot) if tot > 0 else 0.0


def paired_pairwise(df: pd.DataFrame, metric: str, *,
                    baseline: Optional[str] = None,
                    min_pairs: int = 6) -> pd.DataFrame:
    """All (or vs-baseline) pairwise paired Wilcoxon tests per group, Holm-corrected."""
    out_rows: List[dict] = []
    for gkey, g in df.groupby(_GROUP_COLS, dropna=False):
        aggs = sorted(g["aggregation"].unique())
        if len(aggs) < 2:
            continue
        if baseline is not None and baseline in aggs:
            pairs = [(a, baseline) for a in aggs if a != baseline]
        else:
            pairs = list(combinations(aggs, 2))     # (A, B) with A<B

        group_rows: List[dict] = []
        for a_name, b_name in pairs:
            va, vb, seeds = _paired(g[g.aggregation == a_name],
                                    g[g.aggregation == b_name], metric)
            n = len(seeds)
            rec = dict(zip(_GROUP_COLS, gkey))
            rec.update(metric=metric, method=a_name, vs=b_name, n_pairs=n)
            if n < min_pairs:
                rec.update(median_diff=np.nan, mean_diff=np.nan, win_rate=np.nan,
                           rank_biserial=np.nan, W=np.nan, p_value=np.nan,
                           note=f"n<{min_pairs}")
                group_rows.append(rec)
                continue
            diff = va - vb                            # >0 => `method` better
            try:
                stat = wilcoxon(va, vb, alternative="two-sided",
                                zero_method="wilcox")
                W, p = float(stat.statistic), float(stat.pvalue)
            except ValueError:                        # all-zero diffs -> tie
                W, p = np.nan, 1.0
            rec.update(median_diff=float(np.median(diff)),
                       mean_diff=float(np.mean(diff)),
                       win_rate=float(np.mean(diff > 0)),
                       rank_biserial=_rank_biserial(diff),
                       W=W, p_value=p, note="")
            group_rows.append(rec)

        ps = [r["p_value"] for r in group_rows if np.isfinite(r["p_value"])]
        padj = dict(zip([id(r) for r in group_rows if np.isfinite(r["p_value"])],
                        holm_bonferroni(ps)))
        for r in group_rows:
            r["p_holm"] = padj.get(id(r), np.nan)
        out_rows.extend(group_rows)

    cols = _GROUP_COLS + ["metric", "method", "vs", "n_pairs", "median_diff",
                          "mean_diff", "win_rate", "rank_biserial", "W",
                          "p_value", "p_holm", "note"]
    return pd.DataFrame(out_rows, columns=cols).sort_values(_GROUP_COLS + ["method"])


# ----------------------------------------------------------------------------- #
#  Friedman omnibus (+ optional Nemenyi post-hoc)
# ----------------------------------------------------------------------------- #
def friedman_omnibus(df: pd.DataFrame, metric: str, *, min_common: int = 6
                     ) -> Tuple[pd.DataFrame, Dict[Tuple, pd.DataFrame]]:
    """Friedman test over aggregators per group (seeds common to all aggregators).

    Returns (summary_df, {group_key: nemenyi_matrix}). Nemenyi is computed only
    if scikit-posthocs is installed; otherwise the matrix dict is empty.
    """
    try:
        import scikit_posthocs as sp
        have_nemenyi = True
    except ImportError:
        have_nemenyi = False

    rows: List[dict] = []
    nemenyi: Dict[Tuple, pd.DataFrame] = {}
    for gkey, g in df.groupby(_GROUP_COLS, dropna=False):
        aggs = sorted(g["aggregation"].unique())
        if len(aggs) < 3:
            continue
        wide = g.pivot_table(index="seed", columns="aggregation", values=metric,
                             aggfunc="last")
        wide = wide.dropna(axis=0, how="any")          # seeds present for ALL aggs
        rec = dict(zip(_GROUP_COLS, gkey))
        rec.update(metric=metric, n_aggregators=len(aggs), n_common_seeds=len(wide))
        if len(wide) < min_common:
            rec.update(chi2=np.nan, p_value=np.nan, note=f"n_common<{min_common}")
            rows.append(rec)
            continue
        stat = friedmanchisquare(*[wide[a].to_numpy() for a in wide.columns])
        rec.update(chi2=float(stat.statistic), p_value=float(stat.pvalue),
                   mean_ranks=json_ranks(wide), note="")
        rows.append(rec)
        if have_nemenyi:
            nemenyi[gkey] = sp.posthoc_nemenyi_friedman(wide.to_numpy())
            nemenyi[gkey].index = wide.columns
            nemenyi[gkey].columns = wide.columns

    summary = pd.DataFrame(rows)
    return summary, nemenyi


def json_ranks(wide: pd.DataFrame) -> str:
    """Mean rank per aggregator (1 = best/highest metric), as a compact string."""
    ranks = wide.rank(axis=1, ascending=False).mean(axis=0)  # higher metric -> rank 1
    return "; ".join(f"{a}:{r:.2f}" for a, r in ranks.sort_values().items())


# ----------------------------------------------------------------------------- #
#  Pretty console print
# ----------------------------------------------------------------------------- #
def _print_pairwise(pw: pd.DataFrame, metric: str) -> None:
    print(f"\n===== paired Wilcoxon ({metric}), Holm-corrected per cell =====")
    for gkey, g in pw.groupby(_GROUP_COLS, dropna=False):
        tag = " / ".join(f"{k}={v}" for k, v in zip(_GROUP_COLS, gkey))
        print(f"\n[{tag}]")
        for _, r in g.iterrows():
            if not np.isfinite(r["p_value"]):
                print(f"  {r['method']:>8} vs {r['vs']:<8}  n={int(r['n_pairs'])}  "
                      f"({r['note']})")
                continue
            star = "*" if r["p_holm"] < 0.05 else " "
            print(f"  {r['method']:>8} vs {r['vs']:<8}  n={int(r['n_pairs'])}  "
                  f"Δmed={r['median_diff']:+.4f}  win={r['win_rate']:.2f}  "
                  f"r={r['rank_biserial']:+.2f}  p={r['p_value']:.4f}  "
                  f"p_holm={r['p_holm']:.4f} {star}")


def _print_friedman(fr: pd.DataFrame, metric: str) -> None:
    if fr.empty:
        return
    print(f"\n===== Friedman omnibus ({metric}) =====")
    for _, r in fr.iterrows():
        tag = " / ".join(f"{k}={r[k]}" for k in _GROUP_COLS)
        if not np.isfinite(r.get("p_value", np.nan)):
            print(f"[{tag}]  ({r.get('note','')})")
            continue
        star = "*" if r["p_value"] < 0.05 else " "
        print(f"[{tag}]  chi2={r['chi2']:.3f}  p={r['p_value']:.4f} {star}  "
              f"ranks[{r['mean_ranks']}]  (n={int(r['n_common_seeds'])})")


# ----------------------------------------------------------------------------- #
#  CLI
# ----------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="results root (walks for fl_results.json)")
    ap.add_argument("--metrics", nargs="+", default=["best_test_acc", "best_test_f1"])
    ap.add_argument("--baseline", default="retavg",
                    help="anchor aggregator for pairwise tests; 'none' = all pairs")
    ap.add_argument("--min-pairs", type=int, default=6)
    ap.add_argument("--out-dir", default=None, help="write per-metric CSVs here")
    args = ap.parse_args()

    df = collect_runs(args.root)
    print(f"Collected {len(df)} runs across "
          f"{df.groupby(_GROUP_COLS, dropna=False).ngroups} cells.")
    baseline = None if args.baseline.lower() == "none" else args.baseline.lower()
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    for metric in args.metrics:
        if metric not in df.columns:
            print(f"[warn] metric {metric!r} absent; skipping.")
            continue
        pw = paired_pairwise(df, metric, baseline=baseline, min_pairs=args.min_pairs)
        fr, nem = friedman_omnibus(df, metric)
        _print_pairwise(pw, metric)
        _print_friedman(fr, metric)
        if args.out_dir:
            pw.to_csv(os.path.join(args.out_dir, f"pairwise_{metric}.csv"), index=False)
            fr.to_csv(os.path.join(args.out_dir, f"friedman_{metric}.csv"), index=False)
            for gkey, mat in nem.items():
                tag = "_".join(str(v) for v in gkey)
                mat.to_csv(os.path.join(args.out_dir, f"nemenyi_{metric}_{tag}.csv"))
    if args.out_dir:
        df.to_csv(os.path.join(args.out_dir, "runs_tidy.csv"), index=False)
        print(f"\nWrote CSVs to {args.out_dir}/")


if __name__ == "__main__":
    main()
