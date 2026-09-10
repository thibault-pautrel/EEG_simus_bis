#!/usr/bin/env python3
# file: analysis/tests_v2.py
"""
Paired significance tests for the contrasts the paper turns on.

WHY PAIRED.  Every arm is run on the same ten seeds, and a seed fixes the within-subject
split as well as the initialisation, so the arms are matched sample by sample.  Comparing
their means with an unpaired test would throw that away and inflate the variance; the
Wilcoxon signed-rank test on the per-seed differences is the right instrument and needs no
normality assumption at n = 10.

WHAT IS TESTED, and nothing else -- the four differences the claims rest on:
  learn        shared minus shared-random: what learning the shared representation adds.
  pers         FedPer minus shared: what personalising the head adds.
  fed-loc      FedPer minus purely local: what federation adds once the head is personal.
  trunk-loc    local minus local-random: what a learned trunk adds with no federation at
               all.  Called "trunk", not "BiMap": EEGNet's trunk is convolutional.

A CAUTION ON READING THESE.  Twelve contrasts per regime across three datasets, two
architectures and four regimes is a lot of tests; treat an isolated p just under 0.05 as
suggestive rather than settled, and read the pattern across datasets instead.  The
contrasts that matter here are the large ones, and they do not need a p to be visible.

Standard library plus scipy.

    python3 analysis/tests_v2.py --root fl_final_v2
    python3 analysis/tests_v2.py --root fl_final_v2 --caps 0 10 30 50
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from typing import Dict, List, Optional, Tuple

DATASETS = ("Schirrmeister2017", "BNCI2014_001", "Cho2017", "Weibo2014")
MODELS = (("spdnet", "projavg"), ("eegnet", "fedavg"))

CONTRASTS: List[Tuple[str, str, str, str, str]] = [
    # label,      arm A,          tag A,                  arm B,          tag B
    ("learn",     "{m}",          "epsinf",               "{m}",          "rndtrunk"),
    ("pers",      "{m}_localfc",  "epsinf_headtrained",   "{m}",          "epsinf"),
    ("fed-loc",   "{m}_localfc",  "epsinf_headtrained",   "{m}",          "localonly"),
    ("trunk-loc", "{m}",          "localonly",            "{m}",          "localonly_rndtrunk"),
]


def selected_acc(path: str) -> Optional[float]:
    """Test accuracy at the validation-selected round, in percent.

    Same rule as make_tables_v2.py: the last round is taken at a rate the plateau schedule
    has already halved several times, and can sit several points below the best round.
    """
    try:
        d = json.load(open(path))
    except Exception:
        return None
    sel = d.get("selected_round")
    if isinstance(sel, dict) and isinstance(sel.get("global_test_acc"), (int, float)):
        return 100.0 * float(sel["global_test_acc"])
    rh = d.get("round_history") or {}
    val, tst = rh.get("global_val_acc"), rh.get("global_test_acc")
    if isinstance(val, list) and isinstance(tst, list) and val and len(tst) >= len(val):
        i = max(range(len(val)), key=lambda j: val[j])
        return 100.0 * float(tst[i])
    return None


def by_seed(root: str, ds: str, arm: str, tag: str, agg: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for p in glob.glob(f"{root}/{ds}/{arm}/{tag}/{agg}/seed*/fl_results.json"):
        a = selected_acc(p)
        if a is not None:
            out[p.split("/")[-2]] = a
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final_v2")
    p.add_argument("--caps", type=int, nargs="+", default=[0])
    p.add_argument("--min-seeds", type=int, default=6)
    a = p.parse_args()

    try:
        from scipy.stats import wilcoxon
    except ImportError:
        print("scipy is required for the signed-rank test")
        return 1

    for cap in a.caps:
        sfx = f"_cap{cap}" if cap else ""
        print(f"\n########  cap {cap if cap else 'full'}  ########")
        for ds in DATASETS:
            print(f"\n=== {ds} ===")
            print(f"{'model':<8}{'contrast':<11}{'delta':>8}{'p':>9}{'n':>4}")
            for m, agg in MODELS:
                for lbl, armA, tagA, armB, tagB in CONTRASTS:
                    A = by_seed(a.root, ds, armA.format(m=m), tagA + sfx, agg)
                    B = by_seed(a.root, ds, armB.format(m=m), tagB + sfx, agg)
                    k = sorted(set(A) & set(B))
                    if len(k) < a.min_seeds:
                        print(f"{m:<8}{lbl:<11}{'--':>8}{'--':>9}{len(k):>4}")
                        continue
                    x = [A[s] for s in k]
                    y = [B[s] for s in k]
                    d = st.mean(x) - st.mean(y)
                    if all(abs(u - v) < 1e-12 for u, v in zip(x, y)):
                        pv = 1.0
                    else:
                        pv = float(wilcoxon(x, y).pvalue)
                    star = " *" if pv < 0.05 else ""
                    print(f"{m:<8}{lbl:<11}{d:>+8.2f}{pv:>9.4f}{len(k):>4}{star}")
    print("\nlearn      = shared - shared,random        pers      = FedPer - shared")
    print("fed-loc    = FedPer - local                trunk-loc = local  - local,random")
    print("* marks p < 0.05, uncorrected; with this many contrasts, read the pattern "
          "across datasets rather than any single star.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
