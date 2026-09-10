#!/usr/bin/env python3
# file: analysis/make_tables_v2.py
"""
All v2 tables, read at the SELECTED round.

WHY NOT THE LAST ROUND.  The federated runs use plateau halving plus early stopping, and
the two interact: with a patience of 20 and a stop at 75, the rate has been halved three
times by the moment the run stops, so the last rounds are taken at a step eight times
smaller and the model can no longer move.  The measured consequence is that the last round
is WORSE than the best validation round by up to 4.8 points, and twenty of twenty-four
cells were still flagged as climbing.  Reporting the validation-selected round removes
that artefact and, more importantly, matches what the centralised references already do:
they keep the best checkpoint.  Federated and centralised then differ in the federation
and in nothing else, which is the whole point of the v2 configuration.

ONE CONVENTION FOR EVERY ARM.  The round is selected on pooled validation accuracy,
including for the purely local arms.  That is a READ-OUT convention: it decides which
round is reported, never any client's weights.  Each local client still trains, halves its
own rate and stops on its own validation split, so "purely local" remains literally true
for everything that is learned.  Say this in the paper rather than leave it to be found.

Standard library only.

    python3 analysis/make_tables_v2.py --root fl_final_v2
    python3 analysis/make_tables_v2.py --root fl_final_v2 --depth
    python3 analysis/make_tables_v2.py --root fl_final_v2 --rule final   # sanity check
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from typing import Dict, List, Optional, Tuple

DATASETS = ("BNCI2014_001", "Cho2017", "Weibo2014")
CHANCE = {"BNCI2014_001": 25.0, "Cho2017": 50.0, "Weibo2014": 14.3}

FACT_ROWS: List[Tuple[str, str, str]] = [
    ("shared",      "{m}",         "epsinf"),
    ("FedPer",      "{m}_localfc", "epsinf_headtrained"),
    ("shared, rnd", "{m}",         "rndtrunk"),
    ("FedPer, rnd", "{m}_localfc", "rndtrunk_headtrained"),
    ("local",       "{m}",         "localonly"),
    ("local, rnd",  "{m}",         "localonly_rndtrunk"),
]

DEPTH_ROWS: List[Tuple[str, str, str]] = [
    ("d1recal",  "{m}",         "epsinf_d1recal"),
    ("d1narrow", "{m}",         "epsinf_d1narrow"),
    ("d2",       "{m}",         "epsinf_d2"),
    ("d2flat",   "{m}",         "epsinf_d2flat"),
    ("d1recal  FedPer",  "{m}_localfc", "epsinf_d1recal_headtrained"),
    ("d1narrow FedPer",  "{m}_localfc", "epsinf_d1narrow_headtrained"),
    ("d2       FedPer",  "{m}_localfc", "epsinf_d2_headtrained"),
    ("d2flat   FedPer",  "{m}_localfc", "epsinf_d2flat_headtrained"),
]


def reported_acc(path: str, rule: str = "selected") -> Optional[float]:
    """Test accuracy in percent, under the chosen reporting rule.

    'selected'  the round with the best pooled validation accuracy.  Falls back to the
                stored `selected_round` block when present, and recomputes it from
                `round_history` otherwise, so runs written by either version of the runner
                read the same way.
    'final'     the last round, kept only so the two can be compared.

    A probe cell would need `personalized_metrics` instead; the probe arms are out of the
    v2 campaign, and this function deliberately does not silently mix the two sources.
    """
    try:
        d = json.load(open(path))
    except Exception:
        return None

    if rule == "final":
        fm = d.get("final_metrics") or {}
        a = fm.get("global_test_acc")
        return 100.0 * float(a) if isinstance(a, (int, float)) else None

    sel = d.get("selected_round")
    if isinstance(sel, dict) and isinstance(sel.get("global_test_acc"), (int, float)):
        return 100.0 * float(sel["global_test_acc"])

    rh = d.get("round_history") or {}
    val, tst = rh.get("global_val_acc"), rh.get("global_test_acc")
    if isinstance(val, list) and isinstance(tst, list) and val and len(tst) >= len(val):
        i = max(range(len(val)), key=lambda j: val[j])
        return 100.0 * float(tst[i])
    return None


def cell(root: str, ds: str, arm: str, tag: str, agg: str,
         rule: str) -> Tuple[float, float, int]:
    v = [x for x in (reported_acc(p, rule) for p in
                     glob.glob(f"{root}/{ds}/{arm}/{tag}/{agg}/seed*/fl_results.json"))
         if x is not None]
    if not v:
        return float("nan"), 0.0, 0
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)


def tangent(root: str, ds: str, cap: int = 0
            ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """(mean, s.d.) for the per-client and the pooled fit.

    The s.d. is over seeds, which vary the within-subject split; the fit itself is convex
    and run to convergence, so these are much smaller than the networks' -- worth a word
    in the paper rather than letting the contrast look like a mistake.
    """
    pers, pool = [], []
    sub = f"cap{cap}/" if cap > 0 else ""
    for p in glob.glob(f"{root}/{ds}/tangent_raw/{sub}seed*/tangent.json"):
        r = json.load(open(p))
        r = r[0] if isinstance(r, list) else r
        pers.append(100 * r["personalised_acc"])
        pool.append(100 * r["pooled_acc"])
    def ms(v):
        return ((st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v
                else (float("nan"), 0.0))
    return ms(pers), ms(pool)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final_v2")
    p.add_argument("--rule", default="selected", choices=["selected", "final"])
    p.add_argument("--depth", action="store_true")
    p.add_argument("--cap", type=int, default=0,
                   help="Read the scarce-data runs at this cap (tags get _capN); 0 reads "
                        "the full-data runs.")
    a = p.parse_args()

    suffix = f"_cap{a.cap}" if a.cap > 0 else ""
    rows = [(l, arm, tag + suffix)
            for l, arm, tag in (DEPTH_ROWS if a.depth else FACT_ROWS)]
    models = [("spdnet", "projavg")] if a.depth else [("spdnet", "projavg"),
                                                      ("eegnet", "fedavg")]
    print(f"reporting rule: {a.rule}"
          + (f"   |   cap {a.cap} training trials per client" if a.cap else "") + "\n")

    for ds in DATASETS:
        print(f"=== {ds}   (chance {CHANCE[ds]}) ===")
        head = "".join(f"{m.upper():>16}" for m, _ in models)
        print(f"{'arm':<18}{head}")
        vals: Dict[Tuple[str, str], float] = {}
        for lbl, arm, tag in rows:
            line = f"{lbl:<18}"
            for m, agg in models:
                mu, sd, n = cell(a.root, ds, arm.format(m=m), tag, agg, a.rule)
                vals[(lbl, m)] = mu
                line += f"{mu:11.1f}±{sd:<4.1f}" if n else f"{'--':>16}"
            print(line)

        if not a.depth:
            pers, pool = tangent(a.root, ds, a.cap)
            print(f"{'tangent, pooled':<18}{pool[0]:11.1f}±{pool[1]:<4.1f}"
                  f"{'(no network)':>16}")
            print(f"{'tangent, per client':<18}{pers[0]:11.1f}±{pers[1]:<4.1f}")
            print()
            for m, _ in models:
                def g(x, y):
                    d = vals.get((x, m), float("nan")) - vals.get((y, m), float("nan"))
                    return d
                print(f"  {m}:  learned-random (shared) {g('shared','shared, rnd'):+5.1f}"
                      f"   personalisation {g('FedPer','shared'):+5.1f}"
                      f"   federation over local {g('FedPer','local'):+5.1f}"
                      f"   BiMap locally {g('local','local, rnd'):+5.1f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())