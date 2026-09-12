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
import os
import statistics as st
from typing import Dict, List, Optional, Tuple

CENTRAL_ROOT = None

DATASETS = ("Schirrmeister2017", "BNCI2014_001", "Cho2017", "Weibo2014")
CHANCE = {"Schirrmeister2017": 25.0, "BNCI2014_001": 25.0, "Cho2017": 50.0,
          "Weibo2014": 14.3}

# The fully aggregated arm is named after its aggregation rule rather than called
# "shared": ProjAvg on the Stiefel weights of SPDNet, FedAvg on the Euclidean parameters
# of EEGNet.  One label covers both columns because the row is the same protocol; naming
# it this way puts the standard mechanism in mirror of FedPer instead of leaving the
# baseline unnamed.
FACT_ROWS: List[Tuple[str, str, str]] = [
    ("ProjAvg / FedAvg",      "{m}",         "epsinf"),
    ("FedPer",                "{m}_localfc", "epsinf_headtrained"),
    ("ProjAvg / FedAvg, rnd", "{m}",         "rndtrunk"),
    ("FedPer, rnd",           "{m}_localfc", "rndtrunk_headtrained"),
    ("local",                 "{m}",         "localonly"),
    ("local, rnd",            "{m}",         "localonly_rndtrunk"),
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


def _fmt(mu: float, sd: float, n: int, bold: bool = False) -> str:
    if not n or mu != mu:
        return "--"
    body = f"{mu:.1f} \\pm {sd:.1f}"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def _dsname(ds: str) -> str:
    return ds.replace("_", "-")


def emit_tex(a) -> int:
    """booktabs fragments, one per table, ready to \\input inside a table environment.

    Deliberately separate from the printed views: the console output is for reading while
    a campaign runs, these are for the paper, and mixing the two is how a stale number
    gets copied across by hand.
    """
    import os
    os.makedirs(a.tex, exist_ok=True)
    written = []
    models = [("spdnet", "projavg", "SPDNet"), ("eegnet", "fedavg", "EEGNet")]

    for cap in (a.caps or [a.cap]):
        sfx = f"_cap{cap}" if cap else ""
        name = f"tab_factorial{sfx if sfx else '_full'}.tex"
        L = ["% generated by analysis/make_tables_v2.py -- do not edit by hand",
             "\\begin{tabular}{@{}lcc@{}}", "\\toprule",
             " & SPDNet & EEGNet \\\\"]
        for ds in DATASETS:
            L.append("\\midrule")
            L.append("\\multicolumn{3}{@{}l}{\\emph{" + _dsname(ds) +
                     "}, chance " + f"{CHANCE[ds]}" + "} \\\\")
            best = {}
            for m, agg, _ in models:
                vals = [(lbl, cell(a.root, ds, arm.format(m=m), tag + sfx, agg,
                                   a.rule)[0]) for lbl, arm, tag in FACT_ROWS]
                vals = [(l, v) for l, v in vals if v == v]
                best[m] = max(vals, key=lambda x: x[1])[0] if vals else None
            for lbl, arm, tag in FACT_ROWS:
                row = lbl + " "
                for m, agg, _ in models:
                    mu, sd, n = cell(a.root, ds, arm.format(m=m), tag + sfx, agg, a.rule)
                    row += "& " + _fmt(mu, sd, n, bold=(best[m] == lbl)) + " "
                L.append(row + "\\\\")
            pers, pool = tangent(a.root, ds, cap)
            L.append("tangent, pooled & " + _fmt(pool[0], pool[1], 1) +
                     " & \\multicolumn{1}{c}{\\emph{no network}} \\\\")
            L.append("tangent, per client & " + _fmt(pers[0], pers[1], 1) + " & \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(a.tex, name), "w").write("\n".join(L) + "\n")
        written.append(name)

    # Column count follows DATASETS: hard-coding three broke the moment a fourth
    # dataset was added, and a wrong \begin{tabular} spec fails at compile time with a
    # message that points nowhere near the cause.
    L = ["% generated by analysis/make_tables_v2.py",
         "\\begin{tabular}{@{}l" + "c" * len(DATASETS) + "@{}}", "\\toprule",
         " & " + " & ".join(d.replace("_", "-") for d in DATASETS) + " \\\\",
         "\\midrule"]
    for lbl, arm, tag in DEPTH_ROWS:
        row = lbl.replace("_", " ") + " "
        for ds in DATASETS:
            row += "& " + _fmt(*cell(a.root, ds, arm.format(m="spdnet"), tag,
                                     "projavg", a.rule)) + " "
        L.append(row + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(a.tex, "tab_depth.tex"), "w").write("\n".join(L) + "\n")
    written.append("tab_depth.tex")

    open(os.path.join(a.tex, "tab_central.tex"), "w").write(emit_central_tex(a))
    written.append("tab_central.tex")

    if a.caps:
        L = ["% generated by analysis/make_tables_v2.py",
             "\\begin{tabular}{@{}llrrrr@{}}", "\\toprule",
             " & cap & shared & FedPer & local & FedPer $-$ local \\\\"]
        for ds in DATASETS:
            L.append("\\midrule")
            L.append("\\multicolumn{6}{@{}l}{\\emph{" + _dsname(ds) + "}} \\\\")
            for m, agg, disp in models:
                for i, cap in enumerate(a.caps):
                    sfx = f"_cap{cap}" if cap else ""
                    sh = cell(a.root, ds, m, "epsinf" + sfx, agg, a.rule)[0]
                    fp = cell(a.root, ds, m + "_localfc", "epsinf_headtrained" + sfx,
                              agg, a.rule)[0]
                    lo = cell(a.root, ds, m, "localonly" + sfx, agg, a.rule)[0]
                    head = disp if i == 0 else ""
                    L.append(f"{head} & {cap if cap else 'full'} & {sh:.1f} & "
                             f"{fp:.1f} & {lo:.1f} & ${fp-lo:+.1f}$ \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(a.tex, "tab_regimes.tex"), "w").write("\n".join(L) + "\n")
        written.append("tab_regimes.tex")

    print(f"wrote {len(written)} fragment(s) to {a.tex}/")
    for n in written:
        print("   " + n)
    print("\neach is a bare tabular, safe to \\input inside a table environment; "
          "requires \\usepackage{booktabs}")
    return 0


def _find_acc(obj, depth: int = 0):
    """Test accuracy from a centralized_results.json, as a fraction.

    The centralized runner writes `test_metrics.accuracy`, which is the path tried first.
    The search that follows is a fallback for older or future schemas: the first
    accuracy-like number under a test-like key wins.  Either way None is returned rather
    than a guess, so a schema change surfaces as a missing row instead of a wrong number.
    """
    if depth == 0 and isinstance(obj, dict):
        tm = obj.get("test_metrics")
        if isinstance(tm, dict) and isinstance(tm.get("accuracy"), (int, float)):
            return float(tm["accuracy"])
    if depth > 4 or not isinstance(obj, dict):
        return None
    for k, v in obj.items():
        kl = k.lower()
        if isinstance(v, (int, float)) and "acc" in kl and "test" in kl:
            return float(v)
    for k, v in obj.items():
        if "test" in k.lower() and isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, (int, float)) and "acc" in kk.lower():
                    return float(vv)
    for v in obj.values():
        if isinstance(v, dict):
            r = _find_acc(v, depth + 1)
            if r is not None:
                return r
    return None


def centralized(root: str, ds: str, model: str) -> Tuple[float, float, int]:
    """Centralized reference, read from centralized/<ds>/<model>/seed*/.

    Lives outside the federated results tree, so the path is derived from `--root`'s
    parent unless --central-root says otherwise.
    """
    base = os.path.join(os.path.dirname(os.path.abspath(root)), "centralized") \
        if not CENTRAL_ROOT else CENTRAL_ROOT
    v = []
    for p in glob.glob(f"{base}/{ds}/{model}/seed*/centralized_results.json"):
        try:
            a = _find_acc(json.load(open(p)))
        except Exception:
            a = None
        if a is not None:
            v.append(100.0 * a if a <= 1.0 else float(a))
    if not v:
        return float("nan"), 0.0, 0
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)


def emit_central_tex(a) -> str:
    """The references that communicate nothing: centralized models and tangent fits."""
    L = ["% generated by analysis/make_tables_v2.py",
         "\\begin{tabular}{@{}l" + "c" * len(DATASETS) + "@{}}", "\\toprule",
         " & " + " & ".join(d.replace("_", "-") for d in DATASETS) + " \\\\",
         "\\midrule",
         "\\multicolumn{" + str(len(DATASETS) + 1) +
         "}{@{}l}{\\emph{one shared model}} \\\\"]
    for model, disp in (("spdnet", "SPDNet, centralized"),
                        ("eegnet", "EEGNet, centralized")):
        row = disp + " "
        for ds in DATASETS:
            row += "& " + _fmt(*centralized(a.root, ds, model)) + " "
        L.append(row + "\\\\")
    row = "tangent $+$ logistic, pooled "
    for ds in DATASETS:
        _, pool = tangent(a.root, ds, 0)
        row += "& " + _fmt(pool[0], pool[1], 1) + " "
    L.append(row + "\\\\")
    L.append("\\midrule")
    L.append("\\multicolumn{" + str(len(DATASETS) + 1) +
             "}{@{}l}{\\emph{one model per client}} \\\\")
    row = "tangent $+$ logistic, per client "
    for ds in DATASETS:
        pers, _ = tangent(a.root, ds, 0)
        row += "& " + _fmt(pers[0], pers[1], 1) + " "
    L.append(row + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L) + "\n"


def check(a) -> int:
    """How many seeds exist per cell, for every regime.  Run this before reading numbers:
    a cell with fewer seeds than the others is silently averaged over fewer runs."""
    caps = a.caps or [0]
    models = [("spdnet", "projavg"), ("eegnet", "fedavg")]
    for cap in caps:
        suffix = f"_cap{cap}" if cap else ""
        print(f"\n=== cap {cap or 'full'} ===")
        for ds in DATASETS:
            line = f"{ds:<19}"
            for lbl, arm, tag in FACT_ROWS:
                for m, agg in models:
                    n = len(glob.glob(f"{a.root}/{ds}/{arm.format(m=m)}/{tag}{suffix}"
                                      f"/{agg}/seed*/fl_results.json"))
                    line += f"{lbl[:6]}/{m[:3]}:{n:<3}"
            sub = f"cap{cap}/" if cap else ""
            nt = len(glob.glob(f"{a.root}/{ds}/tangent_raw/{sub}seed*/tangent.json"))
            print(line + f"tan:{nt}")
    return 0


def sweep(a) -> int:
    """The quantities the paper turns on, as a function of how much data each client has.

    This is the experiment that decides whether the shared representation earns its keep:
    with a thousand trials per subject a client can carry a model alone, which says
    nothing about the regime federation exists for.  Everything here stays
    subject-dependent -- no cold start, no held-out subject -- so the paper's question is
    unchanged; only the amount of local data moves.
    """
    for ds in DATASETS:
        print(f"\n=== {ds}   (chance {CHANCE[ds]}) ===")
        print(f"{'cap':>6}{'avg':>9}{'FedPer':>9}{'local':>9}{'tangent':>9}"
              f"{'avg-rnd':>9}{'fp-rnd':>9}   {'learn':>7}{'pers':>7}{'fed-loc':>9}")
        for m, agg in (("spdnet", "projavg"), ("eegnet", "fedavg")):
            print(f"  [{m}]")
            for cap in a.caps:
                sfx = f"_cap{cap}" if cap else ""
                g = lambda arm, tag: cell(a.root, ds, arm.format(m=m), tag + sfx, agg,
                                          a.rule)[0]
                sh   = g("{m}",         "epsinf")
                fp   = g("{m}_localfc", "epsinf_headtrained")
                lo   = g("{m}",         "localonly")
                shr  = g("{m}",         "rndtrunk")
                fpr  = g("{m}_localfc", "rndtrunk_headtrained")
                sub  = f"cap{cap}/" if cap else ""
                tan  = [100 * (json.load(open(p))[0] if isinstance(json.load(open(p)), list)
                               else json.load(open(p)))["personalised_acc"]
                        for p in glob.glob(f"{a.root}/{ds}/tangent_raw/{sub}seed*/"
                                           "tangent.json")]
                tn = st.mean(tan) if tan else float("nan")
                print(f"{cap or 'full':>6}{sh:9.1f}{fp:9.1f}{lo:9.1f}{tn:9.1f}"
                      f"{shr:9.1f}{fpr:9.1f}   {sh-shr:7.1f}{fp-sh:7.1f}{fp-lo:9.1f}")
    print("\nlearn = aggregated minus aggregated-random: what learning the shared "
          "representation adds.\npers  = FedPer minus aggregated (ProjAvg on SPDNet, "
          "FedAvg on EEGNet): what personalising the head adds."
          "\nfed-loc = FedPer minus purely local: what federation adds once the head is "
          "personal.\n  If fed-loc turns positive as the cap shrinks, the shared "
          "representation earns its keep\n  in the data-poor regime and the conclusion "
          "splits in two.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final_v2")
    p.add_argument("--central-root", default=None,
                   help="Where the centralized runs live; defaults to a sibling "
                        "'centralized' directory next to --root.")
    p.add_argument("--rule", default="selected", choices=["selected", "final"])
    p.add_argument("--depth", action="store_true")
    p.add_argument("--caps", type=int, nargs="+", default=None,
                   help="Regime sweep: print the key quantities as a function of the "
                        "training-set cap, e.g. --caps 0 10 30 50 (0 = full data).")
    p.add_argument("--tex", default=None,
                   help="Write booktabs fragments to this directory instead of printing.")
    p.add_argument("--check", action="store_true",
                   help="Count the runs found per cell instead of printing accuracies.")
    p.add_argument("--cap", type=int, default=0,
                   help="Read the scarce-data runs at this cap (tags get _capN); 0 reads "
                        "the full-data runs.")
    a = p.parse_args()

    global CENTRAL_ROOT
    CENTRAL_ROOT = a.central_root
    if a.tex:
        return emit_tex(a)
    if a.check:
        return check(a)
    if a.caps:
        return sweep(a)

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
        print(f"{'arm':<22}{head}")
        vals: Dict[Tuple[str, str], float] = {}
        for lbl, arm, tag in rows:
            line = f"{lbl:<22}"
            for m, agg in models:
                mu, sd, n = cell(a.root, ds, arm.format(m=m), tag, agg, a.rule)
                vals[(lbl, m)] = mu
                line += f"{mu:11.1f}±{sd:<4.1f}" if n else f"{'--':>16}"
            print(line)

        if not a.depth:
            if not a.cap:
                cs = centralized(a.root, ds, "spdnet")
                ce = centralized(a.root, ds, "eegnet")
                print(f"{'centralized':<22}{cs[0]:11.1f}±{cs[1]:<4.1f}"
                      f"{ce[0]:11.1f}±{ce[1]:<4.1f}")
            pers, pool = tangent(a.root, ds, a.cap)
            print(f"{'tangent, pooled':<22}{pool[0]:11.1f}±{pool[1]:<4.1f}"
                  f"{'(no network)':>16}")
            print(f"{'tangent, per client':<22}{pers[0]:11.1f}±{pers[1]:<4.1f}")
            print()
            for m, _ in models:
                def g(x, y):
                    d = vals.get((x, m), float("nan")) - vals.get((y, m), float("nan"))
                    return d
                # "trunk", not "BiMap": EEGNet has no BiMap, its trunk is convolutional.
                print(f"  {m}:  learned-random (agg) "
                      f"{g('ProjAvg / FedAvg','ProjAvg / FedAvg, rnd'):+5.1f}"
                      f"   personalisation {g('FedPer','ProjAvg / FedAvg'):+5.1f}"
                      f"   federation over local {g('FedPer','local'):+5.1f}"
                      f"   learned trunk, locally {g('local','local, rnd'):+5.1f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())