#!/usr/bin/env python3
# file: analysis/make_curves.py
"""
Learning curves for the non-private factorial paper: test accuracy against
communication round.

NO TRAINING ENVIRONMENT NEEDED.  Standard library only -- json, glob, statistics,
argparse.  Everything it needs is already inside the fl_results.json files, so it runs on
a login node or a laptop and must not be made to depend on the venv that produced the
runs.

WHY THE PROBE ARM IS EXCLUDED.  In the probe cells the head is pinned at a random
initialisation for the whole of training and fitted only after the last round, so the
per-round accuracy in round_history is measured THROUGH A RANDOM CLASSIFIER.  Those
curves understate the arm at every point and are not comparable with the others; only
their endpoint, once the head has been fitted, is.  Plotting them next to shared and
FedPer would be actively misleading, so --include-probe exists but warns.

WHAT THE FIGURE SHOWS.  Four curves per dataset and per architecture: the trunk learned
or frozen at a random initialisation, crossed with a shared or a FedPer head.  The gap
between the two trunk states is the quantity the paper is about; on SPDNet the two should
nearly coincide, on EEGNet they should not.

GREYSCALE.  Line style and dash pattern carry the encoding, never colour, so the figure
survives greyscale printing.

    python3 analysis/make_curves.py --inspect
    python3 analysis/make_curves.py --out paper_figs
    python3 analysis/make_curves.py --datasets BNCI2014_001 --arch spdnet
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from typing import Dict, List, Optional, Sequence, Tuple

# Per-round pooled test accuracy: the key is not identical across runner versions.
ROUND_ACC_KEYS = ("global_test_acc", "test_acc", "global_test_accuracy", "avg_test_acc")

CHANCE = {"BNCI2014_001": 25.0, "Cho2017": 50.0, "Weibo2014": 14.286}

# Purely local arms, drawn only with --with-local.  They are not federated -- one model
# per client, trained alone -- so putting them beside the federated curves unasked would
# read as another federated arm.
LOCAL_ARMS: Dict[str, List[Tuple[str, str, str, str, str]]] = {
    "spdnet": [
        ("local, learned trunk", "spdnet", "localonly",
         "projavg", "black!70, thick, dash dot"),
        ("local, random trunk",  "spdnet", "localonly_rndtrunk",
         "projavg", "black!30, thick, dash dot"),
    ],
    "eegnet": [
        ("local, learned trunk", "eegnet", "localonly",
         "fedavg", "black!70, thick, dash dot"),
        ("local, random trunk",  "eegnet", "localonly_rndtrunk",
         "fedavg", "black!30, thick, dash dot"),
    ],
}

# (label, arm directory, tag, aggregation, tikz style)
ARMS: Dict[str, List[Tuple[str, str, str, str, str]]] = {
    "spdnet": [
        ("learned trunk, shared head", "spdnet",          "epsinf",
         "projavg", "black, thick"),
        ("learned trunk, FedPer",      "spdnet_localfc",  "epsinf_headtrained",
         "projavg", "black, thick, densely dashed"),
        ("random trunk, shared head",  "spdnet",          "rndtrunk",
         "projavg", "black!45, thick"),
        ("random trunk, FedPer",       "spdnet_localfc",  "rndtrunk_headtrained",
         "projavg", "black!45, thick, densely dashed"),
    ],
    "eegnet": [
        ("learned trunk, shared head", "eegnet",          "epsinf",
         "fedavg", "black, thick"),
        ("learned trunk, FedPer",      "eegnet_localfc",  "epsinf_headtrained",
         "fedavg", "black, thick, densely dashed"),
        ("random trunk, shared head",  "eegnet",          "rndtrunk",
         "fedavg", "black!45, thick"),
        ("random trunk, FedPer",       "eegnet_localfc",  "rndtrunk_headtrained",
         "fedavg", "black!45, thick, densely dashed"),
    ],
}

PROBE_ARMS: Dict[str, List[Tuple[str, str, str, str, str]]] = {
    "spdnet": [("learned trunk, probe", "spdnet_localfc", "epsinf",
                "projavg", "black!70, thick, dotted")],
    "eegnet": [("learned trunk, probe", "eegnet_localfc", "epsinf",
                "fedavg", "black!70, thick, dotted")],
}


# --------------------------------------------------------------------------- #
#  Reading
# --------------------------------------------------------------------------- #
def seed_files(root: str, ds: str, arm: str, tag: str, agg: str) -> List[str]:
    return sorted(glob.glob(f"{root}/{ds}/{arm}/{tag}/{agg}/seed*/fl_results.json"))


def round_series(path: str) -> Optional[List[float]]:
    """Per-round pooled test accuracy, in percent.

    Falls back to the unweighted mean of `per_client_test_acc`, which differs slightly
    from the pooled estimator used for the headline numbers: fine for a trajectory, not
    to be quoted as a final accuracy.
    """
    try:
        rh = json.load(open(path))["round_history"]
    except Exception:
        return None
    for k in ROUND_ACC_KEYS:
        v = rh.get(k)
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            return [100.0 * x for x in v]
    v = rh.get("per_client_test_acc")
    if isinstance(v, list) and v and isinstance(v[0], list):
        return [100.0 * st.mean(r) for r in v if r]
    return None


def mean_curve(paths: Sequence[str]) -> Optional[Tuple[List[float], List[float]]]:
    """Per-round mean and s.d. across seeds, truncated to the shortest run."""
    series = [s for s in (round_series(p) for p in paths) if s]
    if len(series) < 2:
        return None
    n = min(len(s) for s in series)
    cols = [[s[i] for s in series] for i in range(n)]
    return [st.mean(c) for c in cols], [st.stdev(c) for c in cols]


# --------------------------------------------------------------------------- #
#  Emitting
# --------------------------------------------------------------------------- #
def coords(xs, ys, stride=1) -> str:
    return " ".join(f"({x},{y:.3f})" for x, y in list(zip(xs, ys))[::stride])


def band(xs, mu, sd, stride=1) -> str:
    up = list(zip(xs, (m + s for m, s in zip(mu, sd))))[::stride]
    lo = list(zip(xs, (m - s for m, s in zip(mu, sd))))[::stride]
    return " ".join(f"({x},{y:.3f})" for x, y in up + lo[::-1])


def esc(s: str) -> str:
    return s.replace("_", r"\_")


def figure(root: str, ds: str, arch: str, stride: int, show_band: bool,
           include_probe: bool, suffix: str = "",
           with_local: bool = False) -> Optional[str]:
    base = list(ARMS[arch])
    if with_local:
        base += LOCAL_ARMS[arch]
    if include_probe:
        base += PROBE_ARMS[arch]
    arms = [(l, a, t + suffix, g, st_) for l, a, t, g, st_ in base]
    lines, legend, last_n = [], [], 0
    for label, arm, tag, agg, style in arms:
        c = mean_curve(seed_files(root, ds, arm, tag, agg))
        if not c:
            continue
        mu, sd = c
        xs = list(range(1, len(mu) + 1))
        last_n = max(last_n, len(mu))
        if show_band:
            lines.append(f"    \\addplot[fill=black, fill opacity=0.07, draw=none, "
                         f"forget plot] coordinates {{{band(xs, mu, sd, stride)}}} "
                         f"\\closedcycle;")
        lines.append(f"    \\addplot[{style}] coordinates {{{coords(xs, mu, stride)}}};")
        # \addlegendentry rather than \legend: pgfplots splits \legend on commas, and
        # every label here contains one.
        lines.append(f"    \\addlegendentry{{{esc(label)}}}")
        legend.append(label)
    if not lines:
        return None
    ch = CHANCE.get(ds)
    if ch and last_n:
        lines.append(f"    \\addplot[black, dashed, forget plot] coordinates "
                     f"{{(1,{ch:.2f}) ({last_n},{ch:.2f})}};")
    head = [
        r"% learning curves -- generated by analysis/make_curves.py",
        r"% needs pgfplots; greyscale only, style carries the encoding",
        r"\begin{tikzpicture}",
        r"  \begin{axis}[width=\linewidth, height=5cm,",
        r"    xlabel={communication round}, ylabel={test accuracy (\%)},",
        r"    legend style={font=\scriptsize, at={(0.98,0.02)}, anchor=south east,",
        r"                  draw=black!30, fill=white, fill opacity=0.9,",
        r"                  text opacity=1},",
        r"    legend cell align=left, tick label style={font=\scriptsize},",
        r"    label style={font=\scriptsize}, grid=major,",
        r"    grid style={black!12, very thin}]",
    ]
    tail = [
        r"  \end{axis}",
        r"\end{tikzpicture}",
    ]
    return "\n".join(head + lines + tail)


# --------------------------------------------------------------------------- #
#  Inspection
# --------------------------------------------------------------------------- #
def inspect(root: str, a_suffix: str = "") -> int:
    hits = sorted(glob.glob(f"{root}/*/*/*/*/seed*/fl_results.json"))
    if not hits:
        print(f"No fl_results.json under {root}/")
        return 1
    print(f"{len(hits)} runs under {root}/\nsample: {hits[0]}\n")
    rh = json.load(open(hits[0])).get("round_history", {})
    print(f"round_history keys ({len(rh)}):")
    for k, v in sorted(rh.items()):
        kind = (f"list[{type(v[0]).__name__}], {len(v)}" if isinstance(v, list) and v
                else "empty" if isinstance(v, list) else type(v).__name__)
        print(f"   {k:<26} {kind}")
    found = [k for k in ROUND_ACC_KEYS if isinstance(rh.get(k), list) and rh.get(k)]
    print(f"\nper-round accuracy key -> {found[0] if found else 'NOT FOUND'}")
    if not found:
        print("   the curves would come out EMPTY, not wrong. Add the right key to "
              "ROUND_ACC_KEYS at the top of this script.")
    print("\ncells found per dataset (curves need at least two seeds):")
    for ds in sorted(CHANCE):
        for arch, arms in ARMS.items():
            for label, arm, tag, agg, _ in arms:
                n = len(seed_files(root, ds, arm, tag + a_suffix, agg))
                flag = "" if n >= 2 else "   <-- too few for a curve"
                print(f"   {ds:<14} {arch:<7} {label:<28} {n:>3} seeds{flag}")
    return 0


# --------------------------------------------------------------------------- #
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final")
    p.add_argument("--out", default="paper_figs")
    p.add_argument("--datasets", nargs="+", default=sorted(CHANCE))
    p.add_argument("--arch", nargs="+", default=["spdnet", "eegnet"],
                   choices=["spdnet", "eegnet"])
    p.add_argument("--stride", type=int, default=2,
                   help="keep one round in N; keeps the .tex small without changing "
                        "what the curve shows")
    p.add_argument("--band", action="store_true",
                   help="shade mean +/- s.d. across seeds")
    p.add_argument("--include-probe", action="store_true",
                   help="also draw the probe arms -- MISLEADING: their per-round "
                        "accuracy is measured through a random head")
    p.add_argument("--with-local", action="store_true",
                   help="also draw the purely local arms (no broadcast, no aggregation)")
    p.add_argument("--suffix", default="",
                   help="append to every tag: _long for the MULT=3 runs, _x9 for MULT=9")
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()

    if a.inspect:
        return inspect(a.root, a.suffix)
    if a.include_probe:
        print("WARNING: probe curves are measured through a random classifier until the "
              "last round; do not put them next to shared and FedPer in the paper.")

    os.makedirs(a.out, exist_ok=True)
    written = []
    for ds in a.datasets:
        for arch in a.arch:
            tex = figure(a.root, ds, arch, a.stride, a.band, a.include_probe,
                         a.suffix, a.with_local)
            if tex is None:
                print(f"   (skipped {ds}/{arch}: no curve had two seeds)")
                continue
            tail = "_local" if a.with_local else ""
            name = f"curve_{ds}_{arch}{a.suffix}{tail}.tex"
            open(os.path.join(a.out, name), "w").write(tex + "\n")
            written.append(name)

    if not written:
        print("nothing written -- run --inspect to see which cells are missing")
        return 1

    preview = "\n".join([
        r"\documentclass{article}",
        r"\usepackage[margin=2cm]{geometry}\usepackage{pgfplots}",
        r"\pgfplotsset{compat=1.18}",
        r"\begin{document}",
        *[f"\\section*{{{esc(n)}}}\n\\input{{{n}}}\\clearpage" for n in written],
        r"\end{document}",
    ])
    open(os.path.join(a.out, "preview_curves.tex"), "w").write(preview + "\n")

    print(f"wrote {len(written)} fragment(s) to {a.out}/")
    for n in written:
        print("   " + n)
    print(f"\ncompile-check:  cd {a.out} && pdflatex preview_curves.tex")
    print("each fragment is a bare tikzpicture, safe to \\input inside a figure")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())