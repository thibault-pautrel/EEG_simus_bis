#!/usr/bin/env python3
# file: analysis/make_curves.py
"""
Learning curves: test accuracy against communication round.

ONE FIGURE PER DATASET, EIGHT CURVES, THREE VISUAL CHANNELS.  Colour is the architecture,
blue for SPDNet and orange for EEGNet.  The line style is the trunk, solid when learned and
dashed when frozen at a random initialisation.  Markers are the head scope: none for the
fully aggregated baseline -- ProjAvg on the Stiefel weights, FedAvg on the Euclidean ones
-- and small dots for FedPer, whose head stays on its client.  Both effects are then
readable on one picture: the two blue solid/dashed pairs nearly coincide while the orange
ones do not, and the marked curves sit above the unmarked ones for SPDNet but not for
EEGNet.

WHY CURVES END AT DIFFERENT ROUNDS.  Training uses the centralised schedule: the rate is
halved after 20 rounds without a new best pooled validation accuracy, and the run stops
after 75 such rounds, with a budget of 500.  Each curve is also truncated to the shortest
of its ten seeds, so every plotted point is an average over the same ten runs.

THE PURELY LOCAL ARMS ARE NOT DRAWN, ON PURPOSE.  They are not federated -- a "round"
there is a local epoch with no broadcast and no aggregation -- so putting them on a
communication-round axis beside the federated arms would compare two different x units and
invite exactly the wrong reading.  Their converged accuracies belong in the tables.

NO TRAINING ENVIRONMENT NEEDED: standard library only, everything is already inside the
fl_results.json files.

    python3 analysis/make_curves.py --root fl_final_v2 --inspect
    python3 analysis/make_curves.py --root fl_final_v2 --band --out paper_figs
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from typing import List, Optional, Sequence, Tuple

# Per-round pooled test accuracy: the key is not identical across runner versions.
ROUND_ACC_KEYS = ("global_test_acc", "test_acc", "global_test_accuracy", "avg_test_acc")

CHANCE = {"Schirrmeister2017": 25.0, "BNCI2014_001": 25.0, "Cho2017": 50.0,
          "Weibo2014": 14.286}

# head scope -> (tag with a learned trunk, tag with a frozen random trunk)
HEADS = {
    "shared": ("epsinf", "rndtrunk"),
    "fedper": ("epsinf_headtrained", "rndtrunk_headtrained"),
}

# The fully aggregated baseline is named after its aggregation rule rather than called
# "shared": ProjAvg for the Stiefel weights of SPDNet, FedAvg for the Euclidean parameters
# of EEGNet.  Those are the standard mechanisms the paper is measuring against, and naming
# them mirrors FedPer on the other side.
AGG_NAME = {"spdnet": "ProjAvg", "eegnet": "FedAvg"}
COLOUR = {"spdnet": "blue!70!black", "eegnet": "orange!85!black"}
MARK = {"shared": "", "fedper": ", mark=*, mark size=0.9pt, mark repeat=6, "
                                "mark phase=3"}


def curve_specs(head: str) -> List[Tuple[str, str, str, int, str]]:
    """(label, arm directory, aggregation, 0 learned / 1 random, tikz style)."""
    loc = "" if head == "shared" else "_localfc"
    out = []
    for model, agg in (("spdnet", "projavg"), ("eegnet", "fedavg")):
        name = AGG_NAME[model] if head == "shared" else "FedPer"
        for which, trunk, dash in ((0, "learned", ""), (1, "random", ", densely dashed")):
            out.append((f"{model.upper()[:3]}Net, {name}, {trunk}".replace(
                            "SPDNet", "SPDNet").replace("EEGNet", "EEGNet"),
                        model + loc, agg, which,
                        f"{COLOUR[model]}, thick{dash}{MARK[head]}"))
    return out


def seed_files(root: str, ds: str, arm: str, tag: str, agg: str) -> List[str]:
    return sorted(glob.glob(f"{root}/{ds}/{arm}/{tag}/{agg}/seed*/fl_results.json"))


def round_series(path: str) -> Optional[List[float]]:
    """Per-round pooled test accuracy, in percent."""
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
    """Per-round mean and s.d. across seeds, truncated to the shortest run.

    Runs stop at different rounds because early stopping is per run, so the tail of a
    figure is averaged over the seeds that lasted longest; truncating to the shortest keeps
    every plotted point an average over the same ten seeds.
    """
    series = [s for s in (round_series(p) for p in paths) if s]
    if len(series) < 2:
        return None
    n = min(len(s) for s in series)
    cols = [[s[i] for s in series] for i in range(n)]
    return [st.mean(c) for c in cols], [st.stdev(c) for c in cols]


def coords(xs, ys, stride=1) -> str:
    return " ".join(f"({x},{y:.3f})" for x, y in list(zip(xs, ys))[::stride])


def band(xs, mu, sd, stride=1) -> str:
    up = list(zip(xs, (m + s for m, s in zip(mu, sd))))[::stride]
    lo = list(zip(xs, (m - s for m, s in zip(mu, sd))))[::stride]
    return " ".join(f"({x},{y:.3f})" for x, y in up + lo[::-1])


def esc(s: str) -> str:
    return s.replace("_", r"\_")


def figure(root: str, ds: str, heads: Sequence[str], stride: int, show_band: bool,
           suffix: str = "") -> Optional[str]:
    lines: List[str] = []
    last_n = 0
    specs = [(h, sp) for h in heads for sp in curve_specs(h)]
    for head, (label, arm, agg, which, style) in specs:
        tag = HEADS[head][which] + suffix
        c = mean_curve(seed_files(root, ds, arm, tag, agg))
        if not c:
            continue
        mu, sd = c
        xs = list(range(1, len(mu) + 1))
        last_n = max(last_n, len(mu))
        if show_band:
            lines.append("    \\addplot[fill=black, fill opacity=0.06, draw=none, "
                         "forget plot] coordinates {" + band(xs, mu, sd, stride)
                         + "} \\closedcycle;")
        lines.append(f"    \\addplot[{style}] coordinates {{"
                     + coords(xs, mu, stride) + "};")
        lines.append("    \\addlegendentry{" + esc(label) + "}")
    if not lines:
        return None

    ch = CHANCE.get(ds)
    if ch and last_n:
        lines.append("    \\addplot[black!45, dotted, forget plot] coordinates "
                     f"{{(1,{ch:.2f}) ({last_n},{ch:.2f})}};")

    head_lines = [
        "% learning curves -- generated by analysis/make_curves.py",
        "% needs pgfplots and xcolor; colour = architecture, dash = trunk state",
        "\\begin{tikzpicture}",
        "  \\begin{axis}[width=\\linewidth, height=5.6cm,",
        "    xlabel={communication round}, ylabel={test accuracy (\\%)},",
        "    legend style={font=\\scriptsize, at={(0.5,-0.30)}, anchor=north,",
        "                  legend columns=2, draw=none, fill=none, column sep=1.4ex},",
        "    legend cell align=left, tick label style={font=\\scriptsize},",
        "    label style={font=\\scriptsize}, grid=major,",
        "    grid style={black!12, very thin}]",
    ]
    return "\n".join(head_lines + lines + ["  \\end{axis}", "\\end{tikzpicture}"])


def inspect(root: str, suffix: str = "") -> int:
    hits = sorted(glob.glob(f"{root}/*/*/*/*/seed*/fl_results.json"))
    if not hits:
        print(f"No fl_results.json under {root}/")
        return 1
    print(f"{len(hits)} runs under {root}/\nsample: {hits[0]}\n")
    rh = json.load(open(hits[0])).get("round_history", {})
    found = [k for k in ROUND_ACC_KEYS if isinstance(rh.get(k), list) and rh.get(k)]
    print(f"per-round accuracy key -> {found[0] if found else 'NOT FOUND'}")
    if not found:
        print("   the curves would come out EMPTY, not wrong. Add the right key to "
              "ROUND_ACC_KEYS at the top of this script.")
    print("\ncells found (a curve needs at least two seeds):")
    for ds in sorted(CHANCE):
        for head in HEADS:
            for label, arm, agg, which, _ in curve_specs(head):
                n = len(seed_files(root, ds, arm, HEADS[head][which] + suffix, agg))
                flag = "" if n >= 2 else "   <-- too few for a curve"
                print(f"   {ds:<14} {label:<28} {n:>3} seeds{flag}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final_v2")
    p.add_argument("--out", default="paper_figs")
    p.add_argument("--datasets", nargs="+", default=sorted(CHANCE))
    p.add_argument("--heads", nargs="+", default=["shared", "fedper"],
                   choices=["shared", "fedper"])
    p.add_argument("--stride", type=int, default=2,
                   help="keep one round in N; keeps the .tex small without changing "
                        "what the curve shows")
    p.add_argument("--band", action="store_true",
                   help="shade mean +/- s.d. across seeds")
    p.add_argument("--suffix", default="",
                   help="append to every tag, e.g. _cap50 for a scarce-data regime")
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()

    if a.inspect:
        return inspect(a.root, a.suffix)

    os.makedirs(a.out, exist_ok=True)
    written = []
    for ds in a.datasets:
        tex = figure(a.root, ds, a.heads, a.stride, a.band, a.suffix)
        if tex is None:
            print(f"   (skipped {ds}: no curve had two seeds)")
            continue
        name = f"curve_{ds}{a.suffix}.tex"
        open(os.path.join(a.out, name), "w").write(tex + "\n")
        written.append(name)

    if not written:
        print("nothing written -- run --inspect to see which cells are missing")
        return 1

    preview = "\n".join([
        r"\documentclass{article}",
        r"\usepackage[margin=2cm]{geometry}\usepackage{pgfplots,xcolor}",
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
