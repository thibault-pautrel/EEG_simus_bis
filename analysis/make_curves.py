#!/usr/bin/env python3
# file: analysis/make_curves_v3.py
"""
Learning curves for the v3 campaign: test accuracy against communication round.

ONE FIGURE PER (DATASET, MODEL).  One curve per configuration chosen with --arms, by
default the paper's two: shared (trunk and head aggregated) and local head (trunk
aggregated, head personal, i.e. FedPer).  Colour is the configuration.  --arms also
accepts localtrunk, shared_rnd (the frozen-random-trunk control, dashed) and local.

EEGNET AND ITS BATCHNORM.  The BatchNorm layers belong to the trunk: they are averaged
with it in the shared and FedPer arms and stay on the client in the local-trunk arm.  The
FedBN control that separates the two effects is out of the default figures; --bn draws
it, one figure per dataset, beside the matching table (make_tables_v3.py --bn).

THE PURELY LOCAL ARM IS OFF BY DEFAULT.  It is not federated: a "round" there is a local
epoch with no broadcast and no aggregation, so drawing it on a communication-round axis
compares two different x units.  --local adds it anyway, dotted, for inspection.

WHAT A CURVE SHOWS AFTER THE SELECTED ROUND (--hold).  The table reports each seed at the
round with the best pooled validation LOSS.  Accuracy can keep rising after that round
while the loss climbs back up -- the model gets more confident faster than it gets more
accurate -- and a run then continues for 150 rounds of patience.  Drawing those rounds
puts the plateau of the curve above the number in the table, by up to ten points on some
cells of this campaign.

  last      (default) each seed is drawn up to its last round and held there: the
            whole run.  The tables report the last round too, so every curve ends
            exactly on its table cell.
  selected  each seed is drawn up to the round selected on validation loss and held
            there, matching make_tables_v3.py --report selected.

WHY RUNS HAVE DIFFERENT LENGTHS, AND HOW THEY ARE ALIGNED.  Every run stops 150 rounds
after its best pooled validation loss, so seeds end at different rounds -- from a few
hundred to the 3000-round budget.  Two alignments:

  ffill     (default) each seed is extended to the longest run of the figure with its
            last value: once a run has stopped its model no longer changes.  Every point
            is then an average over all ten seeds.
  shortest  each curve is cut at its shortest seed.  No extrapolation, but the tail of a
            slow arm disappears, and on this campaign that tail is most of the story.

Cropping the axis with --xmax cuts the slow arms before their selected round: a cropped
curve then ends BELOW the table, and the caption has to say so.

Standard library only.

    python3 analysis/make_curves_v3.py --inspect
    python3 analysis/make_curves_v3.py --out paper_figs --bn --band
    python3 analysis/make_curves_v3.py --out paper_figs --logx
    python3 analysis/make_curves_v3.py --out paper_figs --arms shared fedper localtrunk shared_rnd
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from typing import Dict, List, Optional, Sequence, Tuple

ALL_DATASETS = ("BNCI2014_001", "Weibo2014", "Cho2017", "Schirrmeister2017",
                "PhysionetMI")
DEFAULT_DATASETS = ALL_DATASETS
CHANCE = {"BNCI2014_001": 25.0, "Cho2017": 50.0, "Weibo2014": 14.286,
          "Schirrmeister2017": 25.0, "PhysionetMI": 25.0}
# eegnet_nonorm stays selectable with --models, but is out of the default figures.
MODELS = {"spdnet": "SPDNet", "eegnet": "EEGNet", "eegnet_nonorm": "EEGNet, no norm."}
DEFAULT_MODELS = ("spdnet", "eegnet")

ARM_NAME = {"shared": "Shared", "fedper": "Local head", "localtrunk": "Local trunk",
            "shared_rnd": "Random trunk", "local": "Local only"}
ALL_ARMS = ("shared", "fedper", "localtrunk", "shared_rnd", "local")
DEFAULT_ARMS = ("shared", "fedper")
STYLE = {
    "shared":     "black!80, thick",
    "fedper":     "blue!70!black, thick",
    "localtrunk": "red!75!black, thick",
    "shared_rnd": "black!50, thick, densely dashed",
    "local":      "green!45!black, thick, dotted",
}

# Per-round pooled test accuracy.  Kept as a list so a future runner that renames the key
# produces empty curves and an --inspect warning rather than silently wrong ones.
ROUND_ACC_KEYS = ("global_test_acc", "test_acc", "global_test_accuracy")

Curve = Tuple[List[float], List[float], int]      # mean, sd, n seeds


def seed_files(root: str, ds: str, model: str, arm: str) -> List[str]:
    return sorted(glob.glob(f"{root}/{ds}/{model}/{arm}/*/seed*/fl_results.json"))


def round_series(path: str, hold: str = "last") -> Optional[List[float]]:
    """Per-round pooled test accuracy (%).

    hold='selected' cuts the series at the round selected on validation loss and holds
    that value to the end of the run, so the curve ends on the reported number.
    """
    try:
        with open(path) as f:
            d = json.load(f)
        rh = d["round_history"]
    except Exception:
        return None
    series = None
    for k in ROUND_ACC_KEYS:
        v = rh.get(k)
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            series = [100.0 * x for x in v]
            break
    if series is None or hold != "selected":
        return series
    sel = (d.get("selection") or {}).get("round")
    rounds = rh.get("round") or list(range(1, len(series) + 1))
    if not isinstance(sel, int) or sel not in rounds:
        return series
    pos = rounds.index(sel)
    return series[:pos + 1] + [series[pos]] * (len(series) - pos - 1)


def mean_curve(series: Sequence[List[float]], align: str, length: int
               ) -> Optional[Curve]:
    series = [s for s in series if s]
    if len(series) < 2:
        return None
    if align == "shortest":
        n = min(len(s) for s in series)
        cols = [[s[i] for s in series] for i in range(n)]
    else:
        n = length
        cols = [[s[i] if i < len(s) else s[-1] for s in series] for i in range(n)]
    return ([st.mean(c) for c in cols], [st.stdev(c) for c in cols], len(series))


def _stride(n: int, target: int) -> int:
    return max(1, n // target)


def _pts(xs, ys, stride: int) -> List[Tuple[int, float]]:
    """Subsample, always keeping the last point so a curve ends where its data ends."""
    pts = list(zip(xs, ys))[::stride]
    if pts and pts[-1][0] != xs[-1]:
        pts.append((xs[-1], ys[-1]))
    return pts


def coords(xs, ys, stride: int) -> str:
    return " ".join(f"({x},{y:.2f})" for x, y in _pts(xs, ys, stride))


def band(xs, mu, sd, stride: int) -> str:
    up = _pts(xs, [m + s for m, s in zip(mu, sd)], stride)
    lo = _pts(xs, [m - s for m, s in zip(mu, sd)], stride)
    return " ".join(f"({x},{y:.2f})" for x, y in up + lo[::-1])


def figure(a, ds: str, cells: Sequence[Tuple[str, str, str, str]]) -> Optional[str]:
    """cells: (model directory, arm, legend label, style)."""
    raw = []
    for model, arm, label, style in cells:
        s = [round_series(p, a.hold) for p in seed_files(a.root, ds, model, arm)]
        s = [x for x in s if x]
        if len(s) >= 2:
            raw.append((label, style, s))
    if not raw:
        return None

    length = max(len(x) for _, _, s in raw for x in s)
    if a.xmax:
        length = min(length, a.xmax)
    stride = _stride(length, a.points)

    body: List[str] = []
    for label, style, s in raw:
        c = mean_curve([x[:length] for x in s], a.align, length)
        if c is None:
            continue
        mu, sd, n = c
        xs = list(range(1, len(mu) + 1))
        if a.band:
            body.append("    \\addplot[fill=black, fill opacity=0.07, draw=none, "
                        "forget plot] coordinates {" + band(xs, mu, sd, stride)
                        + "} \\closedcycle;")
        body.append(f"    \\addplot[{style}] coordinates {{"
                    + coords(xs, mu, stride) + "};")
        body.append(f"    \\addlegendentry{{{label}"
                    + ("" if n >= 10 else f" ({n} seeds)") + "}")

    ch = CHANCE.get(ds)
    if ch:
        body.append("    \\addplot[black!40, dotted, forget plot] coordinates "
                    f"{{(1,{ch:.2f}) ({length},{ch:.2f})}};")

    head = [
        "% learning curves -- generated by analysis/make_curves_v3.py",
        f"% alignment: {a.align}; hold: {a.hold}; colour = arm; needs pgfplots and xcolor",
        "\\begin{tikzpicture}",
        "  \\begin{axis}[width=\\linewidth, height=4.6cm,",
        "    xlabel={communication round}, ylabel={test accuracy (\\%)},",
        f"    xmin=1, xmax={length},"
        + (" xmode=log, log basis x=10," if a.logx else ""),
        "    legend style={font=\\scriptsize, at={(0.5,-0.32)}, anchor=north,",
        "                  legend columns=2, draw=none, fill=none, column sep=1.4ex},",
        "    legend cell align=left, tick label style={font=\\scriptsize},",
        "    label style={font=\\scriptsize}, grid=major,",
        "    grid style={black!12, very thin}]",
    ]
    return "\n".join(head + body + ["  \\end{axis}", "\\end{tikzpicture}"])


def arm_cells(a, model: str) -> List[Tuple[str, str, str, str]]:
    arms = [x for x in ALL_ARMS
            if x in a.arms or (x == "shared_rnd" and a.rnd) or (x == "local" and a.local)]
    return [(model, x, ARM_NAME[x], STYLE[x]) for x in arms]


def bn_cells() -> List[Tuple[str, str, str, str]]:
    return [
        ("eegnet",       "shared",     "shared, BN averaged", "black!80, thick"),
        ("eegnet_fedbn", "shared",     "shared, BN local",  "orange!85!black, thick"),
        ("eegnet_fedbn", "fedper",     "FedPer, BN local",  "blue!70!black, thick"),
        ("eegnet",       "localtrunk", "local trunk",       "red!75!black, thick"),
    ]


def inspect(a) -> int:
    hits = sorted(glob.glob(f"{a.root}/*/*/*/*/seed*/fl_results.json"))
    hits = [h for h in hits if "/sweep" not in h]
    if not hits:
        print(f"No campaign fl_results.json under {a.root}/")
        return 1
    rh = {}
    try:
        with open(hits[0]) as f:
            rh = json.load(f).get("round_history", {})
    except Exception:
        pass
    found = [k for k in ROUND_ACC_KEYS if isinstance(rh.get(k), list) and rh.get(k)]
    print(f"{len(hits)} campaign runs under {a.root}/")
    print(f"per-round accuracy key -> {found[0] if found else 'NOT FOUND'}\n")
    arms = ["shared", "fedper", "localtrunk", "shared_rnd", "local"]
    print(f"{'':32s}" + "".join(f"{x[:10]:>11}" for x in arms) + "   rounds (min-max)")
    for ds in a.datasets:
        for m in MODELS:
            line = f"{ds + '/' + m:32s}"
            lens = []
            for x in arms:
                fs = seed_files(a.root, ds, m, x)
                line += f"{len(fs):>11}"
                for p in fs:
                    s = round_series(p)
                    if s:
                        lens.append(len(s))
            if lens:
                print(line + f"   {min(lens)}-{max(lens)}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final_v3")
    p.add_argument("--out", default="paper_figs")
    p.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS),
                   choices=list(ALL_DATASETS))
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS),
                   choices=list(MODELS))
    p.add_argument("--align", default="ffill", choices=["ffill", "shortest"])
    p.add_argument("--hold", default="last", choices=["last", "selected"],
                   help="'last' draws each run to its end, the point the tables report; "
                        "'selected' stops each seed at the round selected on validation "
                        "loss, to match make_tables_v3.py --report selected")
    p.add_argument("--xmax", type=int, default=0,
                   help="crop the round axis; 0 keeps the longest run of the figure")
    p.add_argument("--logx", action="store_true",
                   help="log round axis: runs span 1 to 3000 rounds, and the fast arms "
                        "are otherwise squeezed against the left edge")
    p.add_argument("--points", type=int, default=250,
                   help="approximate points per curve; keeps the .tex small")
    p.add_argument("--band", action="store_true", help="shade mean +/- s.d.")
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), choices=list(ALL_ARMS),
                   help="configurations to draw; the default is the paper's, shared and "
                        "local head")
    p.add_argument("--rnd", action="store_true", help="add the random-trunk control")
    p.add_argument("--local", action="store_true", help="add the purely local arm")
    p.add_argument("--bn", action="store_true",
                   help="also write the FedBN control figures (off by default)")
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()

    if a.inspect:
        return inspect(a)

    os.makedirs(a.out, exist_ok=True)
    if not a.bn:
        # Figures left over from an earlier --bn run would still be picked up by the
        # results document and show a control this run did not draw.
        for old in glob.glob(os.path.join(a.out, "curve_*_bn.tex")) + \
                glob.glob(os.path.join(a.out, "curve_*_eegnet_fedbn.tex")):
            os.remove(old)
            print(f"removed stale {old}")
    written = []
    for ds in a.datasets:
        for m in a.models:
            tex = figure(a, ds, arm_cells(a, m))
            if tex is None:
                print(f"   (skipped {ds}/{m}: no arm had two seeds)")
                continue
            name = f"curve_{ds}_{m}.tex"
            with open(os.path.join(a.out, name), "w") as f:
                f.write(tex + "\n")
            written.append((name, f"{ds} / {MODELS[m]}"))
        if a.bn:
            tex = figure(a, ds, bn_cells())
            if tex is None:
                print(f"   (skipped {ds} BatchNorm figure: eegnet_fedbn missing)")
            else:
                name = f"curve_{ds}_bn.tex"
                with open(os.path.join(a.out, name), "w") as f:
                    f.write(tex + "\n")
                written.append((name, f"{ds} / EEGNet, BatchNorm scope"))

    if not written:
        print("nothing written -- run --inspect to see which cells are missing")
        return 1

    preview = "\n".join([
        r"\documentclass{article}",
        r"\usepackage[margin=2cm]{geometry}\usepackage{pgfplots,xcolor}",
        r"\pgfplotsset{compat=1.18}",
        r"\begin{document}",
        *[f"\\section*{{{t.replace('_', chr(92) + '_')}}}\n"
          f"\\begin{{minipage}}{{0.5\\linewidth}}\\input{{{n}}}\\end{{minipage}}"
          f"\\clearpage" for n, t in written],
        r"\end{document}",
    ])
    with open(os.path.join(a.out, "preview_curves.tex"), "w") as f:
        f.write(preview + "\n")

    print(f"wrote {len(written)} fragment(s) to {a.out}/")
    for n, _ in written:
        print("   " + n)
    print(f"\ncompile-check:  cd {a.out} && pdflatex preview_curves.tex")
    print("each fragment is a bare tikzpicture sized to \\linewidth, safe to \\input "
          "inside a figure; the preview sets it at half a page, about one ICASSP column")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())