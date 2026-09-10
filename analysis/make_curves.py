#!/usr/bin/env python3
# file: analysis/make_curves.py
"""
Learning curves: test accuracy against communication round.

ONE FIGURE PER DATASET, EIGHT CURVES.  Three factors are crossed, so three visual channels
carry them and no two factors share a channel:

    hue        architecture      blue = SPDNet          orange = EEGNet
    shade      head scope        dark = shared head     light = fedper (local head)
    dash+mark  trunk state       solid/circle = learned dashed/triangle = random init

The mark is redundant with the shade on purpose: dark-vs-light is the weakest of the three
distinctions on a projector or in greyscale, so the marker gives a second way to read it.

That layout keeps the paper's contrast legible even at eight curves: the blue family stays
bunched whatever the head scope, while each orange solid/dashed pair splits apart.

THE PURELY LOCAL ARMS ARE NOT DRAWN, ON PURPOSE.  They are not federated -- a "round"
there is a local epoch with no broadcast and no aggregation -- so putting them on a
communication-round axis beside the federated arms would compare two different x units and
invite exactly the wrong reading.  Their converged accuracies belong in the tables.

NO TRAINING ENVIRONMENT NEEDED: standard library only, everything is already inside the
fl_results.json files.

    python3 analysis/make_curves.py --root fl_final_v2 --inspect
    python3 analysis/make_curves.py --root fl_final_v2 --band --out paper_figs
    python3 analysis/make_curves.py --root fl_final_v2 --band --band-heads shared
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

# Per-round pooled test accuracy: the key is not identical across runner versions.
ROUND_ACC_KEYS = ("global_test_acc", "test_acc", "global_test_accuracy", "avg_test_acc")

CHANCE = {"BNCI2014_001": 25.0, "Cho2017": 50.0, "Weibo2014": 14.286}

# Seaborn-flavoured palette, emitted as \definecolor inside every fragment so each .tex
# stays self-contained.  Dark tones are seaborn "deep"; the light tones sit between "deep"
# and "pastel" -- true pastel (blue A1C9F4, orange FFB482) washes out in print, but if you
# want a wider shade gap those two hexes drop straight in here.
PALETTE = {
    "spdshared": "4C72B0",  # seaborn deep blue
    "spdfedper": "7FADDC",  # same hue, lightened
    "eegshared": "DD8452",  # seaborn deep orange
    "eegfedper": "F0A56B",  # same hue, lightened
}


class Arch(NamedTuple):
    label: str
    model: str
    agg: str
    colours: Dict[str, str]  # head scope -> palette key


class Scope(NamedTuple):
    label: str
    arm_suffix: str            # appended to the model name to form the directory arm
    tags: Tuple[str, str]      # (learned trunk, frozen random trunk)


class Trunk(NamedTuple):
    label: str
    which: int                 # index into Scope.tags
    dash: str
    mark: str


ARCHS = [
    Arch("SPDNet", "spdnet", "projavg", {"shared": "spdshared", "fedper": "spdfedper"}),
    Arch("EEGNet", "eegnet", "fedavg", {"shared": "eegshared", "fedper": "eegfedper"}),
]

SCOPES = {
    "shared": Scope("shared", "", ("epsinf", "rndtrunk")),
    "fedper": Scope("fedper", "_localfc", ("epsinf_headtrained", "rndtrunk_headtrained")),
}

TRUNKS = [
    Trunk("learned trunk", 0, "solid", "*"),
    Trunk("random trunk", 1, "densely dashed", "triangle*"),
]

BAND_OPACITY = 0.12  # eight curves means bands overlap; keep them fainter than before
MARK_REPEAT = 4      # one marker every N plotted points, so marks annotate without crowding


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


def line_style(colour: str, trunk: Trunk, marks: bool) -> str:
    """Hue+shade from the palette, dash and marker from the trunk state."""
    style = f"{colour}, thick, {trunk.dash}"
    if marks:
        # mark options={solid} keeps the marker from inheriting the dash pattern.
        style += (f", mark={trunk.mark}, mark size=1.3, mark repeat={MARK_REPEAT}"
                  ", mark phase=1, mark options={solid}")
    return style


def band_style(colour: str, opacity: float) -> str:
    """Same colour as its curve, no outline, opacity low enough to read through."""
    return f"fill={colour}, fill opacity={opacity:g}, draw=none, forget plot"


def figure(root: str, ds: str, heads: Sequence[str], stride: int, show_band: bool,
           band_heads: Sequence[str], suffix: str, marks: bool,
           band_opacity: float = BAND_OPACITY) -> Optional[str]:
    bands: List[str] = []
    curves: List[str] = []
    last_n = 0

    # Scope is the outer loop so the legend reads as two blocks of four.  Later addplots
    # sit on top, so the fedper curves overlay the shared ones; pass --heads in the other
    # order to flip both the stacking and the legend.
    for head in heads:
        scope = SCOPES[head]
        for arch in ARCHS:
            for trunk in TRUNKS:
                arm = arch.model + scope.arm_suffix
                tag = scope.tags[trunk.which] + suffix
                c = mean_curve(seed_files(root, ds, arm, tag, arch.agg))
                if not c:
                    continue
                mu, sd = c
                xs = list(range(1, len(mu) + 1))
                last_n = max(last_n, len(mu))
                colour = arch.colours[head]
                if show_band and head in band_heads:
                    bands.append(f"    \\addplot[{band_style(colour, band_opacity)}] "
                                 "coordinates {" + band(xs, mu, sd, stride)
                                 + "} \\closedcycle;")
                curves.append(f"    \\addplot[{line_style(colour, trunk, marks)}] "
                              "coordinates {" + coords(xs, mu, stride) + "};")
                label = f"{arch.label} {scope.label}, {trunk.label}"
                curves.append("    \\addlegendentry{" + esc(label) + "}")

    if not curves:
        return None

    # Every band goes down before any line, otherwise a late band veils an early curve.
    body = bands + curves

    ch = CHANCE.get(ds)
    if ch and last_n:
        body.append("    \\addplot[black!45, dotted, forget plot] coordinates "
                    f"{{(1,{ch:.2f}) ({last_n},{ch:.2f})}};")

    head_lines = [
        f"% learning curves for {ds} -- generated by analysis/make_curves.py",
        "% needs pgfplots and xcolor",
        "% hue = architecture, shade = head scope, dash+mark = trunk state",
        "% s.d. bands take the colour of the curve they belong to",
        "\\begin{tikzpicture}",
    ]
    head_lines += [f"  \\definecolor{{{name}}}{{HTML}}{{{hexcode}}}"
                   for name, hexcode in PALETTE.items()]
    head_lines += [
        "  \\begin{axis}[width=\\linewidth, height=6cm,",
        "    xlabel={communication round}, ylabel={test accuracy (\\%)},",
        "    legend style={font=\\scriptsize, at={(0.5,-0.28)}, anchor=north,",
        "                  legend columns=2, draw=none, fill=none, column sep=1.4ex},",
        "    legend cell align=left, tick label style={font=\\scriptsize},",
        "    label style={font=\\scriptsize}, grid=major,",
        "    grid style={black!12, very thin}]",
    ]
    return "\n".join(head_lines + body + ["  \\end{axis}", "\\end{tikzpicture}"])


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
        for head, scope in SCOPES.items():
            for arch in ARCHS:
                for trunk in TRUNKS:
                    n = len(seed_files(root, ds, arch.model + scope.arm_suffix,
                                       scope.tags[trunk.which] + suffix, arch.agg))
                    flag = "" if n >= 2 else "   <-- too few for a curve"
                    name = f"{arch.label} {trunk.label}"
                    print(f"   {ds:<14} {head:<7} {name:<24} {n:>3} seeds{flag}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final_v2")
    p.add_argument("--out", default="paper_figs")
    p.add_argument("--datasets", nargs="+", default=sorted(CHANCE))
    p.add_argument("--heads", nargs="+", default=["shared", "fedper"],
                   choices=["shared", "fedper"],
                   help="head scopes drawn in each figure; both by default, so one "
                        "figure per dataset carries all eight curves")
    p.add_argument("--stride", type=int, default=2,
                   help="keep one round in N; keeps the .tex small without changing "
                        "what the curve shows")
    p.add_argument("--band", action="store_true",
                   help="shade mean +/- s.d. across seeds, in the curve's own colour")
    p.add_argument("--band-heads", nargs="+", default=["shared", "fedper"],
                   choices=["shared", "fedper"],
                   help="restrict the bands to one head scope; eight bands at once can "
                        "muddy the plot, four usually reads better")
    p.add_argument("--band-opacity", type=float, default=BAND_OPACITY,
                   help=f"fill opacity of the s.d. bands (default {BAND_OPACITY})")
    p.add_argument("--no-marks", action="store_true",
                   help="drop the circle/triangle markers and let the dash pattern alone "
                        "carry the trunk state")
    p.add_argument("--suffix", default="",
                   help="append to every tag, e.g. _cap50 for a scarce-data regime")
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()

    if a.inspect:
        return inspect(a.root, a.suffix)

    os.makedirs(a.out, exist_ok=True)
    written = []
    for ds in a.datasets:
        tex = figure(a.root, ds, a.heads, a.stride, a.band, a.band_heads,
                     a.suffix, not a.no_marks, a.band_opacity)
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