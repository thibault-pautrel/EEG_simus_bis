#!/usr/bin/env python3
# file: analysis/make_curves.py
"""
Learning curves: test accuracy against communication round.

ONE FIGURE PER DATASET, EIGHT CURVES.  Three factors are crossed, so three visual channels
carry them and no two factors share a channel:

    warm/cool  architecture      cool = SPDNet             warm = EEGNet
    hue+mark   head scope        blue/orange, circle       green/purple, square
    dash       trunk state       solid = learned trunk     dashed = random init

Temperature does the coarse split, so the eye separates the two architectures before it
reads anything else; the hue inside each family then names the head scope.  Four clearly
different colours beat four shades of two, which read as one colour printed twice.

That layout keeps the paper's contrast legible even at eight curves: the blue and green
curves stay bunched whatever the head scope, while each orange and purple solid/dashed
pair splits apart.

ON COLOUR VISION: every factor keeps a cue that survives a greyscale printer or a
colour-blind reader.  The trunk state has the dash, the head scope has the marker shape,
and the architecture has the cool/warm split, the one colour contrast that holds under
every common form of colour blindness.  The palette is Okabe-Ito for the same reason (see
PALETTE below).  --mark-encodes trunk moves the markers onto the trunk state instead, at
the cost of leaving the head scope on colour alone; --mark-encodes none drops them.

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

# Okabe-Ito, the palette built to stay separable under deuteranopia, protanopia and
# tritanopia; seaborn ships nearly the same set as its "colorblind" theme, so the figures
# still look like the rest of the seaborn-styled paper.  Two cool tones for SPDNet, two
# warm ones for EEGNet.  Reddish purple replaces the dark red: vermillion is the one
# Okabe-Ito pair that sits close to orange for a red-blind reader, purple never does.
# Luminance also rises across the four, so the greyscale print keeps them apart.
PALETTE = {
    "spdblue": "0072B2",    # Okabe-Ito blue           -- SPDNet, shared head
    "spdgreen": "009E73",   # Okabe-Ito bluish green   -- SPDNet, fedper head
    "eegorange": "E69F00",  # Okabe-Ito orange         -- EEGNet, shared head
    "eegpurple": "CC79A7",  # Okabe-Ito reddish purple -- EEGNet, fedper head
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
    mark: str                  # used when the marker encodes the head scope


class Trunk(NamedTuple):
    label: str
    which: int                 # index into Scope.tags
    dash: str
    mark: str                  # used when the marker encodes the trunk state


ARCHS = [
    Arch("SPDNet", "spdnet", "projavg", {"shared": "spdblue", "fedper": "spdgreen"}),
    Arch("EEGNet", "eegnet", "fedavg", {"shared": "eegorange", "fedper": "eegpurple"}),
]

SCOPES = {
    "shared": Scope("shared", "", ("epsinf", "rndtrunk"), "*"),
    "fedper": Scope("fedper", "_localfc",
                    ("epsinf_headtrained", "rndtrunk_headtrained"), "square*"),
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


def line_style(colour: str, dash: str, mark: Optional[str]) -> str:
    """Colour names the architecture and head scope, dash the trunk, mark whatever is
    doubling up as the non-colour cue."""
    style = f"{colour}, thick, {dash}"
    if mark:
        # mark options={solid} keeps the marker from inheriting the dash pattern.
        style += (f", mark={mark}, mark size=1.3, mark repeat={MARK_REPEAT}"
                  ", mark phase=1, mark options={solid}")
    return style


def band_style(colour: str, opacity: float) -> str:
    """Same colour as its curve, no outline, opacity low enough to read through."""
    return f"fill={colour}, fill opacity={opacity:g}, draw=none, forget plot"


def figure(root: str, ds: str, heads: Sequence[str], stride: int, show_band: bool,
           band_heads: Sequence[str], suffix: str, mark_encodes: Optional[str],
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
                mark = {"scope": scope.mark, "trunk": trunk.mark}.get(mark_encodes)
                curves.append(f"    \\addplot[{line_style(colour, trunk.dash, mark)}] "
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
        "% cool = SPDNet, warm = EEGNet; hue+marker within a family = head scope",
        "% dash = trunk state; s.d. bands take their curve's colour",
        "% Okabe-Ito palette: separable in greyscale and under colour blindness",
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
    p.add_argument("--mark-encodes", default="scope",
                   choices=["scope", "trunk", "none"],
                   help="what the circle/square/triangle markers stand for. 'scope' "
                        "(default) gives the head scope a cue that survives colour-blind "
                        "vision and greyscale; 'trunk' doubles up the dash pattern "
                        "instead; 'none' drops the markers")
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
                     a.suffix, a.mark_encodes, a.band_opacity)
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