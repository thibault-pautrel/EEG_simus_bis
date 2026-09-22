#!/usr/bin/env python3
# file: analysis/make_tables_v3.py
"""
All v3 tables: the trunk x head campaign, its baselines, and the BatchNorm control.

WHAT IS REPORTED.
  federated runs, local only included (--report last, the default): the LAST round, i.e.
      the model at the end of training, with no selection step.  The end is set by the
      stopping rule, 150 rounds without a better validation loss, so the test split never
      decides anything.  In local only each client stops on its own validation loss and
      is evaluated with its final model; the run ends when the last client has stopped.
      Reporting the selected round instead put some cells up to ten points below their
      own learning curve: the validation loss can reach its minimum early and then climb
      while the accuracy keeps rising, because the model grows confident faster than it
      grows accurate.
  centralised: always the epoch with the best validation loss, the checkpoint the
      centralised runner evaluated on the test split.

  federated    fl_final_v3/<ds>/<model>/<arm>/<agg>/seed<S>/fl_results.json,
               field `last_round_metrics.global_test_acc` (fallback: the last entry of
               `round_history.global_test_acc`).
  centralised  centralized_v3/<ds>/<model>/seed<S>/centralized_results.json,
               field `test_metrics.accuracy`.

--report selected puts the federated runs at the round selected on validation loss, for
comparison; it does not touch the centralised column.  The grid cells (bs*_lr*)
and the sweep cells (sweep_lr*) sit in the same trees and are never matched.

THE ARMS.  The network is split into a trunk (the representation) and a head (the linear
classifier), and each half is either aggregated or kept on the client.

    shared      trunk and head aggregated.  For EEGNet with BatchNorm, the BN too.
    fedper      trunk aggregated, head personal (FedPer).
    localtrunk  trunk personal, head aggregated.
    local       nothing exchanged.  Baseline, not a federated arm.
    shared_rnd  as shared, with the trunk frozen at its random initialisation.  Control.
    CEN         one model trained on the pooled data, no federation.  Baseline.

The three federated arms are the comparison the paper is about.  CEN and local frame it:
one shared model with no communication cost, and one model per client with no
communication at all.

EEGNET AND ITS BATCHNORM.  The BatchNorm layers belong to the trunk.  They are therefore
aggregated with it in `shared`, `fedper` and `shared_rnd`, and stay on the client in
`localtrunk` and `local`.  The EEGNet row is labelled plainly "EEGNet" for that reason: a
BN qualifier on the row would hold for some of its cells and not for others.  Keep in
mind that for EEGNet, local trunk minus shared changes the BatchNorm scope as well as the
trunk scope.  The FedBN control (eegnet_fedbn), which separates the two, is left out of
every table by default; --bn writes its decomposition table, tab_bn.tex, on request.

PAIRED DIFFERENCES.  Every arm of a (dataset, model) pair is run on the same ten seeds,
and the seed fixes the data split.  Contrasts are therefore computed per seed and the
s.d. is that of the paired difference, which removes the between-split variance the two
arms share.  A contrast falls back to unpaired only when fewer than two seeds match, and
says so.

Standard library only.

    python3 analysis/make_tables_v3.py
    python3 analysis/make_tables_v3.py --check
    python3 analysis/make_tables_v3.py --tex paper_tabs
    python3 analysis/make_tables_v3.py --tex paper_tabs --bn      # adds tab_bn.tex
    python3 analysis/make_tables_v3.py --models eegnet eegnet_nonorm --tex paper_tabs_nonorm
    python3 analysis/make_tables_v3.py --arms CEN shared fedper localtrunk local shared_rnd
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st
from typing import Dict, List, Optional, Sequence, Tuple

ALL_DATASETS = ("BNCI2014_001", "Weibo2014", "Cho2017", "Schirrmeister2017",
                "PhysionetMI")
DEFAULT_DATASETS = ALL_DATASETS
CHANCE = {"BNCI2014_001": 25.0, "Cho2017": 50.0, "Weibo2014": 14.3,
          "Schirrmeister2017": 25.0, "PhysionetMI": 25.0}
DS_NAME = {"BNCI2014_001": "BNCI2014-001", "Cho2017": "Cho2017",
           "Weibo2014": "Weibo2014", "Schirrmeister2017": "Schirrmeister2017",
           "PhysionetMI": "PhysionetMI"}

# (directory, display).  Order is the row order of every table.
# Every model the tables can read.  The paper tables show the first two; EEGNet without
# normalisation is a control, shown only when asked for with --models.  The FedBN
# control (eegnet_fedbn) is read by the --bn decomposition only.
ALL_MODELS: Tuple[Tuple[str, str], ...] = (
    ("spdnet", "SPDNet"),
    ("eegnet", "EEGNet"),
    ("eegnet_nonorm", "EEGNet, no norm."),
)
MODELS: Tuple[Tuple[str, str], ...] = ALL_MODELS[:2]

# Column groups, in the order the tables print them: the federated configurations first,
# then the frozen-trunk control, then the baselines.  --arms selects which columns appear;
# the default is the paper's, centralised, shared and local head.
FEDERATED = ("shared", "fedper", "localtrunk")
CONTROL = ("shared_rnd",)
BASELINES = ("CEN", "local")
ALL_ARMS = FEDERATED + CONTROL + BASELINES
DEFAULT_ARMS = ("shared", "fedper", "CEN")
ARM_NAME = {"CEN": "Central.", "local": "Local only", "shared": "Shared",
            "fedper": "Local head", "localtrunk": "Local trunk",
            "shared_rnd": "Random trunk"}


def chosen(a, group=ALL_ARMS):
    """Arms selected with --arms, in table order, restricted to one group."""
    return [x for x in ALL_ARMS if x in a.arms and x in group]


def fed_pairs(a):
    """(x, y) pairs among the selected federated arms: every later arm minus every
    earlier one, e.g. local head - shared."""
    fed = chosen(a, FEDERATED)
    return [(x, y) for i, y in enumerate(fed) for x in fed[i + 1:]]

# Cells read from another model directory.  Empty now that the FedBN rows are gone; kept
# so the reading code stays unchanged if an aliased row is ever added back.
ALIAS: Dict[Tuple[str, str], str] = {}

SEED = re.compile(r"/seed(\d+)/")

Runs = Dict[int, float]


# --------------------------------------------------------------------------- #
#  Reading
# --------------------------------------------------------------------------- #
def _load(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _seed(path: str) -> Optional[int]:
    m = SEED.search(path)
    return int(m.group(1)) if m else None


def fed_acc(d: dict, report: str) -> Optional[float]:
    """Pooled test accuracy (%) of one federated run, at the reported point."""
    if report == "selected":
        a = (d.get("final_metrics") or {}).get("global_test_acc")
    else:
        a = (d.get("last_round_metrics") or {}).get("global_test_acc")
        if not isinstance(a, (int, float)):
            h = (d.get("round_history") or {}).get("global_test_acc")
            a = h[-1] if isinstance(h, list) and h else None
    return 100.0 * float(a) if isinstance(a, (int, float)) else None


def fed_runs(root: str, ds: str, model: str, arm: str, report: str = "last") -> Runs:
    out: Runs = {}
    for p in glob.glob(f"{root}/{ds}/{model}/{arm}/*/seed*/fl_results.json"):
        d, s = _load(p), _seed(p)
        if d is None or s is None:
            continue
        a = fed_acc(d, report)
        if a is not None:
            out[s] = a
    return out


def cen_runs(root: str, ds: str, model: str, report: str = "last") -> Runs:
    out: Runs = {}
    if report == "selected":
        for p in glob.glob(f"{root}/{ds}/{model}/seed*/centralized_results.json"):
            d, s = _load(p), _seed(p)
            if d is None or s is None:
                continue
            a = (d.get("test_metrics") or {}).get("accuracy")
            if isinstance(a, (int, float)):
                out[s] = 100.0 * float(a) if a <= 1.0 else float(a)
        return out
    for p in glob.glob(f"{root}/{ds}/{model}/seed*/last_epoch_test.json"):
        d, s = _load(p), _seed(p)
        if d is None or s is None:
            continue
        a = d.get("test_acc")
        if isinstance(a, (int, float)):
            out[s] = 100.0 * float(a) if a <= 1.0 else float(a)
    return out


def runs(a, ds: str, model: str, arm: str) -> Tuple[Runs, bool]:
    """(accuracy per seed, True when read from an aliased model)."""
    src = ALIAS.get((model, arm), model)
    # The centralised baseline keeps its selected epoch; every federated run, local only
    # included, follows --report.
    rep = "selected" if arm == "CEN" else a.report
    r = (cen_runs(a.central_root, ds, src, rep) if arm == "CEN"
         else fed_runs(a.root, ds, src, arm, rep))
    return r, src != model


def summary(r: Runs) -> Tuple[float, float, int]:
    v = list(r.values())
    if not v:
        return float("nan"), 0.0, 0
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)


def paired(x: Runs, y: Runs) -> Tuple[float, float, int, bool]:
    """x - y.  (mean, s.d., n, paired?)."""
    common = sorted(set(x) & set(y))
    if len(common) >= 2:
        d = [x[s] - y[s] for s in common]
        return st.mean(d), st.stdev(d), len(d), True
    if x and y:
        return st.mean(x.values()) - st.mean(y.values()), float("nan"), \
            min(len(x), len(y)), False
    return float("nan"), float("nan"), 0, False


# --------------------------------------------------------------------------- #
#  Formatting
# --------------------------------------------------------------------------- #
def tex_cell(mu: float, sd: float, n: int, style: str, bold: bool = False,
             dagger: bool = False, full: int = 10) -> str:
    if not n or mu != mu:
        return "--"
    if style == "pm":
        body = f"{mu:.1f} \\pm {sd:.1f}"
    else:
        body = f"{mu:.1f}_{{\\pm {sd:.1f}}}"
    if bold:
        body = f"\\mathbf{{{body}}}"
    mark = ""
    if dagger:
        mark += "^\\dagger"
    if n < full:
        mark += "^{*}"
    return f"${body}{mark}$"


def tex_diff(mu: float, sd: float, n: int, is_paired: bool) -> str:
    if not n or mu != mu:
        return "--"
    if sd == sd:
        return f"${mu:+.1f}_{{\\pm {sd:.1f}}}$" + ("" if is_paired else "$^{u}$")
    return f"${mu:+.1f}$" + ("" if is_paired else "$^{u}$")


def txt_cell(mu: float, sd: float, n: int, dagger: bool = False,
             full: int = 10) -> str:
    if not n or mu != mu:
        return f"{'--':>11}"
    mark = ("+" if dagger else " ") if n >= full else "*"
    return f"{mu:5.1f}±{sd:4.1f}{mark}"


# --------------------------------------------------------------------------- #
#  Console views
# --------------------------------------------------------------------------- #
def print_main(a) -> None:
    arms = chosen(a)
    print("Test accuracy, mean ± sd over seeds.  Federated runs, local only included: "
          + ("last round" if a.report == "last" else "round selected on validation loss")
          + ".  Centralised: epoch selected on validation loss.")
    print("* incomplete cell\n")
    head = f"{'':30s}" + "".join(f"{ARM_NAME[x]:>13}" for x in arms)
    print(head)
    print("-" * len(head))
    for ds in a.datasets:
        print(f"{DS_NAME[ds]}   (chance {CHANCE[ds]:.1f})")
        for m, disp in MODELS:
            cells = {x: runs(a, ds, m, x) for x in arms}
            if not any(r for r, aliased in cells.values() if not aliased):
                continue
            fed = {x: summary(cells[x][0])[0] for x in chosen(a, FEDERATED)}
            fed = {k: v for k, v in fed.items() if v == v}
            best = max(fed, key=fed.get) if len(fed) > 1 else None
            line = f"  {disp:28s}"
            for x in arms:
                mu, sd, n = summary(cells[x][0])
                c = txt_cell(mu, sd, n, cells[x][1])
                line += f"{c:>13}"
            print(line + (f"   best federated: {ARM_NAME[best]}" if best else ""))
        print()


def contrasts(a, ds: str, m: str):
    r = {x: runs(a, ds, m, x)[0] for x in chosen(a, FEDERATED)}
    return [paired(r[x], r[y]) for x, y in fed_pairs(a)]


def print_contrasts(a) -> None:
    pairs = fed_pairs(a)
    if not pairs:
        return
    print("Paired differences between the federated arms, mean ± sd over matched "
          "seeds.")
    print("(u) = fewer than two matching seeds, unpaired difference of means.\n")
    print(f"{'':30s}" + "".join(f"{ARM_NAME[x] + ' - ' + ARM_NAME[y]:>26}"
                                for x, y in pairs))
    for ds in a.datasets:
        print(f"{DS_NAME[ds]}")
        for m, disp in MODELS:
            c = contrasts(a, ds, m)
            if not any(x[2] for x in c):
                continue
            line = f"  {disp:28s}"
            for mu, sd, n, p in c:
                if not n:
                    line += f"{'--':>26}"
                else:
                    s = f"{mu:+5.1f}" + (f"±{sd:4.1f}" if sd == sd else "     ")
                    line += f"{s + ('' if p else '(u)'):>26}"
            print(line)
        print()


def bn_parts(a, ds: str):
    """(total, normalisation, trunk), each a paired difference.

    total          localtrunk          - shared, BN shared
    normalisation  shared with BN local - shared with BN shared   (only the BN scope moves)
    trunk          localtrunk          - shared with BN local    (only the trunk scope
                                                                   moves; BN local in both)
    """
    sh = runs(a, ds, "eegnet", "shared")[0]
    bn = runs(a, ds, "eegnet_fedbn", "shared")[0]
    lt = runs(a, ds, "eegnet", "localtrunk")[0]
    return paired(lt, sh), paired(bn, sh), paired(lt, bn)


def print_bn(a) -> None:
    print("EEGNet: how much of the local-trunk advantage is the BatchNorm scope.")
    print("total = normalisation + trunk, each a paired difference.\n")
    print(f"{'':20s}{'total':>14}{'normalisation':>16}{'trunk':>14}")
    for ds in a.datasets:
        parts = bn_parts(a, ds)
        if not all(p[2] for p in parts):
            continue
        line = f"{DS_NAME[ds]:20s}"
        for mu, sd, n, p in parts:
            line += f"{f'{mu:+5.1f}±{sd:4.1f}':>15}" if sd == sd else f"{mu:+15.1f}"
        print(line)
    print()


def check(a) -> int:
    arms = chosen(a)
    print("seeds found per cell (aliased cells read from eegnet)\n")
    print(f"{'':32s}" + "".join(f"{x[:10]:>11}" for x in arms))
    for ds in a.datasets:
        for m, _ in MODELS:
            line = f"{ds + '/' + m:32s}"
            for x in arms:
                r, al = runs(a, ds, m, x)
                line += f"{str(len(r)) + ('+' if al else ''):>11}"
            print(line)
    return 0


# --------------------------------------------------------------------------- #
#  LaTeX fragments
# --------------------------------------------------------------------------- #
def tex_main(a) -> str:
    arms = chosen(a)
    ncol = 1 + len(arms)
    groups = [(lbl, chosen(a, g)) for lbl, g in
              (("federated", FEDERATED), ("control", CONTROL), ("baselines", BASELINES))]
    groups = [(lbl, g) for lbl, g in groups if g]
    head, rules, col = [], [], 2
    for i, (lbl, g) in enumerate(groups):
        head.append(f"\\multicolumn{{{len(g)}}}{{c}}{{{lbl}}}")
        trim = "lr" if 0 < i < len(groups) - 1 else ("r" if i == 0 else "l")
        if len(groups) == 1:
            trim = "lr"
        rules.append(f"\\cmidrule({trim}){{{col}-{col + len(g) - 1}}}")
        col += len(g)
    L = ["% generated by analysis/make_tables_v3.py -- do not edit by hand",
         "% needs booktabs.  bold = best of the federated configurations in the row;",
         "% * = fewer than ten seeds.",
         "\\begin{tabular}{@{}l" + "c" * len(arms) + "@{}}",
         "\\toprule",
         " & " + " & ".join(head) + " \\\\",
         "".join(rules),
         " & " + " & ".join(ARM_NAME[x] for x in arms) + " \\\\"]
    for ds in a.datasets:
        rows = []
        for m, disp in MODELS:
            cells = {x: runs(a, ds, m, x) for x in arms}
            if not any(r for r, aliased in cells.values() if not aliased):
                continue
            fed = {x: summary(cells[x][0])[0] for x in chosen(a, FEDERATED)}
            fed = {k: v for k, v in fed.items() if v == v}
            best = max(fed, key=fed.get) if len(fed) > 1 else None
            row = disp
            for x in arms:
                mu, sd, n = summary(cells[x][0])
                row += " & " + tex_cell(mu, sd, n, a.style, bold=(x == best),
                                        dagger=cells[x][1])
            rows.append(row + " \\\\")
        if rows:
            L.append("\\midrule")
            L.append(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\emph{{{DS_NAME[ds]}}}, "
                     f"chance {CHANCE[ds]:.1f}}} \\\\")
            L += rows
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L) + "\n"


def tex_contrasts(a) -> str:
    pairs = fed_pairs(a)
    L = ["% generated by analysis/make_tables_v3.py -- do not edit by hand",
         "% paired differences over matched seeds, mean with s.d. as subscript;",
         "% u = unpaired (fewer than two matching seeds).",
         "\\begin{tabular}{@{}l" + "c" * len(pairs) + "@{}}",
         "\\toprule",
         " & " + " & ".join(f"{ARM_NAME[x]} $-$ {ARM_NAME[y]}" for x, y in pairs)
         + " \\\\"]
    for ds in a.datasets:
        rows = []
        for m, disp in MODELS:
            c = contrasts(a, ds, m)
            if not any(x[2] for x in c):
                continue
            rows.append(disp + " & " + " & ".join(tex_diff(*x) for x in c) + " \\\\")
        if rows:
            L.append("\\midrule")
            L.append(f"\\multicolumn{{{1 + len(pairs)}}}{{@{{}}l}}"
                     f"{{\\emph{{{DS_NAME[ds]}}}}} \\\\")
            L += rows
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L) + "\n"


def tex_bn(a) -> str:
    L = ["% generated by analysis/make_tables_v3.py -- do not edit by hand",
         "% EEGNet only.  total = local trunk - shared (BN shared);",
         "% normalisation = shared with BN local - shared with BN shared;",
         "% trunk = local trunk - shared with BN local.  Paired over seeds.",
         "\\begin{tabular}{@{}lcccc@{}}",
         "\\toprule",
         " & shared, BN local & total & normalisation & trunk \\\\",
         "\\midrule"]
    for ds in a.datasets:
        parts = bn_parts(a, ds)
        if not all(p[2] for p in parts):
            continue
        mu, sd, n = summary(runs(a, ds, "eegnet_fedbn", "shared")[0])
        L.append(DS_NAME[ds] + " & " + tex_cell(mu, sd, n, a.style) + " & "
                 + " & ".join(tex_diff(*p) for p in parts) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L) + "\n"


def emit_tex(a) -> int:
    os.makedirs(a.tex, exist_ok=True)
    frags = {"tab_main.tex": tex_main(a)}
    if fed_pairs(a):
        frags["tab_contrasts.tex"] = tex_contrasts(a)
    if a.bn:
        frags["tab_bn.tex"] = tex_bn(a)
    else:
        # A tab_bn.tex left over from an earlier run would still be \\input by the
        # results document and show numbers this run did not produce.
        stale = os.path.join(a.tex, "tab_bn.tex")
        if os.path.exists(stale):
            os.remove(stale)
            print(f"removed stale {stale}")
    for name, body in frags.items():
        with open(os.path.join(a.tex, name), "w") as f:
            f.write(body)
    preview = "\n".join([
        r"\documentclass{article}",
        r"\usepackage[margin=1.5cm,landscape]{geometry}\usepackage{booktabs}",
        r"\begin{document}",
        *[f"\\section*{{{n.replace('_', chr(92) + '_')}}}\n{{\\small\\input{{{n}}}}}"
          f"\\clearpage" for n in frags],
        r"\end{document}",
    ])
    with open(os.path.join(a.tex, "preview_tables.tex"), "w") as f:
        f.write(preview + "\n")
    print(f"wrote {len(frags)} fragment(s) to {a.tex}/")
    for n in frags:
        print("   " + n)
    print(f"\ncompile-check:  cd {a.tex} && pdflatex preview_tables.tex")
    print("each fragment is a bare tabular, safe to \\input inside a table; "
          "tab_main is wide, use table* in a two-column layout")
    return 0


# --------------------------------------------------------------------------- #
def main() -> int:
    global MODELS
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final_v3")
    p.add_argument("--central-root", default="centralized_v3")
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS),
                   choices=list(ALL_ARMS),
                   help="columns to show; the default is the paper's, shared, local "
                        "head and centralised")
    p.add_argument("--models", nargs="+", default=[m for m, _ in MODELS],
                   choices=[m for m, _ in ALL_MODELS],
                   help="rows to read; the default is the paper's, SPDNet and EEGNet")
    p.add_argument("--report", default="last", choices=["last", "selected"],
                   help="federated runs, local only included: 'last' round (default) or "
                        "round 'selected' on validation loss.  The centralised column "
                        "always keeps its selected epoch.")
    p.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS),
                   choices=list(ALL_DATASETS))
    p.add_argument("--style", default="sub", choices=["sub", "pm"],
                   help="'sub' writes 56.4 with the s.d. as a subscript, narrower "
                        "for a two-column paper; 'pm' writes 56.4 \\pm 1.9.")
    p.add_argument("--tex", default=None,
                   help="write booktabs fragments to this directory")
    p.add_argument("--bn", action="store_true",
                   help="also produce the FedBN decomposition (tab_bn.tex, and the "
                        "console view); off by default, the FedBN rows are out of the "
                        "tables")
    p.add_argument("--check", action="store_true",
                   help="count the seeds found per cell instead of printing numbers")
    a = p.parse_args()
    MODELS = tuple(md for md in ALL_MODELS if md[0] in a.models)

    if a.check:
        return check(a)
    if a.tex:
        return emit_tex(a)
    print_main(a)
    print_contrasts(a)
    if a.bn:
        print_bn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())