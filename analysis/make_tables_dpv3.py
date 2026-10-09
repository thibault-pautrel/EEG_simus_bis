#!/usr/bin/env python3
# file: analysis/make_tables_dpv3.py
"""
LaTeX tables of the DP-v3 campaign, from the final stages.

    python analysis/make_tables_dpv3.py --out paper_tables
    python analysis/make_tables_dpv3.py --out paper_tables --metric f1

Writes three table fragments and a preview document:

  table_central.tex   centralised test accuracy, one column per model
  table_fed.tex       federated test accuracy: non-private and eps in {20, 10, 5},
                      one row per arm (SPDNet ProjAvg / RLAvg / RetAvg, EEGNet no BN)
  table_prirfed.tex   RetAvg under PriRFed's accounting against our arms at eps = 20,
                      with the noise ratio sigma_PriRFed / sigma_ours
  preview_tables.tex  compile-check:  cd paper_tables && pdflatex preview_tables.tex

Cells are mean +/- standard deviation over the final seeds, of the LAST iterate.
Within a dataset, the best value of a column is bold and the second best underlined
(ties on the displayed decimal share the mark).  A cell with fewer than all the seeds
carries a dagger, and the caption says so, so a partial table is never mistaken for a
final one.  Standard library only.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Sequence, Tuple

from dpv3_results import (
    CHANCE, DATASETS, DS_LABEL, EPS_FINAL, EPS_PRIRFED, N_SEEDS, collect, collect_by_T,
    mean_sd,
)
from experiments.sweeps.protocol import HALF_ARMS  # noqa: E402  (path set by dpv3_results)

CENTRAL_MODELS = (("spdnet", "SPDNet"), ("eegnet_bn", "EEGNet (BN)"),
                  ("eegnet_nobn", "EEGNet (no BN)"))
FED_ARMS = (("spdnet_projavg", "SPDNet \\textsc{ProjAvg}"),
            ("spdnet_rlavg", "SPDNet \\textsc{RLAvg}"),
            ("spdnet_retavg", "SPDNet \\textsc{RetAvg}"),
            ("eegnet_nobn_fedavg", "EEGNet (no BN)"))
DAGGER_NOTE = (f"$^\\dagger$ fewer than {N_SEEDS} seeds finished; "
               "the cell is provisional.")

Cell = Optional[Tuple[float, float, int]]          # mean, sd, n


def cell_of(runs: List[dict], metric: str) -> Cell:
    vals = [r[metric] for r in runs if r.get(metric) is not None]
    if not vals:
        return None
    m, s = mean_sd(vals)
    return m, s, len(vals)


MARK_MODE = "best"        # set from --marks in main()
PART = "full"             # set from --part in main()
PART_LABEL = {"full": "full", "half": "half"}


def marks(cells: Sequence[Cell]) -> List[str]:
    """'best' / 'second' / '' per cell, compared on the displayed decimal.

    --marks best (default) keeps only the bold best: the aggregation rules sit within a
    standard deviation of each other, and an underline would suggest a ranking the
    seeds do not support.  --marks both restores the underline, --marks none drops both.
    """
    if MARK_MODE == "none":
        return [""] * len(cells)
    shown = [round(c[0], 1) if c else None for c in cells]
    distinct = sorted({v for v in shown if v is not None}, reverse=True)
    best = distinct[0] if distinct else None
    second = distinct[1] if len(distinct) > 1 else None
    if MARK_MODE == "best":
        second = None
    return ["best" if v is not None and v == best else
            "second" if v is not None and v == second else "" for v in shown]


def fmt(c: Cell, mark: str = "") -> Tuple[str, bool]:
    """LaTeX of one cell, and whether it is provisional."""
    if c is None:
        return "---", False
    m, s, n = c
    body = f"{m:.1f} \\pm {s:.1f}"
    if mark == "best":
        body = f"\\mathbf{{{body}}}"
    elif mark == "second":
        body = f"\\underline{{{body}}}"
    partial = n < N_SEEDS
    dagger = "^{\\dagger}" if partial else ""
    return f"${body}{dagger}$", partial


def chance_label(ds: str) -> str:
    label = DS_LABEL.get(ds, ds.replace("_", "\\_"))
    chance = CHANCE.get(ds, float("nan"))
    return f"\\shortstack[l]{{{label}\\\\\\footnotesize chance ${chance:.1f}$}}"


def mark_note(scope: str) -> str:
    if MARK_MODE == "none":
        return ""
    note = f"Best per {scope} in bold"
    return note + (", second best underlined." if MARK_MODE == "both" else ".")


def caption(text: str, partial: bool) -> str:
    return text + (" " + DAGGER_NOTE if partial else "")


def metric_name(metric: str) -> str:
    return "test accuracy" if metric == "acc" else "macro F1 on the test set"


def table_central(metric: str) -> str:
    data = collect("final_central")
    rows, partial = [], False
    for ds in DATASETS:
        cells = [cell_of(data.get((ds, m, None, "ours"), []), metric)
                 for m, _ in CENTRAL_MODELS]
        texts = []
        for c, mk in zip(cells, marks(cells)):
            t, p = fmt(c, mk)
            texts.append(t)
            partial |= p
        rows.append(f"{chance_label(ds)} & " + " & ".join(texts) + " \\\\[2pt]")
    cap = caption(f"Centralized {metric_name(metric)} (\\%), mean $\\pm$ standard "
                  f"deviation over {N_SEEDS} seeds, last epoch. {mark_note('dataset')}",
                  partial)
    head = " & ".join(["Dataset"] + [lab for _, lab in CENTRAL_MODELS])
    return "\n".join([
        "\\begin{table}[h]", "\\centering", f"\\caption{{{cap}}}",
        "\\label{tab:centralized-results}", "\\small",
        "\\begin{tabular}{l" + "r" * len(CENTRAL_MODELS) + "}", "\\toprule",
        head + " \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
        "\\end{table}"])


def table_fed(metric: str) -> str:
    nonpriv = collect("final_fed", PART)
    priv = collect("final_priv", PART)
    # At half participation only the arms of HALF_ARMS are run: no empty rows.
    arms = FED_ARMS if PART == "full" else tuple(a for a in FED_ARMS if a[0] in HALF_ARMS)
    tuning = ("Learning rate and batch size are tuned separately for every privacy level, "
              "on validation accuracy." if PART == "full" else
              "Learning rate, batch size and $T$ are those of full participation.")
    columns = [None] + list(EPS_FINAL)                 # None = non-private
    lines, partial = [], False
    for i, ds in enumerate(DATASETS):
        grid = []
        for arm, _ in arms:
            row = []
            for eps in columns:
                src = nonpriv if eps is None else priv
                row.append(cell_of(src.get((ds, arm, eps, "ours"), []), metric))
            grid.append(row)
        col_marks = [marks([grid[r][c] for r in range(len(arms))])
                     for c in range(len(columns))]
        for r, (arm, label) in enumerate(arms):
            texts = []
            for c in range(len(columns)):
                t, p = fmt(grid[r][c], col_marks[c][r])
                texts.append(t)
                partial |= p
            first = (f"\\multirow{{{len(arms)}}}{{*}}{{{chance_label(ds)}}}"
                     if r == 0 else "")
            lead = first + "\n" if first else ""
            lines.append(f"{lead}  & {label} & " + " & ".join(texts) + " \\\\")
        if i < len(DATASETS) - 1:
            lines.append("\\midrule")
    eps_head = " & ".join(f"$\\varepsilon = {e:g}$" for e in EPS_FINAL)
    cap = caption(f"Federated {metric_name(metric)} (\\%) at {PART_LABEL[PART]} client "
                  "participation, "
                  f"mean $\\pm$ standard deviation over {N_SEEDS} seeds, last round, "
                  "$\\delta = 10^{-5}$. " + tuning + " "
                  f"{mark_note('column within a dataset')}", partial)
    return "\n".join([
        "\\begin{table}[h]", "\\centering", f"\\caption{{{cap}}}", "\\label{tab:final" + ("" if PART == "full" else "-half") + "}",
        "\\small", "\\begin{tabular}{ll" + "r" * len(columns) + "}", "\\toprule",
        f"& & & \\multicolumn{{{len(EPS_FINAL)}}}{{c}}{{Private}} \\\\",
        f"\\cmidrule(lr){{4-{3 + len(EPS_FINAL)}}}",
        f"Dataset & Arm & Non-private & {eps_head} \\\\", "\\midrule", *lines,
        "\\bottomrule", "\\end{tabular}", "\\end{table}"])


def table_prirfed(metric: str) -> str:
    if PART != "full" and "spdnet_retavg" not in HALF_ARMS:
        raise FileNotFoundError("PriRFed is not run at half participation")
    priv = collect("final_priv", PART)
    prir = collect("final_prirfed", PART)
    eps = EPS_PRIRFED[0]
    rows, partial = [], False
    for ds in DATASETS:
        ours_proj = priv.get((ds, "spdnet_projavg", eps, "ours"), [])
        ours_ret = priv.get((ds, "spdnet_retavg", eps, "ours"), [])
        theirs = prir.get((ds, "spdnet_retavg", eps, "prirfed"), [])
        cells = [cell_of(ours_proj, metric), cell_of(ours_ret, metric),
                 cell_of(theirs, metric)]
        texts = []
        for c, mk in zip(cells, marks(cells)):
            t, p = fmt(c, mk)
            texts.append(t)
            partial |= p
        s_ours = [r["sigma"] for r in ours_ret if r.get("sigma")]
        s_theirs = [r["sigma"] for r in theirs if r.get("sigma")]
        ratio = (f"${mean_sd(s_theirs)[0] / mean_sd(s_ours)[0]:.1f}$"
                 if s_ours and s_theirs else "---")
        rows.append(f"{chance_label(ds)} & " + " & ".join(texts) + f" & {ratio} \\\\[2pt]")
    cap = caption(f"Comparison with PriRFed on SPDNet at $\\varepsilon = {eps:g}$, "
                  f"$\\delta = 10^{{-5}}$, {metric_name(metric)} (\\%) over {N_SEEDS} "
                  "seeds. PriRFed is \\textsc{RetAvg} run at the noise its own "
                  "accounting requires (with the most favourable per-round bound), "
                  "with the learning rate and batch size tuned for our \\textsc{RetAvg} "
                  "at the same budget. "
                  "The last column is the ratio of the noise levels, "
                  "$\\sigma_{\\mathrm{PriRFed}} / \\sigma_{\\mathrm{ours}}$, "
                  "at the same $(C, B, q, \\tau, T)$.", partial)
    return "\n".join([
        "\\begin{table}[h]", "\\centering", f"\\caption{{{cap}}}",
        "\\label{tab:prirfed" + ("" if PART == "full" else "-half") + "}", "\\small", "\\begin{tabular}{lrrrr}", "\\toprule",
        "& \\multicolumn{2}{c}{Ours} & PriRFed & \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-4}",
        "Dataset & \\textsc{ProjAvg} & \\textsc{RetAvg} & \\textsc{RetAvg} & "
        "$\\sigma$ ratio \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}",
        "\\end{table}"])


ABLATION_LABEL = {"spdnet_projavg": "SPDNet", "eegnet_nobn_fedavg": "EEGNet (no BN)"}


def table_ablation(metric: str) -> str:
    """Private runs at T_fed/2, T_fed and 2 T_fed: one row per dataset, model and budget."""
    if PART != "full":
        raise FileNotFoundError("the horizon ablation is a full-participation table")
    data = collect_by_T("priv_T_ablation")
    if not data:
        raise FileNotFoundError("priv_T_ablation has no finished run yet")
    rows, partial = [], False
    datasets = [ds for ds in DATASETS if any(k[0] == ds for k in data)]
    for i, ds in enumerate(datasets):
        groups = [(arm, eps) for arm in ABLATION_LABEL
                  for eps in sorted({k[2] for k in data if k[0] == ds and k[1] == arm},
                                    reverse=True)]
        for j, (arm, eps) in enumerate(groups):
            keys = sorted((k for k in data if k[0] == ds and k[1] == arm and k[2] == eps),
                          key=lambda k: k[3])
            cells = [cell_of(data[k], metric) for k in keys]
            texts = []
            for k, c, mk in zip(keys, cells, marks(cells)):
                t, p = fmt(c, mk)
                sig = [r["sigma"] for r in data[k] if r.get("sigma")]
                sig_txt = (f" \\scriptsize($\\sigma={mean_sd(sig)[0]:.3f}$)" if sig
                           else "")
                texts.append(f"{t}{sig_txt}")
                partial |= p
            first = (f"\\multirow{{{len(groups)}}}{{*}}{{{chance_label(ds)}}}"
                     if j == 0 else "")
            model = ABLATION_LABEL[arm] if (j == 0 or groups[j - 1][0] != arm) else ""
            horizons = "/".join(str(k[3]) for k in keys)
            rows.append(f"{first} & {model} & ${eps:g}$ & {horizons} & "
                        + " & ".join(texts) + " \\\\")
            if j < len(groups) - 1 and groups[j + 1][0] != arm:
                rows.append("\\cmidrule(lr){2-7}")
        if i < len(datasets) - 1:
            rows.append("\\midrule")
    cap = caption(f"Horizon under privacy, $\\delta = 10^{{-5}}$, {metric_name(metric)} (\\%) "
                  f"over {N_SEEDS} seeds. SPDNet uses \\textsc{{ProjAvg}}. The middle column "
                  "is the horizon $T_{\\mathrm{fed}}$ calibrated without noise and used in "
                  "every private run. The other two halve and double it at the learning rate "
                  "and batch size tuned for that budget, with the noise $\\sigma$ "
                  "recalibrated. $\\sigma$ is the noise on the averaged minibatch gradient, "
                  "so it also depends on the batch size, which differs across budgets.",
                  partial)
    return "\n".join([
        "\\begin{table}[h]", "\\centering", f"\\caption{{{cap}}}",
        "\\label{tab:T-ablation}", "\\small",
        "\\begin{adjustbox}{max width=\\linewidth}",
        "\\begin{tabular}{lllllll}", "\\toprule",
        "Dataset & Model & $\\varepsilon$ & $T$ & $T_{\\mathrm{fed}}/2$ & "
        "$T_{\\mathrm{fed}}$ & $2\\,T_{\\mathrm{fed}}$ \\\\", "\\midrule", *rows,
        "\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}"])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="paper_tables")
    p.add_argument("--metric", default="acc", choices=["acc", "f1"])
    p.add_argument("--part", default="full", choices=["full", "half"],
                   help="participation level of the federated tables")
    p.add_argument("--marks", default="best", choices=["best", "both", "none"],
                   help="bold best only (default), bold and underline, or no marks")
    a = p.parse_args()
    global MARK_MODE, PART
    MARK_MODE = a.marks
    PART = a.part
    os.makedirs(a.out, exist_ok=True)

    written = []
    for name, build in (("table_central.tex", table_central),
                        ("table_fed.tex", table_fed),
                        ("table_prirfed.tex", table_prirfed),
                        ("table_T_ablation.tex", table_ablation)):
        try:
            tex = build(a.metric)
        except FileNotFoundError as e:           # a selection file is still missing
            print(f"   (skipped {name}: {e})")
            continue
        with open(os.path.join(a.out, name), "w") as f:
            f.write("% generated by analysis/make_tables_dpv3.py\n" + tex + "\n")
        written.append(name)

    preview = "\n".join([
        "\\documentclass{article}",
        "\\usepackage[margin=2cm]{geometry}",
        "\\usepackage{amsmath,booktabs,multirow,adjustbox}",
        "\\begin{document}",
        *[f"\\input{{{n}}}" for n in written],
        "\\end{document}"])
    with open(os.path.join(a.out, "preview_tables.tex"), "w") as f:
        f.write(preview + "\n")
    print(f"wrote {len(written)} table(s) to {a.out}/: " + ", ".join(written))
    print(f"compile-check:  cd {a.out} && pdflatex preview_tables.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())