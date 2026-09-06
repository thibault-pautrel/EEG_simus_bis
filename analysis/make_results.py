#!/usr/bin/env python3
# file: analysis/make_results.py
"""
Results tables and pgfplots figures for the DP federated campaign.

DEPENDENCIES: the Python standard library ONLY -- json, glob, statistics, argparse.
No torch, no numpy, no scipy, no matplotlib.  Everything it needs is already in the
fl_results.json files, so it runs on a submit node, a laptop, or inside a condor job
without the training environment.  That is deliberate: figure regeneration should never
depend on the venv that produced the runs.

WHAT IT EMITS (into --out, default paper_figs/)

    table_final.tex        final test accuracy, arms x privacy level, mean +/- sd over
                           seeds, with chance level and the seed count per cell
    table_decomp.tex       cost of admission / cost of noise / total, per arm
    table_aggtime.tex      per-round aggregation time: median, IQR, ratio to projavg
    table_mechanism.tex    the privacy mechanism per arm: B, m_star, m_max, q, tau, the
                           composition count, C, sigma, mu0 and the realised eps. Needed
                           because the two architectures were granted different round
                           budgets and therefore train at different sigma at the same
                           nominal eps.
    table_prirfed.tex      PriRFed comparison, at eps = 20 ONLY. sigma_B is the noise
                           our accountant calibrates to reach that budget; sigma_A is the
                           noise PriRFed's analysis requires to claim the same budget.
                           Three accuracy columns (ours @ sigma_B / their rule @ sigma_B /
                           their rule @ sigma_A) separate the aggregation gap from the
                           accounting gap, and eps' is what our accountant certifies for
                           the run at sigma_A. Omitted when the sigma_A runs are absent.
    curve_<ds>_<tag>.tex   test accuracy vs communication round: the three Riemannian
                           rules against the published EEGNet (BatchNorm), plus PriRFed
                           at eps=20. Mean over seeds, optional +/-1 sd band.
    ablation_<ds>_<tag>.tex the same axes for EEGNet's normalisation variants only
                           (BatchNorm, BN+affine, BN-init, GroupNorm), with BatchNorm
                           carried over as the shared reference line
    aggtime_<ds>.tex       aggregation seconds vs communication round, one line per rule
    preview.tex            a standalone document that \\input's everything, so the
                           figures can be compiled and eyeballed before being pasted in

Every figure fragment is a bare `tikzpicture` and is safe to \\input inside a `figure`
environment.  Coordinates are inlined rather than written to .dat sidecars, so a single
file is self-contained.

REPORTED METRIC.  Accuracy is `final_metrics.global_test_acc` -- the LAST round, not a
validation-selected one.  Under DP the BatchNorm statistics are calibrated on the
validation split, so validation accuracy is optimistically biased in the private arms and
selecting on it would favour them.  The curves show every round, so the reader can see the
whole trajectory rather than trusting a single endpoint.

USAGE
    python3 analysis/make_results.py --inspect          # what keys exist; run this first
    python3 analysis/make_results.py                    # tables + eps20 curves
    python3 analysis/make_results.py --tags epsinf eps20.0 eps5.0 --stride 4
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
#  What to plot.  (label, arm directory, aggregation dir, sigma=0 anchor tag)
# --------------------------------------------------------------------------- #
ARMS: List[Tuple[str, str, str, str]] = [
    ("SPDNet projavg",    "spdnet",          "projavg", "epsinf_dp0"),
    ("SPDNet rlavg",      "spdnet",          "rlavg",   "epsinf_dp0"),
    ("SPDNet retavg",     "spdnet",          "retavg",  "epsinf_dp0"),
    ("EEGNet BatchNorm",  "eegnet",          "fedavg",  "epsinf_frozenbn"),
    ("EEGNet BN+affine",  "eegnet_bnaffine", "fedavg",  "epsinf_dp0"),
    ("EEGNet BN-init",    "eegnet_bninit",   "fedavg",  "epsinf_dp0"),
    ("EEGNet GroupNorm",  "eegnet_gn_local", "fedavg",  "epsinf_dp0"),
    # ---- ICASSP local-FC campaign -----------------------------------------
    # Head client-local and OUT of the DP scope: pinned at its data-independent
    # initialisation during the rounds, re-fitted on each client's own records after the
    # last release.  final_acc() reads personalized_metrics for these.
    ("SPDNet local-FC",   "spdnet_localfc",           "projavg", "epsinf_dp0"),
    ("EEGNet local-FC",   "eegnet_localfc",           "fedavg",  "epsinf_dp0"),
    ("EEGNet BN+aff local-FC", "eegnet_bnaffine_localfc", "fedavg", "epsinf_dp0"),
    # Head client-local but INSIDE the DP scope: trained during the rounds from the
    # clipped and noised gradient (FedPer under DP).  Reported from final_metrics.
    ("SPDNet local-FC (DP-trained)", "spdnet_localfcdpt",  "projavg", "epsinf_dp0"),
    ("EEGNet local-FC (DP-trained)", "eegnet_localfcdpt",  "fedavg",  "epsinf_dp0"),
]
# Arms whose non-private ceiling lives under a DIFFERENT directory: the BatchNorm
# variants share eegnet/epsinf (they differ only once DP is enabled), while GroupNorm is a
# different architecture and has its own.
CEILING_OF = {"eegnet_bnaffine": "eegnet", "eegnet_bninit": "eegnet",
              # The BN+affine local-FC arm has no epsinf of its own: without DP the two
              # BatchNorm treatments are the same run.
              "eegnet_bnaffine_localfc": "eegnet_localfc",
              # The DP-trained-head arms exist only under DP, so their non-private
              # ceiling is the pinned-head arm's epsinf -- the same trunk algorithm.
              "spdnet_localfcdpt": "spdnet_localfc",
              "eegnet_localfcdpt": "eegnet_localfc"}

# PriRFed run end-to-end: their aggregation (retavg) AT THEIR OWN NOISE sigma_A, the
# level their Theorem-7 analysis requires to claim the stated epsilon. It lives at its
# own TAG rather than its own arm directory, so it cannot be expressed in ARMS above --
# hence the separate constant and the separate table. Drawn on the eps=20 figure only,
# since that is the only budget it was run at (the sigma_A/sigma_B ratio is flat in
# epsilon, so the curve adds nothing).
PRIRFED = ("PriRFed (retavg @ $\\sigma_A$)", "spdnet", "retavg", "eps20.0_prirfed")

# Which arms appear on which FIGURE. The tables still cover every arm in ARMS; this only
# splits the convergence plots, because seven curves on one axis is unreadable and mixes
# two different questions -- how the two architectures compare, and how EEGNet's
# normalisation variants compare among themselves.
#
#   MAIN      the three Riemannian rules against the PUBLISHED EEGNet (BatchNorm). The
#             architecture comparison, and the only one the headline claim rests on.
#   ABLATION  the EEGNet normalisation variants, with BatchNorm carried over as the
#             reference line so the two figures share a common curve.
MAIN_FIG_ARMS = [a for a in ARMS
                 if a[1] == "spdnet" or (a[1] == "eegnet" and a[2] == "fedavg")]
ABLATION_FIG_ARMS = [a for a in ARMS
                     if a[1].startswith("eegnet") and not a[1].endswith(
                         ("_localfc", "_localfcdpt"))]

# The local-FC campaign's own figure: the head-scope comparison, one architecture pair
# per curve set.
#
# WARNING ON THE CURVES.  In the PINNED-head arms (spdnet_localfc, eegnet_localfc,
# eegnet_bnaffine_localfc) the per-round accuracy in round_history is measured through a
# RANDOM classifier -- the head is only fitted after the last round.  Those curves
# therefore understate the arm at every point and are NOT comparable to a full-FC curve;
# only their endpoint, once personalized_metrics is used, is.  Use this list for the
# TABLES; for a convergence figure either restrict to the DP-trained-head arms, whose
# heads are live throughout, or label the axis accordingly.
LOCALFC_TABLE_ARMS = [a for a in ARMS
                      if a[1].endswith(("_localfc", "_localfcdpt"))]

# Colour is keyed to the ARM, not to its position within a figure, so EEGNet BatchNorm is
# the same colour in the main plot and in the ablation plot. Without this the reference
# line would change colour between the two figures, which is exactly the sort of thing a
# reader notices and mistrusts.
ARM_COLOR = {a[0]: i for i, a in enumerate(ARMS)}
ARM_COLOR[PRIRFED[0]] = len(ARMS)
PRIRFED_SRC_TAG = "eps20.0"          # calibrated run sigma_A and its ratio are read from

AGG_RULES = ["projavg", "rlavg", "retavg"]

# Which centralized run is the non-federated upper bound for each federated arm.
# The three BatchNorm variants share one centralized run: dp_bn_mode is only read when
# DP is enabled, so centrally they are the same network. GroupNorm is a different
# architecture and has its own.
CENTRAL_OF = {
    "spdnet": "spdnet",
    "eegnet": "eegnet", "eegnet_bnaffine": "eegnet", "eegnet_bninit": "eegnet",
    "eegnet_gn_local": "eegnet_gn",
    # local-FC is a federation-scope choice: it has no meaning without clients, so the
    # centralized upper bound is the same run as for the corresponding full-FC arm.
    "spdnet_localfc": "spdnet", "spdnet_localfcdpt": "spdnet",
    "eegnet_localfc": "eegnet", "eegnet_localfcdpt": "eegnet",
    "eegnet_bnaffine_localfc": "eegnet",
}
CENTRAL_ARMS = [("SPDNet", "spdnet"), ("EEGNet BatchNorm", "eegnet"),
                ("EEGNet GroupNorm", "eegnet_gn")]
CHANCE = {"BNCI2014_001": 25.0, "Cho2017": 50.0, "Weibo2014": 100.0 / 7.0}
TAG_LABEL = {"epsinf": r"non-private", "epsinf_dp0": r"$\sigma=0$",
             # local-FC only: the non-private cell in which the head trains during the
             # rounds (FedPer), as opposed to epsinf where it is pinned.
             "epsinf_headtrained": r"non-private, FedPer",
             # SIGMA0 is the pseudo-tag that resolves per arm to its own sigma=0 anchor
             # (epsinf_frozenbn for BatchNorm EEGNet, epsinf_dp0 for everything else).
             # Without an entry here the table header printed the literal "SIGMA0".
             "SIGMA0": r"$\sigma=0$",
             "epsinf_frozenbn": r"$\sigma=0$", "eps20.0": r"$\varepsilon=20$",
             "eps10.0": r"$\varepsilon=10$", "eps5.0": r"$\varepsilon=5$"}

# Per-round test accuracy is not stored under a fixed name in every version of the
# runner; these are tried in order, then a per-client fallback.
ROUND_ACC_KEYS = ("global_test_acc", "test_acc", "global_test_accuracy", "avg_test_acc")


# --------------------------------------------------------------------------- #
#  Loading
# --------------------------------------------------------------------------- #
def seed_files(root: str, ds: str, arm: str, tag: str, agg: str) -> List[str]:
    return sorted(glob.glob(f"{root}/{ds}/{arm}/{tag}/{agg}/seed*/fl_results.json"))


def final_acc(path: str) -> Optional[float]:
    """Test accuracy of the model the protocol actually delivers, in percent.

    In the local-FC arms with a pinned head, `final_metrics` measures the model BEFORE
    each client re-fits its classifier, i.e. with a RANDOM head: reporting it would
    understate those arms by tens of points.  `personalized_metrics` is written by
    experiments/run_federated_experiment.py exactly when a post-training fit took place,
    so preferring it when present is the same rule in every arm and needs no per-arm
    table.  It is absent (null) wherever the head trained during the rounds -- fullfc,
    localfc at epsinf_headtrained, and every localfc_dpt cell -- and `final_metrics` is
    then the number.
    """
    try:
        d = json.load(open(path))
    except Exception:
        return None
    pm = d.get("personalized_metrics")
    if isinstance(pm, dict) and pm.get("personalized_test_acc") is not None:
        return 100.0 * pm["personalized_test_acc"]
    try:
        return 100.0 * d["final_metrics"]["global_test_acc"]
    except Exception:
        return None


def round_series(path: str, keys: Sequence[str] = ROUND_ACC_KEYS) -> Optional[List[float]]:
    """Per-round pooled test accuracy, in percent.

    Falls back to averaging `per_client_test_acc` when no pooled key is present.  The
    fallback is an UNWEIGHTED client mean, which differs slightly from the pooled
    estimator used for the headline numbers; it is fine for a trajectory but should not
    be quoted as a final accuracy.
    """
    try:
        rh = json.load(open(path))["round_history"]
    except Exception:
        return None
    for k in keys:
        v = rh.get(k)
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            return [100.0 * x for x in v]
    v = rh.get("per_client_test_acc")
    if isinstance(v, list) and v and isinstance(v[0], list):
        return [100.0 * st.mean(r) for r in v if r]
    return None


def agg_series(path: str) -> Optional[List[float]]:
    try:
        v = json.load(open(path))["round_history"].get("agg_seconds")
        return [float(x) for x in v] if isinstance(v, list) and v else None
    except Exception:
        return None


def mean_curve(paths: Sequence[str], getter) -> Optional[Tuple[List[float], List[float]]]:
    """Per-round mean and sd across seeds, truncated to the shortest run."""
    series = [s for s in (getter(p) for p in paths) if s]
    if len(series) < 2:
        return None
    n = min(len(s) for s in series)
    cols = [[s[i] for s in series] for i in range(n)]
    return [st.mean(c) for c in cols], [st.stdev(c) for c in cols]


# --------------------------------------------------------------------------- #
#  Inspection
# --------------------------------------------------------------------------- #
def inspect(root: str) -> int:
    hits = sorted(glob.glob(f"{root}/*/*/*/*/seed*/fl_results.json"))
    if not hits:
        print(f"No fl_results.json under {root}/")
        return 1
    d = json.load(open(hits[0]))
    print(f"sample: {hits[0]}\n")
    print("top level:", ", ".join(d))
    print("\nfinal_metrics:", ", ".join(d.get("final_metrics", {})))
    rh = d.get("round_history", {})
    print(f"\nround_history ({len(rh)} keys, "
          f"{len(rh.get('round', []))} rounds):")
    for k, v in rh.items():
        kind = (f"list[{type(v[0]).__name__}]" if isinstance(v, list) and v else "empty")
        print(f"   {k:26s} {kind}")
    s = round_series(hits[0])
    a = agg_series(hits[0])
    print(f"\nper-round accuracy  -> {'OK, %d rounds' % len(s) if s else 'NOT FOUND'}")
    print(f"per-round agg_seconds -> {'OK, %d rounds' % len(a) if a else 'NOT FOUND'}")
    if not s:
        print("\n   No per-round accuracy key matched. Add the right name to "
              "ROUND_ACC_KEYS at the top of this script.")
    print(f"\ntotal runs under {root}: {len(hits)}")
    return 0


# --------------------------------------------------------------------------- #
#  LaTeX helpers
# --------------------------------------------------------------------------- #
def coords(xs, ys, stride=1) -> str:
    return " ".join(f"({x:g},{y:.4f})" for x, y in list(zip(xs, ys))[::stride])


def band(xs, mu, sd, stride=1) -> str:
    """A filled +/-1 sd region as a single closed path (upper then lower reversed)."""
    pts = list(zip(xs, mu, sd))[::stride]
    up = " ".join(f"({x:g},{m + s:.4f})" for x, m, s in pts)
    dn = " ".join(f"({x:g},{m - s:.4f})" for x, m, s in reversed(pts))
    return up + " " + dn


def esc(s: str) -> str:
    """Escape underscores for LaTeX, but ONLY outside math mode.

    Dataset names like BNCI2014_001 need the escape; a label such as
    "PriRFed (retavg @ $\\sigma_A$)" must not have its subscript mangled into
    `\\sigma\\_A`, which is a compile error in math mode. Splitting on `$` alternates
    text and math segments, so escaping only the even ones does both jobs.
    """
    parts = s.split("$")
    return "$".join(q.replace("_", r"\_") if i % 2 == 0 else q
                    for i, q in enumerate(parts))


# --------------------------------------------------------------------------- #
#  Figures
# --------------------------------------------------------------------------- #
def fig_accuracy(root, ds, tag, stride, show_band, arms=None, title_suffix="",
                 with_prirfed=True) -> Optional[str]:
    """Test accuracy vs communication round, one line per arm, mean over seeds.

    `arms` defaults to MAIN_FIG_ARMS. Pass ABLATION_FIG_ARMS for the normalisation
    ablation figure. Colours come from ARM_COLOR, so an arm keeps its colour across both.
    """
    lines, legend, seen = [], [], set()
    arms = list(MAIN_FIG_ARMS if arms is None else arms)
    # PriRFed exists at eps=20 only, and belongs to the architecture comparison rather
    # than the normalisation ablation.
    if with_prirfed and tag == "eps20.0":
        arms = arms + [PRIRFED]
    for (label, arm, agg, d0) in arms:
        i = ARM_COLOR.get(label, 0)
        # For PRIRFED the fourth field IS the tag, not a sigma=0 anchor.
        real = (d0 if tag == "SIGMA0"
                else d0 if (label, arm, agg, d0) == PRIRFED else tag)
        src = CEILING_OF.get(arm, arm) if real == "epsinf" else arm
        # CEILING_OF sends the BatchNorm variants back to `eegnet` for their non-private
        # ceiling, because dp_bn_mode is only read once DP is enabled -- with DP off,
        # BatchNorm, BN+affine and BN-init ARE the same run. Correct for the tables, but
        # in a figure it draws one curve three times under three legend entries, so the
        # plot appears to show seven arms agreeing when it shows five. Draw each source
        # once, under the first arm that claims it.
        key = (src, real, agg)
        if key in seen:
            continue
        seen.add(key)
        c = mean_curve(seed_files(root, ds, src, real, agg), round_series)
        if not c:
            continue
        mu, sd = c
        xs = list(range(1, len(mu) + 1))
        if show_band:
            lines.append(f"    \\addplot[fill=C{i}, fill opacity=0.12, draw=none, "
                         f"forget plot] coordinates {{{band(xs, mu, sd, stride)}}} "
                         f"\\closedcycle;")
        lines.append(f"    \\addplot[C{i}, thick] coordinates "
                     f"{{{coords(xs, mu, stride)}}};")
        legend.append(label)
    if not lines:
        return None
    ch = CHANCE.get(ds)
    if ch:
        lines.append(f"    \\addplot[black, dashed, forget plot] coordinates "
                     f"{{(1,{ch:.2f}) ({len(xs)},{ch:.2f})}};")
    return "\n".join([
        r"% test accuracy vs communication round -- generated by analysis/make_results.py",
        r"\begin{tikzpicture}",
        r"  \begin{axis}[width=\linewidth, height=0.62\linewidth,",
        r"    xlabel={Communication round}, ylabel={Test accuracy (\%)},",
        r"    legend pos=south east, legend cell align=left, legend style={font=\small},",
        r"    grid=major, grid style={gray!20},",
        f"    title={{{esc(ds)}, {TAG_LABEL.get(tag, esc(tag))}{esc(title_suffix)}}}]",
        *lines,
        r"    \legend{" + ", ".join(esc(l) for l in legend) + r"}",
        r"  \end{axis}",
        r"\end{tikzpicture}",
    ])


def fig_aggtime(root, ds, tag, stride) -> Optional[str]:
    lines, legend = [], []
    for i, rule in enumerate(AGG_RULES):
        c = mean_curve(seed_files(root, ds, "spdnet", tag, rule), agg_series)
        if not c:
            continue
        mu, _ = c
        xs = list(range(1, len(mu) + 1))
        lines.append(f"    \\addplot[C{i}, thick] coordinates "
                     f"{{{coords(xs, [1000 * m for m in mu], stride)}}};")
        legend.append(rule)
    if not lines:
        return None
    return "\n".join([
        r"% aggregation time per round -- generated by analysis/make_results.py",
        r"\begin{tikzpicture}",
        r"  \begin{axis}[width=\linewidth, height=0.62\linewidth,",
        r"    xlabel={Communication round}, ylabel={Aggregation time (ms)},",
        r"    legend pos=north east, legend cell align=left, legend style={font=\small},",
        r"    grid=major, grid style={gray!20},",
        f"    title={{{esc(ds)}, {TAG_LABEL.get(tag, esc(tag))}}}]",
        *lines,
        r"    \legend{" + ", ".join(legend) + r"}",
        r"  \end{axis}",
        r"\end{tikzpicture}",
    ])


# --------------------------------------------------------------------------- #
#  Tables
# --------------------------------------------------------------------------- #
def table_final(root, datasets, tags) -> str:
    out = [r"% final test accuracy -- generated by analysis/make_results.py",
           r"\begin{tabular}{ll" + "r" * len(tags) + "}", r"\toprule",
           "Dataset & Arm & " + " & ".join(TAG_LABEL.get(t, esc(t)) for t in tags)
           + r" \\", r"\midrule"]
    for ds in datasets:
        first = True
        for label, arm, agg, d0 in ARMS:
            cells, any_cell = [], False
            for t in tags:
                real = d0 if t == "SIGMA0" else t
                src = CEILING_OF.get(arm, arm) if real == "epsinf" else arm
                v = [a for a in (final_acc(p) for p in
                                 seed_files(root, ds, src, real, agg)) if a is not None]
                if len(v) < 2:
                    cells.append("--")
                    continue
                any_cell = True
                mark = "" if len(v) == 10 else r"\textsuperscript{*}"
                cells.append(f"${st.mean(v):.1f} \\pm {st.stdev(v):.1f}${mark}")
            if not any_cell:
                continue
            head = (f"{esc(ds)} (ch.\\ {CHANCE[ds]:.1f}\\%)" if first else "")
            first = False
            out.append(f"{head} & {esc(label)} & " + " & ".join(cells) + r" \\")
        if not first:                     # skip the rule for a dataset with no rows
            out.append(r"\midrule")
    if out and out[-1] == r"\midrule":
        out[-1] = r"\bottomrule"
    out += [r"\end{tabular}",
            r"% * fewer than 10 seeds -- do not quote without checking completeness"]
    return "\n".join(out)


def table_decomp(root, datasets) -> str:
    out = [r"% admission / noise decomposition -- generated by analysis/make_results.py",
           r"\begin{tabular}{llrrrr}", r"\toprule",
           r"Dataset & Arm & Ceiling & Admission & Noise & Total \\", r"\midrule"]
    for ds in datasets:
        first = True
        for label, arm, agg, d0 in ARMS:
            base = CEILING_OF.get(arm, arm)
            g = lambda a, t: (lambda v: st.mean(v) if len(v) > 1 else None)(
                [x for x in (final_acc(p) for p in seed_files(root, ds, a, t, agg))
                 if x is not None])
            i, d, e = g(base, "epsinf"), g(arm, d0), g(arm, "eps20.0")
            if None in (i, d, e):
                continue
            head = esc(ds) if first else ""
            first = False
            out.append(f"{head} & {esc(label)} & {i:.1f} & {i-d:.2f} & {d-e:.2f} & "
                       f"{i-e:.2f} " + r"\\")
        if not first:
            out.append(r"\midrule")
    if out and out[-1] == r"\midrule":
        out[-1] = r"\bottomrule"
    out += [r"\end{tabular}",
            r"% Admission = non-private $-$ $\sigma{=}0$; Noise = $\sigma{=}0$ $-$ "
            r"$\varepsilon{=}20$. Points."]
    return "\n".join(out)


def table_prirfed(root: str, datasets: Sequence[str],
                  src_tag: str = PRIRFED_SRC_TAG,
                  out_tag: str = PRIRFED[3]) -> Optional[str]:
    """The PriRFed comparison: three rungs at one budget, the sigma ratio, and epsilon'.

    This does not fit the arm x epsilon table. It compares three configurations that
    differ in how much of the competitor is adopted, all at eps = 20:

        Ours              projavg at our sigma
        Aggregation only  retavg  at our sigma   -- their lifting rule, our accounting
        PriRFed entire    retavg  at sigma_A     -- their lifting rule AND their accounting

    The last column is the load-bearing one. At sigma_A, OUR accountant certifies eps'
    for the identical mechanism. It is task-independent, so it survives datasets whose
    accuracies have collapsed to chance -- which at 5x the noise is most of them -- and
    it is the number to lead with.

    sigma_A varies per SEED (the split seed moves m_star and m_max, hence q and n_steps),
    so the ratio is averaged over seeds rather than quoted once. The override runs carry
    no prirfed block of their own -- setup_dp skips it when sigma_source != "calibrated"
    -- so the ratio is read from the CALIBRATED source runs.

    Returns None when the sigma_A runs are absent, so the caller can skip the table.
    """
    rows = []
    for ds in datasets:
        cells = []
        for tag, agg in ((src_tag, "projavg"), (src_tag, "retavg"), (out_tag, "retavg")):
            v = [a for a in (final_acc(p) for p in seed_files(root, ds, "spdnet", tag, agg))
                 if a is not None]
            cells.append((st.mean(v), st.stdev(v), len(v)) if len(v) > 1 else None)
        if cells[2] is None:
            continue                       # no sigma_A runs for this dataset

        ratio, eps = [], []
        for path in seed_files(root, ds, "spdnet", src_tag, "retavg"):
            r = json.load(open(path)).get("dp_budget", {}).get("prirfed", {})
            if r.get("sigma_ratio_rho1") is not None:
                ratio.append(r["sigma_ratio_rho1"])
        for path in seed_files(root, ds, "spdnet", out_tag, "retavg"):
            b = json.load(open(path)).get("dp_budget", {})
            if b.get("realized_eps") is not None:
                eps.append(b["realized_eps"])
        rows.append((ds, cells, ratio, eps))

    if not rows:
        return None

    def cell(x):
        if not x:
            return "--"
        mark = "" if x[2] == 10 else r"\textsuperscript{*}"
        return f"${x[0]:.1f} \\pm {x[1]:.1f}${mark}"

    out = [r"% PriRFed comparison -- generated by analysis/make_results.py",
           r"\begin{tabular}{lccccc}", r"\toprule",
           r"& \multicolumn{3}{c}{Test accuracy (\%) at $\varepsilon = 20$}"
           r" & \multicolumn{2}{c}{Noise and budget} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
           r"Dataset & Ours ($\sigma_B$) & Their rule ($\sigma_B$) & "
           r"PriRFed ($\sigma_A$) & $\sigma_A/\sigma_B$ & "
           r"$\varepsilon^{\prime}$ at $\sigma_A$ \\", r"\midrule"]
    for ds, c, ratio, eps in rows:
        rtxt = f"${st.mean(ratio):.2f}\\times$" if ratio else "--"
        etxt = (f"${st.mean(eps):.2f} \\pm {st.stdev(eps):.2f}$" if len(eps) > 1
                else (f"${eps[0]:.2f}$" if eps else "--"))
        out.append(f"{esc(ds)} & {cell(c[0])} & {cell(c[1])} & {cell(c[2])} & "
                   f"{rtxt} & {etxt} " + r"\\")
    out += [r"\bottomrule", r"\end{tabular}",
            r"%",
            r"% ---- caption (copy into the paper) --------------------------------------",
            r"% Comparison against PriRFed. EVERY column is at $\varepsilon = 20$,",
            r"% $\delta = 10^{-5}$; this is the only budget at which the $\sigma_A$ runs",
            r"% were performed, since the $\sigma_A/\sigma_B$ ratio is flat in",
            r"% $\varepsilon$ (it varies by under $6\%$ from $\varepsilon = 20$ to",
            r"% $\varepsilon = 5$).",
            r"%",
            r"% $\sigma_B$ is the noise OUR accountant calibrates to reach",
            r"% $\varepsilon = 20$; $\sigma_A$ is the noise PRIRFED'S analysis requires",
            r"% to claim the same $\varepsilon = 20$ on the same architecture, data and",
            r"% round budget. Both are calibrated PER RUN, since the split seed shifts the",
            r"% client set sizes and hence the subsampling rate; the ratio is averaged over",
            r"% seeds.",
            r"%",
            r"% The three accuracy columns isolate which part of the competitor is adopted:",
            r"%   Ours          our aggregation (projavg) at $\sigma_B$",
            r"%   Their rule    their aggregation (retavg) at $\sigma_B$ -- their lifting",
            r"%                 rule under our accounting, so the gap to column 1 is",
            r"%                 attributable to the AGGREGATION alone",
            r"%   PriRFed       their aggregation at $\sigma_A$ -- their method entire, so",
            r"%                 the gap to column 2 is attributable to the ACCOUNTING alone",
            r"%",
            r"% $\varepsilon^{\prime}$ is what our accountant certifies for the run at",
            r"% $\sigma_A$: the SAME mechanism their analysis can only certify at",
            r"% $\varepsilon = 20$. It is task-independent, so unlike the accuracy columns",
            r"% it remains informative on datasets whose accuracy has collapsed to chance",
            r"% under the larger noise.",
            r"%",
            r"% * fewer than 10 seeds.",
            r"% -------------------------------------------------------------------------"]
    return "\n".join(out)


def table_mechanism(root: str, datasets: Sequence[str],
                    tags: Sequence[str] = ("eps20.0", "eps10.0", "eps5.0"),
                    arms: Optional[Sequence] = None) -> Optional[str]:
    """The privacy mechanism, per arm: what was actually composed and at what noise.

    Exists because SPDNet and EEGNet were granted different round budgets, so they compose
    over different numbers of steps and train at different sigma at the SAME nominal
    epsilon. A reader comparing the two architectures is entitled to see that, and a
    reviewer will ask for it. Every field is read from dp_budget; nothing is recomputed.

    sigma and the realised epsilon are averaged over seeds, since the split seed moves the
    client sizes and hence q, the composition count and sigma. The integer fields are
    reported at the first seed and asserted constant across seeds -- if they were not, the
    arms would not be comparable and the discrepancy would be worth knowing about.

    `arms` defaults to MAIN_FIG_ARMS: the three Riemannian rules and EEGNet. The EEGNet
    normalisation variants are deliberately excluded, because they share EEGNet's
    mechanism EXACTLY -- same B, q, tau, composition count, C and sigma -- and differ only
    in the normalisation layer. Listing them would add rows identical in every column of
    this table, which is misleading rather than merely redundant: a reader takes repeated
    rows to carry information. That the mechanism is identical across the variants is what
    makes the normalisation ablation a comparison of normalisation alone, and it belongs
    in that section rather than here.
    """
    rows = []
    for ds in datasets:
        for label, arm, agg, _d0 in (MAIN_FIG_ARMS if arms is None else arms):
            for tag in tags:
                fs = seed_files(root, ds, arm, tag, agg)
                if not fs:
                    continue
                bs = [json.load(open(f)).get("dp_budget", {}) for f in fs]
                bs = [b for b in bs if b.get("n_steps") is not None]
                if not bs:
                    continue
                b0 = bs[0]
                spread = len({(b["n_steps"], b["B"], b["tau"]) for b in bs}) > 1
                rows.append((
                    ds, label, TAG_LABEL.get(tag, tag), b0["B"],
                    b0["m_star"], b0["m_max"], b0["q"], b0["tau"], b0["n_steps"],
                    b0["C"], st.mean([b["sigma"] for b in bs]),
                    st.mean([b["mu0"] for b in bs]),
                    st.mean([b["realized_eps"] for b in bs]), spread))
    if not rows:
        return None

    out = [r"% privacy mechanism per arm -- generated by analysis/make_results.py",
           r"\begin{tabular}{llcrrrcrrcccc}", r"\toprule",
           r"Dataset & Arm & $\varepsilon$ & $B$ & $m_\star$ & $m_{\max}$ & $q$ & "
           r"$\tau$ & steps & $C$ & $\sigma$ & $\mu_0$ & $\varepsilon$ real \\",
           r"\midrule"]
    last = None
    for (ds, arm, tag, B, ms, mm, q, tau, n, C, sig, mu, eps, spread) in rows:
        head = esc(ds) if ds != last else ""
        last = ds
        flag = r"\textsuperscript{\dag}" if spread else ""
        out.append(f"{head} & {esc(arm)} & {tag} & {B} & {ms} & {mm} & {q:.4f} & "
                   f"{tau} & {n} & {C:g} & {sig:.4g}{flag} & {mu:.4g} & {eps:.3g} " + r"\\")
    out += [r"\bottomrule", r"\end{tabular}",
            r"% $q = B/m_\star$ at the SMALLEST client and the composition count",
            r"% $\tau \cdot T$ at the LARGEST: a single uniform bound over a heterogeneous",
            r"% cohort, so every client is charged at least what it spends.",
            r"% $\mu_0 = 2C/(B\sigma)$ is the per-step Gaussian-DP parameter.",
            r"% $\sigma$, $\mu_0$ and the realised $\varepsilon$ are means over seeds:",
            r"% the split seed moves the client sizes and hence the whole chain.",
            r"% \dag\ marks an arm whose integer mechanism fields are not constant across",
            r"% seeds; absent it, they are.",
            r"% The EEGNet normalisation variants share this mechanism exactly and are",
            r"% omitted: they differ only in the normalisation layer, which is the point",
            r"% of that ablation."]
    return "\n".join(out)


def table_aggtime(root, datasets, tag) -> str:
    out = [r"% per-round aggregation time -- generated by analysis/make_results.py",
           r"\begin{tabular}{llrrr}", r"\toprule",
           r"Dataset & Rule & Median (ms) & IQR (ms) & $\times$ projavg \\", r"\midrule"]
    for ds in datasets:
        first, base = True, None
        for rule in AGG_RULES:
            v = []
            for p in seed_files(root, ds, "spdnet", tag, rule):
                s = agg_series(p)
                if s:
                    v += [1000 * x for x in s]
            if len(v) < 4:
                continue
            v.sort()
            med, q1, q3 = st.median(v), v[len(v) // 4], v[3 * len(v) // 4]
            base = base or med
            head = esc(ds) if first else ""
            first = False
            out.append(f"{head} & {rule} & {med:.2f} & [{q1:.2f}, {q3:.2f}] & "
                       f"{med/base:.2f} " + r"\\")
        if not first:
            out.append(r"\midrule")
    if out and out[-1] == r"\midrule":
        out[-1] = r"\bottomrule"
    out += [r"\end{tabular}",
            r"% Wall-clock on a heterogeneous cluster: read the RATIO, not the absolute",
            r"% value. Aggregation is a negligible share of round time at these sizes."]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
#  Centralized upper bounds
# --------------------------------------------------------------------------- #
def central_accs(croot: str, ds: str, arm: str) -> List[float]:
    """Test accuracies (percent) over seeds for one centralized arm."""
    out = []
    for f in sorted(glob.glob(f"{croot}/{ds}/{arm}/seed*/centralized_results.json")):
        try:
            out.append(100.0 * json.load(open(f))["test_metrics"]["accuracy"])
        except Exception:
            pass
    return out


def table_centralized(croot: str, datasets: Sequence[str]) -> Optional[str]:
    """Non-federated, non-private upper bound per architecture.

    This is the ceiling the whole campaign is measured against, and it is also the
    control that separates "GroupNorm does not help under DP" from "GroupNorm is simply
    a weaker architecture" -- the centralized GN-vs-BN difference is measured at
    identical settings and identical per-seed splits, so it is clean in a way the
    centralized-vs-federated comparison is not.
    """
    rows = []
    for ds in datasets:
        first = True
        got = {}
        for label, arm in CENTRAL_ARMS:
            v = central_accs(croot, ds, arm)
            if len(v) < 2:
                continue
            got[arm] = v
            mark = "" if len(v) == 10 else r"\textsuperscript{*}"
            head = (f"{esc(ds)} (ch.\\ {CHANCE[ds]:.1f}\\%)" if first else "")
            first = False
            rows.append(f"{head} & {esc(label)} & ${st.mean(v):.1f} \\pm "
                        f"{st.stdev(v):.1f}${mark} & {st.mean(v) - CHANCE[ds]:.1f} " + r"\\")
        if "eegnet" in got and "eegnet_gn" in got and len(got["eegnet"]) == len(got["eegnet_gn"]):
            d = st.mean([g - b for b, g in zip(got["eegnet"], got["eegnet_gn"])])
            rows.append(r"\multicolumn{4}{l}{\quad\footnotesize GroupNorm $-$ BatchNorm, "
                        f"paired over seeds: ${d:+.2f}$ points" + r"} \\")
        if not first:            # no rule for an empty dataset
            rows.append(r"\midrule")
    if not rows:
        return None
    if rows and rows[-1] == r"\midrule":
        rows[-1] = r"\bottomrule"
    return "\n".join([
        r"% centralized upper bounds -- generated by analysis/make_results.py",
        r"\begin{tabular}{llrr}", r"\toprule",
        r"Dataset & Architecture & Test accuracy & Above chance \\", r"\midrule",
        *rows, r"\end{tabular}",
        r"% Non-federated, non-private, 500 epochs. The GroupNorm row uses identical",
        r"% settings and identical per-seed splits to the BatchNorm row.",
        r"% * fewer than 10 seeds.",
    ])


def table_federation_gap(root: str, croot: str, datasets: Sequence[str]) -> Optional[str]:
    """Centralized vs federated non-private, per arm.

    READ WITH CARE. The centralized runs use their own batch sizes and 500 epochs
    against 154-236 federated rounds, so this gap mixes the protocol with the
    configuration and is NOT a measured cost of federation. It is a sanity check that
    the federated pipeline lands in the right neighbourhood.
    """
    rows = []
    for ds in datasets:
        first = True
        for label, arm, agg, _d0 in ARMS:
            carm = CENTRAL_OF.get(arm)
            if carm is None:
                continue
            v = central_accs(croot, ds, carm)
            f = [x for x in (final_acc(p) for p in seed_files(root, ds, arm, "epsinf", agg))
                 if x is not None]
            if len(v) < 2 or len(f) < 2:
                continue
            c_, f_ = st.mean(v), st.mean(f)
            head = esc(ds) if first else ""
            first = False
            rows.append(f"{head} & {esc(label)} & {c_:.1f} & {f_:.1f} & {c_ - f_:.2f} "
                        + r"\\")
        if not first:            # no rule for an empty dataset
            rows.append(r"\midrule")
    if not rows:
        return None
    if rows and rows[-1] == r"\midrule":
        rows[-1] = r"\bottomrule"
    return "\n".join([
        r"% centralized vs federated (non-private) -- generated by analysis/make_results.py",
        r"\begin{tabular}{llrrr}", r"\toprule",
        r"Dataset & Arm & Centralized & Federated & Gap \\", r"\midrule",
        *rows, r"\end{tabular}",
        r"% Batch size and epoch/round budget differ between the two columns, so the gap",
        r"% mixes protocol with configuration. Sanity check, not a measured quantity.",
    ])


# --------------------------------------------------------------------------- #
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="fl_final")
    p.add_argument("--out", default="paper_figs")
    p.add_argument("--datasets", nargs="+",
                   default=["BNCI2014_001", "Cho2017", "Weibo2014"])
    p.add_argument("--tags", nargs="+",
                   default=["epsinf", "SIGMA0", "eps20.0", "eps10.0", "eps5.0"],
                   help="SIGMA0 resolves per arm to its own sigma=0 anchor.")
    p.add_argument("--curve-tags", nargs="+", default=["eps20.0"],
                   help="Privacy levels to draw accuracy curves for.")
    p.add_argument("--aggtime-tag", default="eps20.0")
    p.add_argument("--centralized", default="centralized",
                   help="Root of the centralized runs. Set to '' to skip those tables.")
    p.add_argument("--stride", type=int, default=1,
                   help="Plot every k-th round; raises compile speed on long runs.")
    p.add_argument("--band", action="store_true", help="Shade +/-1 sd around each curve.")
    p.add_argument("--title", default=None,
                   help="Heading for preview.tex. Defaults to 'Half participation "
                        "results' when --root contains 'half', else 'Full participation "
                        "results'. The two documents are otherwise identical in layout, "
                        "so a distinguishing title is the only thing stopping them being "
                        "confused once printed.")
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()

    if a.inspect:
        return inspect(a.root)
    if not os.path.isdir(a.root):
        print(f"--root {a.root} does not exist (run from the campaign root?)")
        return 1
    os.makedirs(a.out, exist_ok=True)

    written = []

    def put(name, text):
        if not text:
            return
        with open(os.path.join(a.out, name), "w") as f:
            f.write(text + "\n")
        written.append(name)

    put("table_final.tex", table_final(a.root, a.datasets, a.tags))
    put("table_decomp.tex", table_decomp(a.root, a.datasets))
    put("table_aggtime.tex", table_aggtime(a.root, a.datasets, a.aggtime_tag))
    # None (and therefore skipped) unless the sigma_A runs exist -- so this is safe to
    # run against fl_final_half, where they do not.
    put("table_prirfed.tex", table_prirfed(a.root, a.datasets))
    put("table_mechanism.tex", table_mechanism(a.root, a.datasets))
    if a.centralized and os.path.isdir(a.centralized):
        put("table_centralized.tex", table_centralized(a.centralized, a.datasets))
        put("table_federation_gap.tex",
            table_federation_gap(a.root, a.centralized, a.datasets))
    elif a.centralized:
        print(f"note: --centralized {a.centralized!r} not found; skipping those tables")

    for ds in a.datasets:
        for t in a.curve_tags:
            put(f"curve_{ds}_{t}.tex",
                fig_accuracy(a.root, ds, t, a.stride, a.band))
            put(f"ablation_{ds}_{t}.tex",
                fig_accuracy(a.root, ds, t, a.stride, a.band,
                             arms=ABLATION_FIG_ARMS,
                             title_suffix=" -- EEGNet normalisation",
                             with_prirfed=False))
        put(f"aggtime_{ds}.tex", fig_aggtime(a.root, ds, a.aggtime_tag, a.stride))

    # Default the heading from the root, so the two documents are never confused: they
    # have identical filenames and near-identical layout, and the only visible difference
    # once printed is this line.
    title = a.title or ("Half participation results" if "half" in a.root.lower()
                        else "Full participation results")

    figs = [w for w in written if w.startswith(("curve_", "ablation_", "aggtime_"))]
    tabs = [w for w in written if w.startswith("table_")]
    put("preview.tex", "\n".join([
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=2cm]{geometry}\usepackage{booktabs}\usepackage{pgfplots}",
        r"\pgfplotsset{compat=1.18}",
        *[f"\\definecolor{{C{i}}}{{HTML}}{{{c}}}" for i, c in enumerate(
            ["1B6CA8", "E1701A", "2C8B57", "A02C2C", "6A4C93", "8C6D31", "B5379B",
             "444444"])],
        r"\begin{document}",
        f"\\section*{{{esc(title)}}}",
        f"\\noindent\\small Generated from \\texttt{{{esc(a.root)}}}"
        + (f", centralized \\texttt{{{esc(a.centralized)}}}"
           if a.centralized and os.path.isdir(a.centralized) else "")
        + r".\par\medskip",
        *sum(([r"\begin{table}[h]\centering\small", f"  \\input{{{t}}}",
               f"  \\caption{{{esc(t)}}}", r"\end{table}"] for t in tabs), []),
        *sum(([r"\begin{figure}[h]\centering", f"  \\input{{{f}}}",
               f"  \\caption{{{esc(f)}}}", r"\end{figure}"] for f in figs), []),
        r"\end{document}"]))

    print(f"wrote {len(written)} file(s) to {a.out}/")
    for w in sorted(written):
        print("   ", w)
    print(f"\nThe figures need pgfplots and the C0..C6 colours defined in preview.tex.")
    print(f"Compile a check with:  cd {a.out} && pdflatex preview.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())