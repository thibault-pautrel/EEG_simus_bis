#!/usr/bin/env python3
# file: experiments/collect_fl.py
"""
Collect non-DP federated results into per-(dataset, model, fc-mode, aggregation)
summaries over seeds. Produces:
  * completeness report  : which (cell, seed) are present / complete / missing
  * final-metric table   : Option-A pooled global_test_acc, mean+-std over seeds,
                           plus macro-F1 and per-client spread; agg time for spdnet
  * convergence curves   : mean+-std pooled global_test_acc vs round, one CSV per
                           cell (long form) + a combined tidy CSV; PNGs if matplotlib
  * plateau check        : does the mean curve flatten by the calibrated T? reports
                           round-at-95%/99%-of-final and the last-20-round slope.

Reads ONLY fl_results.json in each seed dir (fl_history.json is identical to its
round_history, so it's redundant). Groups by config, not by path, so it's robust
to path quirks.

Layout expected (nodp only):
  <root>/<dataset>/<model>/nodp/<fullfc|localfc>/<agg>/seed<seed>/fl_results.json

Usage:
  python experiments/collect_fl.py --root $BASE/fl_runs --out-dir $BASE/summaries/fl
  # optional: --datasets BNCI2014_001 Weibo2014 --expect-seeds 7 42 123 400 800
  # optional: --participation full   (adds a 'participation' column to the CSVs)
"""
import argparse, json, math, os, csv, glob
from collections import defaultdict

try:
    import numpy as np
except ImportError:
    raise SystemExit("needs numpy")

# Headless: no matplotlib. Curves are emitted as CSV + standalone TikZ/pgfplots.


def find_results(root):
    """Yield every fl_results.json under root (any depth)."""
    return glob.glob(os.path.join(root, "**", "fl_results.json"), recursive=True)


def load(path):
    with open(path) as f:
        return json.load(f)


def cell_key(cfg):
    """Group key from CONFIG (not path): dataset, model, fc-mode, aggregation."""
    fc = "localfc" if cfg.get("fl_local_fc") else "fullfc"
    return (cfg["dataset"], cfg["model_type"], fc, cfg["fl_aggregation"])


def seed_of(cfg):
    return cfg.get("seed")


def is_complete(res):
    """A run is complete iff it reached its configured last round."""
    fm = res.get("final_metrics", {})
    cfg = res.get("config", {})
    T = cfg.get("fl_rounds")
    r = fm.get("round")
    return (T is not None and r is not None and int(r) == int(T)), r, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="fl_runs root")
    ap.add_argument("--out-dir", default="summaries/fl")
    ap.add_argument("--datasets", nargs="+", default=None, help="filter (default: all found)")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--phase", default="nodp", help="only collect this phase tag (path contains /<phase>/)")
    ap.add_argument("--expect-seeds", type=int, nargs="+", default=None,
                    help="seeds that SHOULD be present; missing ones are flagged")
    ap.add_argument("--participation", default=None,
                    help="label added as a leading 'participation' column in every CSV "
                         "(e.g. full/half). Omit to keep the original schema unchanged.")
    ap.add_argument("--plateau-frac", type=float, default=0.99,
                    help="curve is 'converged' at the first round reaching this fraction of final acc")
    ap.add_argument("--no-tikz", action="store_true", help="skip .tex TikZ figure emission (CSV only)")
    ap.add_argument("--tikz-downsample", type=int, default=1,
                    help="plot every k-th round in TikZ to keep .tex small (default 1 = all rounds)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Prepend a 'participation' column to a row dict, but only when the label is
    # set -- so without --participation the CSV schema is byte-for-byte as before.
    def tag(d):
        return {"participation": args.participation, **d} if args.participation else d

    # --- gather: cell -> seed -> record ------------------------------------
    cells = defaultdict(dict)         # (ds,model,fc,agg) -> {seed: res}
    incomplete = []                   # (cell, seed, round, T)
    skipped_phase = 0

    for path in find_results(args.root):
        # phase filter by path segment (nodp / dp)
        parts = path.split(os.sep)
        if args.phase and args.phase not in parts:
            skipped_phase += 1
            continue
        try:
            res = load(path)
        except Exception as e:
            print(f"[warn] unreadable {path}: {e}")
            continue
        cfg = res.get("config", {})
        if not cfg:
            continue
        if args.datasets and cfg.get("dataset") not in args.datasets:
            continue
        if args.models and cfg.get("model_type") not in args.models:
            continue
        key = cell_key(cfg)
        s = seed_of(cfg)
        ok, r, T = is_complete(res)
        if not ok:
            incomplete.append((key, s, r, T, path))
            # keep it anyway but mark; summary will exclude incompletes
        cells[key][s] = res

    # --- completeness report ----------------------------------------------
    comp_path = os.path.join(args.out_dir, "completeness.txt")
    with open(comp_path, "w") as f:
        f.write(f"root: {args.root}\nphase: {args.phase}\n")
        if args.participation:
            f.write(f"participation: {args.participation}\n")
        f.write(f"cells found: {len(cells)}   (phase-skipped files: {skipped_phase})\n\n")
        for key in sorted(cells):
            seeds = sorted(cells[key])
            line = f"{'/'.join(key)}: {len(seeds)} seeds {seeds}"
            if args.expect_seeds:
                missing = sorted(set(args.expect_seeds) - set(seeds))
                if missing:
                    line += f"   MISSING {missing}"
            f.write(line + "\n")
        if incomplete:
            f.write("\nINCOMPLETE (round < fl_rounds) -- excluded from summary:\n")
            for key, s, r, T, p in incomplete:
                f.write(f"  {'/'.join(key)} seed={s}: round {r}/{T}\n")
    print(f"[write] {comp_path}")

    # --- final-metric table (Option A: pooled global_test_acc, final round) -
    tbl_path = os.path.join(args.out_dir, "final_metrics.csv")
    rows = []
    for key in sorted(cells):
        ds, model, fc, agg = key
        recs = [(s, r) for s, r in cells[key].items() if is_complete(r)[0]]
        if not recs:
            continue
        recs.sort()
        seeds = [s for s, _ in recs]
        g = np.array([r["final_metrics"]["global_test_acc"] for _, r in recs])   # POOLED (headline)
        gf = np.array([r["final_metrics"]["avg_test_f1"] for _, r in recs])
        au = np.array([r["final_metrics"]["avg_test_acc"] for _, r in recs])     # client-uniform (secondary)
        # per-client spread at final round: mean across clients of per-seed, then across seeds
        pc_std = np.array([np.std(r["final_metrics"]["per_client_test_acc"]) for _, r in recs])
        # aggregation time (spdnet comparison): median per-round agg_seconds, meaned over seeds
        agg_ms = np.array([1e3 * np.median(r["round_history"]["agg_seconds"]) for _, r in recs])
        rows.append(tag(dict(
            dataset=ds, model=model, fc_mode=fc, aggregation=agg,
            n_seeds=len(seeds), seeds=";".join(map(str, seeds)),
            T=recs[0][1]["config"]["fl_rounds"],
            global_test_acc_mean=round(float(g.mean()), 4),
            global_test_acc_std=round(float(g.std()), 4),
            avg_test_f1_mean=round(float(gf.mean()), 4),
            avg_test_f1_std=round(float(gf.std()), 4),
            client_uniform_acc_mean=round(float(au.mean()), 4),
            per_client_std_mean=round(float(pc_std.mean()), 4),
            agg_ms_median_mean=round(float(agg_ms.mean()), 4),
        )))
    if rows:
        with open(tbl_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"[write] {tbl_path}  ({len(rows)} cells)")

    # --- convergence curves + plateau check --------------------------------
    curve_dir = os.path.join(args.out_dir, "curves")
    os.makedirs(curve_dir, exist_ok=True)
    tidy_path = os.path.join(args.out_dir, "curves_tidy.csv")
    plateau_rows = []
    tidy = []
    curve_data = {}   # (ds,model,fc,agg) -> dict(rounds, mean, std, T, n_seeds)  for TikZ

    for key in sorted(cells):
        ds, model, fc, agg = key
        recs = [(s, r) for s, r in cells[key].items() if is_complete(r)[0]]
        if not recs:
            continue
        # align curves on round (all complete runs share T -> same length)
        T = recs[0][1]["config"]["fl_rounds"]
        mat = []
        for s, r in recs:
            gh = r["round_history"]["global_test_acc"]
            if len(gh) == T:
                mat.append(gh)
        if not mat:
            continue
        mat = np.array(mat)                     # [n_seeds, T]
        rounds = np.array(recs[0][1]["round_history"]["round"])
        mean = mat.mean(0); std = mat.std(0)
        curve_data[key] = dict(rounds=rounds, mean=mean, std=std, T=T, n_seeds=mat.shape[0])

        # per-cell curve CSV
        cname = "__".join(key).replace("/", "_")
        cpath = os.path.join(curve_dir, f"{cname}.csv")
        with open(cpath, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["round", "global_test_acc_mean", "global_test_acc_std", "n_seeds"])
            for i in range(len(rounds)):
                w.writerow([int(rounds[i]), round(float(mean[i]), 5), round(float(std[i]), 5), mat.shape[0]])
        for i in range(len(rounds)):
            tidy.append(tag(dict(dataset=ds, model=model, fc_mode=fc, aggregation=agg,
                                 round=int(rounds[i]), mean=round(float(mean[i]), 5),
                                 std=round(float(std[i]), 5), n_seeds=mat.shape[0])))

        # plateau diagnostics
        final = mean[-1]
        frac = args.plateau_frac
        thresh = frac * final
        reach = next((int(rounds[i]) for i in range(len(mean)) if mean[i] >= thresh), None)
        # last-20-round slope (acc per round), and peak-vs-final gap
        w = min(20, len(mean))
        slope = float(np.polyfit(rounds[-w:], mean[-w:], 1)[0])
        peak = float(mean.max()); peak_round = int(rounds[int(mean.argmax())])
        plateau_rows.append(tag(dict(
            dataset=ds, model=model, fc_mode=fc, aggregation=agg, T=T,
            final_acc=round(final, 4), peak_acc=round(peak, 4), peak_round=peak_round,
            round_reaching_frac=reach, plateau_frac=frac,
            last20_slope_per_round=round(slope, 6),
            # crude verdict: converged if frac reached well before T and tail slope ~0
            converged_by_T=bool(reach is not None and reach <= 0.9 * T and abs(slope) < 1e-4),
        )))

    if tidy:
        with open(tidy_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(tidy[0].keys()))
            w.writeheader(); w.writerows(tidy)
        print(f"[write] {tidy_path}")

    if plateau_rows:
        ppath = os.path.join(args.out_dir, "plateau_check.csv")
        with open(ppath, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(plateau_rows[0].keys()))
            w.writeheader(); w.writerows(plateau_rows)
        print(f"[write] {ppath}")

    # --- TikZ/pgfplots figures: ONE per (dataset, model) -------------------
    # Per (dataset, model) because T differs between spdnet and eegnet even on the
    # same dataset -> different x-axis, can't share a figure. Each .tex is a
    # standalone compilable document AND \input-able (it uses \ifdefined guards),
    # with fullfc and localfc as two side-by-side pgfplots axes, aggregators
    # overlaid, mean line + shaded +-std band, and a dashed vertical line at T.
    if not args.no_tikz:
        tikz_dir = os.path.join(args.out_dir, "tikz")
        os.makedirs(tikz_dir, exist_ok=True)
        by_dm = defaultdict(list)
        for key in curve_data:
            by_dm[(key[0], key[1])].append(key)

        # a small fixed colour cycle so aggregators are consistent across figures
        agg_colour = {"projavg": "blue", "rlavg": "red!70!black",
                      "retavg": "green!55!black", "fedavg": "blue"}
        k = max(1, args.tikz_downsample)

        # participation-aware suffix so full/half figures never overwrite when a
        # user (unusually) points both at the same tikz dir; empty otherwise.
        psuffix = f"__{args.participation}" if args.participation else ""

        def _band_coords(rounds, lo, hi):
            # forward along lo, back along hi -> closed band for \fill
            fwd = " ".join(f"({int(rounds[i])},{lo[i]:.4f})" for i in range(0, len(rounds), k))
            bwd = " ".join(f"({int(rounds[i])},{hi[i]:.4f})" for i in range(len(rounds) - 1, -1, -k))
            return fwd + " " + bwd

        def _line_coords(rounds, y):
            return " ".join(f"({int(rounds[i])},{y[i]:.4f})" for i in range(0, len(rounds), k))

        for (ds, model), keys in sorted(by_dm.items()):
            # T is per (dataset,model): identical across this figure's cells
            T = curve_data[keys[0]]["T"]
            # y-range from all cells in this figure
            allmean = np.concatenate([curve_data[key]["mean"] for key in keys])
            allstd = np.concatenate([curve_data[key]["std"] for key in keys])
            ymin = max(0.0, float((allmean - allstd).min()) - 0.02)
            ymax = min(1.0, float((allmean + allstd).max()) + 0.02)

            ptitle = f" ({args.participation})" if args.participation else ""
            lines = []
            lines.append("% Auto-generated by collect_fl.py -- pooled global_test_acc convergence")
            lines.append(f"% dataset={ds} model={model}  T={T}  (T is per-model)"
                         + (f"  participation={args.participation}" if args.participation else ""))
            lines.append(r"% Standalone: `pdflatex this.tex`.  To \input into a paper, put")
            lines.append(r"%   \def\CollectFLnoPreamble{1}  BEFORE \input (preamble then skipped;")
            lines.append(r"%   ensure your paper loads pgfplots + \usepgfplotslibrary{fillbetween}).")
            lines.append(r"\ifdefined\CollectFLnoPreamble\else")
            lines.append(r"  \documentclass[tikz,border=3pt]{standalone}")
            lines.append(r"  \usepackage{pgfplots}\pgfplotsset{compat=1.17}")
            lines.append(r"  \usepgfplotslibrary{groupplots}")
            lines.append(r"  \usepgfplotslibrary{fillbetween}")
            lines.append(r"  \begin{document}")
            lines.append(r"\fi")
            lines.append(r"\begin{tikzpicture}")
            lines.append(r"\begin{groupplot}[")
            lines.append(r"  group style={group size=2 by 1, horizontal sep=1.6cm},")
            lines.append(r"  width=0.5\linewidth, height=6cm,")
            lines.append(f"  xmin=1, xmax={T}, ymin={ymin:.3f}, ymax={ymax:.3f},")
            lines.append(r"  xlabel={round}, grid=both, grid style={gray!20},")
            lines.append(r"  legend style={font=\scriptsize, at={(0.98,0.02)}, anchor=south east},")
            lines.append(r"  tick label style={font=\scriptsize}, label style={font=\small},")
            lines.append(r"  title style={font=\small},")
            lines.append(r"]")

            for fcmode, nice in (("fullfc", "full-FC"), ("localfc", "local-FC")):
                ds_tex = ds.replace("_", r"\_")
                lines.append(f"\\nextgroupplot[title={{{ds_tex}/{model}/{nice}{ptitle}}}, ylabel={{pooled global\\_test\\_acc}}]")
                cells_here = sorted(k2 for k2 in keys if k2[2] == fcmode)
                if not cells_here:
                    lines.append(r"  % (no complete runs for this fc-mode)")
                    continue
                for key in cells_here:
                    cd = curve_data[key]
                    agg = key[3]
                    col = agg_colour.get(agg, "black")
                    r_, m_, s_ = cd["rounds"], cd["mean"], cd["std"]
                    lo = np.clip(m_ - s_, 0, 1); hi = np.clip(m_ + s_, 0, 1)
                    # shaded std band (no legend entry)
                    lines.append(f"  \\fill[{col}, opacity=0.12] {_band_coords(r_, lo, hi)} -- cycle;")
                    # mean line
                    lines.append(f"  \\addplot[{col}, thick, mark=none] coordinates {{{_line_coords(r_, m_)}}};")
                    lines.append(f"  \\addlegendentry{{{agg} (n={cd['n_seeds']})}}")
                # dashed vertical line at the calibrated T
                lines.append(f"  \\draw[gray, dashed] (axis cs:{T},{ymin:.3f}) -- (axis cs:{T},{ymax:.3f})")
                lines.append(f"    node[above left, gray, font=\\scriptsize, pos=0.02] {{$T={T}$}};")

            lines.append(r"\end{groupplot}")
            lines.append(r"\end{tikzpicture}")
            lines.append(r"\ifdefined\CollectFLnoPreamble\else\end{document}\fi")

            tpath = os.path.join(tikz_dir, f"{ds}__{model}{psuffix}.tex")
            with open(tpath, "w") as f:
                f.write("\n".join(lines) + "\n")
            print(f"[tikz]  {tpath}")

        # a tiny master that \inputs every figure, for a one-shot compile
        master = os.path.join(tikz_dir, "all_figures.tex")
        with open(master, "w") as f:
            f.write(r"\documentclass[border=3pt]{standalone}" "\n")
            f.write(r"\usepackage{pgfplots}\pgfplotsset{compat=1.17}" "\n")
            f.write(r"\usepgfplotslibrary{groupplots}" "\n")
            f.write(r"\usepgfplotslibrary{fillbetween}" "\n")
            f.write(r"\def\CollectFLnoPreamble{1}% per-file preamble suppressed here" "\n")
            f.write(r"\begin{document}" "\n")
            for (ds, model) in sorted(by_dm):
                f.write(f"\\input{{{ds}__{model}{psuffix}.tex}}\\par\\bigskip\n")
            f.write(r"\end{document}" "\n")
        print(f"[tikz]  {master}  (\\input master; compile with pdflatex for all figures)")

    print("\nDone. Read completeness.txt first, then plateau_check.csv (converged_by_T),")
    print("then final_metrics.csv for the headline pooled global_test_acc mean+-std.")
    print("TikZ figures (one per dataset+model) under <out-dir>/tikz/ -- compilable standalone or \\input-able.")


if __name__ == "__main__":
    main()