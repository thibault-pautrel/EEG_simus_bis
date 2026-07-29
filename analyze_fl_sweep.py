#!/usr/bin/env python3
"""
analyze_fl_sweep.py -- read the DP-RFedProj tuning sweeps across datasets and models,
and judge whether clip-C / batch x lr x schedule tuning moves the needle. Works on
PARTIAL sweeps (runs still in flight) and auto-discovers every sweep beneath a base dir.

DISCOVERY
  Point --base at fl_runs (or any parent) and it finds every
      <dataset>/<model>/dp/eps<E>/[clipC<C>/]<cell>/<fc>/<agg>/seed<S>/fl_results.json
  grouping by (dataset, model, eps, clipC). Each such group is one "sweep" and is
  reported separately. --dataset / --model / --eps filter the discovered set.
  Alternatively --root points straight at one eps or clipC directory (old behaviour).

CELL TYPES
  clipC<val>      the clip-constant sweep      (B, lr, schedule pinned; C is the axis)
  tune_b<B>_lr<lr>[_cosine|_step]   the batch x lr x schedule sweep (C fixed by the path)
  When C is pinned via a clipC<val> PARENT dir, the tune cells sit under it and C is read
  from the path, not the cell name.

WHAT IT REPORTS  (per sweep)
  * PRIVACY INVARIANTS FIRST. A clip sweep is only interpretable if realized_eps is flat
    across C and sigma ~ C. A tune sweep must hold eps flat across cells. Checked and
    printed before any accuracy, because if the accounting moved the accuracy is moot.
  * final_metrics (LAST round) as the headline; selected_round alongside as a diagnostic
    (final << selected => peaked then decayed, the noise-starvation signature).
  * mean +/- std across the seeds THAT EXIST, with the seed count shown so partial cells
    are obvious. Per-B best (each batch at its own best lr/sched) for the fair comparison.
  * optional non-DP reference per (dataset, model) for the utility gap.

USAGE
  python analyze_fl_sweep.py --base ./fl_runs
  python analyze_fl_sweep.py --base ./fl_runs --dataset Cho2017 Weibo2014
  python analyze_fl_sweep.py --base ./fl_runs --model spdnet --csv out.csv
  python analyze_fl_sweep.py --root ./fl_runs/Cho2017/spdnet/dp/eps20.0/clipC1.0
  # non-DP baselines are auto-matched by <dataset>/<model>/nondp if present under --base
"""
from __future__ import annotations
import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict
from statistics import mean, pstdev


def load_results(path):
    with open(path) as f:
        return json.load(f)


_SWEEP_RE = re.compile(
    r"(?P<dataset>[^/]+)/(?P<model>[^/]+)/dp/eps(?P<eps>[^/]+)"
    r"(?:/clipC(?P<clip>[^/]+))?/(?P<cell>[^/]+)/fullfc/(?P<agg>[^/]+)/seed(?P<seed>[^/]+)"
    r"/fl_results\.json$")


def discover(base):
    """{(dataset, model, eps, clipC_or_None): {cell: {seed: results}}} under `base`."""
    sweeps = defaultdict(lambda: defaultdict(dict))
    pat = os.path.join(base, "**", "fullfc", "*", "seed*", "fl_results.json")
    for p in glob.glob(pat, recursive=True):
        norm = p.replace(os.sep, "/")
        m = _SWEEP_RE.search(norm)
        if not m:
            continue
        key = (m["dataset"], m["model"], m["eps"], m["clip"])
        try:
            sweeps[key][m["cell"]][m["seed"]] = load_results(p)
        except Exception as e:  # noqa: BLE001
            print(f"  WARN could not read {p}: {e}")
    return sweeps


def collect_root(root):
    """Old single-directory mode: everything one level under `root` (a cell dir)."""
    cells = defaultdict(dict)
    for p in glob.glob(os.path.join(root, "*", "fullfc", "*", "seed*", "fl_results.json")):
        parts = p.split(os.sep)
        cell, seed = parts[-5], parts[-2].replace("seed", "")
        try:
            cells[cell][seed] = load_results(p)
        except Exception as e:  # noqa: BLE001
            print(f"  WARN could not read {p}: {e}")
    return cells


def parse_clip_cell(name):
    m = re.fullmatch(r"clipC([0-9.]+|auto)", name)
    return None if not m else m.group(1)


def parse_tune_cell(name):
    m = re.fullmatch(r"tune_b(\d+)_lr([0-9.eE+-]+?)(_cosine|_step)?", name)
    if not m:
        return None
    return int(m.group(1)), float(m.group(2)), (m.group(3) or "_none")[1:]


def agg(seed_map, key_path):
    vals = []
    for _seed, res in sorted(seed_map.items()):
        d = res
        ok = True
        for k in key_path:
            if isinstance(d, dict) and k in d:
                d = d[k]
            else:
                ok = False
                break
        if ok and d is not None and not (isinstance(d, float) and math.isnan(d)):
            vals.append(float(d))
    if not vals:
        return None
    return (mean(vals), pstdev(vals) if len(vals) > 1 else 0.0, len(vals), vals)


def fmt(stat, pct=True):
    if stat is None:
        return "    --    "
    m, s, n, _ = stat
    body = f"{100*m:5.2f}\u00b1{100*s:4.2f}" if pct else f"{m:.4g}\u00b1{s:.2g}"
    return f"{body}({n})"          # trailing (n) = seeds present, so partial cells show


def dp_field(seed_map, field):
    for _s, res in sorted(seed_map.items()):
        b = res.get("dp_budget") or {}
        if field in b and b[field] is not None:
            return b[field]
    return None


def check_privacy_clip(cells):
    print("-" * 78)
    print(" PRIVACY INVARIANTS -- clip-C axis (check BEFORE reading accuracy)")
    print(f" {'C(req)':>8} {'C(used)':>9} {'sigma':>9} {'mu0':>8} {'eps':>8} "
          f"{'sigma/C':>9} {'certify':>9}")
    rows = []
    for cell, seed_map in cells.items():
        c_req = parse_clip_cell(cell)
        if c_req is None:
            continue
        C = dp_field(seed_map, "C"); sigma = dp_field(seed_map, "sigma")
        mu0 = dp_field(seed_map, "mu0"); eps = dp_field(seed_map, "realized_eps")
        cert = dp_field(seed_map, "certify")
        gap = cert.get("min_gap") if isinstance(cert, dict) else None
        ratio = (sigma / C) if (sigma and C) else float("nan")
        rows.append((float(c_req) if c_req != "auto" else float("inf"),
                     c_req, C, sigma, mu0, eps, ratio, gap))
    rows.sort(key=lambda r: r[0])
    eps_seen, ratio_seen = [], []
    for _k, c_req, C, sigma, mu0, eps, ratio, gap in rows:
        gp = "n/a" if gap is None else f"{gap:+.1e}"
        cs = "  --  " if C is None else f"{C:9.4g}"
        ss = "  --  " if sigma is None else f"{sigma:9.4g}"
        ms = "  --  " if mu0 is None else f"{mu0:8.4g}"
        es = "  --  " if eps is None else f"{eps:8.4g}"
        print(f" {c_req:>8} {cs} {ss} {ms} {es} {ratio:>9.4g} {gp:>9}")
        if eps is not None:
            eps_seen.append(eps)
        if not math.isnan(ratio):
            ratio_seen.append(ratio)
    ok = True
    if eps_seen:
        spread = max(eps_seen) - min(eps_seen)
        ok &= spread < 1e-3
        print(f" realized_eps spread across C: {spread:.2e}   "
              f"{'OK' if spread < 1e-3 else '*** FAIL: eps moves with C'}")
    if ratio_seen:
        rs = (max(ratio_seen) - min(ratio_seen)) / max(ratio_seen)
        ok &= rs < 1e-3
        print(f" sigma/C relative spread:       {rs:.2e}   "
              f"{'OK (sigma = C*s)' if rs < 1e-3 else '*** FAIL: sigma not linear in C'}")
    gaps = [r[7] for r in rows if r[7] is not None]
    if gaps:
        ok &= min(gaps) >= -1e-9
        print(f" min certify.min_gap:           {min(gaps):+.2e}   "
              f"{'OK' if min(gaps) >= -1e-9 else '*** FAIL: min_gap < 0'}")
    print(f" => clip axis is {'INTERPRETABLE' if ok else 'NOT trustworthy; fix accounting'}")
    return ok


def check_privacy_tune(cells, pinned_C):
    """eps must be flat across cells; sigma must depend on B only (C, T fixed)."""
    eps_seen, sig_by_B = [], defaultdict(list)
    clips = set()
    for cell, seed_map in cells.items():
        pt = parse_tune_cell(cell)
        if pt is None:
            continue
        B, _lr, _sched = pt
        eps = dp_field(seed_map, "realized_eps")
        sigma = dp_field(seed_map, "sigma")
        c = dp_field(seed_map, "C")
        if eps is not None:
            eps_seen.append(eps)
        if sigma is not None:
            sig_by_B[B].append(sigma)
        if c is not None:
            clips.add(round(float(c), 6))
    if not eps_seen:
        return
    print("-" * 78)
    print(" PRIVACY INVARIANTS -- batch x lr x schedule sweep")
    pin = pinned_C if pinned_C is not None else "(from path)"
    print(f" clip C in effect: {sorted(clips) or pin}   (should be a single value)")
    spread = max(eps_seen) - min(eps_seen)
    print(f" realized_eps spread across cells: {spread:.2e}   "
          f"{'OK' if spread < 1e-3 else '*** FAIL: eps varies'}")
    print(" sigma should depend on B only (lr / schedule must NOT move it):")
    for B in sorted(sig_by_B):
        v = sig_by_B[B]
        sp = max(v) - min(v)
        print(f"   B={B:<4} sigma={mean(v):.4g}  (spread {sp:.1e} across lr/sched)  "
              f"{'OK' if sp < 1e-6 else '*** varies within B'}")


FINAL_ACC = ("final_metrics", "global_test_acc")
FINAL_F1 = ("final_metrics", "global_test_f1")
SEL_ACC = ("selected_round", "global_test_acc")
SEL_ROUND = ("selected_round", "round")


def peak_decay_flag(final_stat, sel_stat):
    if final_stat is None or sel_stat is None:
        return ""
    margin = max(final_stat[1], 0.005)
    return "  <-- peaks then decays" if (sel_stat[0] - final_stat[0]) > margin else ""


def report_clip(cells, csv_rows, tag):
    rows = []
    for cell, seed_map in cells.items():
        c = parse_clip_cell(cell)
        if c is None:
            continue
        rows.append((float(c) if c != "auto" else float("inf"), c, seed_map))
    if not rows:
        return
    rows.sort(key=lambda r: r[0])
    print("-" * 78)
    print(" CLIP-C SWEEP  (B, lr, schedule pinned; C is the axis)  -- (n)=seeds present")
    print(f" {'C':>8} {'final acc':>15} {'final F1':>15} {'sel acc':>15} {'sel@rnd':>8}  note")
    best = None
    for _k, c, seed_map in rows:
        fa = agg(seed_map, FINAL_ACC); ff = agg(seed_map, FINAL_F1)
        sa = agg(seed_map, SEL_ACC); sr = agg(seed_map, SEL_ROUND)
        srn = "  --  " if sr is None else f"{sr[0]:6.0f}"
        print(f" {c:>8} {fmt(fa):>15} {fmt(ff):>15} {fmt(sa):>15} {srn:>8} "
              f"{peak_decay_flag(fa, sa)}")
        if fa is not None and (best is None or fa[0] > best[1]):
            best = (c, fa[0], fa[1])
        for metric, stat in (("final_acc", fa), ("final_f1", ff), ("sel_acc", sa)):
            if stat is not None:
                csv_rows.append((*tag, "clipC", c, "", "", metric, stat[0], stat[1], stat[2]))
    if best:
        print(f" best final acc: C={best[0]}  ->  {100*best[1]:.2f} +- {100*best[2]:.2f}")
    print(" READ: flat below the median-at-init, falling above -> heuristic ~ok. Still")
    print(" climbing as C drops -> median sits past the knee (a result). 'peaks then decays'")
    print(" on high-C rows is the noise-starvation signature.")


def report_tune(cells, csv_rows, tag):
    grid = {}
    for cell, seed_map in cells.items():
        pt = parse_tune_cell(cell)
        if pt is not None:
            grid[pt] = seed_map
    if not grid:
        return
    Bs = sorted({k[0] for k in grid})
    lrs = sorted({k[1] for k in grid})
    scheds = sorted({k[2] for k in grid})
    print("-" * 78)
    print(" BATCH x LR x SCHEDULE SWEEP  -- final test acc  (n)=seeds present")
    for sched in scheds:
        print(f"\n  schedule = {sched}")
        print("   " + " " * 9 + "".join(f"{('B='+str(B)):>18}" for B in Bs))
        for lr in lrs:
            line = []
            for B in Bs:
                sm = grid.get((B, lr, sched))
                stat = agg(sm, FINAL_ACC) if sm else None
                line.append(fmt(stat))
                if stat is not None:
                    csv_rows.append((*tag, "tune", "", B, lr, f"final_acc/{sched}",
                                     stat[0], stat[1], stat[2]))
            print(f"   lr={lr:<8.0e}" + "".join(f"{c:>18}" for c in line))
    best = None
    for (B, lr, sched), sm in grid.items():
        stat = agg(sm, FINAL_ACC)
        if stat and (best is None or stat[0] > best[3]):
            best = (B, lr, sched, stat[0], stat[1])
    if best:
        print(f"\n best final acc: B={best[0]} lr={best[1]:.0e} {best[2]}  ->  "
              f"{100*best[3]:.2f} +- {100*best[4]:.2f}")
    print(" per-B best (each batch at its OWN best lr/schedule -- the fair comparison):")
    for B in Bs:
        bb = None
        for (BB, lr, sched), sm in grid.items():
            if BB != B:
                continue
            stat = agg(sm, FINAL_ACC)
            if stat and (bb is None or stat[0] > bb[2]):
                bb = (lr, sched, stat[0], stat[1])
        if bb:
            print(f"   B={B:<4} -> {100*bb[2]:5.2f} +- {100*bb[3]:4.2f}  at lr={bb[0]:.0e} {bb[1]}")


def find_nondp_best(base, dataset, model):
    """Best non-DP final acc for this (dataset, model), if a nondp tree exists."""
    if not base:
        return None
    root = os.path.join(base, dataset, model, "nondp")
    if not os.path.isdir(root):
        return None
    best = None
    for p in glob.glob(os.path.join(root, "**", "fl_results.json"), recursive=True):
        try:
            res = load_results(p)
        except Exception:
            continue
        d = res
        for k in FINAL_ACC:
            d = d.get(k) if isinstance(d, dict) else None
        if isinstance(d, (int, float)) and (best is None or d > best):
            best = float(d)
    return best


def analyze_sweep(key, cells, csv_rows, base_for_nondp):
    dataset, model, eps, clip = key
    n_runs = sum(len(v) for v in cells.values())
    n_clip = sum(1 for c in cells if parse_clip_cell(c))
    n_tune = sum(1 for c in cells if parse_tune_cell(c))
    clip_tag = f" clipC{clip}" if clip else ""
    print("\n" + "=" * 78)
    print(f" {dataset} / {model} / eps{eps}{clip_tag}"
          f"   [{len(cells)} cells, {n_runs} runs: {n_clip} clip, {n_tune} tune]")
    print("=" * 78)

    tag = (dataset, model, eps, clip or "")
    if n_clip:
        check_privacy_clip(cells)
        report_clip(cells, csv_rows, tag)
    if n_tune:
        check_privacy_tune(cells, clip)
        report_tune(cells, csv_rows, tag)

    best = None
    for cell, seed_map in cells.items():
        if not (parse_clip_cell(cell) or parse_tune_cell(cell)):
            continue
        stat = agg(seed_map, FINAL_ACC)
        if stat and (best is None or stat[0] > best[0]):
            best = (stat[0], stat[1], cell)
    print("-" * 78)
    if best:
        line = f" BEST DP final acc: {100*best[0]:.2f} +- {100*best[1]:.2f}  ({best[2]})"
        ref = find_nondp_best(base_for_nondp, dataset, model)
        if ref is not None:
            line += f"   | non-DP {100*ref:.2f}, gap {100*(ref-best[0]):.2f} pts"
        print(line)
    else:
        print(" no completed runs yet in this sweep.")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--base", help="parent dir (e.g. ./fl_runs); auto-discovers all sweeps")
    g.add_argument("--root", help="single cell-parent dir (e.g. .../eps20.0/clipC1.0)")
    ap.add_argument("--dataset", nargs="*", default=None, help="filter (base mode)")
    ap.add_argument("--model", nargs="*", default=None, help="filter (base mode)")
    ap.add_argument("--eps", nargs="*", default=None, help="filter (base mode)")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    csv_rows = []

    if args.root:
        cells = collect_root(args.root)
        if not cells:
            print(f"no fl_results.json found under {args.root}")
            return
        parts = args.root.replace(os.sep, "/").rstrip("/").split("/")
        clip = next((p[5:] for p in parts if p.startswith("clipC")), None)
        eps = next((p[3:] for p in parts if p.startswith("eps")), "?")
        model = parts[-3] if len(parts) >= 3 else "?"
        dataset = parts[-4] if len(parts) >= 4 else "?"
        analyze_sweep((dataset, model, eps, clip), cells, csv_rows, None)
    else:
        sweeps = discover(args.base)
        if not sweeps:
            print(f"no sweeps found under {args.base}")
            return
        keys = sorted(sweeps, key=lambda k: tuple("" if x is None else str(x) for x in k))
        if args.dataset:
            keys = [k for k in keys if k[0] in set(args.dataset)]
        if args.model:
            keys = [k for k in keys if k[1] in set(args.model)]
        if args.eps:
            keys = [k for k in keys if k[2] in set(args.eps)]
        if not keys:
            print("no sweeps match the filters.")
            return
        print(f"discovered {len(keys)} sweep(s) under {args.base}:")
        for k in keys:
            n = sum(len(v) for v in sweeps[k].values())
            print(f"   {k[0]}/{k[1]}/eps{k[2]}"
                  f"{('/clipC'+k[3]) if k[3] else ''}  ({n} runs)")
        for k in keys:
            analyze_sweep(k, sweeps[k], csv_rows, args.base)

    if args.csv and csv_rows:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "model", "eps", "clipC", "sweep",
                        "C", "B", "lr", "metric", "mean", "std", "n_seeds"])
            w.writerows(csv_rows)
        print(f"\nwrote {len(csv_rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()