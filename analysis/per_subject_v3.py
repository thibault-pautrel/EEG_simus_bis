#!/usr/bin/env python3
# file: analysis/per_subject_v3.py
"""
Per-subject test accuracy for the v3 campaign.

WHERE THE NUMBERS COME FROM.  One subject per client, so a client IS a subject.  Each
fl_results.json stores the test accuracy of every client at the LAST round in
`last_round_metrics.per_client_test_acc`, and the subject of every client in
`fl_info.client_subjects`, in the same order.  Nothing is recomputed: this is the same
round and the same model as the pooled number in the tables.  --report selected reads
the round selected on validation loss instead, as the tables do with the same flag.

POOLED IS NOT THE MEAN OF SUBJECTS.  The tables pool every test prediction; a subject with
more test trials weighs more.  The per-subject mean printed here weighs every subject
equally, so it can differ from the table by a point or so.  Both are legitimate; say which
one a sentence uses.

NO CENTRALISED COLUMN.  The centralised runner stores only pooled test metrics.  Its test
trials are the same as the federated ones, so a per-subject centralised column is
possible, but it needs the saved checkpoints re-evaluated per subject.

EEGNET.  Its BatchNorm belongs to the trunk: averaged in shared and FedPer, local in
local trunk.  The FedBN control is not read here, as in the tables.

    python3 analysis/per_subject_v3.py
    python3 analysis/per_subject_v3.py --datasets BNCI2014_001 --models eegnet
    python3 analysis/per_subject_v3.py --csv per_subject.csv --tex paper_tabs
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import re
import statistics as st
from typing import Dict, List, Optional, Tuple

ALL_DATASETS = ("BNCI2014_001", "Cho2017", "Weibo2014", "Schirrmeister2017")
DEFAULT_DATASETS = ("BNCI2014_001", "Cho2017", "Weibo2014")
DS_NAME = {"BNCI2014_001": "BNCI2014-001", "Cho2017": "Cho2017",
           "Weibo2014": "Weibo2014", "Schirrmeister2017": "Schirrmeister2017"}
MODELS = (("spdnet", "SPDNet"), ("eegnet", "EEGNet"))
ARMS = ("shared", "fedper", "localtrunk", "local", "shared_rnd")
FEDERATED = ("shared", "fedper", "localtrunk")
ARM_NAME = {"shared": "shared", "fedper": "FedPer", "localtrunk": "loc.trunk",
            "local": "local", "shared_rnd": "rnd trunk"}
ALIAS = {("eegnet_fedbn", "localtrunk"): "eegnet", ("eegnet_fedbn", "local"): "eegnet"}
PAIRS = (("fedper", "shared"), ("localtrunk", "shared"), ("localtrunk", "fedper"))

SEED = re.compile(r"/seed(\d+)/")

# subject -> seed -> accuracy (%)
Cell = Dict[str, Dict[int, float]]


def _load(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _subject_key(s) -> str:
    if isinstance(s, (list, tuple)):
        return "+".join(str(x) for x in s)
    return str(s)


def _sort_key(k: str):
    try:
        return (0, int(k.split("+")[0]))
    except ValueError:
        return (1, k)


def _per_client(d: dict, report: str):
    if report == "selected":
        return (d.get("final_metrics") or {}).get("per_client_test_acc")
    v = (d.get("last_round_metrics") or {}).get("per_client_test_acc")
    if isinstance(v, list):
        return v
    h = (d.get("round_history") or {}).get("per_client_test_acc")
    return h[-1] if isinstance(h, list) and h else None


REPORT = "last"


def read_cell(root: str, ds: str, model: str, arm: str) -> Cell:
    src = ALIAS.get((model, arm), model)
    out: Cell = collections.defaultdict(dict)
    for p in glob.glob(f"{root}/{ds}/{src}/{arm}/*/seed*/fl_results.json"):
        d = _load(p)
        m = SEED.search(p)
        if d is None or m is None:
            continue
        # The local baseline keeps its selected round; the federated arms follow --report.
        accs = _per_client(d, "selected" if arm == "local" else REPORT)
        subs = (d.get("fl_info") or {}).get("client_subjects")
        if not isinstance(accs, list) or not isinstance(subs, list) \
                or len(accs) != len(subs):
            continue
        for s, a in zip(subs, accs):
            if isinstance(a, (int, float)):
                out[_subject_key(s)][int(m.group(1))] = 100.0 * float(a)
    return dict(out)


def subject_means(cell: Cell) -> Dict[str, float]:
    return {s: st.mean(v.values()) for s, v in cell.items() if v}


def wins(a: Cell, b: Cell) -> Tuple[int, int, int]:
    """(subjects where a > b, ties, subjects compared), on seed-averaged accuracy."""
    ma, mb = subject_means(a), subject_means(b)
    common = set(ma) & set(mb)
    gt = sum(1 for s in common if ma[s] > mb[s] + 1e-9)
    eq = sum(1 for s in common if abs(ma[s] - mb[s]) <= 1e-9)
    return gt, eq, len(common)


def print_dataset(a, ds: str) -> None:
    for m, disp in MODELS:
        if m not in a.models:
            continue
        cells = {x: read_cell(a.root, ds, m, x) for x in ARMS}
        if not any(cells[x] for x in FEDERATED if (m, x) not in ALIAS):
            continue
        subjects = sorted({s for c in cells.values() for s in c}, key=_sort_key)
        present = [x for x in ARMS if cells[x]]
        print(f"\n=== {DS_NAME[ds]} / {disp} ===   mean ± sd over seeds, per subject")
        print(f"{'subject':>9}" + "".join(f"{ARM_NAME[x]:>13}" for x in present)
              + "   best federated")
        best_count = collections.Counter()
        for s in subjects:
            row = f"{s:>9}"
            for x in present:
                v = list(cells[x].get(s, {}).values())
                if not v:
                    row += f"{'--':>13}"
                else:
                    sd = st.stdev(v) if len(v) > 1 else 0.0
                    row += f"{st.mean(v):>8.1f}±{sd:<4.1f}"
            fed = {x: st.mean(cells[x][s].values()) for x in FEDERATED
                   if cells[x].get(s)}
            if fed:
                b = max(fed, key=fed.get)
                best_count[b] += 1
                row += f"   {ARM_NAME[b]}"
            print(row)
        row = f"{'mean':>9}"
        for x in present:
            mu = subject_means(cells[x])
            row += f"{st.mean(mu.values()):>13.1f}" if mu else f"{'--':>13}"
        print(row + "   (subjects weighted equally)")
        print("  best federated arm per subject: "
              + ", ".join(f"{ARM_NAME[k]} {v}" for k, v in best_count.most_common()))
        for x, y in PAIRS:
            if cells[x] and cells[y]:
                g, e, n = wins(cells[x], cells[y])
                print(f"  {ARM_NAME[x]} > {ARM_NAME[y]} on {g}/{n} subjects"
                      + (f" ({e} ties)" if e else ""))


def write_csv(a, path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "model", "arm", "subject", "seed", "test_acc",
                    "aliased_from"])
        for ds in a.datasets:
            for m, _ in MODELS:
                if m not in a.models:
                    continue
                for x in ARMS:
                    cell = read_cell(a.root, ds, m, x)
                    for s in sorted(cell, key=_sort_key):
                        for seed, acc in sorted(cell[s].items()):
                            w.writerow([ds, m, x, s, seed, f"{acc:.4f}",
                                        ALIAS.get((m, x), "")])
    print(f"wrote {path}")


def write_tex(a, outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    L = ["% generated by analysis/per_subject_v3.py -- do not edit by hand",
         "% number of subjects on which the first arm beats the second, on",
         "% seed-averaged per-subject test accuracy at the last round.",
         "\\begin{tabular}{@{}lccc@{}}",
         "\\toprule",
         " & FedPer $>$ shared & local trunk $>$ shared & local trunk $>$ FedPer \\\\"]
    for ds in a.datasets:
        rows = []
        for m, disp in MODELS:
            if m not in a.models:
                continue
            cells = {x: read_cell(a.root, ds, m, x) for x in FEDERATED}
            if not any(cells[x] for x in FEDERATED if (m, x) not in ALIAS):
                continue
            parts = []
            for x, y in PAIRS:
                if cells[x] and cells[y]:
                    g, _, n = wins(cells[x], cells[y])
                    parts.append(f"{g}/{n}")
                else:
                    parts.append("--")
            rows.append(disp + " & " + " & ".join(parts) + " \\\\")
        if rows:
            L.append("\\midrule")
            L.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{DS_NAME[ds]}}}}} \\\\")
            L += rows
    L += ["\\bottomrule", "\\end{tabular}"]
    path = os.path.join(outdir, "tab_subjects.tex")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {path}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="fl_final_v3")
    p.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS),
                   choices=list(ALL_DATASETS))
    p.add_argument("--models", nargs="+", default=[m for m, _ in MODELS],
                   choices=[m for m, _ in MODELS])
    p.add_argument("--report", default="last", choices=["last", "selected"],
                   help="last round (default) or round selected on validation loss")
    p.add_argument("--csv", default=None,
                   help="write every (dataset, model, arm, subject, seed) accuracy")
    p.add_argument("--tex", default=None,
                   help="write tab_subjects.tex (win counts) to this directory")
    a = p.parse_args()
    global REPORT
    REPORT = a.report

    if a.csv:
        write_csv(a, a.csv)
    if a.tex:
        write_tex(a, a.tex)
    if not a.csv and not a.tex:
        for ds in a.datasets:
            print_dataset(a, ds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())