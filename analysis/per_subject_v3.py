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

TRAINING TRIALS PER CLIENT.  Every fl_results.json also stores the number of training
trials of each client, `fl_info.client_train_samples`, in the same order as the subjects.
--sizes prints it per dataset, the per-subject table shows it in its own column, and the
CSV carries it on every row.  The split depends on the seed, so the count is read over all
seeds and flagged when it varies.  Validation and test sizes are not stored per client.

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
    python3 analysis/per_subject_v3.py --sizes
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import os
import re
import statistics as st
from typing import Dict, List, Optional, Tuple

ALL_DATASETS = ("BNCI2014_001", "Weibo2014", "Cho2017", "Schirrmeister2017",
                "PhysionetMI")
DEFAULT_DATASETS = ALL_DATASETS
DS_NAME = {"BNCI2014_001": "BNCI2014-001", "Cho2017": "Cho2017",
           "Weibo2014": "Weibo2014", "Schirrmeister2017": "Schirrmeister2017",
           "PhysionetMI": "PhysionetMI"}
# The paper shows SPDNet and EEGNet; EEGNet without normalisation is a control, read only
# when asked for with --models.
MODELS = (("spdnet", "SPDNet"), ("eegnet", "EEGNet"),
          ("eegnet_nonorm", "EEGNet, no norm."))
ARMS = ("shared", "fedper", "localtrunk", "local", "shared_rnd")
FEDERATED = ("shared", "fedper", "localtrunk")
ARM_NAME = {"shared": "shared", "fedper": "FedPer", "localtrunk": "loc.trunk",
            "local": "local", "shared_rnd": "rnd trunk"}
ALIAS = {("eegnet_fedbn", "localtrunk"): "eegnet", ("eegnet_fedbn", "local"): "eegnet"}
PAIRS = (("fedper", "shared"), ("localtrunk", "shared"), ("localtrunk", "fedper"))
# Each federated configuration against the purely local baseline: does exchanging
# anything at all beat not exchanging anything, subject by subject?
PAIRS_LOCAL = (("shared", "local"), ("fedper", "local"), ("localtrunk", "local"))
DEFAULT_ARMS = ("shared", "fedper")
SELECTED = set(DEFAULT_ARMS)          # set from --arms in main()


def _keep(pairs):
    """The pairs whose two arms are both selected with --arms."""
    return tuple((x, y) for x, y in pairs if x in SELECTED and y in SELECTED)
TEX_NAME = {"shared": "Shared", "fedper": "Local head", "localtrunk": "Local trunk",
            "local": "Local only", "shared_rnd": "Random trunk"}
DS_SHORT = {"BNCI2014_001": "BNCI", "Cho2017": "Cho", "Weibo2014": "Weibo",
            "Schirrmeister2017": "Schirr.", "PhysionetMI": "Physio"}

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
LOCAL_REPORT = "last"


def read_cell(root: str, ds: str, model: str, arm: str) -> Cell:
    src = ALIAS.get((model, arm), model)
    out: Cell = collections.defaultdict(dict)
    for p in glob.glob(f"{root}/{ds}/{src}/{arm}/*/seed*/fl_results.json"):
        d = _load(p)
        m = SEED.search(p)
        if d is None or m is None:
            continue
        # --local-report sets the point read for local only; the other arms follow --report.
        accs = _per_client(d, LOCAL_REPORT if arm == "local" else REPORT)
        subs = (d.get("fl_info") or {}).get("client_subjects")
        if not isinstance(accs, list) or not isinstance(subs, list) \
                or len(accs) != len(subs):
            continue
        for s, a in zip(subs, accs):
            if isinstance(a, (int, float)):
                out[_subject_key(s)][int(m.group(1))] = 100.0 * float(a)
    return dict(out)


def train_sizes(root: str, ds: str) -> Dict[str, List[int]]:
    """subject -> training-trial counts seen over every campaign run of the dataset.

    Read from all models and arms, since the split does not depend on either: a subject
    whose count differs across runs is flagged, which would mean the split moved.
    Sweep, archive and scarce-data (_cap) directories are skipped.
    """
    out: Dict[str, set] = collections.defaultdict(set)
    for m, _ in MODELS:
        for arm in ARMS:
            for p in glob.glob(f"{root}/{ds}/{m}/{arm}/*/seed*/fl_results.json"):
                d = _load(p)
                if d is None:
                    continue
                info = d.get("fl_info") or {}
                subs, sizes = info.get("client_subjects"), info.get("client_train_samples")
                if not isinstance(subs, list) or not isinstance(sizes, list) \
                        or len(subs) != len(sizes):
                    continue
                for sub, n in zip(subs, sizes):
                    if isinstance(n, (int, float)):
                        out[_subject_key(sub)].add(int(n))
    return {k: sorted(v) for k, v in out.items()}


def _size_str(v: List[int]) -> str:
    if not v:
        return "--"
    return str(v[0]) if len(v) == 1 else f"{v[0]}-{v[-1]}"


def print_sizes(a) -> None:
    for ds in a.datasets:
        sizes = train_sizes(a.root, ds)
        if not sizes:
            print(f"\n=== {DS_NAME[ds]} ===  no fl_info.client_train_samples found")
            continue
        subjects = sorted(sizes, key=_sort_key)
        flat = [x for s in subjects for x in sizes[s]]
        print(f"\n=== {DS_NAME[ds]} ===  training trials per client "
              f"({len(subjects)} clients)")
        for i in range(0, len(subjects), 8):
            chunk = subjects[i:i + 8]
            print("  " + "  ".join(f"S{s}: {_size_str(sizes[s]):>7}" for s in chunk))
        per = [st.mean(sizes[s]) for s in subjects]
        print(f"  min {min(flat)}  median {st.median(per):.0f}  max {max(flat)}  "
              f"total {sum(per):.0f}")
        moving = [s for s in subjects if len(sizes[s]) > 1]
        if moving:
            print(f"  (varies with the seed for {len(moving)} subject(s): the split is "
                  "drawn at random over all subjects pooled, once per seed)")


def subject_means(cell: Cell) -> Dict[str, float]:
    return {s: st.mean(v.values()) for s, v in cell.items() if v}


def sign_test(k: int, n: int) -> float:
    """Two-sided exact sign test: chance of a split at least this uneven if each subject
    were a fair coin.  n excludes ties."""
    if n <= 0:
        return float("nan")
    lo = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n)


def fmt_p(p: float) -> str:
    if p != p:
        return "--"
    return "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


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
        cells = {x: (read_cell(a.root, ds, m, x) if x in SELECTED else {})
                 for x in ARMS}
        if not any(cells[x] for x in FEDERATED if (m, x) not in ALIAS):
            continue
        subjects = sorted({s for c in cells.values() for s in c}, key=_sort_key)
        present = [x for x in ARMS if cells[x]]
        sizes = train_sizes(a.root, ds)
        print(f"\n=== {DS_NAME[ds]} / {disp} ===   mean ± sd over seeds, per subject")
        print(f"{'subject':>9}{'n_train':>9}" + "".join(f"{ARM_NAME[x]:>13}" for x in present)
              + "   best federated")
        best_count = collections.Counter()
        for s in subjects:
            row = f"{s:>9}{_size_str(sizes.get(s, [])):>9}"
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
        row = f"{'mean':>9}{'':>9}"
        for x in present:
            mu = subject_means(cells[x])
            row += f"{st.mean(mu.values()):>13.1f}" if mu else f"{'--':>13}"
        print(row + "   (subjects weighted equally)")
        print("  best federated arm per subject: "
              + ", ".join(f"{ARM_NAME[k]} {v}" for k, v in best_count.most_common()))
        for x, y in _keep(PAIRS + PAIRS_LOCAL):
            if cells[x] and cells[y]:
                g, e, n = wins(cells[x], cells[y])
                p = sign_test(g, n - e)
                print(f"  {ARM_NAME[x]} > {ARM_NAME[y]} on {g}/{n} subjects"
                      + (f" ({e} ties)" if e else "") + f"   sign test p={fmt_p(p)}")


def write_csv(a, path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "model", "arm", "subject", "seed", "test_acc",
                    "train_trials", "aliased_from"])
        for ds in a.datasets:
            sizes = train_sizes(a.root, ds)
            for m, _ in MODELS:
                if m not in a.models:
                    continue
                for x in ARMS:
                    cell = read_cell(a.root, ds, m, x)
                    for s in sorted(cell, key=_sort_key):
                        for seed, acc in sorted(cell[s].items()):
                            w.writerow([ds, m, x, s, seed, f"{acc:.4f}",
                                        _size_str(sizes.get(s, [])),
                                        ALIAS.get((m, x), "")])
    print(f"wrote {path}")


def write_tex(a, outdir: str) -> None:
    """tab_subjects.tex: comparisons as rows, (dataset, model) as columns.

    Each cell is the number of subjects on which the first configuration beats the
    second, with the two-sided sign-test p-value as a subscript, bold when p < 0.05.
    """
    os.makedirs(outdir, exist_ok=True)
    models = [(m, d) for m, d in MODELS if m in a.models]
    cols = [(ds, m) for ds in a.datasets for m, _ in models]
    cache = {(ds, m, x): read_cell(a.root, ds, m, x)
             for ds, m in cols for x in ("shared", "fedper", "localtrunk", "local")}

    def cell(ds, m, x, y):
        cx, cy = cache[(ds, m, x)], cache[(ds, m, y)]
        if not cx or not cy:
            return "--", None
        g, e, n = wins(cx, cy)
        p = sign_test(g, n - e)
        body = f"\\mathbf{{{g}}}" if p == p and p < 0.05 else f"{g}"
        return f"${body}_{{{fmt_p(p)}}}$", n

    n_subj = {}
    rows = []
    for block in (_keep(PAIRS), _keep(PAIRS_LOCAL)):
        if not block:
            continue
        rows.append(None)                                 # a rule between the blocks
        for x, y in block:
            parts = []
            for ds, m in cols:
                c, n = cell(ds, m, x, y)
                parts.append(c)
                if n:
                    n_subj[ds] = n
            rows.append(f"{TEX_NAME[x]} $>$ {TEX_NAME[y]} & " + " & ".join(parts)
                        + " \\\\")

    k = len(models)
    L = ["% generated by analysis/per_subject_v3.py -- do not edit by hand",
         "% subjects on which the first configuration beats the second, on",
         f"% seed-averaged per-subject test accuracy; federated arms at the {REPORT}"
         f" round, local only at the {LOCAL_REPORT} round.  Subscript: two-sided",
         "% sign-test p-value; bold: p < 0.05.",
         "\\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}",
         "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{DS_SHORT[ds]} "
                            f"($n{{=}}{n_subj.get(ds, '?')}$)}}" for ds in a.datasets)
         + " \\\\"]
    rules = []
    for i, _ in enumerate(a.datasets):
        lo, hi = 2 + i * k, 1 + (i + 1) * k
        rules.append(f"\\cmidrule({'lr' if i + 1 < len(a.datasets) else 'l'})"
                     f"{{{lo}-{hi}}}")
    L.append("".join(rules))
    L.append(" & " + " & ".join(d for _ in a.datasets for _, d in models) + " \\\\")
    for r in rows:
        L.append("\\midrule" if r is None else r)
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
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), choices=list(ARMS),
                   help="configurations to read and compare; the default is the paper's, "
                        "shared and local head")
    p.add_argument("--models", nargs="+", default=["spdnet", "eegnet"],
                   choices=[m for m, _ in MODELS])
    p.add_argument("--report", default="last", choices=["last", "selected"],
                   help="last round (default) or round selected on validation loss")
    p.add_argument("--local-report", default="last", choices=["last", "selected"],
                   help="point read for the local-only baseline. 'last' (default) is the "
                        "rule of every federated run and of the results table")
    p.add_argument("--csv", default=None,
                   help="write every (dataset, model, arm, subject, seed) accuracy")
    p.add_argument("--sizes", action="store_true",
                   help="print the number of training trials of every client")
    p.add_argument("--tex", default=None,
                   help="write tab_subjects.tex (win counts) to this directory")
    a = p.parse_args()
    global REPORT, LOCAL_REPORT, SELECTED
    REPORT = a.report
    LOCAL_REPORT = a.local_report
    SELECTED = set(a.arms)

    if a.sizes:
        print_sizes(a)
        return 0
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