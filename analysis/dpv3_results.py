# file: analysis/dpv3_results.py
"""
Shared reader for the DP-v3 final stages, used by make_tables_dpv3.py and
make_curves_dpv3.py.  Standard library only.

It rebuilds each final stage's job list with the campaign's own generators
(experiments/sweeps/protocol.py), so the figures and tables read exactly the runs the
campaign launched, and nothing else.
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.sweeps.protocol import (  # noqa: E402
    DATASETS, EPS_FINAL, EPS_PRIRFED, FINAL_SEEDS, STAGES, selector,
)

CHANCE = {"BNCI2014_001": 25.0, "Cho2017": 50.0, "Weibo2014": 100.0 / 7,
          "PhysionetMI": 25.0}
DS_LABEL = {"BNCI2014_001": "BNCI2014\\_001", "Cho2017": "Cho2017",
            "Weibo2014": "Weibo2014",
            "PhysionetMI": "PhysionetMI"}
N_SEEDS = len(FINAL_SEEDS)
RESULT_FILE = {"central": "centralized_results.json", "fed": "fl_results.json"}


def _load(job) -> Optional[dict]:
    path = os.path.join(job.out, RESULT_FILE[job.entry])
    if not os.path.exists(path):
        return None
    with open(path) as f:
        r = json.load(f)
    rule = r["training"].get("report_rule") if job.entry == "central" else r.get("report_rule")
    return r if rule == "last" else None


def run_record(job) -> Optional[dict]:
    """Test metrics (in %), per-step curve and sigma of one finished run, or None."""
    r = _load(job)
    if r is None:
        return None
    if job.entry == "central":
        m = r.get("test_metrics") or {}
        curve = r["training"].get("test_acc_history") or []
        acc, f1, sigma = m.get("accuracy"), m.get("f1_macro"), None
    else:
        m = r.get("final_metrics") or {}
        curve = (r.get("round_history") or {}).get("global_test_acc") or []
        acc, f1 = m.get("global_test_acc"), m.get("global_test_f1")
        sigma = (r.get("dp_budget") or {}).get("sigma")
    if acc is None:
        return None
    return {"acc": 100.0 * acc, "f1": 100.0 * f1 if f1 is not None else None,
            "curve": [100.0 * x for x in curve], "sigma": sigma}


def key_of(job) -> Tuple:
    """(dataset, arm, eps or None, accounting)."""
    return (job.ds, job.arm, job.eps, job.accounting)


def collect(stage: str, part: str = "full") -> Dict[Tuple, List[dict]]:
    """key -> list of run records of a final stage (finished runs only).

    Federated runs are kept for ONE participation level (`part`), so full and half
    participation never mix in a cell.  Centralised runs carry part='central' and are
    always kept.
    """
    gen, _ = STAGES[stage]
    out: Dict[Tuple, List[dict]] = defaultdict(list)
    try:
        jobs = list(gen(selector()))
    except (FileNotFoundError, KeyError) as e:
        # A selection the stage needs is missing, or predates the current protocol
        # (for instance a private selection written before per-eps tuning).  The
        # stage is then reported as empty, and its cells print as '---'.
        print(f"   ({stage}: not available yet -- {type(e).__name__}: {e})")
        return out
    for job in jobs:
        if job.entry == "fed" and job.part != part:
            continue
        rec = run_record(job)
        if rec is not None:
            out[key_of(job)].append(rec)
    return out


def mean_sd(values: List[float]) -> Tuple[float, float]:
    values = [v for v in values if v is not None]
    if not values:
        return float("nan"), float("nan")
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def collect_by_T(stage: str) -> Dict[Tuple, List[dict]]:
    """(dataset, arm, eps, T) -> run records, for a stage that varies the horizon."""
    gen, _ = STAGES[stage]
    out: Dict[Tuple, List[dict]] = defaultdict(list)
    try:
        jobs = list(gen(selector()))
    except (FileNotFoundError, KeyError) as e:
        print(f"   ({stage}: not available yet -- {type(e).__name__}: {e})")
        return out
    for job in jobs:
        rec = run_record(job)
        if rec is not None:
            out[(job.ds, job.arm, job.eps, job.T)].append(rec)
    return out