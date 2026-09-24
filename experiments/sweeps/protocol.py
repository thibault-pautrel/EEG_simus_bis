# file: experiments/sweeps/protocol.py
"""
DP-v3 campaign: every constant and every job, in one place.

make_jobs.py writes the Condor job list of a stage.  select_stage.py rebuilds the SAME list,
reads the results and writes the selection that later stages read.  Both call the
generators below, so they always agree on which runs form a stage.

Protocol, identical in every tier:
  * cosine schedule over the whole horizon, floor LR_MIN_RATIO * lr;
  * no plateau decay, no early stopping;
  * the LAST epoch (centralised) or round (federated) is evaluated;
  * selection on the mean over SWEEP_SEEDS of the last validation loss.

Stage order (each line needs the selections of the lines above it):
  central_sweep  (lr, B) per dataset and model, at T = CENTRAL_T_SWEEP
  central_T      T_cent per dataset and model, over CENTRAL_T_GRID
  fed_sweep      (lr, B) for ProjAvg and EEGNet without BN, at T = 2 T_cent
  fed_T          T_fed per dataset and architecture, over FED_T_FACTORS x T_cent
  fed_retavg     RetAvg lr, at full and half participation, B from ProjAvg
  priv_sweep     (lr, B) at eps = 20, T = T_fed
  priv_retavg    private RetAvg lr, at full and half participation
  final_central, final_fed, final_priv, final_prirfed   (10 seeds, no selection)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, Optional, Tuple

# ---------------------------------------------------------------------------- #
#  Paths
# ---------------------------------------------------------------------------- #
BASE = os.environ.get("DPV3_BASE", "/uds_data/listic/thibaultp/EEG_simus_bis")
ROOT = os.path.join(BASE, "results", "dp_v3")
SELECTED_DIR = os.path.join(ROOT, "selected")
JOBS_DIR = os.path.join(BASE, "condor", "dp_v3", "jobs")

# ---------------------------------------------------------------------------- #
#  Data, clients, architecture
# ---------------------------------------------------------------------------- #
DATASETS = ("BNCI2014_001", "Cho2017", "Weibo2014")

# 3 / 26 / 5 clients.  Half participation samples ceil(n/2) = 2 / 13 / 3 per round.
SUBJECTS_PER_CLIENT = {"BNCI2014_001": 3, "Cho2017": 2, "Weibo2014": 2}

# SPDNet (BiMap dimension d, ReEig floor), fixed from the previous centralised table.
SPDNET_ARCH = {"BNCI2014_001": (16, 8e-5), "Cho2017": (16, 6e-5), "Weibo2014": (20, 2e-5)}

# ---------------------------------------------------------------------------- #
#  Protocol constants
# ---------------------------------------------------------------------------- #
SWEEP_SEEDS = (11, 23, 37)                         # disjoint from FINAL_SEEDS
FINAL_SEEDS = (7, 42, 123, 400, 800, 1200, 1600, 2000, 2400, 2800)

LR_MIN_RATIO = 0.01
CLIP_C = 1.0
DELTA = 1e-5
EPS_SWEEP = 20.0
EPS_FINAL = (20.0, 10.0, 5.0)
EPS_PRIRFED = (20.0,)
PARTICIPATION = {"full": 1.0, "half": 0.5}

CENTRAL_MODELS = ("spdnet", "eegnet_bn", "eegnet_nobn")

# Federated arm -> (model, aggregation).  RLAvg inherits everything from ProjAvg.
# RetAvg inherits B and T from ProjAvg and has its own rate per participation level.
FED_ARMS = {
    "spdnet_projavg": ("spdnet", "projavg"),
    "spdnet_rlavg": ("spdnet", "rlavg"),
    "spdnet_retavg": ("spdnet", "retavg"),
    "eegnet_nobn_fedavg": ("eegnet_nobn", "fedavg"),
}
TUNED_ARMS = ("spdnet_projavg", "eegnet_nobn_fedavg")

# ---------------------------------------------------------------------------- #
#  Grids
# ---------------------------------------------------------------------------- #
CENTRAL_T_SWEEP = 300
CENTRAL_T_GRID = (200, 300, 400, 500)       # contains CENTRAL_T_SWEEP: runs are reused
# B = 16 added after the first pass: on BNCI2014_001, EEGNet without BN selected
# B = 32 with a gap of 4 SE to the best cell at larger B.  Added to both EEGNet
# variants so that they keep the same grid.
_EEG_CENTRAL = {"lr": (3e-4, 1e-3, 3e-3, 1e-2), "B": (16, 32, 64, 128)}
CENTRAL_GRID = {
    "spdnet": {"lr": (1e-3, 3e-3, 1e-2, 3e-2), "B": (16, 32, 64)},
    "eegnet_bn": _EEG_CENTRAL,
    "eegnet_nobn": _EEG_CENTRAL,
}

FED_T_SWEEP_FACTOR = 2.0
FED_T_FACTORS = (1.0, 1.5, 2.0, 3.0)        # contains FED_T_SWEEP_FACTOR: reused
FED_GRID = {
    "spdnet": {"lr": (1e-2, 3e-2, 6e-2, 1e-1, 2e-1), "B": (16, 32, 64, 128)},
    "eegnet_nobn": {"lr": (1e-3, 3e-3, 1e-2, 3e-2), "B": (32, 64, 128)},
}
RETAVG_LR = (6e-3, 1e-2, 1.5e-2, 2e-2, 3e-2, 6e-2)

# Under DP a larger B lowers the noise on the averaged gradient, so the grid goes
# higher.  A B above the smallest client makes the run fail (setup_dp refuses it), and
# select_stage.py then treats the cell as infeasible.
PRIV_GRID = {
    "spdnet": {"lr": (1e-2, 3e-2, 6e-2, 1e-1, 2e-1), "B": (32, 64, 128, 256)},
    "eegnet_nobn": {"lr": (1e-3, 3e-3, 1e-2, 3e-2), "B": (64, 128, 256)},
}
PRIV_RETAVG_LR = RETAVG_LR


# ---------------------------------------------------------------------------- #
#  Jobs
# ---------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Job:
    out: str
    entry: str                  # 'central' | 'fed'
    args: Tuple[str, ...]
    ds: str
    arm: str                    # centralised model or federated arm
    lr: float
    B: int
    T: int
    seed: int
    part: str = "central"       # 'central' | 'full' | 'half'
    eps: Optional[float] = None
    accounting: str = "ours"

    def line(self) -> str:
        return " ".join((self.out, self.entry) + self.args)


def _g(x: float) -> str:
    return f"{x:g}"


def _round10(x: float) -> int:
    return int(10 * round(x / 10.0))


def _model_args(model: str, ds: str) -> Tuple[str, ...]:
    if model == "spdnet":
        d, reeig = SPDNET_ARCH[ds]
        return ("--model", "spdnet", "--hidden-dim", str(d), "--epsilon", _g(reeig))
    norm = {"eegnet_bn": "batch", "eegnet_nobn": "none"}[model]
    return ("--model", "eegnet", "--eegnet-norm-type", norm)


def _common(ds: str, seed: int, lr: float, B: int) -> Tuple[str, ...]:
    return ("--dataset", ds, "--task", "all_classes", "--resample", "128",
            "--seed", str(seed), "--batch-size", str(B),
            "--learning-rate", _g(lr), "--lr-min", _g(lr * LR_MIN_RATIO),
            "--lr-schedule", "cosine", "--report", "last")


def central_job(ds: str, model: str, lr: float, B: int, T: int, seed: int) -> Job:
    out = os.path.join(ROOT, "central", ds, model, f"lr{_g(lr)}_B{B}_T{T}", f"seed{seed}")
    args = (_common(ds, seed, lr, B) + _model_args(model, ds)
            + ("--epochs", str(T), "--early-stopping-patience", "0",
               "--experiment-name", "dpv3_central"))
    return Job(out, "central", args, ds, model, lr, B, T, seed)


def fed_job(ds: str, arm: str, part: str, lr: float, B: int, T: int, seed: int,
            eps: Optional[float] = None, accounting: str = "ours") -> Job:
    model, agg = FED_ARMS[arm]
    tier = ["fed"] if eps is None else [
        "priv" if accounting == "ours" else "prirfed", f"eps{_g(eps)}"]
    out = os.path.join(ROOT, *tier, ds, arm, part, f"lr{_g(lr)}_B{B}_T{T}", f"seed{seed}")
    args = (_common(ds, seed, lr, B) + _model_args(model, ds)
            + ("--aggregation", agg,
               "--subjects-per-client", str(SUBJECTS_PER_CLIENT[ds]),
               "--rounds", str(T), "--local-epochs", "1",
               "--client-fraction", _g(PARTICIPATION[part]),
               "--early-stop-patience", "0",
               "--experiment-name", "dpv3_fed"))
    if eps is not None:
        args += ("--dp-enabled", "--dp-target-eps", _g(eps),
                 "--dp-target-delta", _g(DELTA), "--dp-clip-C", _g(CLIP_C),
                 "--dp-accounting", accounting)
    return Job(out, "fed", args, ds, arm, lr, B, T, seed, part, eps, accounting)


# ---------------------------------------------------------------------------- #
#  Selections written by select_stage.py
# ---------------------------------------------------------------------------- #
Selector = Callable[[str], Dict]


def selector() -> Selector:
    """Lazy, cached reader of <SELECTED_DIR>/<stage>.json."""
    cache: Dict[str, Dict] = {}

    def get(stage: str) -> Dict:
        if stage not in cache:
            path = os.path.join(SELECTED_DIR, f"{stage}.json")
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"{path} is missing: run  select_stage.py --stage {stage}  first.")
            with open(path) as f:
                cache[stage] = json.load(f)["selected"]
        return cache[stage]

    return get


def _t_cent(sel: Selector, ds: str, arm: str) -> int:
    return int(sel("central_T")[ds][FED_ARMS[arm][0]]["T"])


def _tuned(arm: str) -> str:
    return "spdnet_projavg" if arm.startswith("spdnet") else arm


def _t_fed(sel: Selector, ds: str, arm: str) -> int:
    return int(sel("fed_T")[ds][_tuned(arm)]["T"])


# ---------------------------------------------------------------------------- #
#  Stage generators
# ---------------------------------------------------------------------------- #
def g_central_sweep(sel: Selector) -> Iterator[Job]:
    for ds in DATASETS:
        for m in CENTRAL_MODELS:
            for lr in CENTRAL_GRID[m]["lr"]:
                for B in CENTRAL_GRID[m]["B"]:
                    for s in SWEEP_SEEDS:
                        yield central_job(ds, m, lr, B, CENTRAL_T_SWEEP, s)


def g_central_T(sel: Selector) -> Iterator[Job]:
    best = sel("central_sweep")
    for ds in DATASETS:
        for m in CENTRAL_MODELS:
            c = best[ds][m]
            for T in CENTRAL_T_GRID:
                for s in SWEEP_SEEDS:
                    yield central_job(ds, m, c["lr"], c["B"], T, s)


def g_fed_sweep(sel: Selector) -> Iterator[Job]:
    for ds in DATASETS:
        for arm in TUNED_ARMS:
            grid = FED_GRID[FED_ARMS[arm][0]]
            T = _round10(FED_T_SWEEP_FACTOR * _t_cent(sel, ds, arm))
            for lr in grid["lr"]:
                for B in grid["B"]:
                    for s in SWEEP_SEEDS:
                        yield fed_job(ds, arm, "full", lr, B, T, s)


def g_fed_T(sel: Selector) -> Iterator[Job]:
    best = sel("fed_sweep")
    for ds in DATASETS:
        for arm in TUNED_ARMS:
            c = best[ds][arm]
            for f in FED_T_FACTORS:
                T = _round10(f * _t_cent(sel, ds, arm))
                for s in SWEEP_SEEDS:
                    yield fed_job(ds, arm, "full", c["lr"], c["B"], T, s)


def g_fed_retavg(sel: Selector) -> Iterator[Job]:
    for ds in DATASETS:
        B = sel("fed_sweep")[ds]["spdnet_projavg"]["B"]
        T = _t_fed(sel, ds, "spdnet_retavg")
        for part in PARTICIPATION:
            for lr in RETAVG_LR:
                for s in SWEEP_SEEDS:
                    yield fed_job(ds, "spdnet_retavg", part, lr, B, T, s)


def g_priv_sweep(sel: Selector) -> Iterator[Job]:
    for ds in DATASETS:
        for arm in TUNED_ARMS:
            grid = PRIV_GRID[FED_ARMS[arm][0]]
            T = _t_fed(sel, ds, arm)
            for lr in grid["lr"]:
                for B in grid["B"]:
                    for s in SWEEP_SEEDS:
                        yield fed_job(ds, arm, "full", lr, B, T, s, eps=EPS_SWEEP)


def g_priv_retavg(sel: Selector) -> Iterator[Job]:
    for ds in DATASETS:
        B = sel("priv_sweep")[ds]["spdnet_projavg"]["B"]
        T = _t_fed(sel, ds, "spdnet_retavg")
        for part in PARTICIPATION:
            for lr in PRIV_RETAVG_LR:
                for s in SWEEP_SEEDS:
                    yield fed_job(ds, "spdnet_retavg", part, lr, B, T, s, eps=EPS_SWEEP)


def _arm_cfg(ds: str, arm: str, part: str, sweep: Dict, retavg: Dict) -> Tuple[float, int]:
    B = sweep[ds][_tuned(arm)]["B"]
    lr = retavg[ds][part]["lr"] if arm == "spdnet_retavg" else sweep[ds][_tuned(arm)]["lr"]
    return lr, B


def g_final_central(sel: Selector) -> Iterator[Job]:
    best, horizon = sel("central_sweep"), sel("central_T")
    for ds in DATASETS:
        for m in CENTRAL_MODELS:
            for s in FINAL_SEEDS:
                yield central_job(ds, m, best[ds][m]["lr"], best[ds][m]["B"],
                                  int(horizon[ds][m]["T"]), s)


def g_final_fed(sel: Selector) -> Iterator[Job]:
    sweep, ret = sel("fed_sweep"), sel("fed_retavg")
    for ds in DATASETS:
        for arm in FED_ARMS:
            for part in PARTICIPATION:
                lr, B = _arm_cfg(ds, arm, part, sweep, ret)
                for s in FINAL_SEEDS:
                    yield fed_job(ds, arm, part, lr, B, _t_fed(sel, ds, arm), s)


def g_final_priv(sel: Selector) -> Iterator[Job]:
    sweep, ret = sel("priv_sweep"), sel("priv_retavg")
    for eps in EPS_FINAL:
        for ds in DATASETS:
            for arm in FED_ARMS:
                for part in PARTICIPATION:
                    lr, B = _arm_cfg(ds, arm, part, sweep, ret)
                    for s in FINAL_SEEDS:
                        yield fed_job(ds, arm, part, lr, B, _t_fed(sel, ds, arm), s,
                                      eps=eps)


def g_final_prirfed(sel: Selector) -> Iterator[Job]:
    """RetAvg under PriRFed's accounting, with the private RetAvg rate inherited."""
    sweep, ret = sel("priv_sweep"), sel("priv_retavg")
    arm = "spdnet_retavg"
    for eps in EPS_PRIRFED:
        for ds in DATASETS:
            for part in PARTICIPATION:
                lr, B = _arm_cfg(ds, arm, part, sweep, ret)
                for s in FINAL_SEEDS:
                    yield fed_job(ds, arm, part, lr, B, _t_fed(sel, ds, arm), s,
                                  eps=eps, accounting="prirfed")


# stage -> (generator, selection rule or None)
STAGES = {
    "central_sweep": (g_central_sweep, "grid"),
    "central_T": (g_central_T, "T"),
    "fed_sweep": (g_fed_sweep, "grid"),
    "fed_T": (g_fed_T, "T"),
    "fed_retavg": (g_fed_retavg, "retavg"),
    "priv_sweep": (g_priv_sweep, "grid"),
    "priv_retavg": (g_priv_retavg, "retavg"),
    "final_central": (g_final_central, None),
    "final_fed": (g_final_fed, None),
    "final_priv": (g_final_priv, None),
    "final_prirfed": (g_final_prirfed, None),
}