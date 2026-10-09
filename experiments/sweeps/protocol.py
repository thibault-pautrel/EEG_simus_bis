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
  * selection on the mean over SWEEP_SEEDS of the last validation accuracy
    (SELECTION_METRIC).

Stage order (each line needs the selections of the lines above it):
  central_sweep  (lr, B) per dataset and model, at T = CENTRAL_T_SWEEP
  central_T      T_cent per dataset and model, over CENTRAL_T_GRID
  central_recheck  lr re-checked at T_cent, where T_cent is far from CENTRAL_T_SWEEP
  fed_sweep      (lr, B) for ProjAvg and EEGNet without BN, at T = 2 T_cent
  fed_T          T_fed per dataset and architecture, over FED_T_FACTORS x T_cent
  fed_recheck    lr re-checked at T_fed, where T_fed is far from the fed sweep horizon
  fed_retavg     RetAvg lr, at full and half participation, B from ProjAvg
  priv_sweep     (lr, B) at every eps of EPS_TUNE, T = T_fed
  priv_retavg    private RetAvg lr at every eps, B from the private ProjAvg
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
DATASETS = ("BNCI2014_001", "Cho2017", "Weibo2014", "PhysionetMI")
# DPV3_DATASETS restricts every stage, job list and table to a subset, for instance
# while one dataset is still being tuned:  DPV3_DATASETS=BNCI2014_001,Cho2017,Weibo2014
if os.environ.get("DPV3_DATASETS"):
    DATASETS = tuple(d.strip() for d in os.environ["DPV3_DATASETS"].split(",") if d.strip())

# 3 / 26 / 5 clients.  Half participation samples ceil(n/2) = 2 / 13 / 3 per round.
# PhysionetMI: 106 subjects, about 67 training trials each, grouped two by two into
# 53 clients of 121 to 149 training trials.
SUBJECTS_PER_CLIENT = {"BNCI2014_001": 3, "Cho2017": 2, "Weibo2014": 2, "PhysionetMI": 2}

# SPDNet (BiMap dimension d, ReEig floor), fixed from the previous centralised table.
# PhysionetMI: d = 16 as for Cho2017 (64 channels as well); SPDNet then has 1 572
# parameters, against 2 900 for EEGNet.  ReEig floor calibrated earlier by the same rule
# (15th percentile of the trace-normalized spectra).
SPDNET_ARCH = {"BNCI2014_001": (16, 8e-5), "Cho2017": (16, 6e-5), "Weibo2014": (20, 2e-5),
               "PhysionetMI": (16, 6e-5)}

# Batch sizes replacing the federated and private grids of a dataset whose clients are
# small.  A private batch must not exceed the smallest client (m_star is about 121 on
# PhysionetMI), so the grid stops at 96 and goes down to 16 instead.
B_GRID_OVERRIDE = {"PhysionetMI": (16, 32, 64, 96)}

# ---------------------------------------------------------------------------- #
#  Protocol constants
# ---------------------------------------------------------------------------- #
SWEEP_SEEDS = (11, 23, 37)                         # disjoint from FINAL_SEEDS
FINAL_SEEDS = (7, 42, 123, 400, 800, 1200, 1600, 2000, 2400, 2800)

# Validation metric every selection stage ranks on (last iterate).  Accuracy: under DP
# the loss rewards near-uniform predictions (loss close to ln K) and no longer tracks
# the accuracy, so it is used for every tier, to keep the protocol symmetric.
SELECTION_METRIC = "val_acc"

LR_MIN_RATIO = 0.01
CLIP_C = 1.0
DELTA = 1e-5
EPS_SWEEP = 20.0
EPS_FINAL = (20.0, 10.0, 5.0)
EPS_PRIRFED = (20.0,)
# (lr, B) of the private arms, and the private RetAvg rate, are tuned at EVERY budget.
EPS_TUNE = EPS_FINAL
assert set(EPS_PRIRFED) <= set(EPS_TUNE), "PriRFed inherits a rate tuned at its eps"
# Half participation: no re-tuning of T, nor of (lr, B) for ProjAvg, RLAvg and EEGNet,
# which inherit the full-participation choices.  Only RetAvg gets its own rate per
# level (fed_retavg, priv_retavg), because its feasible range depends on the drift.
PARTICIPATION = {"full": 1.0, "half": 0.5}
# Arms run at half participation.  Lean design: the two tuned arms only, which inherit
# everything from full participation, so half participation needs no new sweep.  Add
# "spdnet_retavg" (and its rlavg sibling if wanted) to bring in the RetAvg rate sweeps
# at half participation and the PriRFed comparison.
HALF_ARMS = ("spdnet_projavg", "eegnet_nobn_fedavg")


def parts_for(arm: str) -> Tuple[str, ...]:
    """Participation levels an arm is run at."""
    return tuple(p for p in PARTICIPATION if p == "full" or arm in HALF_ARMS)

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
# 700 added after the first pass: on BNCI2014_001 (EEGNet BN) and Weibo2014 (both
# EEGNet variants) the loss still decreased at T = 500.  Added for every group so that
# all groups share the same grid.
CENTRAL_T_GRID = (200, 300, 400, 500, 700)  # contains CENTRAL_T_SWEEP: runs are reused
# Horizons added for a single group, when its best mean is still at the largest
# horizon of the common grid.  Second pass: EEGNet BN on BNCI2014_001 (still
# decreasing at 700) and on Weibo2014 (best mean at 700, flat from 500).
CENTRAL_T_EXTRA = {
    ("BNCI2014_001", "eegnet_bn"): (1000,),
    ("Weibo2014", "eegnet_bn"): (1000,),
}
# B = 16 added after the first pass: on BNCI2014_001, EEGNet without BN selected
# B = 32 with a gap of 4 SE to the best cell at larger B.  Added to both EEGNet
# variants so that they keep the same grid.
_EEG_CENTRAL = {"lr": (3e-4, 1e-3, 3e-3, 1e-2), "B": (16, 32, 64, 128)}
CENTRAL_GRID = {
    "spdnet": {"lr": (1e-3, 3e-3, 1e-2, 3e-2), "B": (16, 32, 64)},
    "eegnet_bn": _EEG_CENTRAL,
    "eegnet_nobn": _EEG_CENTRAL,
}

# Grid values added for a single (dataset, model), when its selected cell sits at the
# edge with a real trend (gap > 1 SE).  The cells are the full product of the extended
# rate and batch lists, so the group keeps a rectangular grid.  Pass on accuracy:
# Cho2017 SPDNet selected (3e-2, 16), with gaps of 1.8 SE on lr and 2.0 SE on B.
CENTRAL_GRID_EXTRA = {
    ("Cho2017", "spdnet"): {"lr": (1e-1,), "B": (8,)},
}

FED_T_SWEEP_FACTOR = 2.0
FED_T_FACTORS = (1.0, 1.5, 2.0, 3.0)        # contains FED_T_SWEEP_FACTOR: reused
# Horizons (absolute, in rounds) added for a single group, when its best mean is still
# at the largest horizon of its grid.  First pass: five of six groups were still
# decreasing at 3 T_cent.  Two horizons are added at once to save a pass.
FED_T_EXTRA = {
    ("BNCI2014_001", "eegnet_nobn_fedavg"): (1200, 1800),
    ("Cho2017", "eegnet_nobn_fedavg"): (900, 1200),
    ("Cho2017", "spdnet_projavg"): (900, 1200),
    ("Weibo2014", "eegnet_nobn_fedavg"): (1800, 2400),
    ("Weibo2014", "spdnet_projavg"): (900, 1200),
}
# 1e-3 and 3e-3 added to SPDNet after the first pass: on Weibo2014 ProjAvg selected
# lr = 1e-2, the lowest rate, with a gap of 2 SE, and the loss decreased with the rate
# on every batch size.  Two rates are added at once, so that one more pass suffices.
FED_GRID = {
    "spdnet": {"lr": (1e-3, 3e-3, 1e-2, 3e-2, 6e-2, 1e-1, 2e-1), "B": (16, 32, 64, 128)},
    "eegnet_nobn": {"lr": (1e-3, 3e-3, 1e-2, 3e-2), "B": (32, 64, 128)},
}
# Extended downward with FED_GRID: RetAvg inherits B from ProjAvg, and its rate grid
# must cover the range where ProjAvg now finds its optimum.  Low rates never leave the
# domain of the inverse retraction, so they are always feasible.
# Same mechanism as CENTRAL_GRID_EXTRA, for the federated (lr, B) sweep.  Pass on
# accuracy: Cho2017 ProjAvg selected B = 16, the smallest batch, with a gap of 4.5 SE.
FED_GRID_EXTRA = {
    ("Cho2017", "spdnet_projavg"): {"B": (8,)},
}

RETAVG_LR = (1e-3, 3e-3, 6e-3, 1e-2, 1.5e-2, 2e-2, 3e-2, 6e-2)

# Under DP a larger B lowers the noise on the averaged gradient, so the grid goes
# higher.  A B above the smallest client makes the run fail (setup_dp refuses it), and
# select_stage.py then treats the cell as infeasible.
PRIV_GRID = {
    # Aligned on the non-private result: ProjAvg found its optimum at 3e-3 to 3e-2, so
    # the private grid starts at 1e-3.  2e-1 is dropped: it lost on every dataset
    # without noise, and the noise only penalises large steps further.
    # 2e-1 added back after the switch to accuracy: on Cho2017 the best cell sat at
    # 1e-1, the top of the grid, with a gap of 1.4 SE.
    "spdnet": {"lr": (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 2e-1), "B": (32, 64, 128, 256)},
    "eegnet_nobn": {"lr": (1e-3, 3e-3, 1e-2, 3e-2), "B": (64, 128, 256)},
}
# Extended upward after the switch to accuracy: on Cho2017 and Weibo2014 the best rate
# sat at 6e-2, the top of the grid.  Rates past the feasible range simply fail and are
# excluded as infeasible.
PRIV_RETAVG_LR = RETAVG_LR + (1e-1, 2e-1)
# Per-dataset extension of the private RetAvg rates, applied to every eps.  Cho2017 at
# eps = 10 selected 2e-1, the top of the grid, with a gap of 2.5 SE (B = 256 there, so
# few local steps and little drift).  At the other budgets 2e-1 is already infeasible:
# 5e-1 will fail there quickly and be excluded.
PRIV_RETAVG_LR_EXTRA = {"Cho2017": (5e-1,)}

# Batch sizes added for a single group, when its selected B sits at the edge of the
# common grid with a real trend (gap > 1 SE).  First pass: both arms on Weibo2014
# selected B = 256.  512 is below the smallest Weibo client (m_star = 815).
#
# Second pass, on accuracy with per-eps tuning: groups with a real trend at the edge
# (gap > 1 SE) at one budget or more.  An extension applies to every eps, so that the
# grid stays identical across budgets.  Cho2017 EEGNet is left as is: every cell sits
# at chance (50 to 51 %), and its "trends" are noise.
PRIV_B_EXTRA = {
    ("Weibo2014", "spdnet_projavg"): (512, 16),
    ("Weibo2014", "eegnet_nobn_fedavg"): (512, 32),
    ("BNCI2014_001", "spdnet_projavg"): (512,),
    # Third pass: B = 32 still at the edge on BNCI2014_001 (1.7 and 1.5 SE at eps = 10
    # and 20).  EEGNet is the competitor: it gets the same treatment as SPDNet.
    ("BNCI2014_001", "eegnet_nobn_fedavg"): (32, 16),
}
PRIV_LR_EXTRA = {
    ("Cho2017", "spdnet_projavg"): (5e-1,),
}

# Re-check of the rate at the selected horizon.  (lr, B) is swept at one horizon and T
# is then calibrated at that (lr, B).  When the selected T is far from the sweep
# horizon, the rate may no longer be optimal.  Outside this ratio range, the two grid
# neighbours of the selected rate are run at the selected T (same B, sweep seeds).  A
# neighbour replaces the selected rate only if it beats it by more than one standard
# error of the selected cell.  One pass only: T is not re-calibrated afterwards.
RECHECK_RATIO = (2.0 / 3.0, 3.0 / 2.0)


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
        if reeig is None:
            raise ValueError(f"SPDNet ReEig floor of {ds} is not calibrated: run "
                             "experiments/sweeps/calibrate_reeig.py and set it in "
                             "SPDNET_ARCH")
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


def ekey(name: str, eps: Optional[float]) -> str:
    """Key of a selection entry: the arm (or participation level), suffixed by the
    budget for the private stages, which are tuned at every eps."""
    return name if eps is None else f"{name}|eps{_g(eps)}"


def _t_cent(sel: Selector, ds: str, arm: str) -> int:
    return int(sel("central_T")[ds][FED_ARMS[arm][0]]["T"])


def _tuned(arm: str) -> str:
    return "spdnet_projavg" if arm.startswith("spdnet") else arm


def _t_fed(sel: Selector, ds: str, arm: str) -> int:
    return int(sel("fed_T")[ds][_tuned(arm)]["T"])


def needs_recheck(T_sel: int, T_sweep: int) -> bool:
    r = T_sel / T_sweep
    return r < RECHECK_RATIO[0] - 1e-9 or r > RECHECK_RATIO[1] + 1e-9


def lr_neighbours(grid, lr: float) -> Tuple[float, ...]:
    """The rates adjacent to `lr` in `grid` (one or two of them)."""
    grid = tuple(sorted(grid))
    i = min(range(len(grid)), key=lambda k: abs(grid[k] - lr))
    return tuple(grid[k] for k in (i - 1, i + 1) if 0 <= k < len(grid))


# ---------------------------------------------------------------------------- #
#  Stage generators
# ---------------------------------------------------------------------------- #
def g_central_sweep(sel: Selector) -> Iterator[Job]:
    for ds in DATASETS:
        for m in CENTRAL_MODELS:
            extra = CENTRAL_GRID_EXTRA.get((ds, m), {})
            lrs = tuple(CENTRAL_GRID[m]["lr"]) + tuple(extra.get("lr", ()))
            bss = tuple(CENTRAL_GRID[m]["B"]) + tuple(extra.get("B", ()))
            for lr in lrs:
                for B in bss:
                    for s in SWEEP_SEEDS:
                        yield central_job(ds, m, lr, B, CENTRAL_T_SWEEP, s)


def g_central_T(sel: Selector) -> Iterator[Job]:
    best = sel("central_sweep")
    for ds in DATASETS:
        for m in CENTRAL_MODELS:
            c = best[ds][m]
            for T in sorted(set(CENTRAL_T_GRID + CENTRAL_T_EXTRA.get((ds, m), ()))):
                for s in SWEEP_SEEDS:
                    yield central_job(ds, m, c["lr"], c["B"], T, s)


def g_central_recheck(sel: Selector) -> Iterator[Job]:
    best, horizon = sel("central_sweep"), sel("central_T")
    for ds in DATASETS:
        for m in CENTRAL_MODELS:
            T = int(horizon[ds][m]["T"])
            if not needs_recheck(T, CENTRAL_T_SWEEP):
                continue
            c = best[ds][m]
            for lr in (c["lr"],) + lr_neighbours(CENTRAL_GRID[m]["lr"], c["lr"]):
                for s in SWEEP_SEEDS:
                    yield central_job(ds, m, lr, c["B"], T, s)


def g_fed_sweep(sel: Selector) -> Iterator[Job]:
    for ds in DATASETS:
        for arm in TUNED_ARMS:
            grid = FED_GRID[FED_ARMS[arm][0]]
            extra = FED_GRID_EXTRA.get((ds, arm), {})
            T = _round10(FED_T_SWEEP_FACTOR * _t_cent(sel, ds, arm))
            for lr in tuple(grid["lr"]) + tuple(extra.get("lr", ())):
                for B in B_GRID_OVERRIDE.get(ds, tuple(grid["B"]) + tuple(extra.get("B", ()))):
                    for s in SWEEP_SEEDS:
                        yield fed_job(ds, arm, "full", lr, B, T, s)


def g_fed_T(sel: Selector) -> Iterator[Job]:
    best = sel("fed_sweep")
    for ds in DATASETS:
        for arm in TUNED_ARMS:
            c = best[ds][arm]
            horizons = [_round10(f * _t_cent(sel, ds, arm)) for f in FED_T_FACTORS]
            horizons += list(FED_T_EXTRA.get((ds, arm), ()))
            # An extra horizon can coincide with a factor of a re-selected T_cent.
            horizons = sorted(set(horizons))
            for T in horizons:
                for s in SWEEP_SEEDS:
                    yield fed_job(ds, arm, "full", c["lr"], c["B"], T, s)


def g_fed_recheck(sel: Selector) -> Iterator[Job]:
    best = sel("fed_sweep")
    for ds in DATASETS:
        for arm in TUNED_ARMS:
            T = _t_fed(sel, ds, arm)
            T_sweep = _round10(FED_T_SWEEP_FACTOR * _t_cent(sel, ds, arm))
            if not needs_recheck(T, T_sweep):
                continue
            c = best[ds][arm]
            grid = FED_GRID[FED_ARMS[arm][0]]["lr"]
            for lr in (c["lr"],) + lr_neighbours(grid, c["lr"]):
                for s in SWEEP_SEEDS:
                    yield fed_job(ds, arm, "full", lr, c["B"], T, s)


def g_fed_retavg(sel: Selector) -> Iterator[Job]:
    for ds in DATASETS:
        B = sel("fed_sweep")[ds]["spdnet_projavg"]["B"]
        T = _t_fed(sel, ds, "spdnet_retavg")
        for part in parts_for("spdnet_retavg"):
            for lr in RETAVG_LR:
                for s in SWEEP_SEEDS:
                    yield fed_job(ds, "spdnet_retavg", part, lr, B, T, s)


def g_priv_sweep(sel: Selector) -> Iterator[Job]:
    for eps in EPS_TUNE:
        for ds in DATASETS:
            for arm in TUNED_ARMS:
                grid = PRIV_GRID[FED_ARMS[arm][0]]
                T = _t_fed(sel, ds, arm)
                batch_sizes = B_GRID_OVERRIDE.get(
                    ds, tuple(grid["B"]) + PRIV_B_EXTRA.get((ds, arm), ()))
                rates = tuple(grid["lr"]) + PRIV_LR_EXTRA.get((ds, arm), ())
                for lr in rates:
                    for B in batch_sizes:
                        for s in SWEEP_SEEDS:
                            yield fed_job(ds, arm, "full", lr, B, T, s, eps=eps)


def g_priv_retavg(sel: Selector) -> Iterator[Job]:
    for eps in EPS_TUNE:
        for ds in DATASETS:
            B = sel("priv_sweep")[ds][ekey("spdnet_projavg", eps)]["B"]
            T = _t_fed(sel, ds, "spdnet_retavg")
            for part in parts_for("spdnet_retavg"):
                for lr in PRIV_RETAVG_LR + PRIV_RETAVG_LR_EXTRA.get(ds, ()):
                    for s in SWEEP_SEEDS:
                        yield fed_job(ds, "spdnet_retavg", part, lr, B, T, s, eps=eps)


def _arm_cfg(ds: str, arm: str, part: str, sweep: Dict, retavg: Dict) -> Tuple[float, int]:
    B = sweep[ds][_tuned(arm)]["B"]
    lr = retavg[ds][part]["lr"] if arm == "spdnet_retavg" else sweep[ds][_tuned(arm)]["lr"]
    return lr, B


def _priv_cfg(ds: str, arm: str, part: str, eps: float, sweep: Dict,
              retavg: Dict) -> Tuple[float, int]:
    tuned = sweep[ds][ekey(_tuned(arm), eps)]
    lr = (retavg[ds][ekey(part, eps)]["lr"] if arm == "spdnet_retavg" else tuned["lr"])
    return lr, tuned["B"]


def g_final_central(sel: Selector) -> Iterator[Job]:
    best, horizon = sel("central_recheck"), sel("central_T")
    for ds in DATASETS:
        for m in CENTRAL_MODELS:
            for s in FINAL_SEEDS:
                yield central_job(ds, m, best[ds][m]["lr"], best[ds][m]["B"],
                                  int(horizon[ds][m]["T"]), s)


def g_final_fed(sel: Selector) -> Iterator[Job]:
    sweep, ret = sel("fed_recheck"), sel("fed_retavg")
    for ds in DATASETS:
        for arm in FED_ARMS:
            for part in parts_for(arm):
                lr, B = _arm_cfg(ds, arm, part, sweep, ret)
                for s in FINAL_SEEDS:
                    yield fed_job(ds, arm, part, lr, B, _t_fed(sel, ds, arm), s)


def g_final_priv(sel: Selector) -> Iterator[Job]:
    sweep, ret = sel("priv_sweep"), sel("priv_retavg")
    for eps in EPS_FINAL:
        for ds in DATASETS:
            for arm in FED_ARMS:
                for part in parts_for(arm):
                    lr, B = _priv_cfg(ds, arm, part, eps, sweep, ret)
                    for s in FINAL_SEEDS:
                        yield fed_job(ds, arm, part, lr, B, _t_fed(sel, ds, arm), s,
                                      eps=eps)


def g_final_prirfed(sel: Selector) -> Iterator[Job]:
    """RetAvg under PriRFed's accounting, with the private RetAvg rate inherited."""
    sweep, ret = sel("priv_sweep"), sel("priv_retavg")
    arm = "spdnet_retavg"
    for eps in EPS_PRIRFED:
        for ds in DATASETS:
            for part in parts_for(arm):
                lr, B = _priv_cfg(ds, arm, part, eps, sweep, ret)
                for s in FINAL_SEEDS:
                    yield fed_job(ds, arm, part, lr, B, _t_fed(sel, ds, arm), s,
                                  eps=eps, accounting="prirfed")


# ---------------------------------------------------------------------------- #
#  Ablation: horizon under DP
# ---------------------------------------------------------------------------- #
# T_fed is calibrated without noise and inherited by the private runs.  At fixed eps a
# longer horizon means more noise per step, so the private optimum in T may differ.
# This ablation reruns the private ProjAvg arm at T_fed/2 and 2 T_fed, with (lr, B)
# fixed at their tuned values for that eps, on the final seeds.  The T_fed point is the
# final_priv run itself (same directory), so it is reused, never recomputed.
ABLATION_DATASETS = ("BNCI2014_001", "Weibo2014")
# Both architectures, so the ablation also checks that EEGNet, whose non-private horizon
# is longer, is not penalized by it under privacy.
ABLATION_ARMS = ("spdnet_projavg", "eegnet_nobn_fedavg")
# Run at every budget of the paper.  Each (dataset, eps) keeps its tuned (lr, B).
ABLATION_EPS = (20.0, 10.0, 5.0)
ABLATION_T_FACTORS = (0.5, 1.0, 2.0)


def g_priv_T_ablation(sel: Selector) -> Iterator[Job]:
    sweep = sel("priv_sweep")
    for arm in ABLATION_ARMS:
        for eps in ABLATION_EPS:
            for ds in DATASETS:
                if ds not in ABLATION_DATASETS:
                    continue
                cfg = sweep[ds][ekey(arm, eps)]
                t_fed = _t_fed(sel, ds, arm)
                for f in ABLATION_T_FACTORS:
                    T = t_fed if f == 1.0 else _round10(f * t_fed)
                    for s in FINAL_SEEDS:
                        yield fed_job(ds, arm, "full", cfg["lr"], cfg["B"], T, s,
                                      eps=eps)


# Recheck stage -> the sweep stage whose (lr, B) it confirms or corrects.
RECHECK_SOURCE = {"central_recheck": "central_sweep", "fed_recheck": "fed_sweep"}

# stage -> (generator, selection rule or None)
STAGES = {
    "central_sweep": (g_central_sweep, "grid"),
    "central_T": (g_central_T, "T"),
    "central_recheck": (g_central_recheck, "recheck"),
    "fed_sweep": (g_fed_sweep, "grid"),
    "fed_T": (g_fed_T, "T"),
    "fed_recheck": (g_fed_recheck, "recheck"),
    "fed_retavg": (g_fed_retavg, "retavg"),
    "priv_sweep": (g_priv_sweep, "grid"),
    "priv_retavg": (g_priv_retavg, "retavg"),
    "final_central": (g_final_central, None),
    "final_fed": (g_final_fed, None),
    "final_priv": (g_final_priv, None),
    "final_prirfed": (g_final_prirfed, None),
    "priv_T_ablation": (g_priv_T_ablation, None),
}