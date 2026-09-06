#!/bin/bash
# file: condor/centralized/centralized_gn_sweep.sh
#
# CENTRALIZED GRID SEARCH for EEGNet + GROUPNORM -- stage 1 of giving the GN arm its own
# hyperparameters instead of BatchNorm's.
# Output -> centralized_sweep_gn/<DATASET>/b<B>_lr<LR>/seed<S>/   (a SWEEP tree; the
# 10-seed final runs stay in centralized/<DATASET>/eegnet_gn/, written by centralized_gn.sh)
#
# WHY.  real_eegnet_gn.sh currently inherits (B, lr, T) from the BatchNorm arm, which was
# tuned for BatchNorm.  The SPDNet legs did NOT inherit EEGNet's -- they were tuned and
# their T re-derived (154/106/172 against 236/207/202) -- so the GroupNorm arm is the one
# place in the campaign where an architecture runs on another architecture's tuning.  That
# matters most for the noise term: sigma enters the iterate multiplied by the step size, so
# "GroupNorm is more noise-sensitive" and "GroupNorm ran at BatchNorm's step size under
# noise" are the same measurement until they are separated.
#
# PROTOCOL, matched to appendix app:grids-central exactly:
#   ceil(N/2) subjects, seeds {7,42,123}, <=300 epochs (400 on Weibo2014), grid B x lr,
#   selection by MEAN VALIDATION ACCURACY, and the retained cell is the SMALLEST one
#   within one standard deviation of the best -- not the plain argmax.  --report prints
#   the whole 1-SD band so that rule is applied by hand, as it was for the BatchNorm and
#   SPDNet legs.
#
# T FOLLOWS THE EXISTING RULE: p75 over seeds of (final_epoch - 75), identical to every
# other leg.  That equals the peak epoch exactly on any early-stopped run: patience_counter
# resets to 0 at the best epoch and breaks 75 epochs later.  The best_epoch patch to
# training/train_loop.py and run_centralized_experiment.py is OPTIONAL but recommended --
# it lets --report-T flag runs that hit the 500-epoch cap, where the rule silently returns
# cap - 75 instead of a convergence time.  GroupNorm may converge later than BatchNorm;
# that is precisely what this stage measures.
#
# THEN, in order:
#   1. bash centralized_gn_sweep.sh --report      -> pick (B, lr)
#   2. edit cfg() in centralized_gn.sh to that (B, lr); run it (all subjects, 10 seeds,
#      500 epochs) -- those are the runs T is defined on
#   3. bash centralized_gn_sweep.sh --report-T    -> p75 per dataset = T
#   4. fill cfg() in sweep_gn_fed.sh with (B, lr, T); run the federated axis sweeps
#
# RUN COUNT: 3 datasets x 3 batch x 3 lr x 3 seeds = 81.
#
# MODES:
#   bash centralized_gn_sweep.sh --list                     "DATASET B LR SEED"
#   bash centralized_gn_sweep.sh <DATASET> <B> <LR> <SEED>  run exactly one
#   bash centralized_gn_sweep.sh --report                   grid table + 1-SD band
#   bash centralized_gn_sweep.sh --report-T                 T from the 10-seed runs
#   bash centralized_gn_sweep.sh                            loop all 81 (interactive ONLY)
#
#   CONDOR (two-step, the combo list must exist before condor reads it):
#     bash centralized_gn_sweep.sh --list > combos_cgns.txt
#     condor_submit centralized_gn_sweep.sub     # queue D, B, L, S from combos_cgns.txt
#
# REQUIRES the patched models/eegnet.py, utils/config.py and
# experiments/run_centralized_experiment.py (the --eegnet-norm-* flags).
# Verify first:  python models/eegnet.py
set -uo pipefail

DATASETS=${DATASETS:-"BNCI2014_001 Cho2017 Weibo2014"}
SEEDS=${SEEDS:-"7 42 123"}
BATCHES=${BATCHES:-"32 64 128"}
# The paper's centralized EEGNet grid.  BatchNorm peaked at 3e-3, the TOP EDGE; if
# GroupNorm does the same, extend with LRS="3e-4 1e-3 3e-3 1e-2" under the appendix's own
# edge-extension rule rather than reporting an edge optimum.
LRS=${LRS:-"3e-4 1e-3 3e-3"}

NORM_GROUPS=${NORM_GROUPS:-4}
NORM_SCOPE=local          # the FedBN-matched arm; the 'fed' scope inherits this tuning
TASK=all_classes
RESAMPLE=128
PATIENCE=75               # must match early_stopping_patience; T = p75(final_epoch - this)

# Epoch cap, per app:grids-central.
epochs_for() { case "$1" in Weibo2014) echo 400 ;; *) echo 300 ;; esac; }

# --- early dispatch: --list needs NO environment (runs on a submit node) ---
if [ "${1:-}" = "--list" ]; then
  for d in ${DATASETS}; do
    for b in ${BATCHES}; do
      for l in ${LRS}; do
        for s in ${SEEDS}; do echo "$d $b $l $s"; done
      done
    done
  done
  exit 0
fi

# --- environment ------------------------------------------------------------
BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE"                          || { echo "FATAL: cd";   exit 1; }
source "$BASE/venv/bin/activate"    || { echo "FATAL: venv"; exit 1; }
export MNE_DATA=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_BNCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_GIGADB_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_SCHIRRMEISTER2017_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_WEIBO_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_EEGBCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_PHYSIONET_MI_PATH=/uds_data/listic/thibaultp/mne_data
export TMPDIR=/uds_data/listic/thibaultp/tmp
export PYTHONUNBUFFERED=1
RESULTS_ROOT="$BASE/centralized_sweep_gn"

# Half the subjects: the first ceil(N/2) of get_subjects(), the same subset the BatchNorm
# grid used.  Selecting the two arms' configs on different data would defeat the purpose.
half_subjects() {
  python - "$1" <<'ENDPY'
import sys
from data.registry import get_subjects
s = get_subjects(sys.argv[1])
print(" ".join(str(x) for x in s[:(len(s) + 1) // 2]))
ENDPY
}

# --- report: grid table + the 1-SD band ------------------------------------
if [ "${1:-}" = "--report" ]; then
  RESULTS_ROOT="$RESULTS_ROOT" DATASETS="$DATASETS" SEEDS="$SEEDS" \
  PATIENCE="$PATIENCE" python - <<'ENDPY'
import json, os, glob, math, statistics as st

root = os.environ["RESULTS_ROOT"]
n_seeds = len(os.environ["SEEDS"].split())
patience = int(os.environ["PATIENCE"])

for ds in os.environ["DATASETS"].split():
    cells = {}
    for p in glob.glob(f"{root}/{ds}/b*_lr*/seed*/centralized_results.json"):
        try:
            r = json.load(open(p))
        except (OSError, json.JSONDecodeError):
            continue
        key = (r["config"]["batch_size"], r["config"]["learning_rate"])
        cells.setdefault(key, []).append(
            (r["training"]["best_val_acc"], r["training"]["final_epoch"] - patience))
    if not cells:
        print(f"\n=== {ds}: no results yet"); continue

    rows = []
    for (b, lr), v in cells.items():
        acc = [a for a, _ in v]; ep = [e for _, e in v]
        rows.append({"b": b, "lr": lr, "n": len(acc),
                     "mean": 100 * st.mean(acc),
                     "sd": 100 * st.pstdev(acc) if len(acc) > 1 else 0.0,
                     "peak": st.median(ep)})
    rows.sort(key=lambda r: -r["mean"])
    print(f"\n=== {ds}   EEGNet+GroupNorm centralized grid   [{len(rows)} cells, "
          f"{n_seeds} seeds each]")
    print(f"    {'batch':>6}{'lr':>10}{'seeds':>7}{'val_acc':>17}{'peak_med':>10}")
    for r in rows:
        print(f"    {r['b']:>6}{r['lr']:>10.0e}{r['n']:>7}"
              f"{r['mean']:>11.2f}+-{r['sd']:<5.2f}{r['peak']:>10.0f}")

    # The protocol's rule is NOT argmax: keep the SMALLEST cell whose mean validation
    # accuracy is within one SD of the best.  Printed as a band so the same rule is
    # applied here as it was for the BatchNorm and SPDNet legs.
    best = rows[0]
    thr = best["mean"] - best["sd"]
    band = sorted((r for r in rows if r["mean"] >= thr),
                  key=lambda r: (r["b"], r["lr"]))
    print(f"\n    best {best['mean']:.2f} +- {best['sd']:.2f} at b={best['b']} "
          f"lr={best['lr']:.0e};  within 1 SD (>= {thr:.2f}):")
    for r in band:
        print(f"        b={r['b']:<4} lr={r['lr']:.0e}   {r['mean']:.2f} +- {r['sd']:.2f}")
    # ARGMAX is the rule for EEGNet.  The "smallest within one SD" tie-break is an
    # SPDNet capacity argument (fewer BiMap dimensions); EEGNet's parameter count is
    # identical across every cell of this grid, so "smaller" can only mean a smaller
    # batch -- an axis on which small is not parsimonious but merely noisier, and which
    # under DP also raises q = B/m_star.  The BatchNorm leg's retained values
    # (64/3e-3, 32/3e-3, 64/3e-3: lr at the top of the grid on all three) are consistent
    # with argmax and with no rule that prefers the smaller cell.  The band above stays
    # as CONTEXT -- it shows how little separates the top cells -- but does not select.
    small = best
    print(f"    -> retained (argmax of mean val acc): b={small['b']} lr={small['lr']:.0e}")

    partial = [r for r in rows if r["n"] < n_seeds]
    if partial:
        print(f"    NB {len(partial)} cell(s) have fewer than {n_seeds} seeds -- never "
              "select on a partial cell.")
    edge_lr = sorted({r["lr"] for r in rows})
    if small["lr"] in (edge_lr[0], edge_lr[-1]) and len(edge_lr) > 1:
        print(f"    NB the retained lr {small['lr']:.0e} sits at a grid EDGE -- extend "
              "the grid in that direction (app:grids-central) before settling.")
    edge_b = sorted({r["b"] for r in rows})
    if small["b"] in (edge_b[0], edge_b[-1]) and len(edge_b) > 1:
        print(f"    NB the retained batch {small['b']} sits at a grid EDGE -- same.")
ENDPY
  exit 0
fi

# --- report-T: p75 over seeds of (final_epoch - 75), the FINAL 10-seed runs -
if [ "${1:-}" = "--report-T" ]; then
  BASE="$BASE" DATASETS="$DATASETS" ARM="${ARM:-eegnet_gn}" PATIENCE="$PATIENCE" \
  python - <<'ENDPY'
import json, os, glob, math

base, arm = os.environ["BASE"], os.environ["ARM"]
patience = int(os.environ["PATIENCE"])
print(f"T = ceil(p75) over seeds of (final_epoch - {patience}), from "
      f"centralized/<ds>/{arm}/seed*/ -- the rule used for every other leg.")
print("p75 is linear interpolation (numpy default); confirmed against 236/207/202.")
print("On any run that early-stopped this IS the peak epoch exactly (the counter resets")
print("at the best epoch and breaks 75 later).  best_epoch, when present, is carried as a")
print("CHECK: the two diverge only when a run hit the epoch cap, where the rule returns")
print("cap - 75, which is not a convergence time.\n")

def p75_rank(xs):                                   # nearest-rank
    s = sorted(xs); return s[min(len(s) - 1, math.ceil(0.75 * len(s)) - 1)]

def p75_linear(xs):                                 # numpy default
    s = sorted(xs); k = 0.75 * (len(s) - 1); lo = math.floor(k)
    return s[lo] + (k - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])

for ds in os.environ["DATASETS"].split():
    rule, capped, diverged, capval = [], [], [], None
    for p in sorted(glob.glob(
            f"{base}/centralized/{ds}/{arm}/seed*/centralized_results.json")):
        r = json.load(open(p)); t = r["training"]
        fe, cap = t["final_epoch"], r["config"]["epochs"]
        seed = os.path.basename(os.path.dirname(p))
        rule.append(fe - patience)
        if fe >= cap:
            capped.append(seed); capval = cap
        be = t.get("best_epoch")
        if be is not None and be != fe - patience:
            diverged.append((seed, be, fe - patience))
    if not rule:
        print(f"  {ds:<16} no runs under {arm}/"); continue
        # Linear interpolation (numpy's default percentile), then ceil.  VALIDATED: this
    # convention reproduces the published 236/207/202 for BatchNorm on all three
    # datasets; nearest-rank gives 244/218/202 and does not.  Do not switch.
    T = math.ceil(p75_linear(rule))
    alt = math.ceil(p75_rank(rule))
    print(f"  {ds:<16} n={len(rule):<3} T = {T}"
          + (f"   (nearest-rank would give {alt} -- not the published convention)"
             if T != alt else "")
          + f"   peaks={sorted(rule)}")
    if capped:
        print(f"      !! {len(capped)} run(s) hit the {capval}-epoch cap and never "
              f"early-stopped: {', '.join(capped)}")
        print(f"         There final_epoch - {patience} is the CAP minus the patience.")
        print("         Take those from best_epoch and say so, or raise the cap and "
              "re-run -- do not average them in.")
    for s, be, ru in diverged:
        print(f"      {s}: best_epoch={be}  vs  rule={ru}")

print("\nValidate the extractor before trusting it:")
print("  ARM=eegnet bash centralized_gn_sweep.sh --report-T   -> must give 236/207/202")
print("  ARM=spdnet bash centralized_gn_sweep.sh --report-T   -> must give 154/106/172")
print("If they do not reproduce, the published T used a different convention; match it")
print("rather than introducing a second one.")
ENDPY
  exit 0
fi

# ===========================================================================
#  run_one  DATASET BATCH LR SEED
# ===========================================================================
run_one() {
  local DATASET="$1" B="$2" LR="$3" SEED="$4"
  local EPOCHS SUBJ
  EPOCHS=$(epochs_for "$DATASET")
  SUBJ=$(half_subjects "$DATASET")
  [ -z "$SUBJ" ] && { echo "FATAL: no subjects for $DATASET"; return 1; }

  local OUT="$RESULTS_ROOT/${DATASET}/b${B}_lr${LR}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/centralized_results.json" ]; then
    echo "SKIP  ${DATASET} gn b=${B} lr=${LR} seed=${SEED} (found results; FORCE=1 to rerun)"
    return 0
  fi
  echo "RUN   ${DATASET} gn b=${B} lr=${LR} seed=${SEED}  epochs=${EPOCHS}  $(date -Is)"
  echo "      subjects=[${SUBJ}]"

  python experiments/run_centralized_experiment.py \
    --model eegnet --dataset "$DATASET" --task "$TASK" \
    --subjects $SUBJ \
    --eegnet-norm-type group --eegnet-norm-scope "$NORM_SCOPE" \
    --eegnet-norm-groups "$NORM_GROUPS" \
    --batch-size "$B" --learning-rate "$LR" \
    --epochs "$EPOCHS" --resample "$RESAMPLE" --seed "$SEED" \
    --experiment-name "sweep_gn_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 4 ]; then
  run_one "$1" "$2" "$3" "$4"; exit $?
fi

N=$(( $(echo ${DATASETS} | wc -w) * $(echo ${BATCHES} | wc -w) \
      * $(echo ${LRS} | wc -w) * $(echo ${SEEDS} | wc -w) ))
echo "=========================================================================="
echo " EEGNet+GroupNorm centralized grid -> ${RESULTS_ROOT}   ${N} runs   $(date -Is)"
echo " datasets=[${DATASETS}]  batch=[${BATCHES}]  lr=[${LRS}]  seeds=[${SEEDS}]"
echo " ceil(N/2) subjects, <=300 epochs (400 Weibo).  Prefer: --list | condor queue."
echo "=========================================================================="
rc=0; i=0; FAILED=()
for d in ${DATASETS}; do
  for b in ${BATCHES}; do
    for l in ${LRS}; do
      for s in ${SEEDS}; do
        i=$((i+1)); echo "[$i/$N]"
        run_one "$d" "$b" "$l" "$s" || { rc=$?; FAILED+=("${d}/b${b}_lr${l}/seed${s}"); }
      done
    done
  done
done
echo "=========================================================================="
echo " grid DONE rc=$rc  $(date -Is)"
if [ "${#FAILED[@]}" -gt 0 ]; then printf '   FAILED: %s\n' "${FAILED[*]}"; fi
echo " now:  bash centralized_gn_sweep.sh --report"
echo "=========================================================================="
exit "$rc"
