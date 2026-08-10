#!/bin/bash
# file: condor/dp_fed/real_retavg.sh
#
# FINAL retavg RUNS at retavg's OWN tuned learning rate.
# Output -> fl_final/<dataset>/spdnet/<tag>/retavg/seed<S>/   (fills the gaps in the
# existing spdnet tree; projavg and rlavg are untouched).
#
# WHY A SEPARATE SCRIPT.  The settled learning rates were tuned for SPDNet as a model
# and shared across all three aggregation rules.  At those values retavg's inverse polar
# retraction leaves its domain -- M + M^T ceases to be positive definite, i.e. a client
# drifts more than 90 degrees in principal angle from the global point during its local
# epoch -- and the run dies in round 1 on BNCI2014_001 and Cho2017.  Running the
# competitor at the proposed method's hyperparameters is exactly the objection a reviewer
# raises; this script runs it at its own optimum instead, found by condor/federated/sweep_retavg_lr.sh.
#
# NO FALLBACK.  --retavg-on-domain-error stays at its default 'raise'.  These are real
# PriRFed runs or they are nothing; a run that silently fell back to the first-order
# lifting would be rlavg wearing retavg's name.
#
# ==========================================================================
#  TUNED LEARNING RATES, from condor/federated/sweep_retavg_lr.sh --report
#  (6 lr x 2 modes x 3 seeds x 3 datasets = 108 cells, all launched).
#
#  Rule: the LARGEST lr completing 3/3 in BOTH modes.  epsinf is the binding constraint
#  -- clipping bounds the local update, so the DP runs drift LESS and survive at rates
#  where the non-private ceiling does not (Cho and Weibo both clear 3e-2 at eps=20 and
#  fail it at epsinf).  Each pick was then re-validated at eps=5, where sigma is largest:
#  3/3 for all three.
#
#      dataset        retavg   projavg/rlavg   why not higher
#      BNCI2014_001    3e-2         6e-2       6e-2 fails both modes
#      Cho2017         1e-2         1e-1       2e-2 is 2/3 at epsinf -- NOT safe
#      Weibo2014       2e-2         3e-2       3e-2 fails epsinf
#
#  NB Cho at 2e-2: same configuration, one seed leaves the neighbourhood and two do not.
#  The domain boundary is stochastic, not a clean threshold -- which is why the rule is
#  "3/3", not "the largest that ever worked".
# ==========================================================================
lr_for() {
  case "$1" in
    BNCI2014_001) echo "3e-2" ;;
    Cho2017)      echo "1.5e-2" ;;
    Weibo2014)    echo "1e-2" ;;
    *) echo "" ;;
  esac
}
#
# REPORTING.  retavg then sits at a DIFFERENT lr from projavg/rlavg, which must be
# stated: the comparison is "each rule at its own best configuration", not "all rules at
# one configuration".  That is the fairer of the two, and the harder one to attack.  Give
# both learning rates in the caption.
#
# RUN COUNT: 5 modes x 3 datasets x 10 seeds = 150.
#
# !! DELETE Weibo2014's EXISTING retavg RESULTS FIRST.  Its eps20/10/5 cells were
# completed at the SHARED lr=3e-2, and the tuned value is 2e-2, so the skip-if-present
# logic would silently leave three cells of that curve at a different learning rate from
# the other two.  Before submitting:
#     rm -rf fl_final/Weibo2014/spdnet/eps{20.0,10.0,5.0}/retavg
# (or run with FORCE=1, which overwrites everything.)  Never mix two learning rates
# inside one curve.
#
# MODES:
#   bash real_retavg.sh --list                          "DATASET MODE SEED"
#   bash real_retavg.sh <DATASET> <MODE> <SEED>         run exactly one
#   bash real_retavg.sh                                 loop all (interactive ONLY)
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
MODES=${MODES:-"inf dp0 20.0 10.0 5.0"}

SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val
DP_ACCT_H=0.01
CLIP_C=1.0

#   dataset : spc  B   hidden reeig  T
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 16 8e-5 154" ;;
    Cho2017)      echo "2 32 16 6e-5 106" ;;
    Weibo2014)    echo "2 96 20 2e-5 172" ;;
    *) echo "" ;;
  esac
}

if [ "${1:-}" = "--list" ]; then
  for d in BNCI2014_001 Cho2017 Weibo2014; do
    for m in ${MODES}; do
      for s in 7 42 123 400 800 1200 1600 2000 2400 2800; do echo "$d $m $s"; done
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
RESULTS_ROOT="$BASE/fl_final"

run_one() {
  local DATASET="$1" MODE="$2" SEED="$3"

  local LR; LR="$(lr_for "$DATASET")"
  if [ "$LR" = "TODO" ] || [ -z "$LR" ]; then
    echo "FATAL: no tuned lr for $DATASET -- run ../federated/sweep_retavg_lr.sh --report"
    return 3
  fi

  local SPC B HIDDEN REEIG T
  read -r SPC B HIDDEN REEIG T <<< "$(cfg "$DATASET")"
  [ -z "${T:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  local DP_ARGS TAG
  if [ "$MODE" = inf ]; then
    TAG=epsinf; DP_ARGS=""
  elif [ "$MODE" = dp0 ]; then
    TAG=epsinf_dp0
    DP_ARGS="--dp-enabled --dp-target-eps 20.0 --dp-target-delta ${DP_DELTA} \
             --dp-warmup-source ${DP_WARMUP_SRC} --dp-accountant-h ${DP_ACCT_H} \
             --dp-clip-C ${CLIP_C} --dp-sigma-override 0"
  else
    TAG="eps${MODE}"
    DP_ARGS="--dp-enabled --dp-target-eps ${MODE} --dp-target-delta ${DP_DELTA} \
             --dp-warmup-source ${DP_WARMUP_SRC} --dp-accountant-h ${DP_ACCT_H} \
             --dp-clip-C ${CLIP_C}"
  fi

  local OUT="$RESULTS_ROOT/${DATASET}/spdnet/${TAG}/retavg/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} retavg ${TAG} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} retavg ${TAG} seed=${SEED}  lr=${LR} (tuned) T=${T}  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model spdnet --aggregation retavg \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --hidden-dim "$HIDDEN" --epsilon "$REEIG" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    $DP_ARGS \
    --experiment-name "final_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  if [ "$rc" -ne 0 ] && grep -q "not positive definite" "$OUT/run.log" 2>/dev/null; then
    echo "      !! DOMAIN FAILURE at the tuned lr -- the sweep pick is not safe here."
    grep -o 'min eig [^)]*' "$OUT/run.log" | head -1
  fi
  [ "$rc" -ne 0 ] && tail -15 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 3 ]; then
  run_one "$1" "$2" "$3"; exit $?
fi

N=$(( ${#DATASETS[@]} * $(echo ${MODES} | wc -w) * ${#SEEDS[@]} ))
echo "=========================================================================="
echo " retavg at its own tuned lr -> ${RESULTS_ROOT}/*/spdnet/*/retavg/   ${N} runs"
echo "=========================================================================="
rc=0; i=0
for d in "${DATASETS[@]}"; do
  for m in ${MODES}; do
    for s in "${SEEDS[@]}"; do
      i=$((i+1)); echo "[$i/$N]"; run_one "$d" "$m" "$s" || rc=$?
    done
  done
done
echo "=========================================================================="
echo " retavg DONE rc=$rc  $(date -Is)"
echo " NB: retavg sits at a different lr (3e-2/1e-2/2e-2) from projavg/rlavg"
echo "     (6e-2/1e-1/3e-2) -- state BOTH in the caption. The comparison is 'each rule"
echo "     at its own best configuration', which is the fairer framing."
echo " CHECK 10/10 per cell before analysing: a partially-surviving cell must be rerun"
echo " one notch lower, NOT reported, since surviving seeds are those that drifted least."
echo "=========================================================================="
exit "$rc"