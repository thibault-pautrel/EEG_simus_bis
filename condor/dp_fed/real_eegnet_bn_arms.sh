#!/bin/bash
# file: condor/dp_fed/real_eegnet_bn_arms.sh
#
# The two EEGNet BATCHNORM DIAGNOSTIC arms.
# Output -> fl_final/<dataset>/eegnet_<arm>/<tag>/fedavg/seed<S>/   (beside eegnet/,
# nothing existing is touched).
#
# WHY THESE EXIST -- and they are no longer optional.  The SPDNet sigma=0 anchor
# (real_spdnet_dp0.sh) measured the DP MECHANISM cost at 1.44p / 0.65p / 0.00p on
# BNCI / Cho / Weibo: essentially free, and not significant after correction.  The
# sampler and step-count changes are architecture-independent, and EEGNet's gradients
# are barely clipped at C=1, so EEGNet's mechanism column -- +14.16p / +9.73p / +15.62p
# -- is almost entirely BATCHNORM HANDLING.  Meanwhile, measured from each architecture's
# own sigma=0 anchor, the NOISE cost is:
#
#       dataset          SPDNet     EEGNet
#       BNCI2014_001      8.06p      7.06p     <- EEGNet loses LESS
#       Cho2017           3.77p      5.74p
#       Weibo2014        17.28p     13.97p     <- EEGNet loses LESS
#
# So on two of three datasets EEGNet degrades LESS than SPDNet once both are measured
# from the DP mechanism baseline, and the paper's "SPDNet degrades more gracefully"
# headline is currently carried by the 9-16 points that FREEZING BATCHNORM costs.
# Freezing the affine is a design choice, not a DP requirement.  These two arms measure
# what that choice and its public-split dependency are actually worth.
#
#   ARM 'bnaffine'  --dp-bn-mode public_trainable
#       Statistics still public + frozen (that part IS required); the affine gamma,beta
#       is TRAINABLE and inside the DP scope, so it learns from clipped-and-noised
#       gradients like any other federated parameter.  Sound: only the statistics need
#       to be data-independent for Delta = 2C/B.  FedBN is preserved -- the buffers stay
#       local and the affine is still never aggregated -- so this is exactly ONE variable
#       away from the default arm.  QUESTION: how much of the 9-16p comes back?
#
#   ARM 'bninit'    --dp-bn-mode init_frozen
#       Statistics at (0,1), affine at (1,0): NO public data touched anywhere in the run
#       (C is pinned, so the clip needs none either).  BN becomes ~the identity, so this
#       will HURT -- that is the point.  QUESTION: what does the public-split assumption
#       buy, in accuracy points?  Reporting that number converts an assumption a reviewer
#       can attack into an ablation you volunteered.
#
# MODES per arm (each arm's curve needs its own sigma=0 anchor, exactly as SPDNet did):
#   dp0                DP mechanism, C=1, sigma=0  -> the arm's own noise-free baseline
#   20.0 / 10.0 / 5.0  the privacy curve, delta=1e-5
#
# DEFAULT RUN COUNT: bnaffine 4 modes x 3 datasets x 10 seeds = 120
#                    bninit   1 mode  x 3 datasets x 10 seeds =  30   TOTAL 150
# For a leaner first pass (90 runs) that already answers both questions at eps=20:
#     BNAFFINE_MODES="dp0 20.0" bash real_eegnet_bn_arms.sh --list
#
# MODES (same shape as real_<ds>.sh):
#   bash real_eegnet_bn_arms.sh --list                       "DATASET ARM MODE SEED"
#   bash real_eegnet_bn_arms.sh <DATASET> <ARM> <MODE> <SEED>  run exactly one
#   bash real_eegnet_bn_arms.sh                              loop all (interactive ONLY)
#
# REQUIRES the patched dp_grad.py, dp_client.py, orchestration.py, fl_config.py and
# run_federated_experiment.py (the --dp-bn-mode flag).  Verify on one run before queueing:
#   dp_budget.bn_mode == "public_trainable" / "init_frozen"
#   dp_budget.bn_affine_trained == true / false
#   dp_budget.bn_source == "public:val" / "frozen_init"
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
BNAFFINE_MODES=${BNAFFINE_MODES:-"dp0 20.0 10.0 5.0"}
BNINIT_MODES=${BNINIT_MODES:-"20.0"}

SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val
DP_ACCT_H=0.01
CLIP_C=1.0

# per-dataset EEGNet config -- MUST match the existing eegnet runs exactly, so that the
# BatchNorm mode is the only thing that differs.
#   dataset : spc  B   lr    T
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 3e-3 236" ;;
    Cho2017)      echo "2 32 3e-3 207" ;;
    Weibo2014)    echo "2 64 3e-3 202" ;;
    *) echo "" ;;
  esac
}

# --- early dispatch: --list needs NO environment (runs on a submit node) ---
if [ "${1:-}" = "--list" ]; then
  for d in BNCI2014_001 Cho2017 Weibo2014; do
    for m in ${BNAFFINE_MODES}; do
      for s in 7 42 123 400 800 1200 1600 2000 2400 2800; do echo "$d bnaffine $m $s"; done
    done
    for m in ${BNINIT_MODES}; do
      for s in 7 42 123 400 800 1200 1600 2000 2400 2800; do echo "$d bninit $m $s"; done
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

# ===========================================================================
#  run_one  DATASET ARM MODE SEED
# ===========================================================================
run_one() {
  local DATASET="$1" ARM="$2" MODE="$3" SEED="$4"

  local BN_MODE
  case "$ARM" in
    bnaffine) BN_MODE=public_trainable ;;
    bninit)   BN_MODE=init_frozen ;;
    *) echo "FATAL: arm must be 'bnaffine' or 'bninit', got '$ARM'"; return 1 ;;
  esac

  local SPC B LR T
  read -r SPC B LR T <<< "$(cfg "$DATASET")"
  [ -z "${T:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  local DP_ARGS TAG
  if [ "$MODE" = dp0 ]; then
    TAG=epsinf_dp0
    DP_ARGS="--dp-target-eps 20.0 --dp-sigma-override 0"
  else
    TAG="eps${MODE}"
    DP_ARGS="--dp-target-eps ${MODE}"
  fi

  local OUT="$RESULTS_ROOT/${DATASET}/eegnet_${ARM}/${TAG}/fedavg/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} eegnet_${ARM} ${TAG} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} eegnet_${ARM} (${BN_MODE}) ${TAG} seed=${SEED}  B=${B} lr=${LR} T=${T}  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model eegnet --aggregation fedavg \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    --dp-enabled --dp-target-delta "$DP_DELTA" \
    --dp-bn-mode "$BN_MODE" \
    --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H" \
    --dp-clip-C "$CLIP_C" \
    $DP_ARGS \
    --experiment-name "final_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

# ===========================================================================
#  dispatch
# ===========================================================================
if [ "$#" -eq 4 ]; then
  run_one "$1" "$2" "$3" "$4"
  exit $?
fi

N=$(( ${#DATASETS[@]} * ${#SEEDS[@]} * ( $(echo ${BNAFFINE_MODES} | wc -w) + $(echo ${BNINIT_MODES} | wc -w) ) ))
echo "=========================================================================="
echo " EEGNet BatchNorm diagnostic arms -> ${RESULTS_ROOT}/*/eegnet_{bnaffine,bninit}/"
echo " ${N} runs   bnaffine modes=[${BNAFFINE_MODES}]  bninit modes=[${BNINIT_MODES}]"
echo " NB: ${N} sequential runs is a WALL risk -- prefer: --list | condor queue."
echo "=========================================================================="
rc=0; i=0
for d in "${DATASETS[@]}"; do
  for m in ${BNAFFINE_MODES}; do
    for s in "${SEEDS[@]}"; do i=$((i+1)); echo "[$i/$N]"; run_one "$d" bnaffine "$m" "$s" || rc=$?; done
  done
  for m in ${BNINIT_MODES}; do
    for s in "${SEEDS[@]}"; do i=$((i+1)); echo "[$i/$N]"; run_one "$d" bninit "$m" "$s" || rc=$?; done
  done
done
echo "=========================================================================="
echo " eegnet BN arms DONE rc=$rc  $(date -Is)"
echo " bnaffine vs eegnet/       : what pinning the affine costs"
echo " bninit   vs eegnet/       : what the public split buys"
echo " bnaffine dp0->eps* vs spdnet epsinf_dp0->eps* : the like-for-like NOISE comparison"
echo "=========================================================================="
exit "$rc"
