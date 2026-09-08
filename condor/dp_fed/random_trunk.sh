#!/bin/bash
# file: condor/dp_fed/random_trunk.sh
#
# THE CONTROL THAT DECIDES WHETHER THE LOCAL-FC RESULT MEANS ANYTHING.
# Output -> fl_final/<dataset>/<armdir>/randomtrunk/<agg>/seed<S>/
#
# THE PROBLEM.  In the local-FC arms SPDNet is nearly flat across the whole budget range
# (BNCI: 60.18 at eps=inf, 57.53 at eps=5, 57.70 at eps=1), and EEGNet is NON-MONOTONE --
# 35.21 at eps=20, 31.44 at eps=5, then 36.70 at eps=1.  More noise cannot make a model
# better, so something else is going on: as sigma grows the trunk stops moving and stays
# near its initialisation, and the probe then fits a linear head on what is essentially a
# RANDOM PROJECTION.  Random-feature classifiers work reasonably well, and -- crucially --
# they cannot be degraded by noise, because there is nothing left to degrade.
#
# So the headline reading ("privatising SPDNet with a local head is nearly free") has a
# competing explanation ("the trunk contributes almost nothing; the linear probe does the
# work, and its accuracy is a floor the noise cannot push through").  A reviewer will find
# this, and it would take the paper apart.
#
# THE CONTROL.  Probe the head on a trunk that never learned, and compare:
#
#     randomtrunk  vs  eps1.0      is the tightest budget already at the random floor?
#     randomtrunk  vs  epsinf_dp0  how much does federated training actually add?
#
# If randomtrunk lands near the eps=1 numbers, the flatness IS the floor and the claim
# has to be rewritten.  If it lands well below, the trunk genuinely learns under DP and
# the result stands -- with this control as the evidence.
#
# HOW.  One round, and sigma so large that the single update is pure noise around the
# initialisation (--dp-sigma-override 1e8).  The reported epsilon is meaningless here and
# the run is NOT private; it is a diagnostic, not a privacy claim, and the tag says so.
# The probe itself is the usual one, so the comparison with the other arms is like for
# like.
#
# MODES (same shape as the other scripts):
#   bash random_trunk.sh --list                     "DATASET ARM SEED"
#   bash random_trunk.sh <DATASET> <ARM> <SEED>     run exactly one
#   bash random_trunk.sh                            loop all (interactive ONLY)
#
# 3 arms x 3 datasets x 10 seeds = 90 runs, each a single round: minutes, not hours.
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
ARMS=${ARMS:-"spdnet eegnet_bna eegnet_bnb"}

SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val
DP_ACCT_H=0.01
CLIP_C=1.0
BIG_SIGMA=${BIG_SIGMA:-1e8}

FT_EPOCH_GRID=${FT_EPOCH_GRID:-"25,50,100,200"}
FT_SELECTION=${FT_SELECTION:-wd_and_epochs}
FT_WDS=${FT_WDS:-"0,1e-3,1e-1"}

spd_cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 6e-2 16 8e-5" ;;
    Cho2017)      echo "2 32 1e-1 16 6e-5" ;;
    Weibo2014)    echo "2 96 3e-2 20 2e-5" ;;
    *) echo "" ;;
  esac
}
eeg_cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 3e-3" ;;
    Cho2017)      echo "2 32 3e-3" ;;
    Weibo2014)    echo "2 64 3e-3" ;;
    *) echo "" ;;
  esac
}

emit_combos() {
  local d arm s
  for d in "${DATASETS[@]}"; do
    for arm in ${ARMS}; do
      for s in "${SEEDS[@]}"; do echo "$d $arm $s"; done
    done
  done
}

if [ "${1:-}" = "--list" ]; then
  emit_combos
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
  local DATASET="$1" ARM="$2" SEED="$3"

  local MODEL AGG ARMDIR SPC B LR MODEL_ARGS BN_ARGS=()
  case "$ARM" in
    spdnet)
      MODEL=spdnet; AGG=projavg; ARMDIR=spdnet_localfc
      local HIDDEN REEIG
      read -r SPC B LR HIDDEN REEIG <<< "$(spd_cfg "$DATASET")"
      [ -z "${REEIG:-}" ] && { echo "FATAL: no SPDNet config for $DATASET"; return 1; }
      MODEL_ARGS=(--model spdnet --aggregation projavg
                  --batch-size "$B" --learning-rate "$LR"
                  --hidden-dim "$HIDDEN" --epsilon "$REEIG"
                  --spdnet-federation-mode bimap_only)
      ;;
    eegnet_bna|eegnet_bnb)
      MODEL=eegnet; AGG=fedavg
      [ "$ARM" = eegnet_bna ] && ARMDIR=eegnet_localfc || ARMDIR=eegnet_bnaffine_localfc
      [ "$ARM" = eegnet_bna ] && BN_ARGS=(--dp-bn-mode public_frozen) \
                              || BN_ARGS=(--dp-bn-mode public_trainable)
      read -r SPC B LR <<< "$(eeg_cfg "$DATASET")"
      [ -z "${LR:-}" ] && { echo "FATAL: no EEGNet config for $DATASET"; return 1; }
      MODEL_ARGS=(--model eegnet --aggregation fedavg
                  --batch-size "$B" --learning-rate "$LR")
      ;;
    *) echo "FATAL: arm must be spdnet | eegnet_bna | eegnet_bnb, got '$ARM'"; return 1 ;;
  esac

  local OUT="$RESULTS_ROOT/${DATASET}/${ARMDIR}/randomtrunk/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${ARMDIR} randomtrunk seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} ${ARMDIR} randomtrunk seed=${SEED}  $(date -Is)"

  # ONE round, sigma so large the update is pure noise: the trunk stays at its
  # initialisation and the probe fits a head on random features.  NOT a private run --
  # the reported epsilon is meaningless and the tag says so.
  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --subjects-per-client "$SPC" \
    --rounds 1 --local-epochs 1 --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    "${MODEL_ARGS[@]}" "${BN_ARGS[@]}" \
    --dp-enabled --dp-target-eps 20.0 --dp-target-delta "$DP_DELTA" \
    --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H" \
    --dp-clip-C "$CLIP_C" --dp-sigma-override "$BIG_SIGMA" \
    --local-fc --local-fc-mode frozen_init \
    --local-fc-epoch-grid "$FT_EPOCH_GRID" \
    --local-fc-selection "$FT_SELECTION" \
    --local-fc-weight-decays "$FT_WDS" \
    --experiment-name "randomtrunk_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 3 ]; then
  run_one "$1" "$2" "$3"
  exit $?
fi

N=$(emit_combos | wc -l)
echo "=========================================================================="
echo " random-trunk control -> ${RESULTS_ROOT}/*/*_localfc/randomtrunk/   ${N} runs"
echo " arms=[${ARMS}]  one round, sigma=${BIG_SIGMA}  $(date -Is)"
echo "=========================================================================="
rc=0; i=0
while read -r D ARM S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$ARM" "$S" || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc  $(date -Is)"
exit "$rc"
