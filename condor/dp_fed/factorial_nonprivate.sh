#!/bin/bash
# file: condor/dp_fed/factorial_nonprivate.sh
#
# THE NON-PRIVATE FACTORIAL: where does the accuracy of a federated SPD network come
# from -- the learned subspace, or the classifier?
# Output -> fl_final/<dataset>/<armdir>/<tag>/<agg>/seed<S>/
#
# WHAT PROVOKED IT.  A BiMap left at its random initialisation, followed by ReEig, LogEig,
# Vech and a per-subject linear probe, scores 58.03 on BNCI2014_001.  The same network
# TRAINED scores 52.79 with a federated head, 60.18 with a local one, and 55.4 trained
# centrally.  An EEGNet with a random trunk collapses to 34.83.  So the phenomenon is not
# "deep nets need training"; it is specific to the SPD pipeline, where the BiMap is a
# dimension reduction and a random one is apparently almost as good.
#
# THE DESIGN.  Two factors, fully crossed, on two architectures, three datasets, ten seeds.
#
#   TRUNK   learned  the feature extractor trains as usual
#           random   it is pinned at its initialisation (--freeze-trunk); only the head
#                    ever moves.  Aggregating an unchanged trunk is a no-op, so every
#                    client holds the same random features throughout.
#
#   HEAD    fed      federated and trained -- ordinary FL
#           fedper   client-local and trained during the rounds -- FedPer
#           probe    client-local, pinned during the rounds, fitted once at the end
#
# The learned-trunk row is ALREADY RUN: fed = <arm>/epsinf, fedper =
# <arm>_localfc/epsinf_headtrained, probe = <arm>_localfc/epsinf.  This script fills the
# random-trunk row, which is what makes the comparison a factorial rather than an anecdote.
#
#   trunk\head        fed                     fedper                          probe
#   learned      <arm>/epsinf            <arm>_localfc/epsinf_headtrained  <arm>_localfc/epsinf
#   random       <arm>/rndtrunk          <arm>_localfc/rndtrunk_headtrained <arm>_localfc/rndtrunk
#
# NOTHING HERE IS PRIVATE.  No clipping, no noise, no DP path at all -- these are plain
# federated runs.  That is deliberate: the question is about representation learning, not
# about privacy, and the results must not be read as a privacy-utility trade-off.
#
# ONE ROUND FOR probe+random.  With the trunk pinned and the head pinned too, no parameter
# moves during the rounds, so T rounds and one round are exactly equivalent; the run is
# reduced to a single round and the probe.  The other two random-trunk cells train the
# head, so they keep the full T.
#
# MODES:
#   bash factorial_nonprivate.sh --list                        "DATASET ARM HEAD SEED"
#   bash factorial_nonprivate.sh <DATASET> <ARM> <HEAD> <SEED>  run exactly one
#   bash factorial_nonprivate.sh                               loop all (interactive ONLY)
#
# 2 arms x 3 heads x 3 datasets x 10 seeds = 180 runs.
# To start with the cell that decides the reading (is it the random trunk, or the local
# head compensating for it?):
#     HEADS="fed" bash factorial_nonprivate.sh --list        # 60 runs
#
# REQUIRES the patched federated/client.py, federated/fl_config.py and
# experiments/run_federated_experiment.py (the --freeze-trunk flag).  Verify on one run:
#     config.fl_freeze_trunk == true, and the BiMap weight identical across rounds.
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
ARMS=${ARMS:-"spdnet eegnet"}
HEADS=${HEADS:-"fed fedper probe"}

SCHED=cosine
LR_MIN=1e-4
FT_EPOCH_GRID=${FT_EPOCH_GRID:-"25,50,100,200"}
FT_SELECTION=${FT_SELECTION:-wd_and_epochs}
FT_WDS=${FT_WDS:-"0,1e-3,1e-1"}

#   dataset : spc  B   lr    hidden reeig  T
spd_cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 6e-2 16 8e-5 154" ;;
    Cho2017)      echo "2 32 1e-1 16 6e-5 106" ;;
    Weibo2014)    echo "2 96 3e-2 20 2e-5 172" ;;
    *) echo "" ;;
  esac
}
#   dataset : spc  B   lr    T
eeg_cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 3e-3 236" ;;
    Cho2017)      echo "2 32 3e-3 207" ;;
    Weibo2014)    echo "2 64 3e-3 202" ;;
    *) echo "" ;;
  esac
}

emit_combos() {
  local d arm h s
  for d in "${DATASETS[@]}"; do
    for arm in ${ARMS}; do
      for h in ${HEADS}; do
        for s in "${SEEDS[@]}"; do echo "$d $arm $h $s"; done
      done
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
  local DATASET="$1" ARM="$2" HEAD="$3" SEED="$4"

  local AGG SPC B LR T MODEL_ARGS
  case "$ARM" in
    spdnet)
      AGG=projavg
      local HIDDEN REEIG
      read -r SPC B LR HIDDEN REEIG T <<< "$(spd_cfg "$DATASET")"
      [ -z "${T:-}" ] && { echo "FATAL: no SPDNet config for $DATASET"; return 1; }
      MODEL_ARGS=(--model spdnet --aggregation projavg
                  --batch-size "$B" --learning-rate "$LR"
                  --hidden-dim "$HIDDEN" --epsilon "$REEIG")
      ;;
    eegnet)
      AGG=fedavg
      read -r SPC B LR T <<< "$(eeg_cfg "$DATASET")"
      [ -z "${T:-}" ] && { echo "FATAL: no EEGNet config for $DATASET"; return 1; }
      MODEL_ARGS=(--model eegnet --aggregation fedavg
                  --batch-size "$B" --learning-rate "$LR")
      ;;
    *) echo "FATAL: arm must be spdnet | eegnet, got '$ARM'"; return 1 ;;
  esac

  # head scope, output location, and the rounds actually needed
  local ARMDIR TAG HEAD_ARGS ROUNDS="$T"
  case "$HEAD" in
    fed)
      ARMDIR="$ARM"; TAG=rndtrunk; HEAD_ARGS=()
      ;;
    fedper)
      ARMDIR="${ARM}_localfc"; TAG=rndtrunk_headtrained
      HEAD_ARGS=(--local-fc --local-fc-mode trained --local-fc-epoch-grid 0)
      [ "$ARM" = spdnet ] && HEAD_ARGS+=(--spdnet-federation-mode bimap_only)
      ;;
    probe)
      ARMDIR="${ARM}_localfc"; TAG=rndtrunk
      HEAD_ARGS=(--local-fc --local-fc-mode frozen_init
                 --local-fc-epoch-grid "$FT_EPOCH_GRID"
                 --local-fc-selection "$FT_SELECTION"
                 --local-fc-weight-decays "$FT_WDS")
      [ "$ARM" = spdnet ] && HEAD_ARGS+=(--spdnet-federation-mode bimap_only)
      # Trunk pinned AND head pinned: no parameter moves, so T rounds == 1 round.
      ROUNDS=1
      ;;
    *) echo "FATAL: head must be fed | fedper | probe, got '$HEAD'"; return 1 ;;
  esac

  local OUT="$RESULTS_ROOT/${DATASET}/${ARMDIR}/${TAG}/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${ARMDIR}/${TAG} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} ${ARMDIR}/${TAG} (head=${HEAD}) seed=${SEED}  T=${ROUNDS}  $(date -Is)"

  # NO DP flags anywhere: plain federated training with a pinned feature extractor.
  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --subjects-per-client "$SPC" \
    --rounds "$ROUNDS" --local-epochs 1 --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    "${MODEL_ARGS[@]}" "${HEAD_ARGS[@]}" \
    --freeze-trunk \
    --experiment-name "rndtrunk_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 4 ]; then
  run_one "$1" "$2" "$3" "$4"
  exit $?
fi

N=$(emit_combos | wc -l)
echo "=========================================================================="
echo " non-private factorial, random-trunk row -> ${RESULTS_ROOT}   ${N} runs"
echo " arms=[${ARMS}]  heads=[${HEADS}]  $(date -Is)"
echo "=========================================================================="
rc=0; i=0
while read -r D ARM H S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$ARM" "$H" "$S" || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc  $(date -Is)"
exit "$rc"
