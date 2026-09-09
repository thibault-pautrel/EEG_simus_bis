#!/bin/bash
# file: condor/dp_fed/extend_rounds.sh
#
# RUN THE FEDERATED ARMS TO CONVERGENCE.
# Output -> fl_final/<dataset>/<armdir>/<tag>_long/<agg>/seed<S>/
#
# WHY.  $T$ was set per dataset and model from the CENTRALISED convergence epoch, and that
# does not transfer: one round with one local epoch is not one centralised epoch, and the
# mismatch is far larger for SPDNet than for EEGNet.  Reading the learning curves at the
# end of training, EEGNet gains 0.01--0.15 accuracy points per ten rounds -- flat -- while
# SPDNet gains 0.19--2.40.  The SPDNet cells were still improving when the run stopped.
#
# WHY IT MATTERS FOR THE CLAIM.  The paper argues that learning the shared representation
# adds little.  But the learned trunk is climbing faster than the random one at the end
# (+1.12 against +0.10 per ten rounds on Cho2017), so the gap between them is still
# opening.  Reporting truncated runs would invite exactly the objection that sinks the
# result: the learned trunk had not finished learning.  The centralised baselines are run
# to convergence; the federated arms must be too.
#
# WHAT THIS DOES.  The same cells with $T$ multiplied by MULT, written under a `_long`
# tag so nothing existing is touched.  Nothing else changes: same batch, same learning
# rate, same cosine schedule (which is stretched over the new horizon, as it should be).
#
# BOTH ARCHITECTURES ARE INCLUDED.  EEGNet is flat on BNCI and Cho, but it is still
# climbing on Weibo2014 (0.60 / 0.27 / 0.12 points per ten rounds), so it needs the same
# treatment.  Extending everything also keeps the protocol uniform, which is far easier to
# state and to defend than a per-cell budget: every arm is trained until its tail slope
# falls below the tolerance, exactly as the centralised references are.
#
# MODES:
#   bash extend_rounds.sh --list                                "DATASET ARCH ARM SEED"
#   bash extend_rounds.sh <DATASET> <ARCH> <ARM> <SEED>         run exactly one
#   bash extend_rounds.sh                                       loop all (interactive ONLY)
#
# DEFAULT RUN COUNT: 2 archs x 6 arms x 3 datasets x 10 seeds = 360, at MULT=3 rounds --
# except the two probe_rnd arms, where nothing trains during the rounds and one round is
# enough, so 60 of those are nearly free.
# The pass that decides the claim (120 runs):
#     ARMS="shared shared_rnd" bash extend_rounds.sh --list
#
# AFTERWARDS, check it actually converged this time:
#     python3 analysis/check_convergence.py --suffix _long
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
ARCHS=${ARCHS:-"spdnet eegnet"}
ARMS=${ARMS:-"shared fedper probe shared_rnd fedper_rnd probe_rnd"}
MULT=${MULT:-3}
# The suffix encodes the multiplier, so successive budgets live side by side:
# MULT=3 -> _long, MULT=9 -> _x9, and so on.  That is what turns the convergence question
# into something finite: rather than chase an absolute slope that halves every time the
# budget triples, we show that tripling the budget twice leaves every conclusion
# unchanged.  A reviewer can check that claim; an arbitrary tolerance they cannot.
SUFFIX=""
[ "$MULT" -eq 3 ] && SUFFIX="_long"
[ "$MULT" -gt 1 ] && [ "$MULT" -ne 3 ] && SUFFIX="_x${MULT}"

SCHED=cosine
LR_MIN=1e-4
FT_EPOCH_GRID=${FT_EPOCH_GRID:-"25,50,100,200"}
FT_SELECTION=${FT_SELECTION:-wd_and_epochs}
FT_WDS=${FT_WDS:-"0,1e-3,1e-1"}

BASE=/uds_data/listic/thibaultp/EEG_simus_bis

#   dataset : spc  B   lr    h  reeig  T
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
  local d m a s
  for d in "${DATASETS[@]}"; do
    for m in ${ARCHS}; do
      for a in ${ARMS}; do
        for s in "${SEEDS[@]}"; do echo "$d $m $a $s"; done
      done
    done
  done
}

if [ "${1:-}" = "--list" ]; then
  emit_combos
  exit 0
fi

# --- environment ------------------------------------------------------------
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
  local DATASET="$1" MODEL="$2" ARM="$3" SEED="$4"
  case "$MODEL" in spdnet|eegnet) ;; *) echo "FATAL: arch must be spdnet | eegnet, got '$MODEL'"; return 1 ;; esac

  local SPC B LR T MODEL_ARGS AGG
  if [ "$MODEL" = spdnet ]; then
    local H REEIG
    read -r SPC B LR H REEIG T <<< "$(spd_cfg "$DATASET")"
    [ -z "${T:-}" ] && { echo "FATAL: no SPDNet config for $DATASET"; return 1; }
    AGG=projavg
    MODEL_ARGS=(--model spdnet --aggregation projavg
                --batch-size "$B" --learning-rate "$LR"
                --hidden-dim "$H" --epsilon "$REEIG")
  else
    read -r SPC B LR T <<< "$(eeg_cfg "$DATASET")"
    [ -z "${T:-}" ] && { echo "FATAL: no EEGNet config for $DATASET"; return 1; }
    AGG=fedavg
    MODEL_ARGS=(--model eegnet --aggregation fedavg
                --batch-size "$B" --learning-rate "$LR")
  fi
  local TL=$(( T * MULT ))

  # arm -> output directory, tag, trunk state, head mode
  local ARMDIR TAG TRUNK_ARGS=() HEAD_ARGS=()
  case "$ARM" in
    shared)     ARMDIR="$MODEL";            TAG="epsinf${SUFFIX}" ;;
    fedper)     ARMDIR="${MODEL}_localfc";  TAG="epsinf_headtrained${SUFFIX}"
                HEAD_ARGS=(--local-fc --local-fc-mode trained
                           --local-fc-epoch-grid 0) ;;
    probe)      ARMDIR="${MODEL}_localfc";  TAG="epsinf${SUFFIX}"
                HEAD_ARGS=(--local-fc --local-fc-mode frozen_init
                           --local-fc-epoch-grid "$FT_EPOCH_GRID"
                           --local-fc-selection "$FT_SELECTION"
                           --local-fc-weight-decays "$FT_WDS") ;;
    shared_rnd) ARMDIR="$MODEL";            TAG="rndtrunk${SUFFIX}"
                TRUNK_ARGS=(--freeze-trunk) ;;
    fedper_rnd) ARMDIR="${MODEL}_localfc";  TAG="rndtrunk_headtrained${SUFFIX}"
                TRUNK_ARGS=(--freeze-trunk)
                HEAD_ARGS=(--local-fc --local-fc-mode trained
                           --local-fc-epoch-grid 0) ;;
    probe_rnd)  ARMDIR="${MODEL}_localfc";  TAG="rndtrunk${SUFFIX}"
                TRUNK_ARGS=(--freeze-trunk)
                HEAD_ARGS=(--local-fc --local-fc-mode frozen_init
                           --local-fc-epoch-grid "$FT_EPOCH_GRID"
                           --local-fc-selection "$FT_SELECTION"
                           --local-fc-weight-decays "$FT_WDS") ;;
    *) echo "FATAL: arm must be shared | fedper | probe | shared_rnd | fedper_rnd | probe_rnd, got '$ARM'"
       return 1 ;;
  esac
  # The BiMap-only federation scope goes with any local head, on SPDNet.
  if [ "$MODEL" = spdnet ] && [ "${#HEAD_ARGS[@]}" -gt 0 ]; then
    HEAD_ARGS+=(--spdnet-federation-mode bimap_only)
  fi
  # A frozen trunk AND a pinned head means nothing trains during the rounds, so the
  # horizon is irrelevant there; keep one round rather than burn MULT*T of them.
  if [ "$ARM" = probe_rnd ]; then TL=1; fi

  local OUT="$RESULTS_ROOT/${DATASET}/${ARMDIR}/${TAG}/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${ARMDIR}/${TAG} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} ${ARMDIR}/${TAG} seed=${SEED}  T=${TL} (=${MULT}x${T})  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --subjects-per-client "$SPC" \
    --rounds "$TL" --local-epochs 1 --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    "${MODEL_ARGS[@]}" "${TRUNK_ARGS[@]}" "${HEAD_ARGS[@]}" \
    --experiment-name "long_${DATASET}" \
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
echo " run-to-convergence -> ${RESULTS_ROOT}   ${N} runs   $(date -Is)"
echo " archs=[${ARCHS}]  arms=[${ARMS}]  rounds x ${MULT}"
echo "=========================================================================="
rc=0; i=0
while read -r D M A S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$M" "$A" "$S" || rc=$?
done < <(emit_combos)
echo "=========================================================================="
echo " DONE rc=$rc  $(date -Is)"
echo " then:  python3 analysis/check_convergence.py --suffix _long"
echo " every cell must be under the tolerance; if SPDNet still climbs, raise MULT."
echo "=========================================================================="
exit "$rc"
