#!/bin/bash
# file: condor/centralized/centralized_grid.sh
#
# CENTRALISED (batch size x learning rate) GRID -- ONE CONDOR JOB PER CELL AND SEED.
# Output -> centralized_v3/<dataset>/<model>/bs<B>_lr<LR>/seed<S>/centralized_results.json
#
# WHY RE-GRID EVERYTHING AND NOT ONLY THE NEW ARM.  The existing centralised table was
# selected under the old protocol: on validation ACCURACY, with a patience of 75 and a
# budget of 500 epochs.  The protocol now selects on validation LOSS with a patience of
# 150, and a pair chosen under one rule is not the pair the other rule would have chosen.
# Reusing it is the same inheritance the campaign exists to remove.  And EEGNet without a
# normalisation layer is not the published EEGNet minus a layer: nothing rescales the
# activations between convolutions, so both knobs move and neither transfers.
#
# WHAT HAPPENS TO THE RESULT.  The winning pair feeds two places: the centralised
# reference for that model (centralized_v3.sh) and the BATCH SIZE of its federated runs
# (lr_sweep_v3.sh, then federated_v3.sh).  Only the RATE is re-swept federated, because
# one local epoch followed by averaging dilutes the effective step; the batch size does
# not move for that reason and is kept from here, which is what keeps the federated and
# centralised runs differing in the federation and in nothing else.
#
# WHAT IS NOT SWEPT.  For SPDNet, the BiMap output dimension d and the ReEig floor stay at
# the values in arch() below.  They are architecture, not optimisation, and re-selecting
# them here would change what the model IS between the old campaign and this one.
#
# THE PROTOCOL IS THE CAMPAIGN'S PROTOCOL, not a cheaper one: same epoch budget, same
# plateau schedule, same patience, same selection on validation loss.  A cell ranked under
# a shorter horizon would be ranked on how fast it starts, which is not what is being
# chosen.  Three seeds: this RANKS cells, it does not report accuracy, and these runs must
# never appear in a table.
#
# MODES:
#   bash centralized_grid.sh --list                              "DATASET MODEL B LR SEED"
#   bash centralized_grid.sh <DATASET> <MODEL> <B> <LR> <SEED>   run exactly one
#
# COUNT with the defaults, per dataset: spdnet 4x4 + eegnet 4x5 + eegnet_nonorm 4x5 = 56
# cells, times 3 seeds = 168 jobs per dataset, 672 over the four.
set -uo pipefail

DATASETS=${DATASETS:-"Schirrmeister2017 BNCI2014_001 Cho2017 Weibo2014"}
MODELS=${MODELS:-"spdnet eegnet eegnet_nonorm"}
SEEDS=(7 42 123)

# Grids.  Each brackets the value its model is expected to want and extends past it on
# both sides, so that "the old value was best after all" stays a possible outcome rather
# than being excluded by construction.  A winner at an edge is a signal to widen, and
# pick_centralized_hparams.py says so.
BATCH_SPD=${BATCH_SPD:-"16 24 32 64"}
BATCH_EEG=${BATCH_EEG:-"16 32 64 128"}
LR_SPD=${LR_SPD:-"3e-4 1e-3 3e-3 1e-2"}
LR_EEG=${LR_EEG:-"1e-4 3e-4 1e-3 3e-3 1e-2"}
LR_NONORM=${LR_NONORM:-"1e-4 3e-4 1e-3 3e-3 1e-2"}

TASK=all_classes
RESAMPLE=128
EPOCHS=${EPOCHS:-1000}

# Restrict the grid to a subset of subjects.  Ranking cells is not measuring accuracy, so
# half a cohort is enough and halves the compute -- but these runs must then never be
# reported, and the winning batch size is being read off a smaller training set than the
# reference will have.  Empty (the default) uses the full cohort.
SUBJECTS=${SUBJECTS:-}

# ---- the protocol, identical centralised and federated ---------------------
SELECT=${SELECT:-val_loss}       # selection, plateau and stopping all read this
PATIENCE=${PATIENCE:-20}         # epochs without improvement before the rate halves
PLATEAU_FACTOR=${PLATEAU_FACTOR:-0.5}
STOP=${STOP:-150}                # epochs without improvement before the run stops
LR_MIN=${LR_MIN:-1e-4}

# SPDNet architecture, NOT swept:  dataset : d  eps_ReEig
arch() {
  case "$1" in
    BNCI2014_001)      echo "16 8e-5" ;;
    Cho2017)           echo "16 6e-5" ;;
    Weibo2014)         echo "20 2e-5" ;;
    Schirrmeister2017) echo "16 4e-6" ;;
    PhysionetMI)       echo "16 1e-4" ;;
    *) echo "" ;;
  esac
}

emit_combos() {
  local d m b lr s batches rates
  for d in ${DATASETS}; do
    for m in ${MODELS}; do
      case "$m" in
        spdnet)        batches="$BATCH_SPD"; rates="$LR_SPD" ;;
        eegnet)        batches="$BATCH_EEG"; rates="$LR_EEG" ;;
        eegnet_nonorm) batches="$BATCH_EEG"; rates="$LR_NONORM" ;;
        *) echo "FATAL: unknown model '$m'" >&2; return 1 ;;
      esac
      for b in ${batches}; do
        for lr in ${rates}; do
          for s in "${SEEDS[@]}"; do echo "$d $m $b $lr $s"; done
        done
      done
    done
  done
}

if [ "${1:-}" = "--list" ]; then emit_combos; exit $?; fi

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
RESULTS_ROOT="$BASE/centralized_v3"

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

# Model directory name -> the flags it stands for.  ONE mapping, shared by every script in
# the campaign, so a results directory can never disagree with the arm inside it.
#
#   eegnet         BatchNorm.  Centrally the federation scope means nothing, so this row
#                  also serves eegnet_fedbn: there is exactly one centralised EEGNet with
#                  BatchNorm, and giving the two federated scopes separate centralised
#                  directories would put the same numbers in the table twice.
#   eegnet_nonorm  no normalisation layer at all.
model_args() {
  local DATASET="$2" D EPS
  case "$1" in
    spdnet)
      read -r D EPS <<< "$(arch "$DATASET")"
      [ -z "${EPS:-}" ] && { echo "FATAL: no architecture row for $DATASET"; return 1; }
      MODEL_ARGS=(--model spdnet --hidden-dim "$D" --epsilon "$EPS") ;;
    eegnet)
      MODEL_ARGS=(--model eegnet --eegnet-norm-type batch) ;;
    eegnet_nonorm)
      MODEL_ARGS=(--model eegnet --eegnet-norm-type none) ;;
    *) echo "FATAL: unknown model '$1'"; return 2 ;;
  esac
  return 0
}

run_one() {
  local DATASET="$1" MODEL="$2" B="$3" LR="$4" SEED="$5"
  local MODEL_ARGS=()
  model_args "$MODEL" "$DATASET" || return $?

  local SUBJ_ARG=()
  [ -n "$SUBJECTS" ] && SUBJ_ARG=(--subjects ${SUBJECTS//,/ })

  local OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/bs${B}_lr${LR}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/centralized_results.json" ]; then
    echo "SKIP  ${DATASET} ${MODEL} B=${B} lr=${LR} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} ${MODEL} B=${B} lr=${LR} seed=${SEED} epochs=${EPOCHS}"
  echo "      select=${SELECT} stop=${STOP}  $(date -Is)"

  python experiments/run_centralized_experiment.py \
    "${MODEL_ARGS[@]}" --dataset "$DATASET" --task "$TASK" \
    "${SUBJ_ARG[@]}" \
    --batch-size "$B" --learning-rate "$LR" \
    --epochs "$EPOCHS" --resample "$RESAMPLE" --seed "$SEED" \
    --selection-metric "$SELECT" \
    --early-stopping-patience "$STOP" \
    --lr-plateau-patience "$PATIENCE" --lr-plateau-factor "$PLATEAU_FACTOR" \
    --lr-min "$LR_MIN" \
    --experiment-name "grid_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 5 ]; then run_one "$1" "$2" "$3" "$4" "$5"; exit $?; fi

N=$(emit_combos | wc -l)
echo "=== centralised grid -> ${RESULTS_ROOT}   ${N} runs  $(date -Is) ==="
rc=0; i=0
while read -r D M B LR S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$M" "$B" "$LR" "$S" || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc"
echo " then:  python3 analysis/pick_centralized_hparams.py --root centralized_v3 \\"
echo "                --models ${MODELS} --emit-sh"
exit "$rc"
