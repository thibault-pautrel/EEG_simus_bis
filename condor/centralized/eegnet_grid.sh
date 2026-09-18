#!/bin/bash
# file: condor/centralized/eegnet_grid.sh
#
# CENTRALISED (batch size x learning rate) GRID -- ONE CONDOR JOB PER CELL AND SEED.
# Output -> centralized_v3/<dataset>/<model>/bs<B>_lr<LR>/seed<S>/centralized_results.json
#
# WHY THIS EXISTS.  EEGNet without a normalisation layer is not the published EEGNet with
# a layer removed, it is a different optimisation problem: nothing rescales the
# activations between the convolutions, so the usable step size and the batch size both
# move.  Inheriting either from the BatchNorm configuration would make the ablation
# measure tuning instead of normalisation, and the paper would be reporting the wrong
# difference.  Both knobs are therefore selected here, centrally and once.
#
# WHAT HAPPENS TO THE RESULT.  The winning pair feeds two places: the centralised
# reference for this arm (centralized_v3.sh) and the batch size of its federated runs
# (lr_sweep_v3.sh, then federated_v3.sh).  Only the RATE is re-swept federated, because
# one local epoch followed by averaging dilutes the effective step; the batch size does
# not move for that reason and is kept from here, which is what keeps the federated and
# centralised runs differing in the federation and in nothing else.
#
# THE PROTOCOL IS THE CAMPAIGN'S PROTOCOL, not a cheaper one: same epoch budget, same
# plateau schedule, same patience, same selection on validation loss.  A cell ranked
# under a shorter horizon would be ranked on how fast it starts, which is not what is
# being chosen.  Three seeds: this RANKS cells, it does not report accuracy, and these
# runs must never appear in a table.
#
# MODES:
#   bash eegnet_grid.sh --list                              "DATASET MODEL B LR SEED"
#   bash eegnet_grid.sh <DATASET> <MODEL> <B> <LR> <SEED>   run exactly one
#
# COUNT: 4 datasets x 4 batch x 5 rates x 3 seeds = 240 jobs.
set -uo pipefail

DATASETS=${DATASETS:-"Schirrmeister2017 BNCI2014_001 Cho2017 Weibo2014"}
# eegnet_nonorm is the arm that needs this.  `eegnet` is accepted so the published
# architecture can be re-gridded under the new protocol if its old table is ever
# suspected, but it is not in the default.
MODELS=${MODELS:-"eegnet_nonorm"}
BATCHES=${BATCHES:-"16 32 64 128"}
LRS=${LRS:-"1e-4 3e-4 1e-3 3e-3 1e-2"}
SEEDS=(7 42 123)

TASK=all_classes
RESAMPLE=128
EPOCHS=${EPOCHS:-1000}

# ---- the protocol, identical centralised and federated ---------------------
SELECT=${SELECT:-val_loss}       # selection, plateau and stopping all read this
PATIENCE=${PATIENCE:-20}         # epochs without improvement before the rate halves
PLATEAU_FACTOR=${PLATEAU_FACTOR:-0.5}
STOP=${STOP:-150}                # epochs without improvement before the run stops
LR_MIN=${LR_MIN:-1e-4}

emit_combos() {
  local d m b lr s
  for d in ${DATASETS}; do
    for m in ${MODELS}; do
      for b in ${BATCHES}; do
        for lr in ${LRS}; do
          for s in "${SEEDS[@]}"; do echo "$d $m $b $lr $s"; done
        done
      done
    done
  done
}

if [ "${1:-}" = "--list" ]; then emit_combos; exit 0; fi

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

# Model directory name -> the normalisation flags it stands for.  One mapping, used by
# every script in the campaign, so a directory can never disagree with the arm inside it.
model_args() {
  case "$1" in
    eegnet)        MODEL_ARGS=(--model eegnet --eegnet-norm-type batch
                               --eegnet-norm-scope local) ;;
    eegnet_nonorm) MODEL_ARGS=(--model eegnet --eegnet-norm-type none) ;;
    *) echo "FATAL: model must be eegnet | eegnet_nonorm, got '$1'"; return 2 ;;
  esac
  return 0
}

run_one() {
  local DATASET="$1" MODEL="$2" B="$3" LR="$4" SEED="$5"
  local MODEL_ARGS=()
  model_args "$MODEL" || return $?

  local OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/bs${B}_lr${LR}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/centralized_results.json" ]; then
    echo "SKIP  ${DATASET} ${MODEL} B=${B} lr=${LR} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} ${MODEL} B=${B} lr=${LR} seed=${SEED} epochs=${EPOCHS}"
  echo "      $(date -Is)"

  # No --subjects: the centralised runs always use the full cohort.
  python experiments/run_centralized_experiment.py \
    "${MODEL_ARGS[@]}" --dataset "$DATASET" --task "$TASK" \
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
echo " then:  python3 analysis/pick_centralized_hparams.py --root centralized_v3 --emit-sh"
exit "$rc"
