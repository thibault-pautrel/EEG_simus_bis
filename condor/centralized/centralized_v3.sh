#!/bin/bash
# file: condor/centralized/centralized_v3.sh
#
# CENTRALISED REFERENCES, v3 PROTOCOL -- ONE CONDOR JOB PER (dataset, model, seed).
# Output -> centralized_v3/<dataset>/<model>/seed<S>/centralized_results.json
#
# WHAT CHANGES FROM centralized.sh, AND WHY.
#   selection on validation LOSS   one metric now drives the plateau schedule, the
#                                  stopping rule and which checkpoint the test evaluation
#                                  reloads, and the federated protocol uses the same one
#                                  on the pooled validation loss.  The accuracy on a
#                                  small validation split is a step function: it ties, a
#                                  rule that needs a strict improvement treats a tie as a
#                                  failure, and the schedule and the stopping rule then
#                                  fire on quantisation rather than on convergence.
#   patience 150, not 75
#   1000 epochs, not 500           with a longer patience the budget has to grow or the
#                                  stopping rule never gets the chance to fire.  It is a
#                                  BUDGET: `hit_budget` in the results file is True when
#                                  it ran out first, and such a run has not plateaued.
#   plateau knobs are explicit     factor and patience passed on the command line instead
#                                  of hard-coded in the training loop, so the centralised
#                                  and federated schedules are visibly the same schedule.
#   a third model                  eegnet_nonorm, EEGNet with no normalisation layer.
#   the table is re-gridded         every (batch size, rate) pair below was selected under
#                                   the OLD rule, on validation accuracy with a patience
#                                   of 75.  A pair chosen under one rule is not the pair
#                                   the other would have chosen, so the whole table is
#                                   re-selected by condor/centralized/centralized_grid.sub
#                                   and the old rows are kept only as commented reference.
#
# THERE IS NO CENTRALISED eegnet_fedbn.  The federation scope of BatchNorm has no meaning
# without federation: centrally that arm IS `eegnet`, and giving it a directory of its own
# would put the same numbers in the table twice under two names.
#
# HYPERPARAMETERS.  The spdnet and eegnet rows are the existing centralised table.  The
# eegnet_nonorm row is left TODO and must be filled from
#   python3 analysis/pick_centralized_hparams.py --root centralized_v3 --emit-sh
# after condor/centralized/eegnet_grid.sub has run.  An unfilled cell makes that run fail
# loudly rather than silently pick a default, because a default here would produce a
# plausible-looking number nobody chose.
#
# MODES:
#   bash centralized_v3.sh --list                        "DATASET MODEL SEED"
#   bash centralized_v3.sh <DATASET> <MODEL> <SEED>      run exactly one
#
# COUNT: 4 datasets x 3 models x 10 seeds = 120 jobs.
set -uo pipefail

DATASETS=${DATASETS:-"Schirrmeister2017 BNCI2014_001 Cho2017 Weibo2014"}
MODELS=${MODELS:-"spdnet eegnet eegnet_nonorm"}
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)

TASK=all_classes
RESAMPLE=128                 # never upsamples; >128 Hz datasets downsample to 128
EPOCHS=${EPOCHS:-1000}

# ---- the protocol, identical centralised and federated ---------------------
SELECT=${SELECT:-val_loss}
PATIENCE=${PATIENCE:-20}
PLATEAU_FACTOR=${PLATEAU_FACTOR:-0.5}
STOP=${STOP:-150}
LR_MIN=${LR_MIN:-1e-4}

# --- per-(dataset, model) hyperparameters -----------------------------------
# Dataset strings MUST match the keys of DATASET_CONFIGS:
#   python -c "from data.registry import DATASET_CONFIGS; print(sorted(DATASET_CONFIGS))"
# HIDDEN and EPS are ARCHITECTURE and are not re-selected: changing them would change what
# the model IS between the old campaign and this one.  BATCH and LR are, and are filled
# from analysis/pick_centralized_hparams.py.  An unfilled cell makes the run fail loudly
# rather than pick a default, because a default here produces a plausible-looking number
# nobody chose.
lookup_hparams() {
  HIDDEN=TODO; BATCH=TODO; EPS=TODO; LR=TODO
  case "$1" in
    # -- architecture, fixed ---------------------------------------------------
    BNCI2014_001:spdnet)      HIDDEN=16; EPS=8e-5 ;;&
    Weibo2014:spdnet)         HIDDEN=20; EPS=2e-5 ;;&
    Cho2017:spdnet)           HIDDEN=16; EPS=6e-5 ;;&
    Schirrmeister2017:spdnet) HIDDEN=16; EPS=4e-6 ;;&
    PhysionetMI:spdnet)       HIDDEN=16; EPS=6e-5 ;;&
    # -- optimisation, FILL IN from the grid -----------------------------------
    # Selected on validation loss by analysis/pick_centralized_hparams.py.  The four
    # rows still commented are the ones where the grid picked an EDGE cell along a
    # monotone trend, so a top-up is pending and a value here would be premature.
    BNCI2014_001:spdnet)             BATCH=24; LR=3e-3 ;;
    Cho2017:spdnet)                  BATCH=32; LR=3e-4 ;;   
    Weibo2014:spdnet)                BATCH=16; LR=1e-3 ;;
    Schirrmeister2017:spdnet)        BATCH=24; LR=3e-4 ;; 
    BNCI2014_001:eegnet)             BATCH=32; LR=3e-3 ;;
    Cho2017:eegnet)                  BATCH=32; LR=1e-2 ;;   
    Weibo2014:eegnet)                BATCH=16; LR=1e-3 ;;
    Schirrmeister2017:eegnet)        BATCH=128; LR=3e-3 ;;   
    BNCI2014_001:eegnet_nonorm)      BATCH=128; LR=1e-2 ;;  
    Cho2017:eegnet_nonorm)           BATCH=16; LR=1e-3 ;;
    Weibo2014:eegnet_nonorm)         BATCH=32; LR=1e-3 ;;
    Schirrmeister2017:eegnet_nonorm) BATCH=16; LR=1e-3 ;; 
    PhysionetMI:spdnet)              BATCH=8; LR=0.003 ;;
    PhysionetMI:eegnet)              BATCH=8; LR=0.001 ;;
    *) ;;
    *) ;;
  esac
  case "$1" in
    *:spdnet|*:eegnet|*:eegnet_nonorm) return 0 ;;
    *) echo "FATAL: no hyperparameter row for '$1' -- add a case"; return 3 ;;
  esac
}

emit_combos() {
  local d m s
  for d in ${DATASETS}; do
    for m in ${MODELS}; do
      for s in "${SEEDS[@]}"; do echo "$d $m $s"; done
    done
  done
}

if [ "${1:-}" = "--list" ]; then emit_combos; exit 0; fi

# --- environment ------------------------------------------------------------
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

run_one() {
  local DATASET="$1" MODEL="$2" SEED="$3"
  lookup_hparams "${DATASET}:${MODEL}" || return 3

  local MODEL_ARGS=()
  case "$MODEL" in
    spdnet)
      for v in HIDDEN BATCH EPS LR; do
        [ "${!v}" = TODO ] && { echo "FATAL: $v is TODO for ${DATASET}:${MODEL}"; return 4; }
      done
      MODEL_ARGS=(--model spdnet --hidden-dim "$HIDDEN" --epsilon "$EPS") ;;
    eegnet)
      for v in BATCH LR; do
        [ "${!v}" = TODO ] && { echo "FATAL: $v is TODO for ${DATASET}:${MODEL}"; return 4; }
      done
      MODEL_ARGS=(--model eegnet --eegnet-norm-type batch --eegnet-norm-scope local) ;;
    eegnet_nonorm)
      for v in BATCH LR; do
        [ "${!v}" = TODO ] && { echo "FATAL: $v is TODO for ${DATASET}:${MODEL}. Run"
                                echo "       condor/centralized/eegnet_grid.sub, then"
                                echo "       python3 analysis/pick_centralized_hparams.py \\"
                                echo "               --root centralized_v3 --emit-sh"
                                echo "       and fill lookup_hparams() in this script."
                                return 4; }
      done
      MODEL_ARGS=(--model eegnet --eegnet-norm-type none) ;;
    *) echo "FATAL: model must be spdnet | eegnet | eegnet_nonorm, got '$MODEL'"
       return 2 ;;
  esac

  # There is no centralised eegnet_fedbn: the federation scope of BatchNorm has no
  # meaning without federation, so centrally that arm IS `eegnet`.
  local OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/centralized_results.json" ]; then
    echo "SKIP  ${DATASET} ${MODEL} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} ${MODEL} seed=${SEED}  B=${BATCH} lr=${LR} epochs=${EPOCHS}"
  echo "      select=${SELECT} stop=${STOP}  $(date -Is)"

  # No --subjects: the centralised reference always uses the full cohort.
  python experiments/run_centralized_experiment.py \
    "${MODEL_ARGS[@]}" --dataset "$DATASET" --task "$TASK" \
    --batch-size "$BATCH" --learning-rate "$LR" \
    --epochs "$EPOCHS" --resample "$RESAMPLE" --seed "$SEED" \
    --selection-metric "$SELECT" \
    --early-stopping-patience "$STOP" \
    --lr-plateau-patience "$PATIENCE" --lr-plateau-factor "$PLATEAU_FACTOR" \
    --lr-min "$LR_MIN" \
    --experiment-name "centralized_v3_${DATASET}" \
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
echo " centralised references v3   ${N} runs   datasets=[${DATASETS}]  $(date -Is)"
echo "=========================================================================="
rc=0; i=0
while read -r D M S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$M" "$S" || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc  $(date -Is)"
exit "$rc"
