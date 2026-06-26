#!/bin/bash
# file: condor/centralized/centralized.sh
#
# Centralized baseline runner -- TEMPLATE, one dataset per invocation.
# Runs SEQUENTIALLY: spdnet over all seeds, then eegnet over all seeds, one
# Python process at a time. ALWAYS the full dataset (all subjects).
# Hyperparameters looked up per (dataset, model) from the table below; unfilled
# entries fail fast. Completed seeds (centralized_results.json present) are
# skipped on restart unless FORCE=1 is set -> safe to resume after preemption.
#
#   The dataset is set in the DATASET= line below -- edit that ONE line for
#   other datasets, then resubmit. Force rerun of completed seeds: set FORCE=1
#   in the environment (see the .sub).
set -uo pipefail

# >>> SET THE DATASET HERE (change this one line for other datasets) <<<
# Must match a key of DATASET_CONFIGS:
#   BNCI2014_001 | Weibo2014 | Cho2017 | Schirrmeister2017 | PhysionetMI
DATASET="Weibo2014"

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

# --- scope / fixed knobs ----------------------------------------------------
SUBJ_ARG=""                  # empty --subjects -> get_subjects() = ALL subjects
TASK=all_classes
EPOCHS=300
RESAMPLE=128                 # never upsamples; >128 Hz datasets downsample to 128

MODELS=(spdnet eegnet)                 # run in this order, sequentially
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)   # sweep's 7/42/123 + 7 evenly spaced (10 seeds)

# --- per-(dataset, model) best hyperparameters ------------------------------
# Dataset strings MUST match --dataset choices (keys of DATASET_CONFIGS):
#   python -c "from data.registry import DATASET_CONFIGS; print(sorted(DATASET_CONFIGS))"
# Sets HIDDEN BATCH EPS LR. Leave untuned cells as TODO -> that model is skipped
# (with a loud message), the rest of the job still runs.
lookup_hparams() {
  HIDDEN=TODO; BATCH=TODO; EPS=TODO; LR=TODO
  case "$1" in
    BNCI2014_001:spdnet)        HIDDEN=16;   BATCH=24;   EPS=8e-5; LR=3e-3 ;;
    BNCI2014_001:eegnet)                     BATCH=64;             LR=3e-3 ;;

    Weibo2014:spdnet)           HIDDEN=TODO; BATCH=16; EPS=2e-5; LR=3e-3 ;;
    Weibo2014:eegnet)                        BATCH=64;           LR=3e-3 ;;

    Cho2017:spdnet)             HIDDEN=16; BATCH=32; EPS=6e-5; LR=3e-3 ;;
    Cho2017:eegnet)                          BATCH=32;           LR=3e-3 ;;

    Schirrmeister2017:spdnet)   HIDDEN=16; BATCH=32; EPS=4e-6; LR=3e-3 ;;
    Schirrmeister2017:eegnet)                BATCH=64;           LR=3e-3 ;;

    PhysionetMI:spdnet)         HIDDEN=TODO; BATCH=TODO; EPS=TODO; LR=TODO ;;
    PhysionetMI:eegnet)                      BATCH=TODO;           LR=TODO ;;

    *) echo "FATAL: no hparam entry for '$1' -- add a case row"; return 3 ;;
  esac
  return 0
}

# return nonzero (don't exit) if a required knob is still TODO
need() { for v in "$@"; do
  if [ "${!v}" = "TODO" ]; then
    echo "[skip] $v is TODO for ${DATASET}:${MODEL} -- fill it from the sweep best_config"; return 1
  fi
done; return 0; }

echo "== host =="; hostname
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || echo "(no GPU visible)"
echo "== centralized ${DATASET} subjects=[ALL] START: $(date -Is) =="

overall_rc=0
FAILED=()

for MODEL in "${MODELS[@]}"; do
  lookup_hparams "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${MODEL}/lookup"); continue; }
  case "$MODEL" in
    spdnet) need HIDDEN BATCH EPS LR || { overall_rc=4; FAILED+=("${MODEL}/hparams"); continue; } ;;
    eegnet) need BATCH LR            || { overall_rc=4; FAILED+=("${MODEL}/hparams"); continue; } ;;
    *)      echo "FATAL: unknown model '$MODEL'"; overall_rc=2; continue ;;
  esac

  echo ""
  echo "############################################################"
  echo "# ${MODEL}  hp{hidden=${HIDDEN} batch=${BATCH} eps=${EPS} lr=${LR}}"
  echo "############################################################"

  for SEED in "${SEEDS[@]}"; do
    OUT="$BASE/centralized/${DATASET}/${MODEL}/seed${SEED}"
    mkdir -p "$OUT"
    RESULT="$OUT/centralized_results.json"
    if [ -z "${FORCE:-}" ] && [ -f "$RESULT" ]; then
      echo "-- ${MODEL} seed=${SEED} SKIP (found results; FORCE=1 to rerun): $(date -Is) --"
      continue
    fi

    echo "-- ${MODEL} seed=${SEED} start: $(date -Is) -> $OUT/run.log --"
    if [ "$MODEL" = "spdnet" ]; then
      python experiments/run_centralized_experiment.py \
        --model spdnet --dataset "$DATASET" $SUBJ_ARG --task "$TASK" \
        --hidden-dim "$HIDDEN" --batch-size "$BATCH" --epsilon "$EPS" --learning-rate "$LR" \
        --epochs "$EPOCHS" --resample "$RESAMPLE" --seed "$SEED" \
        --experiment-name "centralized_${DATASET}" \
        --save-dir "$OUT" > "$OUT/run.log" 2>&1
    else
      python experiments/run_centralized_experiment.py \
        --model eegnet --dataset "$DATASET" $SUBJ_ARG --task "$TASK" \
        --batch-size "$BATCH" --learning-rate "$LR" \
        --epochs "$EPOCHS" --resample "$RESAMPLE" --seed "$SEED" \
        --experiment-name "centralized_${DATASET}" \
        --save-dir "$OUT" > "$OUT/run.log" 2>&1
    fi
    rc=$?
    echo "-- ${MODEL} seed=${SEED} done (rc=$rc): $(date -Is) --"
    if [ "$rc" -ne 0 ]; then overall_rc=$rc; FAILED+=("${MODEL}/seed${SEED}"); fi
  done
done

echo ""
echo "== centralized ${DATASET} DONE (rc=$overall_rc): $(date -Is) =="
if [ "${#FAILED[@]}" -gt 0 ]; then
  printf '   FAILED/SKIPPED-INCOMPLETE: %s\n' "${FAILED[*]}"
fi
exit "$overall_rc"