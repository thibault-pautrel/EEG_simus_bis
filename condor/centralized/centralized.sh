#!/bin/bash
# file: condor/centralized/centralized.sh
#
# Centralized references -- ONE CONDOR JOB PER (dataset, model, seed).
# Output -> centralized/<dataset>/<model>/seed<S>/centralized_results.json
#
# WHY THIS REPLACES THE MONOLITHIC VERSION.  The previous script ran two models over ten
# seeds sequentially inside a single job, and its submit file asked for a GPU.  Both were
# costing far more than they bought: the twenty runs are independent, so serialising them
# turns a twenty-way parallel job into one long one, and a GPU request puts the job behind
# every other GPU user on the pool -- which is exactly why it sat idle.  One local step of
# these models takes tens of milliseconds on four CPU threads, and none of the federated
# campaigns request a GPU either, so asking for one here was buying a scarce resource the
# work does not use.
#
# WHAT IS UNCHANGED.  The hyperparameters, the budget of 500 epochs, the seeds, the full
# subject list, and the skip-on-existing-result behaviour.  Only the scheduling changed,
# so results are directly comparable with any centralized runs already on disk.
#
# MODES:
#   bash centralized.sh --list                        "DATASET MODEL SEED"
#   bash centralized.sh <DATASET> <MODEL> <SEED>      run exactly one
#   bash centralized.sh                               loop all (interactive ONLY)
#
# DATASETS is the list --list emits; override it to restrict, e.g.
#   DATASETS="Schirrmeister2017" bash centralized.sh --list      # 20 jobs
set -uo pipefail

DATASETS=${DATASETS:-"Schirrmeister2017 BNCI2014_001 Cho2017 Weibo2014"}
MODELS=${MODELS:-"spdnet eegnet"}
# RANDOM-TRUNK CONTROL.  TRUNK=random pins everything but the classifier head at its
# initialisation and writes under model name "<model>_rndtrunk", so the learned runs are
# untouched.  It completes the learned-vs-random contrast in the third protocol: federated
# and purely local both have this arm already, and centralized is the case most favourable
# to learning, since the representation sees every client's data at once.  If a random
# BiMap nearly matches a learned one even there, the finding does not depend on federation.
TRUNK=${TRUNK:-learned}
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)

TASK=all_classes
EPOCHS=${EPOCHS:-500}
RESAMPLE=128                 # never upsamples; >128 Hz datasets downsample to 128

# --- per-(dataset, model) hyperparameters -----------------------------------
# Dataset strings MUST match the keys of DATASET_CONFIGS:
#   python -c "from data.registry import DATASET_CONFIGS; print(sorted(DATASET_CONFIGS))"
# An unfilled cell stays TODO and makes that run fail loudly rather than silently pick a
# default -- a default here would produce a plausible-looking number nobody chose.
lookup_hparams() {
  HIDDEN=TODO; BATCH=TODO; EPS=TODO; LR=TODO
  case "$1" in
    BNCI2014_001:spdnet)      HIDDEN=16; BATCH=24; EPS=8e-5; LR=3e-3 ;;
    BNCI2014_001:eegnet)                 BATCH=64;           LR=3e-3 ;;
    Weibo2014:spdnet)         HIDDEN=20; BATCH=16; EPS=2e-5; LR=3e-3 ;;
    Weibo2014:eegnet)                    BATCH=64;           LR=3e-3 ;;
    Cho2017:spdnet)           HIDDEN=16; BATCH=32; EPS=6e-5; LR=3e-3 ;;
    Cho2017:eegnet)                      BATCH=32;           LR=3e-3 ;;
    Schirrmeister2017:spdnet) HIDDEN=16; BATCH=32; EPS=4e-6; LR=3e-3 ;;
    Schirrmeister2017:eegnet)            BATCH=64;           LR=3e-3 ;;
    PhysionetMI:spdnet)       HIDDEN=16; BATCH=16; EPS=1e-4; LR=3e-3 ;;
    PhysionetMI:eegnet)                  BATCH=32;           LR=3e-3 ;;
    *) echo "FATAL: no hyperparameter row for '$1' -- add a case"; return 3 ;;
  esac
  return 0
}

emit_combos() {
  local d m s
  for d in ${DATASETS}; do
    for m in ${MODELS}; do
      for s in "${SEEDS[@]}"; do echo "$d $m $s"; done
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

run_one() {
  local DATASET="$1" MODEL="$2" SEED="$3"
  lookup_hparams "${DATASET}:${MODEL}" || return 3
  case "$MODEL" in
    spdnet) for v in HIDDEN BATCH EPS LR; do
              [ "${!v}" = TODO ] && { echo "FATAL: $v is TODO for ${DATASET}:${MODEL}";
                                      return 4; }
            done ;;
    eegnet) for v in BATCH LR; do
              [ "${!v}" = TODO ] && { echo "FATAL: $v is TODO for ${DATASET}:${MODEL}";
                                      return 4; }
            done ;;
    *) echo "FATAL: model must be spdnet | eegnet, got '$MODEL'"; return 2 ;;
  esac

  local SUB="$MODEL" FREEZE=()
  if [ "$TRUNK" = random ]; then SUB="${MODEL}_rndtrunk"; FREEZE=(--freeze-trunk); fi
  local OUT="$BASE/centralized/${DATASET}/${SUB}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/centralized_results.json" ]; then
    echo "SKIP  ${DATASET} ${SUB} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} ${SUB} seed=${SEED}  B=${BATCH} lr=${LR} epochs=${EPOCHS}"
  echo "      $(date -Is)"

  # No --subjects: the centralized reference always uses the full cohort.
  if [ "$MODEL" = spdnet ]; then
    python experiments/run_centralized_experiment.py \
      --model spdnet --dataset "$DATASET" --task "$TASK" \
      --hidden-dim "$HIDDEN" --batch-size "$BATCH" --epsilon "$EPS" \
      --learning-rate "$LR" "${FREEZE[@]}" \
      --epochs "$EPOCHS" --resample "$RESAMPLE" --seed "$SEED" \
      --experiment-name "centralized_${DATASET}" \
      --save-dir "$OUT" > "$OUT/run.log" 2>&1
  else
    python experiments/run_centralized_experiment.py \
      --model eegnet --dataset "$DATASET" --task "$TASK" \
      --batch-size "$BATCH" --learning-rate "$LR" "${FREEZE[@]}" \
      --epochs "$EPOCHS" --resample "$RESAMPLE" --seed "$SEED" \
      --experiment-name "centralized_${DATASET}" \
      --save-dir "$OUT" > "$OUT/run.log" 2>&1
  fi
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
echo " centralized references   ${N} runs   trunk=${TRUNK}  datasets=[${DATASETS}]"
echo "=========================================================================="
rc=0; i=0
while read -r D M S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$M" "$S" || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc  $(date -Is)"
exit "$rc"