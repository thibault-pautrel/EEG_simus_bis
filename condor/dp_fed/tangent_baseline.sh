#!/bin/bash
# file: condor/dp_fed/tangent_baseline.sh
#
# THE NO-NETWORK BASELINE: log-Euclidean tangent features + logistic regression.
# Output -> fl_final/<dataset>/tangent/seed<S>/tangent.json
#
# WHY.  A BiMap left at its random initialisation, followed by a personalised linear
# probe, matches the trained federated SPDNet.  The next question is whether the network
# contributes anything at all: what does the same pipeline WITHOUT the BiMap score?
# This computes exactly SPDNet minus its only learned layer --
#
#     Sigma -> trace-normalise -> logm -> vech -> logistic regression
#
# -- so the single thing dropped against the random-trunk arm is the random Stiefel
# projection, and against the trained arm, that projection AND its training.
#
# TWO HEAD SCOPES, mirroring the federated design:
#   personalised  one classifier per client, fitted on its own training split, its
#                 regularisation chosen on its own validation split.  The counterpart of
#                 the local-FC arm.
#   pooled        one classifier fitted on every client's training data at once.  The
#                 counterpart of the federated head, and an UPPER bound on it: a central
#                 fit sees the pooled data directly rather than through rounds of
#                 averaging.  If the federated arm does not beat this, federation is
#                 buying nothing on this task.
#
# The clients, splits and seeds are rebuilt exactly as the federated runs build them, so
# the numbers belong in the same table.
#
# ONE JOB PER (dataset, seed), each writing its OWN json: the result file is rewritten
# whole, so jobs must not share a path.  Aggregate afterwards with --summary.
#
# MODES:
#   bash tangent_baseline.sh --list                 "DATASET SEED"
#   bash tangent_baseline.sh <DATASET> <SEED>       run exactly one
#   bash tangent_baseline.sh                        loop all (interactive ONLY)
#
# 3 datasets x 10 seeds = 30 runs, minutes each: the dataset load dominates, the fit is
# a logistic regression on a few hundred features.
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)

emit_combos() {
  local d s
  for d in "${DATASETS[@]}"; do
    for s in "${SEEDS[@]}"; do echo "$d $s"; done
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

# STD=1 (default) standardises the tangent features; STD=0 fits them raw.  The two are
# reported side by side: standardising fixes the conditioning but removes the relative
# magnitudes of the log-eigenvalues, which are discriminative -- 6 points on Cho2017 and
# 13 on Weibo2014 on this campaign.  Raw runs land in tangent_raw/ so both survive.
STD=${STD:-1}

run_one() {
  local DATASET="$1" SEED="$2"
  local SUB="tangent" SC="--standardize"
  [ "$STD" = 0 ] && { SUB="tangent_raw"; SC="--no-standardize"; }
  local OUT="$RESULTS_ROOT/${DATASET}/${SUB}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/tangent.json" ]; then
    echo "SKIP  ${DATASET} ${SUB} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} ${SUB} seed=${SEED}  $(date -Is)"
  python3 analysis/tangent_baseline.py \
    --dataset "$DATASET" --seed "$SEED" $SC \
    --out "$OUT/tangent.json" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 2 ]; then
  run_one "$1" "$2"
  exit $?
fi

N=$(emit_combos | wc -l)
echo "=========================================================================="
echo " tangent-space baseline -> ${RESULTS_ROOT}/*/tangent/   ${N} runs  $(date -Is)"
echo "=========================================================================="
rc=0; i=0
while read -r D S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$S" || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc  $(date -Is)"
echo " aggregate with:"
echo "   python3 analysis/tangent_baseline.py --summary 'fl_final/*/tangent/seed*/tangent.json'"
exit "$rc"