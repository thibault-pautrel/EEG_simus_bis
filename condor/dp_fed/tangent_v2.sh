#!/bin/bash
# file: condor/dp_fed/tangent_v2.sh
#
# THE NO-NETWORK REFERENCE, v2 configuration.
# Output -> fl_final_v2/<dataset>/<tangent_raw|tangent>/seed<S>/tangent.json
#
# WHAT IT COMPUTES.  Exactly SPDNet with its BiRe block removed:
#
#     Sigma -> trace-normalise -> logm -> vech -> logistic regression
#
# so the only thing dropped against the random-trunk arm is the random Stiefel
# projection, and against the trained arm, that projection AND its training.
#
# NO LEARNING RATE HERE, AND THAT IS THE POINT.  The fit is lbfgs run to convergence; the
# only hyperparameter is the penalty C, chosen per client on that client's own validation
# split from a grid spanning 1e-6 to 1e5.  The learning-rate sweep that the federated arms
#does not apply and must not be assumed to: this reference inherits nothing from the
# tuning, which is what makes it a clean point of comparison.
#
# TWO FITS, and both are needed because they bound different columns:
#   per client  one classifier per client on its own training split -- bounds the
#               personalised arms (FedPer, probe), being the same hypothesis class fitted
#               with all the client's data and no communication constraint.
#   pooled      one classifier on every client's training data at once -- bounds the
#               SHARED-head arm, which is trying to reach that same solution through
#               rounds of averaging.
# The script computes both in one pass; there is no cost to keeping them.
#
# SUBJECTS PER CLIENT MUST MATCH THE FEDERATED CAMPAIGN.  v2 puts one subject per client,
# so the reference must too -- otherwise "the local reference" is not the reference for
# the arms it is being compared against.  SPC is not defaulted silently for that reason.
#
# STD=0 (default) fits the RAW tangent features; STD=1 standardises them.  Raw is what the
# paper reports: standardising fixes the conditioning but removes the relative magnitudes
# of the log-eigenvalues, which are discriminative -- it cost 6 points on Cho2017 and 13 on
# Weibo2014.  Both land in separate directories so the comparison survives.
#
# MODES:
#   bash tangent_v2.sh --list                 "DATASET SEED"
#   bash tangent_v2.sh <DATASET> <SEED>       run exactly one
#   bash tangent_v2.sh                        loop all (interactive ONLY)
#
# 3 datasets x 10 seeds = 30 runs, minutes each: the MOABB load dominates.
set -uo pipefail

DATASETS=(Schirrmeister2017 BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
SPC=${SPC:-1}          # subjects per client; MUST match the federated campaign
STD=${STD:-0}          # 0 = raw features (reported), 1 = standardised (appendix)
CAP=${CAP:-0}          # training trials per client (0 = all)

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
RESULTS_ROOT=${RESULTS_ROOT:-$BASE/fl_final_v2}

run_one() {
  local DATASET="$1" SEED="$2"
  local SUB SC EXTRA=()
  if [ "$STD" = 1 ]; then SUB="tangent"; SC="--standardize"
  else SUB="tangent_raw"; SC="--no-standardize"; fi
  [ "$CAP" -gt 0 ] && { SUB="${SUB}/cap${CAP}"; EXTRA+=(--max-train-per-client "$CAP"); }

  local OUT="$RESULTS_ROOT/${DATASET}/${SUB}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/tangent.json" ]; then
    echo "SKIP  ${DATASET} ${SUB} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} ${SUB} seed=${SEED}  spc=${SPC}  $(date -Is)"
  python3 analysis/tangent_baseline.py \
    --dataset "$DATASET" --seed "$SEED" $SC \
    --subjects-per-client "$SPC" "${EXTRA[@]}" \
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
echo " tangent reference -> ${RESULTS_ROOT}   ${N} runs  spc=${SPC} std=${STD} cap=${CAP}"
echo "=========================================================================="
rc=0; i=0
while read -r D S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$S" || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc  $(date -Is)"
echo " aggregate with:"
echo "   python3 analysis/tangent_baseline.py --summary '${RESULTS_ROOT}/*/tangent_raw/seed*/tangent.json'"
exit "$rc"
