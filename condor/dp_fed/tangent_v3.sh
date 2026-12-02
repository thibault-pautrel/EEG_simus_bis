#!/bin/bash
# file: condor/dp_fed/tangent_v3.sh
#
# TS+LR PER SUBJECT, ON THE SPLITS OF THE v3 CAMPAIGN.
# Output -> tangent_v3/<dataset>/<reference>/seed<S>/tangent.json
#
# Tangent features of the trace-normalised covariances, then a logistic regression, C
# chosen on the validation split:
#   personalised  one classifier per subject (one subject per client), the classical
#                 single-subject baseline;
#   pooled        one classifier on every subject's training data.
# Two tangent spaces (--reference):
#   identity      log-Euclidean, SPDNet without its BiMap;
#   riemann       at the Riemannian mean of the training covariances (pyriemann), per
#                 subject for the personalised fit, pooled for the pooled fit.
# Raw features (no standardisation), as in the v2 reference. Unlike the v2 runs, the split
# follows the seed (data_split_seed = seed), as in the federated and centralised v3 runs.
#
# MODES:
#   bash tangent_v3.sh --list                          "DATASET SEED REFERENCE"
#   bash tangent_v3.sh <DATASET> <SEED> <REFERENCE>    run exactly one
#
# COUNT: 3 datasets x 10 seeds x 2 references = 60 jobs, minutes each.
set -uo pipefail

DATASETS=${DATASETS:-"BNCI2014_001 Weibo2014 Cho2017"}
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
REFERENCES=${REFERENCES:-"identity riemann"}

if [ "${1:-}" = "--list" ]; then
  for d in ${DATASETS}; do for s in "${SEEDS[@]}"; do for r in ${REFERENCES}; do
    echo "$d $s $r"; done; done; done
  exit 0
fi

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE"                          || { echo "FATAL: cd";   exit 1; }
source "$BASE/venv/bin/activate"    || { echo "FATAL: venv"; exit 1; }
export MNE_DATA=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_BNCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_GIGADB_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_WEIBO_PATH=/uds_data/listic/thibaultp/mne_data
export TMPDIR=/uds_data/listic/thibaultp/tmp
export PYTHONUNBUFFERED=1

[ "$#" -eq 3 ] || { echo "usage: $0 DATASET SEED REFERENCE | --list"; exit 2; }
DATASET="$1"; SEED="$2"; REF="$3"
OUT="$BASE/tangent_v3/${DATASET}/${REF}/seed${SEED}"
mkdir -p "$OUT"
if [ -z "${FORCE:-}" ] && [ -f "$OUT/tangent.json" ]; then
  echo "SKIP  ${DATASET} ${REF} seed=${SEED}"; exit 0
fi
echo "RUN   ${DATASET} ${REF} seed=${SEED}  $(date -Is)"
python3 analysis/tangent_baseline.py --dataset "$DATASET" --seed "$SEED" \
  --no-standardize --subjects-per-client 1 --reference "$REF" \
  --out "$OUT/tangent.json" > "$OUT/run.log" 2>&1
rc=$?
echo "      done rc=$rc  $(date -Is)"
[ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
exit $rc
