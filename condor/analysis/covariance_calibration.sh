#!/bin/bash
# file: condor/analysis/covariance_calibration.sh
#
# Calibrate the SPDNet ReEig thresholds from the covariance spectra, one job per dataset.
# Output -> covariance_analysis/<dataset>/covariance_analysis.{json,txt}
#
# WHAT IT PRODUCES.  Two numbers per dataset:
#   epsilon_1  the 15th percentile of the trace-normalised spectrum -- the existing
#              calibration, reproduced so the depth campaign and the single-block runs
#              share one procedure.
#   epsilon_2  the same percentile of the spectrum entering the SECOND ReEig, taken over
#              the eigenvalues left STRICTLY FREE by epsilon_1.
#
# WHY epsilon_2 CANNOT REUSE epsilon_1's RECIPE.  After block 1 every eigenvalue is at
# least epsilon_1, and a semi-orthogonal congruence cannot leave the spectral interval
# (Poincare separation), so the eigenvalues reaching the second ReEig are still >=
# epsilon_1.  If epsilon_2 <= epsilon_1 that layer is the identity and the two blocks
# collapse into one, whatever the depth.  And since epsilon_1 has already lifted its
# bottom tail onto the floor, the RAW 15th percentile of the post-block spectrum would
# return epsilon_1 itself -- exactly the degenerate case.  Conditioning on the free
# eigenvalues is what keeps epsilon_2 > epsilon_1 by construction.
#
# THE DIAGNOSTIC TO READ FIRST.  The report prints what epsilon_1 actually clamps after
# the congruence.  Near zero would mean the first nonlinearity is inert on this data, and
# the whole depth question would be moot -- the network would already be a congruence
# followed by LogEig.
#
# The block-1 width must match the depth campaign's, hence one per dataset below.
#
# MODES:
#   bash covariance_calibration.sh --list          "DATASET"
#   bash covariance_calibration.sh <DATASET>       run exactly one
#   bash covariance_calibration.sh                 loop all (interactive ONLY)
#
# 3 jobs, minutes each (no training; it loads covariances and takes eigenvalues).
set -uo pipefail

DATASETS=(Schirrmeister2017 BNCI2014_001 Cho2017 Weibo2014)
PCT=${PCT:-15}
MAX_SUBJECTS=${MAX_SUBJECTS:-5}
MAX_SAMPLES=${MAX_SAMPLES:-2000}

# Block-1 BiMap width per dataset -- MUST match depth_ablation.sh.
h1_of() {
  case "$1" in
    BNCI2014_001) echo 16 ;;
    Cho2017)      echo 16 ;;
    Weibo2014)    echo 20 ;;
    Schirrmeister2017) echo 16 ;;
    PhysionetMI)       echo 16 ;;
    *) echo "" ;;
  esac
}

if [ "${1:-}" = "--list" ]; then
  for d in "${DATASETS[@]}"; do echo "$d"; done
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
  local DATASET="$1"
  local H1; H1=$(h1_of "$DATASET")
  [ -z "$H1" ] && { echo "FATAL: no block-1 width for $DATASET"; return 1; }
  local OUT="$BASE/covariance_analysis/${DATASET}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/covariance_analysis.json" ]; then
    echo "SKIP  ${DATASET}"; return 0
  fi
  echo "RUN   ${DATASET}  h1=${H1}  pct=${PCT}  $(date -Is)"
  python3 experiments/analyze_covariances.py \
    --datasets "$DATASET" \
    --hidden-dim-block1 "$H1" \
    --epsilon-clamp-percentile "$PCT" \
    --max-subjects "$MAX_SUBJECTS" --max-samples "$MAX_SAMPLES" \
    --trace-normalize \
    --output-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 1 ]; then
  run_one "$1"; exit $?
fi

rc=0
for d in "${DATASETS[@]}"; do run_one "$d" || rc=$?; done
echo "DONE rc=$rc"
echo " read the thresholds with:"
echo "   python3 -c \"import json,glob;[print(r['dataset'], r['recommended_epsilon'], (r.get('block2') or {}).get('recommended_epsilon2')) for f in glob.glob('covariance_analysis/*/covariance_analysis.json') for r in json.load(open(f))['datasets']]\""
exit "$rc"
