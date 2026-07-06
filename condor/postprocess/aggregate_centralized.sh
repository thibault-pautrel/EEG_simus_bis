#!/bin/bash
# file: condor/postprocess/aggregate_centralized.sh
#
# Aggregate centralized baseline runs across seeds and emit the seed-averaged
# metrics + final/best-epoch distribution used to calibrate the FL round budget T.
# Post-processing: CPU-only, fast, reads
#   <CENTRAL_ROOT>/<dataset>/<model>/seed*/centralized_results.json.
#
# Override any of these in the environment (or the .sub) without editing:
#   CENTRAL_ROOT  results root to scan        (default $BASE/centralized)
#   OUT_DIR       where the CSVs/table go      (default $BASE/summaries/centralized)
#   DATASETS      space-separated dataset list to restrict the scan
#                 (default "BNCI2014_001 Cho2017 Weibo2014"; set DATASETS="" for ALL)
#   PERCENTILE    pctl of best_epoch for T     (default 75)
#   LOCAL_EPOCHS  planned fl_local_epochs       (default 1; T = ceil(best_ep_pctl/LE))
set -uo pipefail
# --- environment ------------------------------------------------------------
BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE"                          || { echo "FATAL: cd";   exit 1; }
source "$BASE/venv/bin/activate"    || { echo "FATAL: venv"; exit 1; }   # for numpy
export PYTHONUNBUFFERED=1
# --- knobs (env-overridable) ------------------------------------------------
SCRIPT="$BASE/experiments/aggregate_centralized.py"   # place the .py here
CENTRAL_ROOT="${CENTRAL_ROOT:-$BASE/centralized}"
OUT_DIR="${OUT_DIR:-$BASE/summaries/centralized}"     # NOT inside a package dir
DATASETS="${DATASETS-BNCI2014_001 Cho2017 Weibo2014}"   # default: BNCI+Cho+Weibo; "" = all
PERCENTILE="${PERCENTILE:-75}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-1}"
[ -f "$SCRIPT" ]        || { echo "FATAL: aggregator not found at $SCRIPT"; exit 1; }
[ -d "$CENTRAL_ROOT" ] || { echo "FATAL: centralized root not found: $CENTRAL_ROOT"; exit 1; }
mkdir -p "$OUT_DIR"
# Build the optional --datasets argument only when DATASETS is non-empty.
DS_ARG=()
if [ -n "$DATASETS" ]; then DS_ARG=(--datasets $DATASETS); fi
echo "== host =="; hostname
echo "== aggregate centralized  root=$CENTRAL_ROOT  out=$OUT_DIR  datasets=[${DATASETS:-ALL}]  p$PERCENTILE  LE=$LOCAL_EPOCHS  START: $(date -Is) =="
python "$SCRIPT" \
  --root "$CENTRAL_ROOT" \
  "${DS_ARG[@]}" \
  --percentile "$PERCENTILE" \
  --local-epochs "$LOCAL_EPOCHS" \
  --out-dir "$OUT_DIR"
rc=$?
echo "== aggregate centralized DONE (rc=$rc): $(date -Is) =="
echo "   summary : $OUT_DIR/centralized_summary.csv"
echo "   per-seed: $OUT_DIR/centralized_per_seed.csv"
exit "$rc"