#!/bin/bash
# file: condor/postprocess/collect_fl.sh
#
# Collect non-DP federated runs across seeds -> completeness report, Option-A
# final-metric table (pooled global_test_acc mean+-std, macro-F1, per-client
# spread, spdnet aggregation time), convergence-curve CSVs, plateau check, and
# standalone TikZ/pgfplots figures (one per dataset+model, since T differs per
# model). Post-processing: CPU-only, reads fl_results.json under RESULTS_ROOT.
#
# Override any of these in the environment (or the .sub) without editing:
#   FL_ROOT       results root to scan        (default $BASE/fl_runs)
#   OUT_DIR       where CSVs/tikz go           (default $BASE/summaries/fl)
#   DATASETS      restrict scan (space-sep)    (default ""=all found)
#   MODELS        restrict models              (default ""=all)
#   PHASE         phase tag to collect         (default nodp)
#   EXPECT_SEEDS  seeds that should be present (default "7 42 123 400 800")
#   PLATEAU_FRAC  frac-of-final for converged  (default 0.99)
#   TIKZ_DOWNSAMPLE  plot every k-th round     (default 1)
set -uo pipefail
# --- environment ------------------------------------------------------------
BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE"                          || { echo "FATAL: cd";   exit 1; }
source "$BASE/venv/bin/activate"    || { echo "FATAL: venv"; exit 1; }   # for numpy
export PYTHONUNBUFFERED=1
# --- knobs (env-overridable) ------------------------------------------------
SCRIPT="$BASE/experiments/collect_fl.py"          # place the .py here
FL_ROOT="${FL_ROOT:-$BASE/fl_runs_half}"
OUT_DIR="${OUT_DIR:-$BASE/summaries/fl_half}"           # NOT inside a package dir
DATASETS="${DATASETS-}"                            # "" = all found
MODELS="${MODELS-}"                                # "" = all
PHASE="${PHASE:-nodp}"
EXPECT_SEEDS="7 42 123 400 800 1200 1600 2000 2400 2800"
PLATEAU_FRAC="${PLATEAU_FRAC:-0.99}"
TIKZ_DOWNSAMPLE="${TIKZ_DOWNSAMPLE:-1}"
[ -f "$SCRIPT" ] || { echo "FATAL: collector not found at $SCRIPT"; exit 1; }
[ -d "$FL_ROOT" ] || { echo "FATAL: fl root not found: $FL_ROOT"; exit 1; }
mkdir -p "$OUT_DIR"
# Build optional list args only when non-empty (single-dash ${VAR-} default).
DS_ARG=();  [ -n "$DATASETS" ] && DS_ARG=(--datasets $DATASETS)
MD_ARG=();  [ -n "$MODELS" ]   && MD_ARG=(--models $MODELS)
ES_ARG=();  [ -n "$EXPECT_SEEDS" ] && ES_ARG=(--expect-seeds $EXPECT_SEEDS)

echo "== host =="; hostname
echo "== collect_fl  root=$FL_ROOT  out=$OUT_DIR  phase=$PHASE  datasets=[${DATASETS:-ALL}]  models=[${MODELS:-ALL}]  START: $(date -Is) =="
python "$SCRIPT" \
  --root "$FL_ROOT" \
  "${DS_ARG[@]}" "${MD_ARG[@]}" "${ES_ARG[@]}" \
  --phase "$PHASE" \
  --plateau-frac "$PLATEAU_FRAC" \
  --tikz-downsample "$TIKZ_DOWNSAMPLE" \
  --out-dir "$OUT_DIR"
rc=$?
echo "== collect_fl DONE (rc=$rc): $(date -Is) =="
echo "   completeness : $OUT_DIR/completeness.txt"
echo "   final table  : $OUT_DIR/final_metrics.csv"
echo "   plateau chk  : $OUT_DIR/plateau_check.csv"
echo "   curves       : $OUT_DIR/curves/  (+ curves_tidy.csv)"
echo "   tikz figures : $OUT_DIR/tikz/*.tex  (pdflatex <file>, or the all_figures.tex master)"
exit "$rc"
