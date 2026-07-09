#!/bin/bash
# file: condor/postprocess/collect_fl.sh
#
# Collect non-DP federated runs across seeds -> completeness report, Option-A
# final-metric table (pooled global_test_acc mean+-std, macro-F1, per-client
# spread, spdnet aggregation time), convergence-curve CSVs, plateau check, and
# standalone TikZ/pgfplots figures (one per dataset+model, since T differs per
# model). Post-processing: CPU-only, reads fl_results.json under each root.
#
# Runs the collector for FULL and/or HALF participation in ONE invocation,
# writing each to its OWN output directory. The collector emits fixed filenames
# (final_metrics.csv, curves_tidy.csv, ...), so the participation split is by
# directory (summaries/fl vs summaries/fl_half). Each run is also passed
# --participation <tag>, which stamps a leading 'participation' column into every
# CSV so the two summary sets remain distinguishable after you concat them.
#
# Override any of these in the environment (or the .sub) without editing:
#   PARTICIPATION    which to collect: full | half | both   (default both)
#   FL_ROOT_FULL     full results root      (default $BASE/fl_runs)
#   OUT_DIR_FULL     full output dir        (default $BASE/summaries/fl)
#   FL_ROOT_HALF     half results root      (default $BASE/fl_runs_half)
#   OUT_DIR_HALF     half output dir        (default $BASE/summaries/fl_half)
#   DATASETS         restrict scan (space-sep)    (default ""=all found)
#   MODELS           restrict models              (default ""=all)
#   PHASE            phase tag to collect         (default nodp)
#   EXPECT_SEEDS     seeds that should be present (default 10-seed list below)
#   PLATEAU_FRAC     frac-of-final for converged  (default 0.99)
#   TIKZ_DOWNSAMPLE  plot every k-th round        (default 1)
set -uo pipefail
# --- environment ------------------------------------------------------------
BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE"                          || { echo "FATAL: cd";   exit 1; }
source "$BASE/venv/bin/activate"    || { echo "FATAL: venv"; exit 1; }   # for numpy
export PYTHONUNBUFFERED=1
# --- knobs (env-overridable) ------------------------------------------------
SCRIPT="$BASE/experiments/collect_fl.py"          # place the .py here
PARTICIPATION="${PARTICIPATION:-both}"            # full | half | both
DATASETS="${DATASETS-}"                            # "" = all found
MODELS="${MODELS-}"                                # "" = all
PHASE="${PHASE:-nodp}"
EXPECT_SEEDS="${EXPECT_SEEDS:-7 42 123 400 800 1200 1600 2000 2400 2800}"
PLATEAU_FRAC="${PLATEAU_FRAC:-0.99}"
TIKZ_DOWNSAMPLE="${TIKZ_DOWNSAMPLE:-1}"
[ -f "$SCRIPT" ] || { echo "FATAL: collector not found at $SCRIPT"; exit 1; }

# --- select participations to run (parallel arrays: tag / root / out) -------
TAGS=(); ROOTS=(); OUTS=()
add_cfg() { TAGS+=("$1"); ROOTS+=("$2"); OUTS+=("$3"); }
case "$PARTICIPATION" in
  full) add_cfg full "${FL_ROOT_FULL:-$BASE/fl_runs}"      "${OUT_DIR_FULL:-$BASE/summaries/fl}" ;;
  half) add_cfg half "${FL_ROOT_HALF:-$BASE/fl_runs_half}" "${OUT_DIR_HALF:-$BASE/summaries/fl_half}" ;;
  both) add_cfg full "${FL_ROOT_FULL:-$BASE/fl_runs}"      "${OUT_DIR_FULL:-$BASE/summaries/fl}"
        add_cfg half "${FL_ROOT_HALF:-$BASE/fl_runs_half}" "${OUT_DIR_HALF:-$BASE/summaries/fl_half}" ;;
  *) echo "FATAL: PARTICIPATION must be full|half|both (got '$PARTICIPATION')"; exit 2 ;;
esac

# Build optional list args only when non-empty (single-dash ${VAR-} default).
DS_ARG=();  [ -n "$DATASETS" ] && DS_ARG=(--datasets $DATASETS)
MD_ARG=();  [ -n "$MODELS" ]   && MD_ARG=(--models $MODELS)
ES_ARG=();  [ -n "$EXPECT_SEEDS" ] && ES_ARG=(--expect-seeds $EXPECT_SEEDS)

echo "== host =="; hostname
echo "== collect_fl  participation=$PARTICIPATION  phase=$PHASE  datasets=[${DATASETS:-ALL}]  models=[${MODELS:-ALL}]  START: $(date -Is) =="

overall_rc=0
ran=0
# Iterate full then half. A missing root is skipped (not fatal) so 'both' still
# collects whichever exists; a nonzero collector rc is remembered but does not
# abort the other participation.
for i in "${!TAGS[@]}"; do
  tag="${TAGS[$i]}"; root="${ROOTS[$i]}"; out="${OUTS[$i]}"
  if [ ! -d "$root" ]; then
    echo "-- [$tag] SKIP: results root not found: $root --"
    [ "$overall_rc" -eq 0 ] && overall_rc=3
    continue
  fi
  mkdir -p "$out"
  echo ""
  echo "== [$tag]  root=$root  out=$out  START: $(date -Is) =="
  python "$SCRIPT" \
    --root "$root" \
    "${DS_ARG[@]}" "${MD_ARG[@]}" "${ES_ARG[@]}" \
    --phase "$PHASE" \
    --participation "$tag" \
    --plateau-frac "$PLATEAU_FRAC" \
    --tikz-downsample "$TIKZ_DOWNSAMPLE" \
    --out-dir "$out"
  rc=$?
  ran=$(( ran + 1 ))
  [ "$rc" -ne 0 ] && overall_rc=$rc
  echo "== [$tag] DONE (rc=$rc): $(date -Is) =="
  echo "   completeness : $out/completeness.txt"
  echo "   final table  : $out/final_metrics.csv   (participation=$tag column)"
  echo "   plateau chk  : $out/plateau_check.csv"
  echo "   curves       : $out/curves/  (+ curves_tidy.csv)"
  echo "   tikz figures : $out/tikz/*.tex  (pdflatex <file>, or the all_figures.tex master)"
done

if [ "$ran" -eq 0 ]; then
  echo "FATAL: no participation roots existed -- nothing collected."
  exit 1
fi

echo ""
echo "== collect_fl ALL DONE (rc=$overall_rc): $(date -Is) =="
exit "$overall_rc"