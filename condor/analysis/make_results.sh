#!/bin/bash
# file: condor/analysis/make_results.sh
#
# Regenerate the paper's results tables and pgfplots figures from fl_final/.
# Output -> paper_figs/
#
# NO TRAINING ENVIRONMENT NEEDED.  analysis/make_results.py imports only the Python
# standard library -- json, glob, statistics, argparse.  No torch, no numpy, no scipy, no
# matplotlib.  Everything it needs is already inside the fl_results.json files.  So this
# runs on a submit node, a login node, a laptop, or in a condor slot, and does NOT source
# the venv: figure regeneration should not depend on the environment that produced the
# runs, which is exactly the sort of coupling that makes results irreproducible a year
# later.
#
# It is also fast (seconds over ~900 JSON files), so the condor route is a convenience
# for nodes where the login shell is restricted, not a compute requirement.  If python3
# is available where you are, just run:
#     bash make_results.sh
#
# MODES:
#   bash make_results.sh --inspect     print the JSON schema actually present and say
#                                      whether the per-round accuracy and agg_seconds
#                                      keys were found.  RUN THIS FIRST: the per-round
#                                      accuracy key is not identical across runner
#                                      versions, and if it is missing the curves come out
#                                      empty rather than wrong.
#   bash make_results.sh               tables + eps=20 curves + aggregation-time figures
#   bash make_results.sh --all         also curves at epsinf, eps10 and eps5
#   bash make_results.sh <args...>     pass anything straight through to the python
#
# AFTERWARDS:
#   cd paper_figs && pdflatex preview.tex      # compile-check every fragment at once
# Each fragment is a bare tikzpicture or tabular and is safe to \input inside a figure
# or table environment in the paper. preview.tex also defines the C0..C6 colours the
# figures reference -- copy those \definecolor lines into the paper preamble.
set -uo pipefail

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE" || { echo "FATAL: cd $BASE"; exit 1; }

PY=$(command -v python3) || { echo "FATAL: no python3 on PATH"; exit 1; }
echo "python: $PY ($("$PY" --version 2>&1))"
echo "root:   $BASE/fl_final"
echo

case "${1:-}" in
  --inspect)
    "$PY" analysis/make_results.py --inspect
    ;;
  --all)
    "$PY" analysis/make_results.py \
      --curve-tags epsinf SIGMA0 eps20.0 eps10.0 eps5.0 --band \
      --band --out "$BASE/paper_figs"
    ;;
  *)
    "$PY" analysis/make_results.py --band --out "$BASE/paper_figs" "$@"
    ;;
esac
rc=$?

if [ "$rc" -eq 0 ] && [ -d "$BASE/paper_figs" ]; then
  echo
  echo "=========================================================================="
  echo " paper_figs/ now contains:"
  ls -1 "$BASE/paper_figs" | sed 's/^/   /'
  echo
  echo " compile-check:   cd $BASE/paper_figs && pdflatex preview.tex"
  echo "=========================================================================="
fi
exit "$rc"
