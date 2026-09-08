#!/bin/bash
# file: condor/analysis/make_curves.sh
#
# Regenerate the learning-curve figures from fl_final/.  Output -> paper_figs/
#
# NO TRAINING ENVIRONMENT NEEDED.  analysis/make_curves.py imports only the Python
# standard library -- json, glob, statistics, argparse.  No torch, no numpy, no
# matplotlib.  Everything it needs is already inside the fl_results.json files, so this
# runs on a submit node, a login node or a laptop and does NOT source the venv: figure
# regeneration must not depend on the environment that produced the runs.
#
# It is also fast (seconds over the JSON files), so the condor route is a convenience for
# nodes where the login shell is restricted, not a compute requirement.
#
# MODES:
#   bash make_curves.sh --inspect   print the round_history schema and count the seeds
#                                   available per cell.  RUN THIS FIRST: the per-round
#                                   accuracy key is not identical across runner versions,
#                                   and if it is missing the curves come out EMPTY rather
#                                   than wrong.
#   bash make_curves.sh             one figure per dataset and architecture, with bands
#   bash make_curves.sh <args...>   pass anything straight through to the python
#
# THE PROBE ARM IS DELIBERATELY ABSENT.  Its head is pinned at a random initialisation
# until the last round, so its per-round accuracy is measured through a random classifier
# and is not comparable with the other arms; only its endpoint is.  --include-probe exists
# and warns.
#
# AFTERWARDS:
#   cd paper_figs && pdflatex preview_curves.tex
# Each fragment is a bare tikzpicture, safe to \input inside a figure environment.
set -uo pipefail

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE" || { echo "FATAL: cd $BASE"; exit 1; }

PY=$(command -v python3) || { echo "FATAL: no python3 on PATH"; exit 1; }
echo "python: $PY ($("$PY" --version 2>&1))"
echo "root:   $BASE/fl_final"
echo

case "${1:-}" in
  --inspect)
    "$PY" analysis/make_curves.py --root "$BASE/fl_final" --inspect
    ;;
  *)
    "$PY" analysis/make_curves.py --root "$BASE/fl_final" \
        --band --out "$BASE/paper_figs" "$@"
    ;;
esac
rc=$?

if [ "$rc" -eq 0 ] && [ -d "$BASE/paper_figs" ]; then
  echo
  echo "=========================================================================="
  echo " paper_figs/ now contains:"
  ls -1 "$BASE/paper_figs" | sed 's/^/   /'
  echo
  echo " compile-check:   cd $BASE/paper_figs && pdflatex preview_curves.tex"
  echo "=========================================================================="
fi
exit "$rc"
