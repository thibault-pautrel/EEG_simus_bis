#!/bin/bash
# file: condor/dp_v3/run_job.sh
#
# Run ONE job of the DP-v3 campaign.  A job is one line written by
# experiments/sweeps/make_jobs.py:   <OUT> <ENTRY> <python arguments...>
#
#   ENTRY = central   experiments/run_centralized_experiment.py
#   ENTRY = fed       experiments/run_federated_experiment.py
#
# The run is skipped when its result file already exists.  FORCE=1 deletes OUT first:
# a centralised run otherwise RESUMES from the checkpoints it finds there.
# The exit code is written to OUT/exit_code, which select.py reads to tell a failed
# run from a pending one.
set -uo pipefail

OUT="$1"; ENTRY="$2"; shift 2

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE"                          || { echo "FATAL: cd";   exit 1; }
source "$BASE/venv/bin/activate"    || { echo "FATAL: venv"; exit 1; }
export MNE_DATA=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_BNCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_GIGADB_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_WEIBO_PATH=/uds_data/listic/thibaultp/mne_data
export TMPDIR=/uds_data/listic/thibaultp/tmp
export PYTHONUNBUFFERED=1

case "$ENTRY" in
  central) SCRIPT=experiments/run_centralized_experiment.py; DONE=centralized_results.json ;;
  fed)     SCRIPT=experiments/run_federated_experiment.py;   DONE=fl_results.json ;;
  *) echo "FATAL: entry must be central | fed, got '$ENTRY'"; exit 1 ;;
esac

[ -n "${FORCE:-}" ] && rm -rf "$OUT"
if [ -f "$OUT/$DONE" ]; then echo "SKIP  $OUT"; exit 0; fi
mkdir -p "$OUT"
rm -f "$OUT/exit_code"

echo "RUN   $OUT  $(date -Is)"
python "$SCRIPT" "$@" --save-dir "$OUT" > "$OUT/run.log" 2>&1
rc=$?
echo "$rc" > "$OUT/exit_code"
echo "      done rc=$rc  $(date -Is)"
[ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
exit "$rc"
