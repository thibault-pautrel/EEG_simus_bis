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
# PhysionetMI is served by MNE's EEGBCI fetcher, and its data were downloaded under the
# project directory, not under mne_data.  Without this variable, and with the per-job
# MNE configuration below, MOABB fell back to another path and every job tried to
# download the dataset at once.
export MNE_DATASETS_EEGBCI_PATH=/mustfs/MUST-DATA/listic/thibaultp/EEG_simus_bis/mne_data
export MNE_DATASETS_PHYSIONET_MI_PATH=/mustfs/MUST-DATA/listic/thibaultp/EEG_simus_bis/mne_data
export TMPDIR=/uds_data/listic/thibaultp/tmp
export PYTHONUNBUFFERED=1

# One MNE configuration directory per job.  MNE and MOABB rewrite
# ~/.mne/mne-python.json when they start.  With hundreds of jobs starting together, one
# job read the shared file while another was rewriting it, found invalid JSON and
# failed.  The dataset paths come from the MNE_* variables above, which take precedence
# over the file, so a private, empty configuration is enough.
mkdir -p "$TMPDIR"
MNE_HOME_JOB=$(mktemp -d "$TMPDIR/mnehome.XXXXXX")
export _MNE_FAKE_HOME_DIR="$MNE_HOME_JOB"
trap 'rm -rf "$MNE_HOME_JOB"' EXIT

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