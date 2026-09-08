#!/bin/bash
# file: condor/dp_fed/refit_heads.sh
#
# Re-fit the client-local heads of finished local-FC runs, one condor job per run.
# NO training is redone: the trunk is loaded from global_model_final.pt and never moves.
#
# WHY.  The epoch count of the head fit is a REGULARISER, not just a budget: with the
# trunk frozen the fit is convex, so fitting to convergence reaches the training optimum
# and over-fits the few hundred trials a client holds.  Running this campaign with a
# 2000-epoch cap and a training-loss criterion cost a median of 4.2 accuracy points
# against a 200-epoch cap.  The fit now SELECTS its epoch count and weight decay on the
# client's validation split, and this script re-applies that selection to finished runs.
#
# WHY IT IS SOUND.  The fit is post-processing of an already-released model -- nothing is
# published, nothing is spent, no privacy claim changes.  With the trunk frozen the fit is
# convex, so the optimum does not depend on where the head starts or on how it was reached.
#
# WHAT IT REWRITES.  `personalized_metrics` inside each run's fl_results.json, with the
# previous value preserved under `personalized_metrics_prev`.  Nothing else is touched, and
# re-running is idempotent (the fit restarts from the pinned head every time).
#
# MODES:
#   bash refit_heads.sh --list         run dirs whose stored fit HIT THE CAP (default)
#   ALL=1 bash refit_heads.sh --list   every local-FC run with a pinned head
#   bash refit_heads.sh <RUN_DIR>      re-fit exactly one run (what each condor job calls)
#   bash refit_heads.sh                loop over the list sequentially (interactive only)
#
#   CONDOR:
#     bash refit_heads.sh --list > combos_refit.txt
#     condor_submit refit_heads.sub
#
# COST.  Minutes per run: the trunk is frozen and in eval(), the heads are a few hundred
# parameters, and the only slow step is reloading the dataset through MOABB.
#
# AFTER IT FINISHES, re-run the inspector.  No epoch is selected any more, so the cap
# warning can no longer fire; what to check instead is that the per-client diagnostics
# report the epoch budget you asked for and a spread of weight decays.
set -uo pipefail

EPOCH_GRID=${EPOCH_GRID:-"25,50,100,200"}
SELECTION=${SELECTION:-wd_and_epochs}
WDS=${WDS:-"0,1e-3,1e-1"}

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
ROOT="$BASE/fl_final"

# --- early dispatch: --list needs no venv, only python3 + stdlib -------------
if [ "${1:-}" = "--list" ]; then
  ALL="${ALL:-}" ROOT="$ROOT" python3 - <<'PY'
import glob, json, os
root = os.environ["ROOT"]
every = bool(os.environ.get("ALL"))
pat = os.path.join(root, "*", "*_localfc", "*", "*", "seed*", "fl_results.json")
for p in sorted(glob.glob(pat)):
    try:
        r = json.load(open(p))
    except Exception:
        continue
    cfg = r.get("config", {})
    if not cfg.get("fl_local_fc"):
        continue
    if str(cfg.get("local_fc_mode")) != "frozen_init":
        continue                      # head trained in-round: nothing to re-fit
    if not os.path.exists(os.path.join(os.path.dirname(p), "global_model_final.pt")):
        continue                      # no checkpoint: would have to be re-trained
    pm = r.get("personalized_metrics") or {}
    if every or not pm.get("personalized_all_converged", True):
        print(os.path.dirname(p))
PY
  exit 0
fi

# --- environment ------------------------------------------------------------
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
  local RUN_DIR="$1"
  [ -f "$RUN_DIR/fl_results.json" ] || { echo "FATAL: no fl_results.json in $RUN_DIR"; return 1; }
  echo "REFIT $RUN_DIR  epoch_grid=$EPOCH_GRID selection=$SELECTION  $(date -Is)"
  python3 analysis/refit_heads.py \
    --run "$RUN_DIR" \
    --epoch-grid "$EPOCH_GRID" --selection "$SELECTION" \
    --weight-decays "$WDS" --verbose >> "$RUN_DIR/refit.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$RUN_DIR/refit.log"
  return $rc
}

if [ "$#" -eq 1 ]; then
  run_one "$1"
  exit $?
fi

# no args -> sequential loop over the same list (interactive only)
mapfile -t DIRS < <(ALL="${ALL:-}" bash "$0" --list)
echo "=========================================================================="
echo " head re-fit: ${#DIRS[@]} run(s), epoch_grid=${EPOCH_GRID} selection=${SELECTION}   $(date -Is)"
echo "=========================================================================="
rc=0; i=0
for d in "${DIRS[@]}"; do
  i=$((i+1)); echo "[$i/${#DIRS[@]}]"
  run_one "$d" || rc=$?
done
echo "DONE rc=$rc  $(date -Is)"
exit "$rc"
