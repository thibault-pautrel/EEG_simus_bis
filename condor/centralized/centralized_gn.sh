#!/bin/bash
# file: condor/centralized/centralized_gn.sh
#
# Centralized EEGNet + GROUPNORM -- the NON-PRIVATE CONTROL for the GroupNorm arm.
# Output -> centralized/<DATASET>/eegnet_gn/seed<SEED>/   (beside eegnet/, nothing
# existing is touched).
#
# WHY THIS RUNS FIRST.  The federated GroupNorm arm asks whether swapping BatchNorm for
# GroupNorm removes the ~9-10p "frozen statistics" term in EEGNet's cost of becoming
# DP-compatible.  A null result there is AMBIGUOUS between two very different readings:
#     (a) GroupNorm does not help under DP, or
#     (b) GroupNorm is simply a worse architecture for this data, DP or not.
# Only a non-private, non-federated comparison can separate them.  If centralized
# EEGNet-GN matches centralized EEGNet-BN at the same seeds, (b) is ruled out and every
# federated difference is attributable to the DP interaction.  If GN loses accuracy here,
# that offset has to be subtracted before interpreting anything federated.
#
# SCOPE.  ONE GroupNorm arm, not two: norm_scope is a FEDERATED concept.  With a single
# model there is nothing to aggregate and nothing to keep local, so 'local' and 'fed' are
# the same network trained the same way.  The scope ablation belongs to real_eegnet_gn.sh
# alone.  This script leaves --eegnet-norm-scope at its default.
#
# PAIRING.  Same 10 seeds as centralized.sh, and --seed also sets data_split_seed, so BN
# and GN see the IDENTICAL split at each seed.  Compare with a paired test (Wilcoxon
# signed-rank over the 10 seeds), not a two-sample test.
#
# RUN COUNT: 3 datasets x 10 seeds = 30, at EPOCHS=500 each -- prefer condor.
#
# MODES:
#   bash centralized_gn.sh --list             print the 30 "DATASET SEED" combos
#   bash centralized_gn.sh <DATASET> <SEED>   run exactly one (condor job)
#   bash centralized_gn.sh                    loop all 30 (interactive ONLY)
#
#   CONDOR (two-step, the combo list must exist before condor reads it):
#     bash centralized_gn.sh --list > combos_cgn.txt
#     condor_submit centralized_gn.sub
#
# REQUIRES the patched models/eegnet.py, utils/config.py and
# experiments/run_centralized_experiment.py (the --eegnet-norm-* flags).
# Verify first:  python models/eegnet.py
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)

TASK=all_classes
EPOCHS=500
RESAMPLE=128
NORM_GROUPS=4

# per-dataset EEGNet hyperparameters -- MUST match the BatchNorm centralized runs in
# centralized.sh, so the normalisation layer is the only difference.
#   dataset : BATCH LR
# Retained by the GroupNorm centralized grid (centralized_gn_sweep.sh --report), by
# argmax of mean validation accuracy over 3 seeds on ceil(N/2) subjects, each axis
# interior at the other's incumbent.  These are NOT the BatchNorm values: GroupNorm's
# optimum moved on both axes on BNCI and on lr on Weibo, which is why the arm needed
# its own grid rather than the inherited one.
cfg() {
  case "$1" in
    BNCI2014_001) echo "32 1e-3" ;;
    Cho2017)      echo "32 3e-3" ;;   # pending the lr=1e-2 / b=16 edge cells
    Weibo2014)    echo "64 1e-3" ;;
    *) echo "" ;;
  esac
}

# --- early dispatch: --list needs NO environment (runs on a submit node) ---
if [ "${1:-}" = "--list" ]; then
  for d in BNCI2014_001 Cho2017 Weibo2014; do
    for s in 7 42 123 400 800 1200 1600 2000 2400 2800; do echo "$d $s"; done
  done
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
  local DATASET="$1" SEED="$2"
  local BATCH LR
  read -r BATCH LR <<< "$(cfg "$DATASET")"
  [ -z "${LR:-}" ] && { echo "FATAL: no hparam entry for '$DATASET'"; return 3; }

  local OUT="$BASE/centralized/${DATASET}/eegnet_gn/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/centralized_results.json" ]; then
    echo "SKIP  ${DATASET} eegnet_gn seed=${SEED} (found results; FORCE=1 to rerun)"
    return 0
  fi
  echo "RUN   ${DATASET} eegnet_gn seed=${SEED}  B=${BATCH} lr=${LR} epochs=${EPOCHS}  $(date -Is)"

  python experiments/run_centralized_experiment.py \
    --model eegnet --dataset "$DATASET" --task "$TASK" \
    --eegnet-norm-type group --eegnet-norm-groups "$NORM_GROUPS" \
    --batch-size "$BATCH" --learning-rate "$LR" \
    --epochs "$EPOCHS" --resample "$RESAMPLE" --seed "$SEED" \
    --experiment-name "centralized_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 2 ]; then
  run_one "$1" "$2"; exit $?
fi

N=$(( ${#DATASETS[@]} * ${#SEEDS[@]} ))
echo "=========================================================================="
echo " centralized EEGNet+GroupNorm -> centralized/*/eegnet_gn/   ${N} runs  $(date -Is)"
echo " Prefer: --list | condor queue."
echo "=========================================================================="
rc=0; i=0; FAILED=()
for d in "${DATASETS[@]}"; do
  for s in "${SEEDS[@]}"; do
    i=$((i+1)); echo "[$i/$N]"
    run_one "$d" "$s" || { rc=$?; FAILED+=("${d}/seed${s}"); }
  done
done
echo "=========================================================================="
echo " centralized eegnet_gn DONE rc=$rc  $(date -Is)"
if [ "${#FAILED[@]}" -gt 0 ]; then printf '   FAILED: %s\n' "${FAILED[*]}"; fi
echo " pair against centralized/<ds>/eegnet/seed*/ at the SAME seeds (Wilcoxon)."
echo "=========================================================================="
exit "$rc"
