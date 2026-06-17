#!/usr/bin/env bash
# Centralized SPDNet + EEGNet on BNCI2014_001 (first three subjects, subject-pooled),
# 3 seeds, for the centralized arm of the comparison.
#
#   SPDNet : best sweep config  hidden_dim=16, batch=32, epsilon=8e-6
#   EEGNet : standard config (F1=8, D=2, dropout=0.5), batch=64
#   both   : resample 128 Hz, 300 epochs, trace-normalized, val/test = 0.1/0.15
#            data_split_seed = seed (matches the federated runs for a paired comparison)
#
# Usage:
#   bash scripts/run_centralized_bnci.sh
#   DRY_RUN=1 bash scripts/run_centralized_bnci.sh          # print commands, run nothing
#   DEVICE=cpu SEEDS="42 7" bash scripts/run_centralized_bnci.sh
#   SUBJECTS="1 2 3 4" bash scripts/run_centralized_bnci.sh
#   REPO_ROOT=/path/to/repo PYTHON=python3 bash scripts/run_centralized_bnci.sh
set -uo pipefail
# ----------------------------- configuration ------------------------------- #
REPO_ROOT="${REPO_ROOT:-.}"
PYTHON="${PYTHON:-python}"
RUN="experiments/run_centralized_experiment.py"
SAVE_ROOT="${SAVE_ROOT:-./experiments}"
EXP="${EXP:-centralized_bnci_eegbs16}"
DEVICE="${DEVICE:-cuda}"
DATASET=BNCI2014_001
SUBJECTS="${SUBJECTS:-1 2 3}"   # first three subjects (same as the sweep)
SEEDS="${SEEDS:-42 7 123}"      # same 3 seeds as the sweep; reuse for federated
EPOCHS=300
RESAMPLE=128
# SPDNet best config (from ./sweep/BNCI2014_001/sweep_results.json)
SPD_HIDDEN=16
SPD_EPS=8e-6
SPD_BATCH=32
# EEGNet (not swept; standard config)
EEG_BATCH=16
# --------------------------------------------------------------------------- #
cd "$REPO_ROOT" || { echo "[error] cannot cd to REPO_ROOT=$REPO_ROOT"; exit 1; }
[[ -f "$RUN" ]] || { echo "[error] $RUN not found (run from repo root or set REPO_ROOT)"; exit 1; }
DRY=0; [[ "${DRY_RUN:-0}" == "1" ]] && DRY=1
run () {                       # $1 = label, rest = command
  local label="$1"; shift
  echo ">>> $label"
  if [[ $DRY -eq 1 ]]; then echo "    $*"; return 0; fi
  "$@"
  local st=$?
  [[ $st -ne 0 ]] && echo "[warn] '$label' exited with status $st"
  return 0
}
echo "=========================================================================="
echo " Centralized BNCI2014_001 | subjects: $SUBJECTS | seeds: $SEEDS | device: $DEVICE"
echo " SPDNet: hidden=$SPD_HIDDEN eps=$SPD_EPS batch=$SPD_BATCH | EEGNet: batch=$EEG_BATCH"
[[ $DRY -eq 1 ]] && echo " *** DRY RUN ***"
echo "=========================================================================="
for S in $SEEDS; do
  echo "------------------------------- seed $S -------------------------------"
    run "SPDNet seed $S" \
    "$PYTHON" "$RUN" \
      --dataset "$DATASET" --subjects $SUBJECTS --model spdnet \
      --hidden-dim "$SPD_HIDDEN" --epsilon "$SPD_EPS" --trace-normalize \
      --batch-size "$SPD_BATCH" --epochs "$EPOCHS" --resample "$RESAMPLE" \
      --seed "$S" --device "$DEVICE" \
      --experiment-name "$EXP" --run-name "spdnet_${DATASET}_seed${S}" \
      --save-root "$SAVE_ROOT"

  run "EEGNet seed $S" \
    "$PYTHON" "$RUN" \
      --dataset "$DATASET" --subjects $SUBJECTS --model eegnet \
      --batch-size "$EEG_BATCH" --epochs "$EPOCHS" --resample "$RESAMPLE" \
      --seed "$S" --device "$DEVICE" \
      --experiment-name "$EXP" --run-name "eegnet_${DATASET}_seed${S}" \
      --save-root "$SAVE_ROOT"
done
echo
echo "Done. Results under ${SAVE_ROOT}/${EXP}/{spdnet,eegnet}_${DATASET}_seed*/"
echo "Each run dir holds centralized_results.json (final/best test metrics + per-epoch history)."