#!/usr/bin/env bash
# Centralized SPDNet hyperparameter sweep for BNCI2014_001.
# Tunes hidden_dim x batch_size x epsilon on the first 3 subjects, 3 seeds.
# Epsilon grid = calibrated rec_eps (8e-5) bracketed by +/- one decade.
#
# Usage:
#   bash scripts/run_spdnet_sweep_bnci.sh             # run
#   DRY_RUN=1 bash scripts/run_spdnet_sweep_bnci.sh   # print grid, run nothing
#   REPO_ROOT=/path/to/repo PYTHON=python3 bash scripts/run_spdnet_sweep_bnci.sh

set -uo pipefail

REPO_ROOT="${REPO_ROOT:-.}"
PYTHON="${PYTHON:-python}"
SWEEP="experiments/spdnet_hparam_sweep.py"
OUT_DIR="${OUT_DIR:-./sweep/BNCI2014_001}"

cd "$REPO_ROOT" || { echo "[error] cannot cd to REPO_ROOT=$REPO_ROOT"; exit 1; }
[[ -f "$SWEEP" ]] || { echo "[error] $SWEEP not found (run from repo root or set REPO_ROOT)"; exit 1; }

DRY_FLAG=""
[[ "${DRY_RUN:-0}" == "1" ]] && DRY_FLAG="--dry-run"

mkdir -p "$OUT_DIR"
echo "=== SPDNet sweep: BNCI2014_001 | subjects 1 2 3 | seeds 42 7 123 -> $OUT_DIR ==="

"$PYTHON" "$SWEEP" \
    --dataset BNCI2014_001 \
    --subjects 1 2 3 \
    --hidden-dims 8 12 16 22 \
    --batch-sizes 32 64 \
    --epsilons 8e-6 8e-5 8e-4 \
    --seeds 42 7 123 \
    --epochs 300 \
    --resample 128 \
    --output-dir "$OUT_DIR" \
    $DRY_FLAG 2>&1 | tee "${OUT_DIR}/sweep.log"

status=${PIPESTATUS[0]}
echo "sweep exited with status $status; best config in ${OUT_DIR}/sweep_results.json"
