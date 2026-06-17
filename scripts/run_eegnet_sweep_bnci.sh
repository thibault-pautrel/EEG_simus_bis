#!/usr/bin/env bash
# Centralized EEGNet batch-size sweep for BNCI2014_001 (baseline tuning).
# Tunes batch_size on the first 3 subjects, 3 seeds; selects by validation accuracy.
# Architecture held standard (F1=8, D=2, dropout=0.5) — only batch_size is swept.
#
# Usage:
#   bash scripts/run_eegnet_sweep_bnci.sh             # run
#   DRY_RUN=1 bash scripts/run_eegnet_sweep_bnci.sh   # print grid, run nothing
#   REPO_ROOT=/path/to/repo PYTHON=python3 bash scripts/run_eegnet_sweep_bnci.sh

set -uo pipefail
REPO_ROOT="${REPO_ROOT:-.}"
PYTHON="${PYTHON:-python}"
SWEEP="experiments/eegnet_hparam_sweep.py"
OUT_DIR="${OUT_DIR:-./sweep_eegnet/BNCI2014_001}"

cd "$REPO_ROOT" || { echo "[error] cannot cd to REPO_ROOT=$REPO_ROOT"; exit 1; }
[[ -f "$SWEEP" ]] || { echo "[error] $SWEEP not found (run from repo root or set REPO_ROOT)"; exit 1; }

DRY_FLAG=""
[[ "${DRY_RUN:-0}" == "1" ]] && DRY_FLAG="--dry-run"

mkdir -p "$OUT_DIR"
echo "=== EEGNet sweep: BNCI2014_001 | subjects 1 2 3 | seeds 42 7 123 -> $OUT_DIR ==="

"$PYTHON" "$SWEEP" \
    --dataset BNCI2014_001 \
    --subjects 1 2 3 \
    --batch-sizes 16 32 64 128 \
    --seeds 42 7 123 \
    --epochs 300 \
    --resample 128 \
    --output-dir "$OUT_DIR" \
    $DRY_FLAG 2>&1 | tee "${OUT_DIR}/sweep.log"

status=${PIPESTATUS[0]}
echo "sweep exited with status $status; best config in ${OUT_DIR}/sweep_results.json"
