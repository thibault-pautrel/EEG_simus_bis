#!/bin/bash
set -uo pipefail
cd /uds_data/listic/thibaultp/EEG_simus_bis || { echo "FATAL: cd";   exit 1; }
source venv/bin/activate                    || { echo "FATAL: venv"; exit 1; }

export MNE_DATA=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_BNCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_GIGADB_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_SCHIRRMEISTER2017_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_WEIBO_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_EEGBCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_PHYSIONET_MI_PATH=/uds_data/listic/thibaultp/mne_data
export TMPDIR="${_CONDOR_SCRATCH_DIR:-/uds_data/listic/thibaultp/tmp}"
export PYTHONUNBUFFERED=1

echo "== host =="; hostname
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || echo "(no GPU visible)"
echo "== start: $(date -Is) =="

SUBJECTS="1 2 3 4 5"
SCRATCH="${_CONDOR_SCRATCH_DIR:-/tmp}"

SPD_OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/spdnet/Weibo2014_fine
EEG_OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/eegnet/Weibo2014_fine
mkdir -p "$SPD_OUT" "$EEG_OUT"

# Logs on the worker's scratch disk (no NFS, no pipe -> immune to EAGAIN), copied
# back to NFS after each sweep and once more at exit as a backstop on early kill.
SPD_LOG="$SCRATCH/spdnet.$$.log"
EEG_LOG="$SCRATCH/eegnet.$$.log"
finalize() {
  cp -f "$SPD_LOG" "$SPD_OUT/sweep.log" 2>/dev/null || true
  cp -f "$EEG_LOG" "$EEG_OUT/sweep.log" 2>/dev/null || true
}
trap finalize EXIT

rc=0

# ---- SPDNet Weibo2014 ----
# eps fixed 2e-5 (2e-6/2e-5 flat-good, 2e-4 over-clamps); hidden {20,30,45} (15 too
# tight for 7 classes; 30>>15, 45 higher still); batch {16,32} (64 worst, like BNCI);
# LR added; epochs 400 (partial hit 300 cap, median ~218).
# 3 hidden x 2 batch x 1 eps x 3 lr x 3 seeds = 54 runs.
echo "== SPDNet Weibo2014 START: $(date -Is) -> $SPD_OUT/sweep.log =="
python experiments/spdnet_hparam_sweep.py \
  --dataset Weibo2014 --subjects $SUBJECTS \
  --hidden-dims 20 30 45 --batch-sizes 16 32 \
  --epsilons 2e-5 --learning-rates 3e-4 1e-3 3e-3 \
  --seeds 42 7 123 --epochs 400 --resample 128 \
  --output-dir "$SPD_OUT" > "$SPD_LOG" 2>&1
spd_rc=$?; cp -f "$SPD_LOG" "$SPD_OUT/sweep.log" 2>/dev/null || true
echo "== SPDNet Weibo2014 DONE (rc=$spd_rc): $(date -Is) =="
[ "$spd_rc" -ne 0 ] && rc="$spd_rc"

# ---- EEGNet Weibo2014 (raw input, no epsilon) ----
# Large batch preferred; LR axis added. 3 batch x 3 lr x 3 seeds = 27 runs.
echo "== EEGNet Weibo2014 START: $(date -Is) -> $EEG_OUT/sweep.log =="
python experiments/eegnet_hparam_sweep.py \
  --dataset Weibo2014 --subjects $SUBJECTS \
  --batch-sizes 32 64 128 --learning-rates 3e-4 1e-3 3e-3 \
  --seeds 42 7 123 --epochs 400 --resample 128 \
  --output-dir "$EEG_OUT" > "$EEG_LOG" 2>&1
eeg_rc=$?; cp -f "$EEG_LOG" "$EEG_OUT/sweep.log" 2>/dev/null || true
echo "== EEGNet Weibo2014 DONE (rc=$eeg_rc): $(date -Is) =="
[ "$eeg_rc" -ne 0 ] && rc="$eeg_rc"

echo "== ALL DONE (spd_rc=$spd_rc eeg_rc=$eeg_rc) rc=$rc: $(date -Is) =="
exit "$rc"