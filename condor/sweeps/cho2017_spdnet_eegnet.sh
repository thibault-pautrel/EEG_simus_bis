#!/bin/bash
set -uo pipefail
cd /uds_data/listic/thibaultp/EEG_simus_bis            || { echo "FATAL: cd";   exit 1; }
source /uds_data/listic/thibaultp/EEG_simus_bis/venv/bin/activate || { echo "FATAL: venv"; exit 1; }

export MNE_DATA=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_BNCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_GIGADB_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_SCHIRRMEISTER2017_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_WEIBO_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_EEGBCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_PHYSIONET_MI_PATH=/uds_data/listic/thibaultp/mne_data
export TMPDIR=/uds_data/listic/thibaultp/tmp
export PYTHONUNBUFFERED=1

echo "== host =="; hostname
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || echo "(no GPU visible)"
echo "== start: $(date -Is) =="

SUBJECTS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26"
rc=0

# ---- SPDNet Cho2017: hidden{16,32} x batch{32,64} x eps 6e-5 x lr{3e-4,1e-3,3e-3} = 36 ----
SPD_OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/spdnet/Cho2017_fine
mkdir -p "$SPD_OUT"
echo "== SPDNet Cho2017 START: $(date -Is) -> $SPD_OUT/sweep.log =="
python experiments/spdnet_hparam_sweep.py \
  --dataset Cho2017 --subjects $SUBJECTS \
  --hidden-dims 16 32 --batch-sizes 32 64 \
  --epsilons 6e-5 --learning-rates 3e-4 1e-3 3e-3 \
  --seeds 42 7 123 --epochs 300 --resample 128 \
  --output-dir "$SPD_OUT" > "$SPD_OUT/sweep.log" 2>&1
spd_rc=$?; echo "== SPDNet Cho2017 DONE (rc=$spd_rc): $(date -Is) =="
[ "$spd_rc" -ne 0 ] && rc="$spd_rc"

# ---- EEGNet Cho2017: batch{32,64,128} x lr{3e-4,1e-3,3e-3} = 27 ----
EEG_OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/eegnet/Cho2017_fine
mkdir -p "$EEG_OUT"
echo "== EEGNet Cho2017 START: $(date -Is) -> $EEG_OUT/sweep.log =="
python experiments/eegnet_hparam_sweep.py \
  --dataset Cho2017 --subjects $SUBJECTS \
  --batch-sizes 32 64 128 --learning-rates 3e-4 1e-3 3e-3 \
  --seeds 42 7 123 --epochs 300 --resample 128 \
  --output-dir "$EEG_OUT" > "$EEG_OUT/sweep.log" 2>&1
eeg_rc=$?; echo "== EEGNet Cho2017 DONE (rc=$eeg_rc): $(date -Is) =="
[ "$eeg_rc" -ne 0 ] && rc="$eeg_rc"

echo "== ALL DONE (spd_rc=$spd_rc eeg_rc=$eeg_rc) rc=$rc: $(date -Is) =="
exit "$rc"