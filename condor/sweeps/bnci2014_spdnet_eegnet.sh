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
rc=0

# ---- SPDNet finer: hidden{16,22} x batch{12,16,24} x eps 8e-5 x lr{1e-3,3e-3,1e-2} = 54 ----
SPD_OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/spdnet/BNCI2014_001_finer
mkdir -p "$SPD_OUT"
echo "== SPDNet finer START: $(date -Is) -> $SPD_OUT/sweep.log =="
python experiments/spdnet_hparam_sweep.py \
  --dataset BNCI2014_001 --subjects 1 2 3 4 \
  --hidden-dims 16 22 --batch-sizes 12 16 24 \
  --epsilons 8e-5 --learning-rates 1e-3 3e-3 1e-2 \
  --seeds 42 7 123 --epochs 300 --resample 128 \
  --output-dir "$SPD_OUT" > "$SPD_OUT/sweep.log" 2>&1
spd_rc=$?; echo "== SPDNet finer DONE (rc=$spd_rc): $(date -Is) =="
[ "$spd_rc" -ne 0 ] && rc="$spd_rc"

# ---- EEGNet finer: batch{32,64,128} x lr{3e-4,1e-3,3e-3} = 27 ----
EEG_OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/eegnet/BNCI2014_001_finer
mkdir -p "$EEG_OUT"
echo "== EEGNet finer START: $(date -Is) -> $EEG_OUT/sweep.log =="
python experiments/eegnet_hparam_sweep.py \
  --dataset BNCI2014_001 --subjects 1 2 3 4 \
  --batch-sizes 32 64 128 --learning-rates 3e-4 1e-3 3e-3 \
  --seeds 42 7 123 --epochs 300 --resample 128 \
  --output-dir "$EEG_OUT" > "$EEG_OUT/sweep.log" 2>&1
eeg_rc=$?; echo "== EEGNet finer DONE (rc=$eeg_rc): $(date -Is) =="
[ "$eeg_rc" -ne 0 ] && rc="$eeg_rc"

echo "== ALL DONE (spd_rc=$spd_rc eeg_rc=$eeg_rc) rc=$rc: $(date -Is) =="
exit "$rc"