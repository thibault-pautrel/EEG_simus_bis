#!/bin/bash
set -e
cd /uds_data/listic/thibaultp/EEG_simus_bis
source /uds_data/listic/thibaultp/EEG_simus_bis/venv/bin/activate
export MNE_DATA=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_BNCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_GIGADB_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_SCHIRRMEISTER2017_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_WEIBO_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_EEGBCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_PHYSIONET_MI_PATH=/uds_data/listic/thibaultp/mne_data
export TMPDIR=/uds_data/listic/thibaultp/tmp
export PYTHONUNBUFFERED=1
echo "== host =="; hostname; nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/eegnet/Cho2017_fine
mkdir -p "$OUT"
# EEGNet (raw input, no epsilon). EEGNet prefers large batch (per the BNCI sweep),
# so focus {32,64,128} and add the LR axis the first run missed.
# 3 batch x 3 lr x 3 seeds = 27 runs.
python experiments/eegnet_hparam_sweep.py \
--dataset Cho2017 \
--subjects 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 \
--batch-sizes 32 64 128 \
--learning-rates 3e-4 1e-3 3e-3 \
--seeds 42 7 123 \
--epochs 300 \
--resample 128 \
--output-dir "$OUT" 2>&1 | tee "$OUT/sweep.log"
echo "== EEGNet Cho2017 fine sweep (with LR) DONE =="