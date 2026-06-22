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
OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/eegnet/Schirrmeister2017_fine
mkdir -p "$OUT"
# EEGNet (raw input, no epsilon). Large batch preferred; LR axis added.
# subjects 1-7 to match SPDNet; epochs 400 (Schirrmeister trains long, hits 300 cap).
# 3 batch x 3 lr x 3 seeds = 27 runs.
python experiments/eegnet_hparam_sweep.py \
--dataset Schirrmeister2017 \
--subjects 1 2 3 4 5 6 7 \
--batch-sizes 32 64 128 \
--learning-rates 3e-4 1e-3 3e-3 \
--seeds 42 7 123 \
--epochs 400 \
--resample 128 \
--output-dir "$OUT" 2>&1 | tee "$OUT/sweep.log"
echo "== EEGNet Schirrmeister2017 fine sweep (with LR) DONE =="