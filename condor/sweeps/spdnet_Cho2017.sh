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
OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/spdnet/Cho2017_fine
mkdir -p "$OUT"
# Refined from the first Cho2017 sweep: epsilon is flat -> fixed at the recommended
# 6e-5 (frees the grid); hidden narrowed to {16,32} (48/64 were worse); LR added
# (the axis the first run missed).  2 x 2 x 1 x 3 x 3 = 36 runs.
python experiments/spdnet_hparam_sweep.py \
--dataset Cho2017 \
--subjects 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 \
--hidden-dims 16 32 \
--batch-sizes 32 64 \
--epsilons 6e-5 \
--learning-rates 3e-4 1e-3 3e-3 \
--seeds 42 7 123 \
--epochs 300 \
--resample 128 \
--output-dir "$OUT" 2>&1 | tee "$OUT/sweep.log"
echo "== SPDNet Cho2017 fine sweep (with LR) DONE =="