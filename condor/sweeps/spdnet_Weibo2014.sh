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
OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/spdnet/Weibo2014_fine
mkdir -p "$OUT"
# epsilon fixed at 2e-5 (partial sweep: 2e-6/2e-5 flat-good, 2e-4 over-clamps -> bad); LR added.
# hidden {20,30,45}: partial showed 15 too tight for 7 classes (30 >> 15, 45 higher still).
# batch {16,32}: val monotonically prefers small batch (64 worst), like BNCI.
# epochs 400: 4/54 partial runs hit the 300 cap (median ~218).
# 3 hidden x 2 batch x 1 eps x 3 lr x 3 seeds = 54 runs.
python experiments/spdnet_hparam_sweep.py \
--dataset Weibo2014 \
--subjects 1 2 3 4 5 \
--hidden-dims 20 30 45 \
--batch-sizes 16 32 \
--epsilons 2e-5 \
--learning-rates 3e-4 1e-3 3e-3 \
--seeds 42 7 123 \
--epochs 400 \
--resample 128 \
--output-dir "$OUT" 2>&1 | tee "$OUT/sweep.log"
echo "== SPDNet Weibo2014 fine sweep (with LR) DONE =="