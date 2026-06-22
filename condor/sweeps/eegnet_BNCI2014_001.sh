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
echo "== host =="; hostname
OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/eegnet/BNCI2014_001_fine
mkdir -p "$OUT"
# Lean CPU sweep with the new learning-rate axis.
# EEGNet prefers LARGE batch (bs64 > 32 >> 16 in the prior sweep), so focus
# {32,64,128} and drop the unstable bs16.  batch{32,64,128} x lr{3e-4,1e-3,3e-3}
# x seeds{42,7,123} = 3 x 3 x 3 = 27 runs.
python experiments/eegnet_hparam_sweep.py \
--dataset BNCI2014_001 \
--subjects 1 2 3 4 5 \
--batch-sizes 32 64 128 \
--learning-rates 3e-4 1e-3 3e-3 \
--seeds 42 7 123 \
--epochs 300 \
--resample 128 \
--output-dir "$OUT" 2>&1 | tee "$OUT/sweep.log"
echo "== EEGNet BNCI2014_001 fine sweep (with LR) DONE =="