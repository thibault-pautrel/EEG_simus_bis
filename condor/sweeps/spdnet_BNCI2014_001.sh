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
OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/spdnet/BNCI2014_001_fine
mkdir -p "$OUT"
# Lean CPU sweep with the new learning-rate axis.
# hidden{16,22} x batch{8,16} x eps{8e-5} x lr{3e-4,1e-3,3e-3} x seeds{42,7,123}
# = 2 x 2 x 1 x 3 x 3 = 36 runs.  (eps fixed at its peak; lr is the new high-value axis.)
python experiments/spdnet_hparam_sweep.py \
--dataset BNCI2014_001 \
--subjects 1 2 3 4 5 \
--hidden-dims 16 22 \
--batch-sizes 8 16 \
--epsilons 8e-5 \
--learning-rates 3e-4 1e-3 3e-3 \
--seeds 42 7 123 \
--epochs 300 \
--resample 128 \
--output-dir "$OUT" 2>&1 | tee "$OUT/sweep.log"
echo "== SPDNet BNCI2014_001 fine sweep (with LR) DONE =="