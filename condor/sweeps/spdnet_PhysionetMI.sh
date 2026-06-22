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
OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/spdnet/PhysionetMI_fine
mkdir -p "$OUT"
# epsilon fixed at the analyze_covariances recommendation (6e-5); LR added; hidden
# {16,32} (64ch, mirrors Cho where 16-32 won, 48/64 worse); batch extremes {16,64}
# (64ch like Cho->large, but 4-class like BNCI->small; direction unknown, probe both).
# 2 hidden x 2 batch x 1 eps x 3 lr x 3 seeds = 36 runs.
python experiments/spdnet_hparam_sweep.py \
--dataset PhysionetMI \
--subjects 1 2 3 4 5 \
--hidden-dims 16 32 \
--batch-sizes 16 64 \
--epsilons 6e-5 \
--learning-rates 3e-4 1e-3 3e-3 \
--seeds 42 7 123 \
--epochs 300 \
--resample 128 \
--output-dir "$OUT" 2>&1 | tee "$OUT/sweep.log"
echo "== SPDNet PhysionetMI fine sweep (with LR) DONE =="