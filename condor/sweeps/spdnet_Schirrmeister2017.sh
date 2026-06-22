#!/bin/bash
set -euo pipefail
cd /uds_data/listic/thibaultp/EEG_simus_bis
source venv/bin/activate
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
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/spdnet/Schirrmeister2017_fine
mkdir -p "$OUT"
# Local log on the worker's scratch disk: no NFS, no pipe, survives EAGAIN
LOG="${_CONDOR_SCRATCH_DIR:-/tmp}/sweep.$$.log"
finalize() { cp -f "$LOG" "$OUT/sweep.log" 2>/dev/null || true; }
trap finalize EXIT
# epsilon fixed at the analyze_covariances recommendation (4e-6) -- flat utility
# axis, dropped; LR added (the missing axis); hidden kept <=64 (128 channels make
# hidden=128 the most expensive and, per BNCI/Cho, larger hidden was worse);
# batch {32,64}: partial sweep showed batch=32 best, 16 worst -> drop the small end.
# epochs 400: partial runs hit the 300 cap (median final_epoch ~239), so raise it.
# 3 hidden x 2 batch x 1 eps x 3 lr x 3 seeds = 54 runs.
python experiments/spdnet_hparam_sweep.py \
--dataset Schirrmeister2017 \
--subjects 1 2 3 4 5 6 7 \
--hidden-dims 16 32 64 \
--batch-sizes 32 64 \
--epsilons 4e-6 \
--learning-rates 3e-4 1e-3 3e-3 \
--seeds 42 7 123 \
--epochs 400 \
--resample 128 \
--output-dir "$OUT" > "$LOG" 2>&1
echo "== SPDNet Schirrmeister2017 fine sweep (with LR) DONE =="