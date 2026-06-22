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

OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/spdnet/Schirrmeister2017
mkdir -p "$OUT"

# Local log on the worker's scratch disk: no NFS, no pipe, survives EAGAIN
LOG="${_CONDOR_SCRATCH_DIR:-/tmp}/sweep.$$.log"

# Always copy the local log back to NFS, whether we succeed, crash, or get signalled
finalize() { cp -f "$LOG" "$OUT/sweep.log" 2>/dev/null || true; }
trap finalize EXIT

python experiments/spdnet_hparam_sweep.py \
  --dataset Schirrmeister2017 \
  --subjects 1 2 3 4 5 6 7 \
  --hidden-dims 16 32 64 128 \
  --batch-sizes 16 32 64 \
  --epsilons 4e-7 4e-6 4e-5 \
  --seeds 42 7 123 \
  --epochs 300 \
  --resample 128 \
  --output-dir "$OUT" > "$LOG" 2>&1

echo "== SPDNet Schirrmeister2017 DONE =="