#!/usr/bin/env bash
# gen_sweep_jobs.sh — generate per-dataset HTCondor wrapper + submit files for
# the centralized SPDNet and EEGNet hyperparameter sweeps (Option B: one looping
# job per dataset per model). Run ONCE from the repo root; it writes everything
# into condor/sweeps/ and prints the condor_submit commands.
#
#   cd /uds_data/listic/thibaultp/EEG_simus_bis
#   bash gen_sweep_jobs.sh
#
# Grid (per dataset):
#   SPDNet : 4 hidden x 3 batch (16 32 64) x 3 eps x 3 seeds = 108 runs
#   EEGNet : 3 batch (16 32 64) x 3 seeds                    = 9 runs
# Subjects: first 5.  Seeds: 42 7 123.  Epochs: 300.  Resample: 128 Hz.
# Per-dataset epsilon = calibrated rec_eps (covariance_analysis.json) +/- 1 decade.
# Per-dataset hidden_dims scaled to n_channels (all <= n_channels).
#
# NOTE on file transfer: workers mount /mustfs, so the wrapper .sh, the venv, the
# editable yetanotherspdnet clone, and the MNE cache are all directly readable on
# the worker. We therefore set should_transfer_files = NO and pass the wrapper by
# ABSOLUTE path in arguments. (Transferring would flatten the path into the job
# sandbox top-level and break the directory-prefixed argument.)

set -euo pipefail

REPO="/uds_data/listic/thibaultp/EEG_simus_bis"
VENV="$REPO/venv"
MNE="/uds_data/listic/thibaultp/mne_data"
TMP="/uds_data/listic/thibaultp/tmp"
SUBJECTS="1 2 3 4 5"
SEEDS="42 7 123"
BATCHES="16 32 64"
EPOCHS=300
RESAMPLE=128

JOBDIR="$REPO/condor/sweeps"
mkdir -p "$JOBDIR"

# dataset : hidden_dims : epsilons   (calibrated from analyze_covariances.py)
# n_channels: BNCI=22 Cho=64 Schirrmeister=128 Physionet=64 Weibo=60
DATASETS=(
  "BNCI2014_001|8 12 16 22|8e-6 8e-5 8e-4"
  "Cho2017|16 32 48 64|6e-6 6e-5 6e-4"
  "Schirrmeister2017|16 32 64 128|4e-7 4e-6 4e-5"
  "PhysionetMI|16 32 48 64|6e-6 6e-5 6e-4"
  "Weibo2014|15 30 45 60|2e-6 2e-5 2e-4"
)

submit_cmds=()

emit_sub () {
  # $1 = base name (e.g. spdnet_BNCI2014_001)
  local base="$1"
  cat > "$JOBDIR/${base}.sub" <<EOF
universe                = vanilla
executable              = /bin/bash
arguments               = "$JOBDIR/${base}.sh"
transfer_executable     = false
should_transfer_files   = NO
getenv                  = False
request_gpus            = 1
request_cpus            = 4
request_memory          = 16384
output                  = $JOBDIR/${base}.out
error                   = $JOBDIR/${base}.err
log                     = $JOBDIR/${base}.log
queue
EOF
}

for entry in "${DATASETS[@]}"; do
  IFS='|' read -r DS HIDDEN EPS <<< "$entry"

  # ---------------- SPDNet ----------------
  cat > "$JOBDIR/spdnet_${DS}.sh" <<EOF
#!/bin/bash
set -e
cd $REPO
source $VENV/bin/activate
export MNE_DATA=$MNE
export MNE_DATASETS_BNCI_PATH=$MNE
export MNE_DATASETS_GIGADB_PATH=$MNE
export MNE_DATASETS_SCHIRRMEISTER2017_PATH=$MNE
export MNE_DATASETS_WEIBO_PATH=$MNE
export MNE_DATASETS_EEGBCI_PATH=$MNE
export MNE_DATASETS_PHYSIONET_MI_PATH=$MNE
export TMPDIR=$TMP
export PYTHONUNBUFFERED=1
echo "== host =="; hostname; nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
OUT=$REPO/sweeps/spdnet/$DS
mkdir -p "\$OUT"
python experiments/spdnet_hparam_sweep.py \\
  --dataset $DS \\
  --subjects $SUBJECTS \\
  --hidden-dims $HIDDEN \\
  --batch-sizes $BATCHES \\
  --epsilons $EPS \\
  --seeds $SEEDS \\
  --epochs $EPOCHS \\
  --resample $RESAMPLE \\
  --output-dir "\$OUT" 2>&1 | tee "\$OUT/sweep.log"
echo "== SPDNet $DS DONE =="
EOF
  chmod +x "$JOBDIR/spdnet_${DS}.sh"
  emit_sub "spdnet_${DS}"

  # ---------------- EEGNet ----------------
  cat > "$JOBDIR/eegnet_${DS}.sh" <<EOF
#!/bin/bash
set -e
cd $REPO
source $VENV/bin/activate
export MNE_DATA=$MNE
export MNE_DATASETS_BNCI_PATH=$MNE
export MNE_DATASETS_GIGADB_PATH=$MNE
export MNE_DATASETS_SCHIRRMEISTER2017_PATH=$MNE
export MNE_DATASETS_WEIBO_PATH=$MNE
export MNE_DATASETS_EEGBCI_PATH=$MNE
export MNE_DATASETS_PHYSIONET_MI_PATH=$MNE
export TMPDIR=$TMP
export PYTHONUNBUFFERED=1
echo "== host =="; hostname; nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
OUT=$REPO/sweeps/eegnet/$DS
mkdir -p "\$OUT"
python experiments/eegnet_hparam_sweep.py \\
  --dataset $DS \\
  --subjects $SUBJECTS \\
  --batch-sizes $BATCHES \\
  --seeds $SEEDS \\
  --epochs $EPOCHS \\
  --resample $RESAMPLE \\
  --output-dir "\$OUT" 2>&1 | tee "\$OUT/sweep.log"
echo "== EEGNet $DS DONE =="
EOF
  chmod +x "$JOBDIR/eegnet_${DS}.sh"
  emit_sub "eegnet_${DS}"

  submit_cmds+=("condor_submit condor/sweeps/spdnet_${DS}.sub")
  submit_cmds+=("condor_submit condor/sweeps/eegnet_${DS}.sub")
done

echo "Generated wrapper + submit files in $JOBDIR"
echo "  (should_transfer_files = NO; wrapper passed by absolute path — workers read /mustfs directly)"
echo ""
echo "To launch ALL sweeps (10 jobs: 5 SPDNet + 5 EEGNet):"
echo "----------------------------------------------------"
for c in "${submit_cmds[@]}"; do echo "  $c"; done
echo ""
echo "Recommended: launch ONE first as a canary, confirm it starts cleanly:"
echo "  condor_submit condor/sweeps/spdnet_BNCI2014_001.sub"
echo "  condor_q ; tail -f condor/sweeps/spdnet_BNCI2014_001.out"