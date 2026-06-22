#!/bin/bash
# clip_report.sh — per-dataset clipping constants C (full vs local-fc) + DP budget.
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
OUT=/uds_data/listic/thibaultp/EEG_simus_bis/sweeps/clip_report
mkdir -p "$OUT"
# C is budget-independent; sigma uses --epoch-budget (set per-dataset median later).
# Cho2017 (52 subj) and PhysionetMI (106 subj) are heavy loads -> give it memory/time.
python -m experiments.clip_report \
  --datasets BNCI2014_001 Cho2017 Schirrmeister2017 Weibo2014 PhysionetMI \
  --models spdnet eegnet \
  --batch-size 64 --resample 128 \
  --target-eps 3.0 --target-delta 1e-5 --epoch-budget 180 \
  --warmup-source val --device cpu \
  --output-dir "$OUT" 2>&1 | tee "$OUT/clip_report.log"
echo "== CLIP REPORT DONE (CSV at $OUT/clip_report.csv) =="
