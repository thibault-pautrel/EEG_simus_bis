#!/bin/bash
# prirfed_check.sh — verify the PriRFed comparison baseline (disposable).
#   * inverse polar retraction (exact round-trip, tangency, guard)
#   * RetAvg aggregation (on-manifold, consensus, runtime ordering)
#   * PriRFed-native accountant (T=1 coincidence sigma_A==sigma_B, monotone tax)
#   * geometry-free privacy invariance across {projavg,rlavg,retavg}  [needs SPDNet]
#   * regression: existing accountant + SPDNet DP pipeline still pass
set -e
cd /uds_data/listic/thibaultp/EEG_simus_bis
source /uds_data/listic/thibaultp/EEG_simus_bis/venv/bin/activate
export MNE_DATA=/uds_data/listic/thibaultp/mne_data
export TMPDIR=/uds_data/listic/thibaultp/tmp
export PYTHONUNBUFFERED=1
echo "== host =="; hostname
python -c "import sys,torch; print('python',sys.version.split()[0],'| torch',torch.__version__)" \
  || { echo "FATAL: venv not active"; exit 2; }
python -c "import yetanotherspdnet; print('yetanotherspdnet: available')" \
  || echo "yetanotherspdnet: NOT importable -> SPDNet-gated tests will SKIP"

fail=0
run() { echo; echo ">>> $*"; if "$@"; then echo "OK"; else echo "!!! FAILED: $*"; fail=1; fi; }

python -m experiments.clip_report --tax-vs-t \
  --datasets BNCI2014_001 --models spdnet \
  --batch-size 24 --hidden-dim 16 --epsilon 8e-5 \
  --target-eps 15.0 --target-delta 1e-5 \
  --epoch-budget 252 --fl-rounds 252 \
  --tax-t-grid 1 2 4 8 16 32 64 100 150 200 252 300 400 \
  --tax-vs-t-mode fixed-total \
  --seeds 42 7 123 --dp-accountant-h 0.02 --warmup-source val \
  --device cpu --output-dir sweeps/prirfed_report/tax_curve