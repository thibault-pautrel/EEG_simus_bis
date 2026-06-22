#!/bin/bash
# tests.sh — run the DP-FedRie test suite (disposable). Run from the repo root.
# On Condor it is launched by tests.sub; interactively just: bash tests.sh
set -uo pipefail
cd "$(dirname "$0")"      # repo root (where tests/ lives)

# --- environment activation (EDIT ONE of these for your setup) ---------------
# source .venv/bin/activate
# source /path/to/conda/etc/profile.d/conda.sh && conda activate eeg-dp
# -----------------------------------------------------------------------------

echo "================= environment ================="
python -c "import sys,torch,numpy,scipy; \
print('python', sys.version.split()[0]); \
print('torch', torch.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__)"
python -c "import yetanotherspdnet as y; print('yetanotherspdnet', y.__version__)" \
  || echo 'WARN: yetanotherspdnet not importable -> SPDNet tests will be skipped'
echo "================================================"

fail=0
run() { echo; echo ">>> $*"; if "$@"; then echo "OK"; else echo "!!! FAILED: $*"; fail=1; fi; }

# Fast suites (already validated locally; re-run on the server for completeness)
run python -m pytest tests/test_accountant.py            -q -k "not calibrate"   # accountant engine
run python -m pytest tests/test_dp_grad.py               -q                      # clip+noise primitives
run python -m pytest tests/test_dp_client_equivalence.py -q                      # DPFLClient (EEGNet)

# NEW on the server: SPDNet path (needs yetanotherspdnet) + full federated pipeline
run python -m pytest tests/test_dp_spdnet.py             -q                      # SPDNet DP + pipeline

# Slow: sigma calibration round-trip (~1 min)
run python -m pytest tests/test_accountant.py            -q -k calibrate

# -----------------------------------------------------------------------------
# OPTIONAL end-to-end with REAL data (needs MOABB + a cached BNCI2014_001).
# Pre-download once on a login node (MOABB caches to ~/mne_data), then uncomment:
#
# run python -m experiments.run_federated_experiment --dataset BNCI2014_001 \
#     --model spdnet --aggregation projavg --subjects-per-client 1 \
#     --rounds 2 --local-epochs 1 --batch-size 64 \
#     --dp-enabled --dp-target-eps 3.0 --spdnet-federation-mode bimap_only \
#     --device cpu --save-dir ./_dp_smoke
# -----------------------------------------------------------------------------

echo
if [ "$fail" -eq 0 ]; then echo "===== ALL TESTS PASSED ====="; else echo "===== SOME TESTS FAILED ====="; fi
exit $fail
