#!/bin/bash
# tests.sh — run the DP-FedRie test suite on the LISTIC cluster (disposable).
# Mirrors the proven sweep-script header (cd + venv + MNE/TMP exports), then runs
# every test file and reports which (if any) failed. set -e guards the SETUP only;
# the test loop uses an if-condition so all suites run even if one fails.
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
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || echo "(no GPU visible — fine, tests run on CPU)"

echo "== env =="
python -c "import sys,torch,numpy,scipy; print('python', sys.version.split()[0], '| torch', torch.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__)" \
  || { echo "FATAL: torch not importable — venv not active or wrong venv. Aborting."; exit 2; }
python -c "import yetanotherspdnet" && echo "yetanotherspdnet: importable (SPDNet tests will run)" \
  || echo "WARN: yetanotherspdnet not importable -> SPDNet tests will be skipped"

# --- run every suite; collect failures (the `if` keeps set -e from aborting) ---
fail=0
run() { echo; echo ">>> $*"; if "$@"; then echo "OK"; else echo "!!! FAILED: $*"; fail=1; fi; }

run python -m pytest tests/test_accountant.py            -q -k "not calibrate"   # accountant engine
run python -m pytest tests/test_dp_grad.py               -q                      # clip+noise primitives (toy)
run python -m pytest tests/test_dp_client_equivalence.py -q                      # DPFLClient (EEGNet)
run python -m pytest tests/test_dp_spdnet.py             -q                      # SPDNet DP path + federated pipeline
run python -m pytest tests/test_accountant.py            -q -k calibrate         # sigma calibration (~1 min)

# --- OPTIONAL end-to-end with REAL data (uses the cached BNCI in $MNE_DATA) ----
# Uncomment to also exercise MOABB + the runner CLI together (2 rounds, ~minutes):
#
run python -m experiments.run_federated_experiment --dataset BNCI2014_001 \
    --model spdnet --aggregation projavg --subjects-per-client 1 \
    --rounds 2 --local-epochs 1 --batch-size 64 \
    --dp-enabled --dp-target-eps 3.0 --spdnet-federation-mode bimap_only \
    --device cpu --save-dir /uds_data/listic/thibaultp/EEG_simus_bis/_dp_smoke
# ------------------------------------------------------------------------------

echo
if [ "$fail" -eq 0 ]; then echo "===== ALL TESTS PASSED ====="; else echo "===== SOME TESTS FAILED ====="; fi
exit $fail