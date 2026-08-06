#!/bin/bash
# file: condor/dp_fed/real_eegnet_ceiling.sh
#
# OPTION A -- the FAIR (noise-isolating) non-private anchor for EEGNet.
#
# WHY.  The existing epsinf/ EEGNet runs use PLAIN FL (normal, learned BatchNorm), while
# the finite-eps EEGNet runs use the DP mechanism's FROZEN-INIT BN.  So the epsinf->eps20
# EEGNet drop conflates TWO changes (BN handling + noise).  This anchor removes that
# confound: it runs the DP mechanism with clipping (C=1) and frozen-init BN but ZERO noise
# (sigma = 0, hence realized eps = inf).  The only thing that then differs between this
# point and the finite-eps points is the NOISE, so the curve isolates the privacy cost.
#
# HOW.  --dp-enabled --dp-clip-C 1.0 --dp-sigma-override 0 :
#   * dp_enabled + C=1 finite  -> DPFLClient, dp_active=True -> freeze_bn_at_init runs.
#   * sigma-override 0          -> zero noise added (dp_grad only noises when sigma>0),
#                                  realized_eps = inf (mu0 = 2C/(B*0) = inf).
#   REQUIRES the orchestration.py patch that guards the mu0 identity / block_snr against
#   s=0 (otherwise setup_dp divides by zero).  Deploy that file first.
#
# SCOPE.  EEGNet only (SPDNet has no BatchNorm, so its epsinf is already confound-free and
# needs no separate anchor).  fedavg, all three datasets, 10 seeds = 30 runs.
# OUTPUT.  fl_final/<dataset>/eegnet/epsinf_frozenbn/fedavg/seed<S>/  -- a NEW tag beside
# the existing epsinf/, so nothing is overwritten and both anchors are available.
#
# MODES (same as real_<ds>.sh):
#   bash real_eegnet_ceiling.sh --list            print the 30 "DATASET SEED" combos
#   bash real_eegnet_ceiling.sh <DATASET> <SEED>  run one
#   bash real_eegnet_ceiling.sh                   loop all 30 (interactive only)
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)

# per-dataset EEGNet config (must MATCH the finite-eps runs so only noise differs)
#   dataset : spc  B   lr    T
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 3e-3 236" ;;
    Cho2017)      echo "2 32 3e-3 207" ;;
    Weibo2014)    echo "2 64 3e-3 202" ;;
    *) echo "" ;;
  esac
}

# ---- early --list dispatch (no env needed) --------------------------------
if [ "${1:-}" = "--list" ]; then
  for d in "${DATASETS[@]}"; do for s in "${SEEDS[@]}"; do echo "$d $s"; done; done
  exit 0
fi

# ---- environment ----------------------------------------------------------
BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE"                          || { echo "FATAL cd";   exit 1; }
source "$BASE/venv/bin/activate"    || { echo "FATAL venv"; exit 1; }
export MNE_DATA=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_BNCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_GIGADB_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_SCHIRRMEISTER2017_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_WEIBO_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_EEGBCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_PHYSIONET_MI_PATH=/uds_data/listic/thibaultp/mne_data
export TMPDIR=/uds_data/listic/thibaultp/tmp
export PYTHONUNBUFFERED=1
RESULTS_ROOT="$BASE/fl_final"

run_one() {
  local DATASET="$1" SEED="$2"
  read -r SPC B LR T <<< "$(cfg "$DATASET")"
  [ -z "$T" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  local OUT="$RESULTS_ROOT/${DATASET}/eegnet/epsinf_frozenbn/fedavg/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} eegnet epsinf_frozenbn seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} eegnet epsinf_frozenbn seed=${SEED}  B=${B} lr=${LR} T=${T}  $(date -Is)"

  # DP mechanism, C=1, ZERO noise: frozen-init BN + clip, realized eps = inf.
  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model eegnet --aggregation fedavg \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --lr-schedule cosine --lr-min 1e-4 \
    --dp-enabled --dp-target-eps 20.0 --dp-target-delta 1e-5 \
    --dp-warmup-source val --dp-accountant-h 0.01 \
    --dp-clip-C 1.0 --dp-sigma-override 0 \
    --experiment-name "final_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  return $rc
}

if [ "$#" -eq 2 ]; then
  run_one "$1" "$2"; exit $?
fi

# no args -> loop all 30
echo "=========================================================================="
echo " EEGNet noise-free ceiling (Option A) -> ${RESULTS_ROOT}/*/eegnet/epsinf_frozenbn/"
echo " 30 runs (3 datasets x 10 seeds).  Prefer: --list | condor queue."
echo "=========================================================================="
rc=0
for d in "${DATASETS[@]}"; do for s in "${SEEDS[@]}"; do run_one "$d" "$s" || rc=$?; done; done
echo "DONE rc=$rc  $(date -Is)"
exit "$rc"
