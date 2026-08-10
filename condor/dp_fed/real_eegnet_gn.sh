#!/bin/bash
# file: condor/dp_fed/real_eegnet_gn.sh
#
# EEGNet with GROUPNORM -- the per-sample normalisation arm.
# Output -> fl_final/<dataset>/eegnet_gn_<scope>/<tag>/fedavg/seed<S>/
#
# THE QUESTION.  The campaign established that a BatchNorm CNN pays 10-16 points simply
# to become DP-compatible, and decomposed that cost:
#     ~1.4p   sampler + step count + clipping  (architecture-independent; the SPDNet
#             sigma=0 anchor measured 1.44 / 0.65 / 0.00p)
#     ~1-5p   frozen affine                    (bnaffine recovers this at sigma=0 but
#             NOTHING at eps=20, and its noise cost is uniformly worse)
#     ~9-10p  FROZEN STATISTICS                (the dominant, residual term)
# The statistics term is FORCED: BatchNorm in training mode computes mu and sigma^2 from
# the batch, so every per-sample gradient depends on every record and Delta = 2C/B fails.
# Freezing them on a split treated as public is the fix -- and bninit priced that public
# dependency at a further 9.45 / 2.10 / 2.70p.
#
# GroupNorm sidesteps the trilemma: it normalises WITHIN each sample, so the forward
# stays a per-record map, the sensitivity holds with nothing frozen, and NO public split
# is needed anywhere in the run (C is pinned, so the clip needs none either).
# THIS ARM ASKS: does the ~9-10p statistics term disappear?
#
# If it does, the paper's claim sharpens from "SPD networks are cheaper to privatise" to
# the more precise "normalisation-free or PER-SAMPLE-NORMALISED architectures are cheaper
# to privatise, and SPD networks are natively in that class" -- the honest version, and
# the one a reviewer would otherwise force.
#
# TWO SCOPES.  Normalisation TYPE and federation SCOPE are separate axes; conflating them
# is how this ablation goes wrong.
#   local  (PRIMARY)  affine kept client-local, never aggregated, FROZEN at init under DP
#          -- exactly the treatment the BatchNorm affine gets.  So eegnet (batch) vs
#          eegnet_gn_local differs in ONE variable: where the statistics come from.
#          This is the arm that answers the question.
#   fed    (SECONDARY) affine aggregated and inside the DP scope, trained from privatised
#          gradients.  The GroupNorm analogue of bnaffine -- and since bnaffine found a
#          trainable affine is HURT by noise (gamma multiplies activations, so perturbing
#          it rescales whole feature maps), expect this to be the weaker of the two.
#          Worth running to confirm the mechanism generalises beyond BatchNorm.
#
# CAVEAT FOR THE PAPER.  GroupNorm EEGNet is NOT the published architecture (Lawhern
# et al. 2018).  Report it as an ablation; the BatchNorm arm stays the headline EEGNet.
# The substitution itself is standard -- Opacus' ModuleValidator does the same.
#
# MODES per scope:
#   inf                TRUE non-DP: plain FL, no clip, no noise, no freeze.  The arm's
#                      own ceiling, and the term WITHOUT WHICH THE COST OF ADMISSION
#                      CANNOT BE COMPUTED: (epsinf - epsinf_dp0) for GroupNorm is only
#                      comparable to the same difference for BatchNorm if both are
#                      measured from their OWN non-private anchor.  Comparing
#                      gn_dp0 against bn_dp0 alone mixes the architecture change with
#                      the mechanism, which is exactly the confound this campaign exists
#                      to remove.  (An earlier version of this script omitted 'inf' on
#                      the grounds that a non-private GroupNorm run is a pure
#                      architecture check belonging in centralized_gn.sh.  That was
#                      wrong: the centralized control answers a DIFFERENT question --
#                      does GroupNorm cost accuracy on its own, absent federation -- and
#                      cannot supply a federated ceiling.)
#   dp0                DP mechanism, C=1, sigma=0 -> the arm's own noise-free baseline
#   20.0 / 10.0 / 5.0  the privacy curve, delta=1e-5
#
# So per scope the ladder is
#     epsinf -> epsinf_dp0 : this arm's COST OF ADMISSION
#     epsinf_dp0 -> eps*   : this arm's COST OF NOISE
# and both are directly comparable to the BatchNorm arm's, and to SPDNet's.
#
# DEFAULT RUN COUNT: 2 scopes x 5 modes x 3 datasets x 10 seeds = 300.
# For the 150-run pass that answers the question, do the primary scope first:
#     SCOPES="local" bash real_eegnet_gn.sh --list
# To add ONLY the non-private ceiling to an already-running local-scope batch (30 runs;
# everything else is skipped anyway because fl_results.json exists):
#     SCOPES="local" MODES="inf" bash real_eegnet_gn.sh --list
#
# MODES (same shape as real_<ds>.sh):
#   bash real_eegnet_gn.sh --list                            "DATASET SCOPE MODE SEED"
#   bash real_eegnet_gn.sh <DATASET> <SCOPE> <MODE> <SEED>   run exactly one
#   bash real_eegnet_gn.sh                                   loop all (interactive ONLY)
#
# REQUIRES the patched models/eegnet.py, federated/param_groups.py, aggregation.py,
# privacy/dp_grad.py, privacy/dp_client.py, privacy/orchestration.py, utils/config.py and
# experiments/run_federated_experiment.py.
# Verify BEFORE queueing:  python models/eegnet.py && python federated/param_groups.py
# and on one local-scope run confirm  dp_local_norm_frozen == 3  in the client metrics.
# If it reads 0 the affine is training on private data unaccounted -- stop and fix.
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
MODES=${MODES:-"inf dp0 20.0 10.0 5.0"}
SCOPES=${SCOPES:-"local fed"}

SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val          # inert for GroupNorm: nothing is calibrated on it
DP_ACCT_H=0.01
CLIP_C=1.0
NORM_GROUPS=4

# per-dataset EEGNet config -- MUST match the existing eegnet runs exactly, so that the
# normalisation layer is the only thing that differs.
#   dataset : spc  B   lr    T
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 3e-3 236" ;;
    Cho2017)      echo "2 32 3e-3 207" ;;
    Weibo2014)    echo "2 64 3e-3 202" ;;
    *) echo "" ;;
  esac
}

# --- early dispatch: --list needs NO environment (runs on a submit node) ---
if [ "${1:-}" = "--list" ]; then
  for d in BNCI2014_001 Cho2017 Weibo2014; do
    for c in ${SCOPES}; do
      for m in ${MODES}; do
        for s in 7 42 123 400 800 1200 1600 2000 2400 2800; do echo "$d $c $m $s"; done
      done
    done
  done
  exit 0
fi

# --- environment ------------------------------------------------------------
BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE"                          || { echo "FATAL: cd";   exit 1; }
source "$BASE/venv/bin/activate"    || { echo "FATAL: venv"; exit 1; }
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

# ===========================================================================
#  run_one  DATASET SCOPE MODE SEED
# ===========================================================================
run_one() {
  local DATASET="$1" SCOPE="$2" MODE="$3" SEED="$4"

  local NORM_SCOPE
  case "$SCOPE" in
    local) NORM_SCOPE=local ;;
    fed)   NORM_SCOPE=federated ;;
    *) echo "FATAL: scope must be 'local' or 'fed', got '$SCOPE'"; return 1 ;;
  esac

  local SPC B LR T
  read -r SPC B LR T <<< "$(cfg "$DATASET")"
  [ -z "${T:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  # epsilon: 'inf' -> TRUE non-DP (no dp flags at all, exactly as real_<ds>.sh does);
  # 'dp0' -> DP mechanism with zero noise; otherwise the finite-eps curve.
  local DP_ARGS TAG
  if [ "$MODE" = inf ] || [ "$MODE" = none ] || [ "$MODE" = None ]; then
    TAG=epsinf
    DP_ARGS=""
  elif [ "$MODE" = dp0 ]; then
    TAG=epsinf_dp0
    DP_ARGS="--dp-enabled --dp-target-eps 20.0 --dp-target-delta ${DP_DELTA} \
             --dp-warmup-source ${DP_WARMUP_SRC} --dp-accountant-h ${DP_ACCT_H} \
             --dp-clip-C ${CLIP_C} --dp-sigma-override 0"
  else
    TAG="eps${MODE}"
    DP_ARGS="--dp-enabled --dp-target-eps ${MODE} --dp-target-delta ${DP_DELTA} \
             --dp-warmup-source ${DP_WARMUP_SRC} --dp-accountant-h ${DP_ACCT_H} \
             --dp-clip-C ${CLIP_C}"
  fi

  local OUT="$RESULTS_ROOT/${DATASET}/eegnet_gn_${SCOPE}/${TAG}/fedavg/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} eegnet_gn_${SCOPE} ${TAG} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} eegnet_gn_${SCOPE} ${TAG} seed=${SEED}  B=${B} lr=${LR} T=${T}  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model eegnet --aggregation fedavg \
    --eegnet-norm-type group --eegnet-norm-scope "$NORM_SCOPE" \
    --eegnet-norm-groups "$NORM_GROUPS" \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    $DP_ARGS \
    --experiment-name "final_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

# ===========================================================================
#  dispatch
# ===========================================================================
if [ "$#" -eq 4 ]; then
  run_one "$1" "$2" "$3" "$4"
  exit $?
fi

N=$(( ${#DATASETS[@]} * ${#SEEDS[@]} * $(echo ${SCOPES} | wc -w) * $(echo ${MODES} | wc -w) ))
echo "=========================================================================="
echo " EEGNet + GroupNorm -> ${RESULTS_ROOT}/*/eegnet_gn_{local,fed}/   ${N} runs"
echo " scopes=[${SCOPES}]  modes=[${MODES}]  datasets=[${DATASETS[*]}]"
echo " NB: ${N} sequential runs is a WALL risk -- prefer: --list | condor queue."
echo "=========================================================================="
rc=0; i=0
for d in "${DATASETS[@]}"; do
  for c in ${SCOPES}; do
    for m in ${MODES}; do
      for s in "${SEEDS[@]}"; do
        i=$((i+1)); echo "[$i/$N]"
        run_one "$d" "$c" "$m" "$s" || rc=$?
      done
    done
  done
done
echo "=========================================================================="
echo " eegnet_gn DONE rc=$rc  $(date -Is)"
echo " epsinf -> epsinf_dp0              : this arm's COST OF ADMISSION"
echo " eegnet (batch) vs eegnet_gn_local : isolates the STATISTICS source (~9-10p?)"
echo " eegnet_gn_local vs eegnet_gn_fed  : the federation scope of the affine"
echo " eegnet_gn_local dp0->eps* vs spdnet epsinf_dp0->eps* : like-for-like NOISE"
echo "=========================================================================="
exit "$rc"
