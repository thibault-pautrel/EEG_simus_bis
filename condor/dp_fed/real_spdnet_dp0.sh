#!/bin/bash
# file: condor/dp_fed/real_spdnet_dp0.sh
#
# The SPDNet NOISE-ISOLATING anchor: the DP mechanism at C = 1 with ZERO noise.
# Output -> fl_final/<dataset>/spdnet/epsinf_dp0/<agg>/seed<S>/   (beside epsinf/ and
# eps*/, so nothing existing is touched).
#
# WHY.  The SPDNet epsinf runs are described in the real_<ds>.sh headers as
# "confound-free" because SPDNet has no BatchNorm.  That is true of the NORMALISATION
# axis only.  epsinf takes the plain FL path and the finite-eps runs take the DP path,
# and those differ in three further ways that have nothing to do with noise:
#
#     1. SAMPLER.      Plain FL iterates a shuffled DataLoader, which PARTITIONS the
#                      training set: each record appears in exactly one step per epoch.
#                      The DP path draws an INDEPENDENT size-B minibatch without
#                      replacement at every step (_sample_wor_batch) -- the hypothesis
#                      the accountant's C_q(G_mu0) actually requires.
#     2. STEP COUNT.   Plain FL runs ceil(m_i/B) steps per epoch, trailing partial batch
#                      included (make_loader leaves drop_last=False). The DP path runs
#                      floor(m_i/B), so it takes one fewer step per client per round
#                      whenever B does not divide m_i -- e.g. ~154 fewer steps over a
#                      BNCI run.
#     3. CLIPPING.     epsinf does not clip. The finite-eps runs clip every per-sample
#                      tangent gradient to C = 1.
#
# So the epsinf -> eps20 drop is noise PLUS those three.  This anchor runs the DP path
# with all three present and sigma = 0, which makes
#
#     epsinf      -> epsinf_dp0   the cost of the DP MECHANISM at zero noise
#     epsinf_dp0  -> eps20/10/5   the cost of the NOISE alone
#
# two clean, separately reportable quantities instead of one conflated drop.  It is the
# SPDNet counterpart of real_eegnet_ceiling.sh, and it is needed for the same reason even
# though SPDNet has no BatchNorm to control for.
#
# HOW.  --dp-enabled --dp-clip-C 1.0 --dp-sigma-override 0 :
#   * dp_enabled + C finite -> _dp_active() is True, so DPFLClient.train_local runs the
#     full DP path rather than short-circuiting to the inherited non-private one.
#   * sigma-override 0      -> dp_grad only adds noise when sigma > 0, and
#     mu0_from_clip returns inf for sigma <= 0, so setup_dp reports realized_eps = inf.
#     No accountant patch is needed; the guard is in accountant.py.
#   * SPDNet has no torch BatchNorm, so calibrate_and_freeze_bn returns 0 immediately and
#     NO public data is touched anywhere in these runs. assert_bn_frozen returns 0 too.
#
# CAVEAT ON THE BUDGET JSON.  With mu0 = inf, setup_dp skips the certify block, so
# dp_budget has no 'certify', 'noise_floor', 'h_requested' or 'h_effective' keys, and no
# 'prirfed' block (that runs only when sigma_source == "calibrated"). Parse with .get().
#
# SCOPE.  All three aggregation rules by default: at sigma = 0 they are still three
# different algorithms, so each privacy curve needs its own anchor. 3 aggs x 3 datasets
# x 10 seeds = 90 runs. For a first pass use
#     AGGS="projavg" bash real_spdnet_dp0.sh --list        # 30 runs
# and add the others once the projavg anchor tells you the mechanism gap is worth
# reporting per rule.
#
# MODES (same shape as real_<ds>.sh):
#   bash real_spdnet_dp0.sh --list                    print the "DATASET AGG SEED" combos
#   bash real_spdnet_dp0.sh <DATASET> <AGG> <SEED>    run exactly one (condor job)
#   bash real_spdnet_dp0.sh                           loop all (interactive ONLY)
#
#   CONDOR:
#     bash real_spdnet_dp0.sh --list > combos_spd_dp0.txt
#     condor_submit real_spdnet_dp0.sub
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
AGGS=${AGGS:-"projavg rlavg retavg"}

SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val        # inert here: SPDNet has no BatchNorm and C is pinned
DP_ACCT_H=0.01
CLIP_C=1.0

# per-dataset SPDNet config -- MUST match the finite-eps runs in real_<ds>.sh exactly,
# so that sigma is the ONLY thing that differs along the privacy curve.
#   dataset : spc  B   lr    hidden reeig  T
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 6e-2 16 8e-5 154" ;;
    Cho2017)      echo "2 32 1e-1 16 6e-5 106" ;;
    Weibo2014)    echo "2 96 3e-2 20 2e-5 172" ;;
    *) echo "" ;;
  esac
}

# --- early dispatch: --list needs NO environment (runs on a submit node) ---
if [ "${1:-}" = "--list" ]; then
  for d in BNCI2014_001 Cho2017 Weibo2014; do
    for a in ${AGGS}; do
      for s in 7 42 123 400 800 1200 1600 2000 2400 2800; do echo "$d $a $s"; done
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
#  run_one  DATASET AGG SEED
# ===========================================================================
run_one() {
  local DATASET="$1" AGG="$2" SEED="$3"

  local SPC B LR HIDDEN REEIG T
  read -r SPC B LR HIDDEN REEIG T <<< "$(cfg "$DATASET")"
  [ -z "${T:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  local OUT="$RESULTS_ROOT/${DATASET}/spdnet/epsinf_dp0/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} spdnet/${AGG} epsinf_dp0 seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} spdnet/${AGG} epsinf_dp0 seed=${SEED}  B=${B} lr=${LR} T=${T}  $(date -Is)"

  # DP mechanism, C=1, ZERO noise: WOR sampler + floor(m_i/B) steps + clipping,
  # realized eps = inf. No BatchNorm and no public data touched.
  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model spdnet --aggregation "$AGG" \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --hidden-dim "$HIDDEN" --epsilon "$REEIG" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    --dp-enabled --dp-target-eps 20.0 --dp-target-delta "$DP_DELTA" \
    --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H" \
    --dp-clip-C "$CLIP_C" --dp-sigma-override 0 \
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
if [ "$#" -eq 3 ]; then
  run_one "$1" "$2" "$3"
  exit $?
fi

N=$(( ${#DATASETS[@]} * $(echo ${AGGS} | wc -w) * ${#SEEDS[@]} ))
echo "=========================================================================="
echo " SPDNet sigma=0 anchor -> ${RESULTS_ROOT}/*/spdnet/epsinf_dp0/   ${N} runs"
echo " aggs=[${AGGS}]  seeds=[${SEEDS[*]}]  datasets=[${DATASETS[*]}]  C=${CLIP_C}"
echo " NB: ${N} sequential runs is a WALL risk -- prefer: --list | condor queue."
echo "=========================================================================="
rc=0; i=0
for d in "${DATASETS[@]}"; do
  for a in ${AGGS}; do
    for s in "${SEEDS[@]}"; do
      i=$((i+1)); echo "[$i/$N]"
      run_one "$d" "$a" "$s" || rc=$?
    done
  done
done
echo "=========================================================================="
echo " spdnet epsinf_dp0 DONE rc=$rc  $(date -Is)"
echo " epsinf     -> epsinf_dp0 : cost of the DP MECHANISM (sampler+steps+clip), no noise"
echo " epsinf_dp0 -> eps20/10/5 : cost of the NOISE alone"
echo "=========================================================================="
exit "$rc"