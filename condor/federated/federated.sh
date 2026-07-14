#!/bin/bash
# file: condor/federated/federated.sh
#
# DP federated sweep. WHAT RUNS IS DECLARED IN THE "SWEEP" BLOCK BELOW -- edit it here,
# not in the .sub. Sequential, one python process at a time.
#
# CURRENT SWEEP: BNCI2014_001, SPDNet + ProjAvg, DP at eps=20.
#   CLIP CONSTANT C x 3 seeds = 7 x 3 = 21 runs. Everything else is pinned at the
#   inherited config (B=24, lr=3e-3, no schedule) so C is the ONLY axis.
#
# ---------------------------------------------------------------------------
# WHAT THIS SWEEP TESTS
# ---------------------------------------------------------------------------
# C IS NOT A PRIVACY KNOB. setup_dp recalibrates sigma = C * s at every C, with s fixed
# by the budget alone, so mu0 = 2C/(B*sigma) = 2/(B*s) and realized_eps is IDENTICAL in
# every cell. If realized_eps MOVES with C, the accounting is wrong -- stop the sweep.
#
# Adam is scale-free, so the trajectory depends only on
#
#     g_tilde / C  =  (1/B) sum_i clip_C(g_i)/C  +  s * zeta ,     zeta ~ N(0, I)
#
# and C enters ONLY through the first term:
#
#   C -> 0     every per-sample gradient becomes a UNIT VECTOR. The signal is the mean
#              unit vector, whose norm is the directional coherence kappa, so
#              SNR = kappa / (s*sqrt(d)) -- INDEPENDENT of C. The curve SATURATES.
#              Magnitude information (hard samples carry bigger gradients) is discarded,
#              which is a bias, but the noise floor does not move.
#
#   C -> inf   nothing clips: the signal is ||g_bar||/C -> 0 while the noise stays at
#              s*sqrt(d). SNR COLLAPSES like 1/C.
#
# Prediction: a PLATEAU below the typical per-sample gradient norm, and a CLIFF above it.
# The heuristic currently sets C = the MEDIAN norm at RANDOM INIT (31.68 on this cell).
# Two things could be wrong with that:
#   (a) it may already sit past the knee;
#   (b) gradient norms SHRINK as training proceeds, so a C fixed at init drifts further
#       onto the bad side as the run goes on -- a mechanism for "peaks early, then decays".
# This sweep measures the knee directly. It costs no code and no privacy.
# ---------------------------------------------------------------------------
set -uo pipefail

# ===========================================================================
#  SWEEP  --  this is what runs
# ===========================================================================
DATASET=BNCI2014_001                     # BNCI2014_001 | Weibo2014 | Cho2017 | Schirrmeister2017
MODELS=(spdnet)                          # spdnet | eegnet
AGGREGATIONS=(projavg)                   # spdnet: projavg rlavg retavg  |  eegnet: fedavg
PHASE=dp                                 # dp | nondp
DP_EPS_LIST=(20.0)

# THE AXIS. A decade either side of the median-at-init (31.68 on BNCI/spdnet).
# Empty -> fall back to the median heuristic (tagged clipCauto).
CLIP_LIST=(2.0 5.0 10.0 20.0 31.68 60.0 120.0)

SEEDS=(7 42 123)

# Pinned: C is the only thing moving.
BATCH=24
LR=3e-3
LR_SCHEDULE=none                         # none | cosine | step
HIDDEN=                                  # empty -> lookup default (16 for BNCI/spdnet)

FC_MODE=fullfc                           # fullfc | localfc
# ===========================================================================

# --- fixed ------------------------------------------------------------------
TASK=all_classes
RESAMPLE=128                             # never upsamples
LOCAL_EPOCHS=1                           # 1 round ~ 1 centralized epoch
CLIENT_FRACTION=1.0                      # full participation; no amplification claimed
DP_DELTA=1e-5
DP_WARMUP_SRC=val                        # BN freeze source (no-op for SPDNet: no BN)
DP_ACCT_H=0.01                           # accountant lattice; not a speed dial
LR_MIN=1e-4                              # floor for the cosine schedule

case "$DATASET" in
  Weibo2014|Cho2017|Schirrmeister2017) SUBJ_PER_CLIENT=2 ;;
  *)                                   SUBJ_PER_CLIENT=3 ;;   # BNCI -> 3 clients
esac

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

RESULTS_ROOT="$BASE/fl_runs"         # NOT $BASE/federated (that path is the python package)

# ===========================================================================
#  PER-(DATASET, MODEL) DEFAULTS   (DEF_EPS = SPDNet's ReEig floor, NOT the DP epsilon)
# ===========================================================================
lookup_hparams() {
  DEF_HIDDEN=""; DEF_EPS=""
  case "$1" in
    BNCI2014_001:spdnet)        DEF_HIDDEN=16; DEF_EPS=8e-5 ;;
    BNCI2014_001:eegnet)                                    ;;
    Weibo2014:spdnet)           DEF_HIDDEN=20; DEF_EPS=2e-5 ;;
    Weibo2014:eegnet)                                       ;;
    Cho2017:spdnet)             DEF_HIDDEN=16; DEF_EPS=6e-5 ;;
    Cho2017:eegnet)                                         ;;
    Schirrmeister2017:spdnet)   DEF_HIDDEN=16; DEF_EPS=4e-6 ;;
    Schirrmeister2017:eegnet)                               ;;
    *) echo "FATAL: no hparam row for '$1'"; return 1 ;;
  esac
  return 0
}

# T = ceil(p75(best_epoch) / local_epochs) from the centralized runs.
# MUST equal clip_report.sh's T for the same cell: it sets n_steps, hence sigma.
lookup_rounds() {
  ROUNDS=""
  case "$1" in
    BNCI2014_001:spdnet)        ROUNDS=154 ;;
    BNCI2014_001:eegnet)        ROUNDS=236 ;;
    Cho2017:spdnet)             ROUNDS=106 ;;
    Cho2017:eegnet)             ROUNDS=207 ;;
    Weibo2014:spdnet)           ROUNDS=172 ;;
    Weibo2014:eegnet)           ROUNDS=202 ;;
    *) echo "FATAL: no ROUNDS row for '$1'"; return 1 ;;
  esac
  return 0
}

# ===========================================================================
#  BANNER
# ===========================================================================
n_clip=${#CLIP_LIST[@]}; [ "$n_clip" -eq 0 ] && n_clip=1
N_RUNS=$(( ${#MODELS[@]} * ${#AGGREGATIONS[@]} * ${#DP_EPS_LIST[@]} * n_clip * ${#SEEDS[@]} ))
[ "$PHASE" = "nondp" ] && N_RUNS=$(( N_RUNS / ${#DP_EPS_LIST[@]} ))

echo "=========================================================================="
echo " host $(hostname)    start $(date -Is)"
echo "--------------------------------------------------------------------------"
echo " SWEEP: clip constant C, at a FIXED privacy budget"
echo "   dataset     : ${DATASET}   (spc=${SUBJ_PER_CLIENT}, local_epochs=${LOCAL_EPOCHS}, fraction=${CLIENT_FRACTION})"
echo "   models      : ${MODELS[*]}"
echo "   aggregation : ${AGGREGATIONS[*]}"
echo "   phase       : ${PHASE}$([ "$PHASE" = dp ] && echo "   eps=${DP_EPS_LIST[*]}  delta=${DP_DELTA}  h=${DP_ACCT_H}")"
echo "   CLIP C      : ${CLIP_LIST[*]:-<median heuristic>}        <-- THE AXIS"
echo "   seeds       : ${SEEDS[*]}"
echo "   pinned      : batch=${BATCH}  lr=${LR}  schedule=${LR_SCHEDULE}  fc=${FC_MODE}"
echo "--------------------------------------------------------------------------"
echo " ${N_RUNS} runs -> ${RESULTS_ROOT}/${DATASET}/<model>/${PHASE}/eps*/clipC*/${FC_MODE}/<agg>/seed*"
echo " sigma is recalibrated at every C, so realized_eps MUST be identical in all cells."
echo " (FORCE=1 to re-run cells that already have an fl_results.json)"
echo "=========================================================================="

# ===========================================================================
#  RUN
# ===========================================================================
overall_rc=0
FAILED=()
n=0

for MODEL in "${MODELS[@]}"; do
  lookup_hparams "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${MODEL}/hparams"); continue; }
  lookup_rounds  "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${MODEL}/rounds");  continue; }
  USE_HIDDEN="${HIDDEN:-$DEF_HIDDEN}"

  echo ""
  echo "### ${MODEL}   T=${ROUNDS}   hidden=${USE_HIDDEN:-n/a}   reeig_eps=${DEF_EPS:-n/a}"

  if [ "$PHASE" = "dp" ]; then EPS_VALUES=("${DP_EPS_LIST[@]}"); else EPS_VALUES=("__none__"); fi
  if [ "${#CLIP_LIST[@]}" -gt 0 ]; then C_VALUES=("${CLIP_LIST[@]}"); else C_VALUES=("__auto__"); fi

  for DP_EPS in "${EPS_VALUES[@]}"; do
    for CLIP in "${C_VALUES[@]}"; do

      DP_ARGS=(); EPS_TAG=""; CLIP_TAG=""
      if [ "$PHASE" = "dp" ]; then
        DP_ARGS=(--dp-enabled --dp-target-eps "$DP_EPS" --dp-target-delta "$DP_DELTA" \
                 --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H")
        EPS_TAG="/eps${DP_EPS}"
        if [ "$CLIP" != "__auto__" ]; then
          # Pins C and SKIPS the median heuristic. sigma = C * s is recalibrated, so the
          # budget is untouched: this moves the MECHANISM, never the guarantee.
          DP_ARGS+=(--dp-clip-C "$CLIP")
          CLIP_TAG="/clipC${CLIP}"
        else
          CLIP_TAG="/clipCauto"
        fi
      fi

      SCHED_ARGS=()
      if [ "$LR_SCHEDULE" != "none" ]; then
        SCHED_ARGS=(--lr-schedule "$LR_SCHEDULE" --lr-min "$LR_MIN")
      fi

      for AGG in "${AGGREGATIONS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
          n=$(( n + 1 ))
          OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/${PHASE}${EPS_TAG}${CLIP_TAG}/${FC_MODE}/${AGG}/seed${SEED}"
          ID="${MODEL}/${AGG} C=${CLIP} seed=${SEED}"
          mkdir -p "$OUT"

          if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
            echo "[$n/$N_RUNS] SKIP  ${ID}   (results present; FORCE=1 to re-run)"
            continue
          fi

          echo "[$n/$N_RUNS] RUN   ${ID}   $(date -Is)"

          MODEL_ARGS=(--model "$MODEL" --batch-size "$BATCH" --learning-rate "$LR")
          [ "$MODEL" = "spdnet" ] && MODEL_ARGS+=(--hidden-dim "$USE_HIDDEN" --epsilon "$DEF_EPS")
          [ "${#SCHED_ARGS[@]}" -gt 0 ] && MODEL_ARGS+=("${SCHED_ARGS[@]}")

          FC_ARGS=()
          [ "$FC_MODE" = "localfc" ] && FC_ARGS=(--local-fc)

          python experiments/run_federated_experiment.py \
            --dataset "$DATASET" --task "$TASK" \
            --aggregation "$AGG" \
            --subjects-per-client "$SUBJ_PER_CLIENT" \
            --rounds "$ROUNDS" --local-epochs "$LOCAL_EPOCHS" \
            --client-fraction "$CLIENT_FRACTION" \
            --resample "$RESAMPLE" --seed "$SEED" \
            "${MODEL_ARGS[@]}" "${FC_ARGS[@]}" "${DP_ARGS[@]}" \
            --experiment-name "federated_${DATASET}" \
            --save-dir "$OUT" > "$OUT/run.log" 2>&1
          rc=$?
          echo "          done rc=$rc   $(date -Is)"
          if [ "$rc" -ne 0 ]; then overall_rc=$rc; FAILED+=("${ID}"); fi
        done
      done

    done   # CLIP
  done     # DP_EPS
done       # MODEL

# ===========================================================================
#  SUMMARY
# ===========================================================================
echo ""
echo "=========================================================================="
echo " ${DATASET} DONE (rc=$overall_rc)   $(date -Is)"
if [ "${#FAILED[@]}" -gt 0 ]; then printf ' FAILED: %s\n' "${FAILED[*]}"; fi
echo "--------------------------------------------------------------------------"
echo " FIRST CHECK -- the sweep is only interpretable if all three hold:"
echo "   dp_budget.realized_eps is THE SAME in every clipC* cell"
echo "   dp_budget.sigma scales LINEARLY with C   (sigma = C * s, s constant)"
echo "   dp_budget.clip_C equals the C that was requested -- if it comes back as the"
echo "   median instead, --dp-clip-C was ignored and the whole sweep is void"
echo " If realized_eps moves with C, the accounting is broken. Stop."
echo "--------------------------------------------------------------------------"
echo " THEN: plot final_metrics.global_test_acc against C on a LOG x-axis."
echo "   flat below 31.68, falling above -> median-at-init is about right; keep it"
echo "   still rising as C falls         -> the heuristic sits PAST the knee. C measured"
echo "                                      at random init is mis-calibrated -- that is a"
echo "                                      RESULT, not a limitation to apologise for."
echo "   flat everywhere                 -> fully saturated; extend the low end (0.5, 1)"
echo " Annotate the x-axis with the norm QUANTILE each C corresponds to, from"
echo " clip_report's histogram for this cell, so the axis is interpretable."
echo "=========================================================================="
exit "$overall_rc"