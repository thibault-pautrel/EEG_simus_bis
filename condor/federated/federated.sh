#!/bin/bash
# file: condor/federated/federated_bracket.sh
#
# CLOSE THE OPEN BRACKET on every config whose best lr sat at a grid EDGE, so that ALL
# reported configs are INTERIOR peaks (best lr beats BOTH neighbours) -- a clean, uniform
# methodological criterion. Two directions:
#
#   EEGNet cells peaked at lr=3e-3, the TOP edge of {3e-4,1e-3,3e-3} -> add 1e-2 ABOVE.
#     -> interior iff 1e-3 < 3e-3 > 1e-2.
#   Weibo:spdnet peaked at lr=3e-2, the BOTTOM edge of {3e-2,1e-1,3e-1} -> add 1e-2 BELOW.
#     -> interior iff 1e-2 < 3e-2 < 1e-1  (1e-1 already tested, lower).
#
# 1e-2 is the sqrt(10)-spaced neighbour in BOTH grids, so it is the single value added.
#
# Expectation: 1e-2 comes in BELOW the current peak in every case (earlier high-lr EEGNet
#   runs went to chance; Weibo:spdnet fell from 25.55 at 3e-2 to 20.62 at 1e-1). If so, all
#   four configs are confirmed interior. A surprise win at 1e-2 would mean the peak is
#   elsewhere -- extend in that direction and re-check.
#
#   BNCI:eegnet   B=96  add lr=1e-2   (peak 3e-3 = 38.17; old fl_runs had 1e-2 ~33)
#   Cho:eegnet    B=32  add lr=1e-2   (peak 3e-3 = 52.96)
#   Weibo:eegnet  B=64  add lr=1e-2   (peak 3e-3 = 18.05 ~chance; may stay chance)
#   Weibo:spdnet  B=96  add lr=1e-2   (peak 3e-2 = 25.55; closing the BOTTOM edge)
#
# Writes into fl_runs_sweep/ next to the existing cells; existing results are skipped.
#
# !!! SUBMISSION -- READ THIS !!!
# EEGNet runs are SLOW (~2h each at these T); the Weibo spdnet run is faster. Twelve
# sequential runs in ONE condor job will blow the wall-clock, as the lr-extend job did
# (it died on run 1 of 21). Submit
# this so each run gets its OWN wall:
#   * either run it the way the sweeps that COMPLETED were run (interactive / no wall), or
#   * submit ONE condor job PER run (queue over the 9), or
#   * raise the job's wall limit to cover ~9 x 2h = ~18h.
# Running it as a single default-wall condor job WILL time out mid-way.
set -uo pipefail

# ===========================================================================
#  BRACKET  --  upper-neighbour lr for the three EEGNet cells
# ===========================================================================
DP_EPS=20.0
CLIP_C=1.0
SCHED=cosine
SEEDS=(7 42 123)
FC_MODE=fullfc

# "dataset:model:agg:B:lr1,lr2,..."   (NEW lr only)
CELLS=(
  "BNCI2014_001:eegnet:fedavg:96:1e-2"     # upper neighbour of the 3e-3 peak
  "Cho2017:eegnet:fedavg:32:1e-2"          # upper neighbour of the 3e-3 peak
  "Weibo2014:eegnet:fedavg:64:1e-2"        # upper neighbour of the 3e-3 peak
  "Weibo2014:spdnet:projavg:96:1e-2"       # LOWER neighbour of the 3e-2 peak
)
# ===========================================================================

# --- fixed ------------------------------------------------------------------
TASK=all_classes
RESAMPLE=128
LOCAL_EPOCHS=1
CLIENT_FRACTION=1.0
DP_DELTA=1e-5
DP_WARMUP_SRC=val
DP_ACCT_H=0.01
LR_MIN=1e-4                               # cosine floor; 1e-2 >> 1e-4, no degeneracy

subj_per_client() {
  case "$1" in
    Weibo2014|Cho2017|Schirrmeister2017) echo 2 ;;
    *)                                   echo 3 ;;
  esac
}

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

RESULTS_ROOT="$BASE/fl_runs_sweep"

lookup_hparams() {   # SPDNet only: DEF_EPS = ReEig floor (NOT the DP epsilon)
  DEF_HIDDEN=""; DEF_EPS=""
  case "$1" in
    BNCI2014_001:spdnet)  DEF_HIDDEN=16; DEF_EPS=8e-5 ;;
    Weibo2014:spdnet)     DEF_HIDDEN=20; DEF_EPS=2e-5 ;;
    Cho2017:spdnet)       DEF_HIDDEN=16; DEF_EPS=6e-5 ;;
    *:eegnet)                                          ;;   # no extra args
    *) echo "FATAL: no hparam row for '$1'"; return 1 ;;
  esac
  return 0
}

lookup_rounds() {   # T = ceil(p75(best_epoch)/local_epochs); MUST match the sweep
  ROUNDS=""
  case "$1" in
    BNCI2014_001:eegnet) ROUNDS=236 ;;  BNCI2014_001:spdnet) ROUNDS=154 ;;
    Cho2017:eegnet)      ROUNDS=207 ;;  Cho2017:spdnet)      ROUNDS=106 ;;
    Weibo2014:eegnet)    ROUNDS=202 ;;  Weibo2014:spdnet)    ROUNDS=172 ;;
    *) echo "FATAL: no ROUNDS row for '$1'"; return 1 ;;
  esac
  return 0
}

# ===========================================================================
#  count + banner
# ===========================================================================
N_RUNS=0
for c in "${CELLS[@]}"; do
  IFS=: read -r _d _m _a _b lrs <<< "$c"
  IFS=, read -ra LR_ARR <<< "$lrs"
  N_RUNS=$(( N_RUNS + ${#LR_ARR[@]} * ${#SEEDS[@]} ))
done

echo "=========================================================================="
echo " host $(hostname)    start $(date -Is)"
echo " EDGE-BRACKET (make every edge config an INTERIOR peak) -> ${RESULTS_ROOT}"
echo "--------------------------------------------------------------------------"
echo "   eps=${DP_EPS}  clipC=${CLIP_C}  sched=${SCHED}  seeds=[${SEEDS[*]}]  fc=${FC_MODE}"
for c in "${CELLS[@]}"; do
  IFS=: read -r d m a b lrs <<< "$c"
  echo "   ${d}:${m} (${a}) B=${b}  NEW lr=[${lrs//,/ }]  (grid neighbour of the peak)"
done
echo "--------------------------------------------------------------------------"
echo " ${N_RUNS} new runs (existing cells skipped; FORCE=1 to override)"
echo " NB: submit one condor job PER run, or run without a wall (EEGNet runs are slow)."
echo "=========================================================================="

# ===========================================================================
#  run
# ===========================================================================
overall_rc=0
FAILED=()
n=0

for c in "${CELLS[@]}"; do
  IFS=: read -r DATASET MODEL AGG BAT lrs <<< "$c"
  IFS=, read -ra LR_ARR <<< "$lrs"

  lookup_rounds  "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${DATASET}:${MODEL}/rounds");  continue; }
  lookup_hparams "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${DATASET}:${MODEL}/hparams"); continue; }
  SUBJ_PER_CLIENT=$(subj_per_client "$DATASET")

  echo ""
  echo "### ${DATASET} : ${MODEL} (${AGG})  spc=${SUBJ_PER_CLIENT}  T=${ROUNDS}  B=${BAT}  hidden=${DEF_HIDDEN:-n/a}  reeig_eps=${DEF_EPS:-n/a}"

  DP_ARGS=(--dp-enabled --dp-target-eps "$DP_EPS" --dp-target-delta "$DP_DELTA" \
           --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H" \
           --dp-clip-C "$CLIP_C")

  for LRV in "${LR_ARR[@]}"; do
    TUNE_CELL="tune_b${BAT}_lr${LRV}_${SCHED}"
    for SEED in "${SEEDS[@]}"; do
      n=$(( n + 1 ))
      OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/dp/eps${DP_EPS}/clipC${CLIP_C}/${TUNE_CELL}/${FC_MODE}/${AGG}/seed${SEED}"
      ID="${DATASET}:${MODEL}/${AGG} b=${BAT} lr=${LRV} seed=${SEED}"
      mkdir -p "$OUT"

      if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
        echo "[$n/$N_RUNS] SKIP  ${ID}"
        continue
      fi
      echo "[$n/$N_RUNS] RUN   ${ID}   $(date -Is)"

      MODEL_ARGS=(--model "$MODEL" --batch-size "$BAT" --learning-rate "$LRV" \
                  --lr-schedule "$SCHED" --lr-min "$LR_MIN")
      # SPDNet-only args; EEGNet takes neither
      [ "$MODEL" = "spdnet" ] && MODEL_ARGS+=(--hidden-dim "$DEF_HIDDEN" --epsilon "$DEF_EPS")

      python experiments/run_federated_experiment.py \
        --dataset "$DATASET" --task "$TASK" \
        --aggregation "$AGG" \
        --subjects-per-client "$SUBJ_PER_CLIENT" \
        --rounds "$ROUNDS" --local-epochs "$LOCAL_EPOCHS" \
        --client-fraction "$CLIENT_FRACTION" \
        --resample "$RESAMPLE" --seed "$SEED" \
        "${MODEL_ARGS[@]}" "${DP_ARGS[@]}" \
        --experiment-name "sweep_${DATASET}" \
        --save-dir "$OUT" > "$OUT/run.log" 2>&1
      rc=$?
      echo "          done rc=$rc   $(date -Is)"
      if [ "$rc" -ne 0 ]; then overall_rc=$rc; FAILED+=("${ID}"); fi
    done
  done
done

echo ""
echo "=========================================================================="
echo " EDGE-BRACKET DONE (rc=$overall_rc)   $(date -Is)"
if [ "${#FAILED[@]}" -gt 0 ]; then printf ' FAILED: %s\n' "${FAILED[*]}"; fi
echo " python analyze_fl_sweep.py --base ./fl_runs_sweep"
echo " Expect the new lr=1e-2 BELOW each current peak -> every reported config is interior."
echo "=========================================================================="
exit "$overall_rc"