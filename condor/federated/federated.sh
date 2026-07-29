#!/bin/bash
# file: condor/federated/federated_lr_extend.sh
#
# SETTLE-THE-TUNING extension. The unified search left four (dataset:model) cells with
# their best lr at the LOW EDGE of the grid -- still improving toward it, so best-of-grid
# was not best. This adds ONLY the lr values BELOW those edges, at each cell's already-
# chosen B. Everything else (the two settled SPDNet interior optima, all C/schedule/B
# choices) is untouched.
#
#   BNCI:eegnet  best 3e-3 (edge)  -> add 1e-4, 3e-4       (33.85->37.45->38.17, climbing)
#   Cho:eegnet   best 3e-3 (edge)  -> add 1e-4, 3e-4       (51.48->52.68->52.96, climbing)
#   Weibo:eegnet best 3e-3 (edge)  -> add 1e-4, 3e-4       (15.80->17.97->18.05, ~chance)
#   Weibo:spdnet best 3e-2 (edge)  -> add 1e-2             (spdnet low edge)
#
# Writes into fl_runs_sweep/ alongside the existing cells; the existence check skips
# anything already present, so this adds 21 runs and repeats none.
#
# INTERPRETATION when done (re-run: python analyze_fl_sweep.py --base ./fl_runs_sweep):
#   * If a cell keeps climbing as lr drops, the optimum is still lower -- but returns are
#     diminishing and at some point the schedule/rounds bind, not lr. One more step at
#     most, then stop.
#   * Weibo:eegnet is the watch case: if 1e-4/3e-4 do NOT lift it clearly off chance
#     (14.3%), the ceiling is the frozen-init (unnormalised) BN, not the step size, and no
#     lr fixes that. That is itself a reportable finding, not a tuning failure.
set -uo pipefail

# ===========================================================================
#  EXTENSION  --  only the four provisional cells, lr extended downward
# ===========================================================================
DP_EPS=20.0
CLIP_C=1.0
SCHED=cosine
SEEDS=(7 42 123)
FC_MODE=fullfc

# "dataset:model:agg:B:lr1,lr2,..."   (lr list is the NEW values only)
CELLS=(
  "BNCI2014_001:eegnet:fedavg:96:1e-4,3e-4"
  "Cho2017:eegnet:fedavg:32:1e-4,3e-4"
  "Weibo2014:eegnet:fedavg:64:1e-4,3e-4"
  "Weibo2014:spdnet:projavg:96:1e-2"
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
LR_MIN=1e-4                               # cosine floor; note lr=1e-4 == LR_MIN (flat schedule)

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

lookup_hparams() {
  DEF_HIDDEN=""; DEF_EPS=""
  case "$1" in
    BNCI2014_001:spdnet)  DEF_HIDDEN=16; DEF_EPS=8e-5 ;;
    Weibo2014:spdnet)     DEF_HIDDEN=20; DEF_EPS=2e-5 ;;
    Cho2017:spdnet)       DEF_HIDDEN=16; DEF_EPS=6e-5 ;;
    *:eegnet)                                          ;;
    *) echo "FATAL: no hparam row for '$1'"; return 1 ;;
  esac
  return 0
}

lookup_rounds() {
  ROUNDS=""
  case "$1" in
    BNCI2014_001:spdnet) ROUNDS=154 ;;  BNCI2014_001:eegnet) ROUNDS=236 ;;
    Cho2017:spdnet)      ROUNDS=106 ;;  Cho2017:eegnet)      ROUNDS=207 ;;
    Weibo2014:spdnet)    ROUNDS=172 ;;  Weibo2014:eegnet)    ROUNDS=202 ;;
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
echo " LR-DOWNWARD EXTENSION (settle the four provisional cells) -> ${RESULTS_ROOT}"
echo "--------------------------------------------------------------------------"
echo "   eps=${DP_EPS}  clipC=${CLIP_C}  sched=${SCHED}  seeds=[${SEEDS[*]}]  fc=${FC_MODE}"
for c in "${CELLS[@]}"; do
  IFS=: read -r d m a b lrs <<< "$c"
  echo "   ${d}:${m} (${a}) B=${b}  NEW lr=[${lrs//,/ }]"
done
echo "--------------------------------------------------------------------------"
echo " ${N_RUNS} new runs (existing cells are skipped; FORCE=1 to override)"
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

  lookup_hparams "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${DATASET}:${MODEL}/hparams"); continue; }
  lookup_rounds  "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${DATASET}:${MODEL}/rounds");  continue; }
  SUBJ_PER_CLIENT=$(subj_per_client "$DATASET")
  USE_HIDDEN="$DEF_HIDDEN"

  echo ""
  echo "### ${DATASET} : ${MODEL} (${AGG})  spc=${SUBJ_PER_CLIENT}  T=${ROUNDS}  B=${BAT}  hidden=${USE_HIDDEN:-n/a}  reeig_eps=${DEF_EPS:-n/a}"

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
      [ "$MODEL" = "spdnet" ] && MODEL_ARGS+=(--hidden-dim "$USE_HIDDEN" --epsilon "$DEF_EPS")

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
echo " EXTENSION DONE (rc=$overall_rc)   $(date -Is)"
if [ "${#FAILED[@]}" -gt 0 ]; then printf ' FAILED: %s\n' "${FAILED[*]}"; fi
echo " python analyze_fl_sweep.py --base ./fl_runs_sweep"
echo "=========================================================================="
exit "$overall_rc"