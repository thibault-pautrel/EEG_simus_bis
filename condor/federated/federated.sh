#!/bin/bash
# file: condor/federated/federated.sh
#
# Federated runner for ONE dataset -- full matrix
#   (non-DP, DP) x (full-FC, local-FC) x (SPDNet, EEGNet)
# SPDNet uses the Riemannian aggregations {projavg, rlavg, retavg}; EEGNet uses
# fedavg (which is FedBN here: BatchNorm is always kept local). Runs SEQUENTIALLY,
# one python process at a time. Completed runs (fl_results.json present) are
# skipped on restart unless FORCE=1 -> safe to resume after preemption.
#
# Operational notes:
#   * FULL participation (client_fraction=1.0) -- required for the DP accountant
#     (it composes T*tau steps assuming every client is touched every round and
#     models no client-level subsampling).
#   * DP clip C is estimated off the held-out VAL split (--dp-warmup-source val),
#     so C stays outside the (eps,delta) budget on the training records.
#   * local-FC is the single FC toggle for both models and both phases. For DP
#     SPDNet it puts the classifier OUT of the DP scope (bimap_only), exactly the
#     federate_classifier=False path in dp_client.
#   * To run only the fast non-DP half first, set PHASES=(nodp) below (or comment
#     'dp' out), validate the numbers, then rerun with PHASES=(dp).
set -uo pipefail

# >>> SET THE DATASET HERE (change this one line for other datasets) <<<
DATASET="BNCI2014_001"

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

# Result root -- MUST NOT be $BASE/federated (that path is the python package:
# client.py / server.py / aggregation.py / privacy/...). Keep runs beside the
# code, like centralized/, not inside the package.
RESULTS_ROOT="$BASE/fl_runs"

# --- scope / fixed knobs ----------------------------------------------------
TASK=all_classes
RESAMPLE=128                 # never upsamples; >128 Hz datasets downsample to 128
ROUNDS=300                    # T communication rounds
LOCAL_EPOCHS=1               # local epochs per round (T*local_epochs ~ centralized 300)
SUBJ_PER_CLIENT=3            # BNCI2014_001: 9 subjects -> 2 clients [1..5],[6..9]
CLIENT_FRACTION=1.0          # FULL participation (required by the DP accountant)

# DP target (used only in the 'dp' phase)
DP_EPS=20.0
DP_DELTA=1e-5
DP_WARMUP_SRC=val            # clip C from held-out val -> C stays out of the budget

MODELS=(spdnet eegnet)       # sequential, in this order
PHASES=(nodp)             # comment 'dp' to run only the fast non-DP half first
FC_MODES=(fullfc localfc)    # fullfc = aggregate head; localfc = personalised local head
SEEDS=(7 42 123)             # first pass; centralized used 7 42 123 400 800 1200 1600 2000 2400 2800

# --- per-(dataset, model) hyperparameters (from centralized best) -----------
# Sets HIDDEN BATCH EPS LR. Untuned cells stay TODO -> that model is skipped
# loudly, the rest of the job still runs.
lookup_hparams() {
  HIDDEN=TODO; BATCH=TODO; EPS=TODO; LR=TODO
  case "$1" in
    BNCI2014_001:spdnet)        HIDDEN=16; BATCH=24; EPS=8e-5; LR=3e-3 ;;
    BNCI2014_001:eegnet)                   BATCH=64;           LR=3e-3 ;;

    # Fill these from each dataset's centralized best_config before running them:
    Weibo2014:spdnet)           HIDDEN=20; BATCH=16; EPS=2e-5; LR=3e-3 ;;
    Weibo2014:eegnet)                      BATCH=64;           LR=3e-3 ;;
    Cho2017:spdnet)             HIDDEN=16; BATCH=32; EPS=6e-5; LR=3e-3 ;;
    Cho2017:eegnet)                        BATCH=32;           LR=3e-3 ;;
    Schirrmeister2017:spdnet)   HIDDEN=16; BATCH=32; EPS=4e-6; LR=3e-3 ;;
    Schirrmeister2017:eegnet)              BATCH=64;           LR=3e-3 ;;

    *) echo "FATAL: no hparam entry for '$1' -- add a case row"; return 3 ;;
  esac
  return 0
}

# return nonzero (don't exit) if a required knob is still TODO
need() { for v in "$@"; do
  if [ "${!v}" = "TODO" ]; then
    echo "[skip] $v is TODO for ${DATASET}:${MODEL} -- fill it from the centralized best_config"; return 1
  fi
done; return 0; }

# aggregations per model: SPDNet = Riemannian set; EEGNet = fedavg (FedBN)
aggs_for() { case "$1" in
  spdnet) echo "projavg rlavg retavg" ;;
  eegnet) echo "fedavg" ;;
  *) echo ""; return 1 ;;
esac; }

echo "== host =="; hostname
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || echo "(no GPU visible)"
echo "== federated ${DATASET} subjects=[ALL] results->${RESULTS_ROOT} START: $(date -Is) =="

overall_rc=0
FAILED=()

for MODEL in "${MODELS[@]}"; do
  lookup_hparams "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${MODEL}/lookup"); continue; }
  case "$MODEL" in
    spdnet) need HIDDEN BATCH EPS LR || { overall_rc=4; FAILED+=("${MODEL}/hparams"); continue; } ;;
    eegnet) need BATCH LR            || { overall_rc=4; FAILED+=("${MODEL}/hparams"); continue; } ;;
    *)      echo "FATAL: unknown model '$MODEL'"; overall_rc=2; continue ;;
  esac

  echo ""
  echo "############################################################"
  echo "# ${MODEL}  hp{hidden=${HIDDEN} batch=${BATCH} eps=${EPS} lr=${LR}}"
  echo "############################################################"

  for PHASE in "${PHASES[@]}"; do
    # DP flags for this phase
    DP_ARGS=()
    if [ "$PHASE" = "dp" ]; then
      DP_ARGS=(--dp-enabled --dp-target-eps "$DP_EPS" --dp-target-delta "$DP_DELTA" \
               --dp-warmup-source "$DP_WARMUP_SRC")
    fi

    for FC in "${FC_MODES[@]}"; do
      FC_ARGS=()
      [ "$FC" = "localfc" ] && FC_ARGS=(--local-fc)

      for AGG in $(aggs_for "$MODEL"); do
        for SEED in "${SEEDS[@]}"; do
          OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/${PHASE}/${FC}/${AGG}/seed${SEED}"
          mkdir -p "$OUT"
          RESULT="$OUT/fl_results.json"
          if [ -z "${FORCE:-}" ] && [ -f "$RESULT" ]; then
            echo "-- ${MODEL}/${PHASE}/${FC}/${AGG} seed=${SEED} SKIP (found results; FORCE=1 to rerun): $(date -Is) --"
            continue
          fi

          echo "-- ${MODEL}/${PHASE}/${FC}/${AGG} seed=${SEED} start: $(date -Is) -> $OUT/run.log --"

          MODEL_ARGS=(--model "$MODEL" --batch-size "$BATCH" --learning-rate "$LR")
          [ "$MODEL" = "spdnet" ] && MODEL_ARGS+=(--hidden-dim "$HIDDEN" --epsilon "$EPS")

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
          echo "-- ${MODEL}/${PHASE}/${FC}/${AGG} seed=${SEED} done (rc=$rc): $(date -Is) --"
          if [ "$rc" -ne 0 ]; then overall_rc=$rc; FAILED+=("${MODEL}/${PHASE}/${FC}/${AGG}/seed${SEED}"); fi
        done
      done
    done
  done
done

echo ""
echo "== federated ${DATASET} DONE (rc=$overall_rc): $(date -Is) =="
if [ "${#FAILED[@]}" -gt 0 ]; then
  printf '   FAILED/SKIPPED-INCOMPLETE: %s\n' "${FAILED[*]}"
fi
exit "$overall_rc"