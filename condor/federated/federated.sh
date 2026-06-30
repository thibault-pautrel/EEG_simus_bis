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
#   * FULL participation (client_fraction=1.0) -- required for the DP accountant.
#   * DP clip C is estimated off the held-out VAL split (--dp-warmup-source val).
#   * local-FC is the single FC toggle for both models and both phases.
#   * The DP phase SWEEPS the privacy budget over DP_EPS_LIST; each eps gets its
#     own output subdir (.../dp/eps<val>/...), so they never collide on the
#     fl_results.json skip-check. Non-DP runs once (eps is irrelevant there).
#   * Results go under RESULTS_ROOT (NOT $BASE/federated, the python package).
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

# Result root -- MUST NOT be $BASE/federated (that path is the python package).
RESULTS_ROOT="$BASE/fl_runs"

# --- scope / fixed knobs ----------------------------------------------------
TASK=all_classes
RESAMPLE=128                 # never upsamples; >128 Hz datasets downsample to 128
# ROUNDS (T) is PER (dataset, model) -- see lookup_rounds() below. It is calibrated
# from the centralized convergence epoch (p75 of best_epoch_est = final_epoch -
# patience), NOT blindly 300. Per-model (not one dataset-wide T) because the two
# architectures converge at different epochs and a too-large T inflates DP noise
# (sigma scales with T*tau) for the faster model. Same T is used for that model's
# non-DP AND every DP eps -> within-model consistency preserved.
LOCAL_EPOCHS=1               # local epochs per round (1 round ~ 1 centralized epoch)
SUBJ_PER_CLIENT=3            # BNCI2014_001: 9 subjects -> 3 clients [1..3],[4..6],[7..9]
CLIENT_FRACTION=1.0          # FULL participation (required by the DP accountant)

# DP target: SWEEP these privacy budgets (target eps) in the 'dp' phase.
# NOTE: this is the DP budget, distinct from SPDNet's ReEig floor EPS (hparams).
DP_EPS_LIST=(20.0 8.0 3.0 1.0)   # edit / trim this list; each value -> its own subdir
DP_DELTA=1e-5
DP_WARMUP_SRC=val            # clip C from held-out val -> C stays out of the budget

MODELS=(spdnet eegnet)       # sequential, in this order
PHASES=(nodp)             # comment 'dp' to run only the fast non-DP half first
FC_MODES=(fullfc localfc)    # fullfc = aggregate head; localfc = personalised local head
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)             # first pass; centralized used 7 42 123 400 800 1200 1600 2000 2400 2800

# --- per-(dataset, model) hyperparameters (from centralized best) -----------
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

# --- per-(dataset, model) round budget T (calibrated from centralized) -------
# T = ceil( p75(best_epoch_est) / local_epochs ), best_epoch_est = final_epoch -
# patience, from aggregate_centralized.py. Per MODEL, not per dataset, because
# spdnet (few params) converges earlier than eegnet in EVERY dataset; capping
# spdnet at eegnet's T would inflate its DP sigma (sigma ~ T*tau) for nothing.
# CEILING CAVEAT: if a cell's centralized seeds hit the 300 epoch ceiling, its
# best_epoch_est is a LOWER bound -> do NOT trim T down from it; round up and let
# the FL plateau decide. Verify on the non-DP FL curve that each cell plateaus by T.
# Ignore the CSV's T_suggest_dataset (max over models) -- the per-model gap is the
# point. Values below from the 3-dataset aggregate (p75 of best_epoch_est):
#   BNCI2014_001: spdnet 154 (clean; 1 ceiling run, above p75)
#                 eegnet 222 (LOWER bound, 3/10 ceiling) -> raise toward 300 if climbing
#   Cho2017:      spdnet 106 (clean, 0/10 ceiling -- fastest cell)
#                 eegnet 207 (clean; 1 ceiling run, above p75)
#   Weibo2014:    spdnet 193 (clean, 0/10 ceiling)
#                 eegnet 225 (HARD lower bound, 4/10 ceiling) -> budget toward 300
lookup_rounds() {
  ROUNDS=TODO
  case "$1" in
    BNCI2014_001:spdnet)        ROUNDS=154 ;;
    BNCI2014_001:eegnet)        ROUNDS=222 ;;   # lower bound (3/10 ceiling); raise toward 300 if FL still climbing

    Cho2017:spdnet)             ROUNDS=106 ;;
    Cho2017:eegnet)             ROUNDS=207 ;;

    Weibo2014:spdnet)           ROUNDS=193 ;;
    Weibo2014:eegnet)           ROUNDS=225 ;;   # hard lower bound (4/10 ceiling); budget toward 300

    # Still unfilled -- fill from Schirrmeister's aggregate_centralized.py output:
    Schirrmeister2017:spdnet)   ROUNDS=TODO ;;   # likely ceiling-limited -> budget high
    Schirrmeister2017:eegnet)   ROUNDS=TODO ;;

    *) echo "FATAL: no ROUNDS entry for '$1' -- add a case row"; return 3 ;;
  esac
  return 0
}

# aggregations per model: SPDNet = Riemannian set; EEGNet = fedavg (FedBN)
aggs_for() { case "$1" in
  spdnet) echo "projavg rlavg retavg" ;;
  eegnet) echo "fedavg" ;;
  *) echo ""; return 1 ;;
esac; }

echo "== host =="; hostname
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || echo "(no GPU visible)"
echo "== federated ${DATASET} subjects=[ALL] results->${RESULTS_ROOT} START: $(date -Is) =="
echo "== DP eps sweep: ${DP_EPS_LIST[*]} (delta=${DP_DELTA}) =="

overall_rc=0
FAILED=()

for MODEL in "${MODELS[@]}"; do
  lookup_hparams "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${MODEL}/lookup"); continue; }
  case "$MODEL" in
    spdnet) need HIDDEN BATCH EPS LR || { overall_rc=4; FAILED+=("${MODEL}/hparams"); continue; } ;;
    eegnet) need BATCH LR            || { overall_rc=4; FAILED+=("${MODEL}/hparams"); continue; } ;;
    *)      echo "FATAL: unknown model '$MODEL'"; overall_rc=2; continue ;;
  esac

  # per-model round budget T (calibrated from centralized); skip if still TODO
  lookup_rounds "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${MODEL}/rounds-lookup"); continue; }
  need ROUNDS || { overall_rc=4; FAILED+=("${MODEL}/rounds"); continue; }

  echo ""
  echo "############################################################"
  echo "# ${MODEL}  hp{hidden=${HIDDEN} batch=${BATCH} eps=${EPS} lr=${LR}}  T=${ROUNDS}"
  echo "############################################################"

  for PHASE in "${PHASES[@]}"; do
    # eps sweep only in the DP phase; non-DP runs once with a sentinel value.
    if [ "$PHASE" = "dp" ]; then EPS_VALUES=("${DP_EPS_LIST[@]}"); else EPS_VALUES=("__none__"); fi

    for EPS_VAL in "${EPS_VALUES[@]}"; do
      # per-eps DP flags + path tag (both empty in the non-DP phase)
      DP_ARGS=(); EPS_TAG=""
      if [ "$PHASE" = "dp" ]; then
        DP_ARGS=(--dp-enabled --dp-target-eps "$EPS_VAL" --dp-target-delta "$DP_DELTA" \
                 --dp-warmup-source "$DP_WARMUP_SRC")
        EPS_TAG="/eps${EPS_VAL}"
      fi

      for FC in "${FC_MODES[@]}"; do
        FC_ARGS=()
        [ "$FC" = "localfc" ] && FC_ARGS=(--local-fc)

        for AGG in $(aggs_for "$MODEL"); do
          for SEED in "${SEEDS[@]}"; do
            OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/${PHASE}${EPS_TAG}/${FC}/${AGG}/seed${SEED}"
            mkdir -p "$OUT"
            RESULT="$OUT/fl_results.json"
            ID="${MODEL}/${PHASE}${EPS_TAG}/${FC}/${AGG} seed=${SEED}"

            if [ -z "${FORCE:-}" ] && [ -f "$RESULT" ]; then
              echo "-- ${ID} SKIP (found results; FORCE=1 to rerun): $(date -Is) --"
              continue
            fi

            echo "-- ${ID} start: $(date -Is) -> $OUT/run.log --"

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
            echo "-- ${ID} done (rc=$rc): $(date -Is) --"
            if [ "$rc" -ne 0 ]; then overall_rc=$rc; FAILED+=("${ID}"); fi
          done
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