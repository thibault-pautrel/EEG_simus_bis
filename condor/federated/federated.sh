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
#
# ---------------------------------------------------------------------------
# PER-BLOCK CLIPPING  (DP_PER_BLOCK=1  ->  --dp-per-block-clip)
# ---------------------------------------------------------------------------
# Joint clip (the default, DP_PER_BLOCK=0): ONE constant C over all federated
# params + ISOTROPIC noise sigma. C is dominated by the block with the largest
# gradients -- the classifier head -- and since sigma ~ C, the geometric trunk is
# perturbed at a scale set by the HEAD's sensitivity, not its own.
#
# Per-block clip: clip each per-sample gradient BLOCKWISE (C_trunk, C_head) and add
# noise sigma_g = C_g * s. Same privacy budget: the release is an anisotropic
# Gaussian, mu0 = (2/B) sqrt(sum_g (C_g/sigma_g)^2) = 2 sqrt(G)/(B s), so the
# accountant is called at C_eff = sqrt(G) and the composed (eps,delta) is UNCHANGED.
# The head pays a sqrt(G) = 1.41x noise surcharge; the trunk gets, from clip_report:
#
#   noise cut on the trunk = C_full / (sqrt(2) * C_local)
#     SPDNet  BNCI 5.3x   Cho 4.1x   Weibo 3.7x
#     EEGNet  BNCI 9.0x   Cho 6.8x   Weibo 6.6x
#
# FULL-FC ONLY. In local-FC the head is not federated, so only ONE block exists,
# G = 1, C_eff = 1, and per-block clipping reduces EXACTLY to the joint clip -- no
# gain, identical results. Full-FC is also what the convergence theorem analyses.
#
# OUTPUT PATHS. Per-block runs get a /pblock tag so they never collide with the
# existing joint-clip results on the fl_results.json skip-check. Without this, a
# per-block run would be SILENTLY SKIPPED at a path an old joint run already
# occupies -- and you would compare against stale numbers.
# ---------------------------------------------------------------------------
set -uo pipefail

# >>> SET THE DATASET HERE (change this one line for other datasets) <<<
DATASET="${DATASET:-BNCI2014_001}"   # BNCI2014_001, Weibo2014, Cho2017, Schirrmeister2017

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
# patience), NOT blindly 500. Per-model (not one dataset-wide T) because the two
# architectures converge at different epochs and a too-large T inflates DP noise
# (sigma scales with T*tau) for the faster model. Same T is used for that model's
# non-DP AND every DP eps -> within-model consistency preserved.
LOCAL_EPOCHS=1               # local epochs per round (1 round ~ 1 centralized epoch)
# subjects-per-client is PER DATASET (must match clip_report.sh spc_for):
#   Weibo2014: 2 -> 10 subjects / 2 = 5 clean clients.
#   BNCI2014_001: 3 -> 9 subjects / 3 = 3 clients.
#   Cho2017: 2 -> 52 subjects / 2 = 26 clients.
#   Schirrmeister2017: 2 -> 14 subjects / 2 = 7 clients.
SUBJ_PER_CLIENT="${SUBJ_PER_CLIENT:-3}"
CLIENT_FRACTION=1.0          # FULL/HALF participation

# --- DP knobs ---------------------------------------------------------------
# DP target: SWEEP these privacy budgets (target eps) in the 'dp' phase.
# NOTE: this is the DP budget, distinct from SPDNet's ReEig floor EPS (hparams).
# One point is not a privacy-utility tradeoff -- a reviewer will ask for a curve.
DP_EPS_LIST=(20.0)           # e.g. (20.0 15.0 10.0 5.0 1.0); each -> its own subdir
DP_DELTA=1e-5
DP_WARMUP_SRC=val            # clip C from held-out val -> C stays out of the budget

# Per-block (trunk/head) clipping: 1 = on (--dp-per-block-clip), 0 = joint clip.
# Same (eps,delta) either way; only the DISTRIBUTION of the noise changes.
DP_PER_BLOCK="${DP_PER_BLOCK:-1}"

# BATCH SIZE: the DP runs use the batch tuned on the NON-private sweep
# (lookup_hparams). Deliberate: a DP-specific batch would confound the DP-vs-nonDP
# gap with a batch-size change, and would force re-running the non-private FL
# baseline at the new B. The clip_report batch sweep (sigma falls ~7.6x from B=24
# to B=512 on BNCI/spdnet) is recorded as a possible future lever, not used here.

MODELS=(spdnet eegnet)       # sequential, in this order
PHASES=(dp)                  # non-DP only (plateau check + paper's non-DP results)
# full-FC ONLY. The classifier head is federated, so it is what the convergence
# theorem actually analyses -- and it is the mode per-block clipping is FOR: in
# local-FC the head is not federated, only one block exists (G = 1), and per-block
# clipping reduces exactly to the joint clip (no gain, identical results).
FC_MODES=(fullfc)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)    #For 10, append 1200 1600 2000 2400 2800.

# --- per-(dataset, model) hyperparameters (from centralized best) -----------
lookup_hparams() {
  HIDDEN=TODO; BATCH=TODO; EPS=TODO; LR=TODO
  case "$1" in
    BNCI2014_001:spdnet)        HIDDEN=16; BATCH=24; EPS=8e-5; LR=3e-3 ;;
    BNCI2014_001:eegnet)                   BATCH=64;           LR=3e-3 ;;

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
# All values below are from the CLEAN 500-epoch recalibration (no ceiling pins;
# hit_ceiling=0 for every seed) -> exact p75, not lower bounds:
#   BNCI2014_001: spdnet 154   eegnet 236
#   Cho2017:      spdnet 106   eegnet 207
#   Weibo2014:    spdnet 172   eegnet 202
# Verify on the non-DP FL curve that each cell plateaus by T; if a cell is still
# climbing at T, raise it; if it flattened well before T, you may lower it (which
# directly cuts DP sigma). Ignore the CSV's T_suggest_dataset (max over models).
lookup_rounds() {
  ROUNDS=TODO
  case "$1" in
    BNCI2014_001:spdnet)        ROUNDS=154 ;;
    BNCI2014_001:eegnet)        ROUNDS=236 ;;

    Cho2017:spdnet)             ROUNDS=106 ;;
    Cho2017:eegnet)             ROUNDS=207 ;;

    Weibo2014:spdnet)           ROUNDS=172 ;;   # clean 500-epoch p75 (was 193)
    Weibo2014:eegnet)           ROUNDS=202 ;;   # clean 500-epoch p75 (was 225 hard lower-bound)

    # Still unfilled -- fill from Schirrmeister's aggregate_centralized.py output:
    Schirrmeister2017:spdnet)   ROUNDS=TODO ;;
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
echo "== federated ${DATASET} subjects=[ALL] spc=${SUBJ_PER_CLIENT} results->${RESULTS_ROOT} START: $(date -Is) =="
echo "== phases: ${PHASES[*]}  seeds: ${SEEDS[*]} =="
if [ "$DP_PER_BLOCK" = "1" ]; then
  echo "== DP clipping: PER-BLOCK (trunk / head), sigma_g = C_g * s, C_eff = sqrt(G)"
  echo "                same (eps,delta); output tagged /pblock"
  echo "                full-FC only (local-FC has no federated head -> G=1 -> no gain)"
else
  echo "== DP clipping: JOINT (single C, isotropic sigma)  [legacy behaviour]"
fi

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
  echo "# ${MODEL}  hp{hidden=${HIDDEN} batch=${BATCH} eps=${EPS} lr=${LR}}  T=${ROUNDS}  spc=${SUBJ_PER_CLIENT}"
  echo "############################################################"

  for PHASE in "${PHASES[@]}"; do
    # eps sweep only in the DP phase; non-DP runs once with a sentinel value.
    if [ "$PHASE" = "dp" ]; then EPS_VALUES=("${DP_EPS_LIST[@]}"); else EPS_VALUES=("__none__"); fi

    for EPS_VAL in "${EPS_VALUES[@]}"; do
      # per-eps DP flags + path tag (all empty in the non-DP phase)
      DP_ARGS=(); EPS_TAG=""; CLIP_TAG=""
      if [ "$PHASE" = "dp" ]; then
        DP_ARGS=(--dp-enabled --dp-target-eps "$EPS_VAL" --dp-target-delta "$DP_DELTA" \
                 --dp-warmup-source "$DP_WARMUP_SRC")
        EPS_TAG="/eps${EPS_VAL}"

        # per-block clipping: same budget, noise redistributed across trunk/head
        if [ "$DP_PER_BLOCK" = "1" ]; then
          DP_ARGS+=(--dp-per-block-clip)
          CLIP_TAG="/pblock"          # keeps joint-clip results at their old paths
        fi
      fi

      for FC in "${FC_MODES[@]}"; do
        FC_ARGS=()
        [ "$FC" = "localfc" ] && FC_ARGS=(--local-fc)   # kept for completeness; unused

        for AGG in $(aggs_for "$MODEL"); do
          for SEED in "${SEEDS[@]}"; do
            OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/${PHASE}${EPS_TAG}${CLIP_TAG}/${FC}/${AGG}/seed${SEED}"
            mkdir -p "$OUT"
            RESULT="$OUT/fl_results.json"
            ID="${MODEL}/${PHASE}${EPS_TAG}${CLIP_TAG}/${FC}/${AGG} seed=${SEED}"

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
if [ "$DP_PER_BLOCK" = "1" ]; then
  echo ""
  echo "   SANITY CHECK on any per-block fl_results.json -- dp_budget must show:"
  echo "     realized_eps  == the joint-clip run's at the same target (budget unchanged)"
  echo "     mu0           == the joint-clip run's (e.g. BNCI/spdnet/seed7: 1.1141)"
  echo "     prirfed.sigma_ratio_rho1 == the joint-clip run's (C-invariant)"
  echo "     per_block_clip=true, n_blocks=2, C_blocks/sigma_blocks populated"
  echo "   If realized_eps or mu0 MOVED, the budget is wrong -- stop and investigate."
fi
exit "$overall_rc"