#!/bin/bash
# file: condor/federated/federated.sh
#
# Federated runner for ONE dataset -- full matrix
#   (non-DP, DP) x (full-FC, local-FC) x (SPDNet, EEGNet)
# SPDNet uses the Riemannian aggregations {projavg, rlavg, retavg}; EEGNet uses
# fedavg (which is FedBN here: BatchNorm is always kept local). Runs SEQUENTIALLY,
# one python process at a time. Completed runs (fl_results.json present AND current)
# are skipped on restart unless FORCE=1 -> safe to resume after preemption.
#
# Operational notes:
#   * FULL participation (client_fraction=1.0) -- required for the DP accountant.
#   * DP clip C is estimated off the held-out VAL split (--dp-warmup-source val).
#   * The DP phase SWEEPS the privacy budget over DP_EPS_LIST; each eps gets its
#     own output subdir (.../dp/eps<val>/...), so they never collide on the
#     fl_results.json skip-check. Non-DP runs once (eps is irrelevant there).
#   * Results go under RESULTS_ROOT (NOT $BASE/federated, the python package).
#
# ---------------------------------------------------------------------------
# MUST-MATCH CONTRACT WITH condor/dp_reports/clip_report.sh
# ---------------------------------------------------------------------------
# These four knobs determine sigma. If they disagree between the two scripts, the
# clip_report preview is not the budget you train with:
#   SUBJ_PER_CLIENT (spc_for)  -> m_star -> q = B/m_star -> mu0 -> sigma
#   DP_EPS_LIST                -> the eps grid
#   DP_PER_BLOCK               -> joint C vs per-block C_g (calibration differs)
#   BATCH (lookup_hparams) and ROUNDS (lookup_rounds) -> n_steps = T*tau
# LOCAL_EPOCHS=1 also means clip_report's --epoch-budget must equal T.
#
# ---------------------------------------------------------------------------
# PER-BLOCK CLIPPING + NOISE ALLOCATION
# ---------------------------------------------------------------------------
# Joint clip (DP_PER_BLOCK=0): ONE constant C over all federated params + ISOTROPIC
# noise sigma. C is dominated by the block with the largest gradients -- the
# classifier head -- and since sigma ~ C, the geometric trunk is perturbed at a scale
# set by the HEAD's sensitivity, not its own.
#
# Per-block clip: clip each per-sample gradient BLOCKWISE (C_trunk, C_head) and add
# ANISOTROPIC noise sigma_g = C_g * s / sqrt(w_g).  The release is an anisotropic
# Gaussian with mu0 = (2/B) sqrt(sum_g (C_g/sigma_g)^2).  Writing r_g = C_g/sigma_g,
# the budget constrains ONLY the radius:  sum_g r_g^2 = R^2, R = B*mu0/2.  So every
# w on the simplex (sum_g w_g = 1) is admissible AT THE SAME (eps,delta), the
# accountant is called at C_eff = 1, and the composed (eps,delta) is UNCHANGED.
#
# => THE NOISE ALLOCATION w IS A FREE DESIGN PARAMETER (DP_ALLOCS below).  It sets
# each block's per-coordinate SNR, sqrt(w_g/d_g)/s, with d_g the block's EFFECTIVE
# dimension (the TANGENT dim for the Stiefel trunk: 216, not 352, on BNCI/SPDNet).
# The old rule sigma_g = C_g*s is the single point w_g = 1/G ('equal_sensitivity'):
# it splits the sensitivity budget evenly between blocks, which on SPDNet
# (C_head/C_trunk ~ 7) hands the trunk a 5x SNR gain PAID FOR by a 1.4x head SNR
# cut -- a losing trade when the head carries the discriminative signal.  Sweep w.
#
# FULL-FC ONLY. In local-FC the head is not federated, so only ONE block exists,
# G = 1, w = {all: 1}, and per-block clipping reduces EXACTLY to the joint clip.
#
# OUTPUT PATHS. Per-block runs get a /pblock tag, and each allocation its own
# /alloc-* tag, so nothing collides on the fl_results.json skip-check.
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
LOCAL_EPOCHS=1               # local epochs per round (1 round ~ 1 centralized epoch)
CLIENT_FRACTION=1.0          # FULL participation

# subjects-per-client is PER DATASET and MUST be byte-identical to clip_report.sh's
# spc_for. The previous flat default (SUBJ_PER_CLIENT="${SUBJ_PER_CLIENT:-3}")
# contradicted this file's own comments AND clip_report.sh for Cho/Weibo/Schirrmeister:
# it silently gave 3 where the preview assumed 2. spc -> m_star -> q -> mu0 -> sigma,
# so that mismatch invalidates the whole budget.
#   Weibo2014:         2 -> 10 subjects / 2 =  5 clients
#   BNCI2014_001:      3 ->  9 subjects / 3 =  3 clients
#   Cho2017:           2 -> 52 subjects / 2 = 26 clients
#   Schirrmeister2017: 2 -> 14 subjects / 2 =  7 clients
spc_for() { case "$1" in
  Weibo2014|Cho2017|Schirrmeister2017) echo 2 ;;
  BNCI2014_001|PhysionetMI)            echo 3 ;;
  *)                                   echo 3 ;;
esac; }
SUBJ_PER_CLIENT="${SUBJ_PER_CLIENT:-$(spc_for "$DATASET")}"

# --- DP knobs ---------------------------------------------------------------
# The eps CURVE. MUST match clip_report.sh DP_EPS_LIST -- edit BOTH together.
# A single point is not a privacy-utility tradeoff, and eps=20 at delta=1e-5 is a weak
# guarantee on its own: a paper reporting only it invites "so you never actually
# achieved DP". All four certify at every (dataset, model) cell at these T.
# NOTE: this is the DP budget, distinct from SPDNet's ReEig floor EPS (lookup_hparams).
# shellcheck disable=SC2206  # word-splitting the env override is INTENTIONAL
DP_EPS_LIST=(${DP_EPS_LIST:-20.0})
DP_DELTA="${DP_DELTA:-1e-5}"
DP_WARMUP_SRC=val            # clip C from held-out val -> C stays out of the budget

# Accountant privacy-loss lattice spacing. Refined internally to min(h, mu0/40): the
# discretisation slack is O(h) PER STEP and accumulates over the composition, so it
# must scale with mu0. Not a speed dial -- leave at 0.01, and keep it equal to
# clip_report.sh's ACCT_H.
DP_ACCT_H="${DP_ACCT_H:-0.01}"

# Clipping mode(s). A LIST: 1 = per-block (--dp-per-block-clip), 0 = joint clip.
# Same (eps,delta) either way; only the DISTRIBUTION of the noise changes.
#   DP_PER_BLOCK=1        per-block only
#   DP_PER_BLOCK=0        joint only  (the BASELINE)
#   DP_PER_BLOCK='0 1'    BOTH, in one job -> baseline and treatment produced by the
#                         SAME code on the SAME node, which is the only way the
#                         comparison is clean. Joint runs are untagged (.../fullfc/...)
#                         and per-block runs get /pblock/alloc-*, so they never collide.
# shellcheck disable=SC2206
DP_PER_BLOCK=(${DP_PER_BLOCK:-1})

# NOISE ALLOCATION sweep (per-block mode only; inert at G=1).  Every entry costs the
# SAME (eps,delta) -- only the noise SHAPE moves -- so this is a pure utility sweep.
#   equal_sensitivity : w_g = 1/G   LEGACY (what the collapsed per-block runs used)
#   equal_snr         : w_g ~ d_g   equal per-coordinate SNR; recommended default
#   manual:<w_head>   : explicit head weight; w_head -> 1 recovers joint's noise shape
# Expected ordering on BNCI/SPDNet: equal_sensitivity < joint < equal_snr ~ 0.85.
# shellcheck disable=SC2206
DP_ALLOCS=(${DP_ALLOCS:-equal_sensitivity equal_snr manual:0.85 manual:0.95})

# Row-wise max-norm on the SPDNet classifier. A LIST; 'none' = OFF (historical).
# Applied every optimiser step -> post-processing of an already-private iterate ->
# FREE in the DP budget. Each value gets its own /mn<val> path tag.
#   SPDNET_HEAD_MAXNORM='none 1.0 2.0'
#
# CALIBRATION. head_norm (Frobenius over 4 rows) ends at ~4.05-4.15 in EVERY arm, so
# the per-row norm is ~2.07. M=2.0 barely binds; M=1.0 halves it.
#
# WHAT IT CAN AND CANNOT DO -- read this before believing a result.
#   head_norm is IDENTICAL in joint (no collapse) and equal_sensitivity (collapse):
#   1.188 -> 4.148 vs 1.188 -> 4.047, matching at every round, despite sigma_head
#   differing by 40%. Adam's step is lr*m/sqrt(v), so on a noise-dominated gradient the
#   walk rate is set by lr and is INDEPENDENT of sigma. The max-norm therefore acts on
#   the ONE quantity that does NOT discriminate the collapsing arms from the stable
#   ones. It is NOT predicted to fix the collapse.
#   It WILL bound the logits, so avg_train_loss can no longer run above ln(4)=1.3863.
#   That may be COSMETIC. Read best_test_acc, NOT the loss curve.
#   And it cuts both ways: renorming to radius M truncates the head's RADIAL noise
#   accumulation, but the ANGULAR diffusion rate on a sphere of radius M scales as
#   lr*sqrt(d)/M -- a TIGHTER M makes the head's DIRECTION diffuse FASTER. Hence sweep.
# shellcheck disable=SC2206
SPDNET_HEAD_MAXNORM=(${SPDNET_HEAD_MAXNORM:-none})

# Dropout during the per-sample DP pass. 1 = on (the FLConfig dp_dropout_active
# default, and what you want). 0 passes --dp-no-dropout, reproducing the pre-fix
# behaviour in which model.eval() turned nn.Dropout into the identity, so DP-EEGNet
# trained at effective dropout=0 while its non-DP baseline trained at 0.5 -- part of
# the reported DP gap was a REGULARISATION gap. Set to 0 only for that ablation.
# A no-op for SPDNet (spdnet_dropout=0.0).
DP_DROPOUT="${DP_DROPOUT:-1}"

# BATCH SIZE: the DP runs use the batch tuned on the NON-private sweep
# (lookup_hparams). Deliberate: a DP-specific batch would confound the DP-vs-nonDP
# gap with a batch-size change, and would force re-running the non-private FL
# baseline at the new B.

# shellcheck disable=SC2206
MODELS=(${MODELS:-spdnet eegnet})      # sequential, in this order
# shellcheck disable=SC2206
PHASES=(${PHASES:-dp})
# Add nondp ONLY if you lack non-DP baselines at these same T and seeds: the
# DP-vs-nonDP gap is meaningless across different T.

# full-FC ONLY. The classifier head is federated, so it is what the convergence
# theorem analyses -- and it is the mode per-block clipping is FOR: in local-FC the
# head is not federated, only one block exists (G = 1), and per-block clipping reduces
# exactly to the joint clip (no gain, identical results).
# shellcheck disable=SC2206
FC_MODES=(${FC_MODES:-fullfc})
# shellcheck disable=SC2206
SEEDS=(${SEEDS:-7 42 123 400 800 1200 1600 2000 2400 2800})

# Aggregation override. Empty -> the per-model default set (aggs_for). Use it WITH
# MODELS=spdnet for a cheap single-cell probe: projavg/rlavg/retavg on EEGNet only
# warn and fall back to fedavg (on the flat manifold they coincide anyway).
AGGS="${AGGS:-}"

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
# patience, from aggregate_centralized.py. Per MODEL, not per dataset: spdnet
# converges earlier than eegnet in every dataset, and capping spdnet at eegnet's T
# would inflate its DP sigma (sigma grows with n_steps = T*tau) for nothing.
# From the CLEAN 500-epoch recalibration (hit_ceiling=0 for every seed) -> exact p75:
#   BNCI2014_001: spdnet 154   eegnet 236
#   Cho2017:      spdnet 106   eegnet 207
#   Weibo2014:    spdnet 172   eegnet 202
# MUST equal clip_report.sh lookup_cell's T for the same cell.
lookup_rounds() {
  ROUNDS=TODO
  case "$1" in
    BNCI2014_001:spdnet)        ROUNDS=154 ;;
    BNCI2014_001:eegnet)        ROUNDS=236 ;;

    Cho2017:spdnet)             ROUNDS=106 ;;
    Cho2017:eegnet)             ROUNDS=207 ;;

    Weibo2014:spdnet)           ROUNDS=172 ;;
    Weibo2014:eegnet)           ROUNDS=202 ;;

    # Still unfilled -- fill from Schirrmeister's aggregate_centralized.py output:
    Schirrmeister2017:spdnet)   ROUNDS=TODO ;;
    Schirrmeister2017:eegnet)   ROUNDS=TODO ;;

    *) echo "FATAL: no ROUNDS entry for '$1' -- add a case row"; return 3 ;;
  esac
  return 0
}

# aggregations per model: SPDNet = Riemannian set; EEGNet = fedavg (FedBN)
aggs_for() {
  if [ -n "$AGGS" ]; then echo "$AGGS"; return 0; fi
  case "$1" in
    spdnet) echo "projavg rlavg retavg" ;;
    eegnet) echo "fedavg" ;;
    *) echo ""; return 1 ;;
  esac
}

# --- staleness guard --------------------------------------------------------
# The skip-check is PATH-based. Results produced BEFORE the accountant rewrite and the
# dropout fix sit at exactly the paths this sweep writes to, so they would be silently
# SKIPPED -- and you would end up comparing eps=1/3/8 (new code) against eps=20 (old
# code) without noticing. A current dp_budget carries "certify" (the domination
# certificate) and "dropout_active"; their absence means the file predates the fix.
# FORCE=1 still overrides everything.
is_stale() {   # $1 = fl_results.json ; exit 0 = stale (rerun), 1 = current (skip)
  python - "$1" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)                       # unreadable / truncated -> rerun
# NON-DP runs have dp_budget = null, so there is no budget to inspect. The old guard
# read `.get("dp_budget") or {}` and then tested `"certify" not in {}` -> ALWAYS True
# -> every non-DP result was judged stale and rerun on every invocation. Short-circuit
# on the config instead: a non-DP run that produced results IS current.
cfg = d.get("config") or {}
if not cfg.get("dp_enabled", False):
    sys.exit(1)                       # non-DP + results present -> current
b = d.get("dp_budget") or {}
sys.exit(0 if ("certify" not in b or "dropout_active" not in b
               or "block_alloc" not in b) else 1)
PY
}

echo "== host =="; hostname
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || echo "(no GPU visible)"
echo "== federated ${DATASET} subjects=[ALL] spc=${SUBJ_PER_CLIENT} results->${RESULTS_ROOT} START: $(date -Is) =="
echo "== models: ${MODELS[*]}  phases: ${PHASES[*]}  eps: ${DP_EPS_LIST[*]} =="
echo "== fc: ${FC_MODES[*]}  aggs: ${AGGS:-<per-model default>}  seeds: ${SEEDS[*]} =="
echo "== accountant h=${DP_ACCT_H}  dropout=${DP_DROPOUT}  (must match clip_report.sh) =="
echo "== DP clipping mode(s): ${DP_PER_BLOCK[*]}  (1=per-block, 0=joint)"
for _pb in "${DP_PER_BLOCK[@]}"; do
  if [ "$_pb" = "1" ]; then
    echo "   [1] PER-BLOCK (trunk / head), sigma_g = C_g * s / sqrt(w_g), C_eff = 1"
    echo "       same (eps,delta) for EVERY allocation; output tagged /pblock/alloc-*"
    echo "       allocations: ${DP_ALLOCS[*]}"
    echo "       full-FC only (local-FC has no federated head -> G=1 -> no gain)"
  else
    echo "   [0] JOINT (single C, isotropic sigma)  [BASELINE; output untagged]"
  fi
done
echo "== SPDNet classifier max-norm: ${SPDNET_HEAD_MAXNORM[*]}   ('none' = OFF, untagged)"
echo "   Free in the DP budget (post-processing). Each value -> its own /mn<val> tag."
echo "   NOTE it also changes NON-DP SPDNet runs (client.py:341 calls apply_constraints)."
echo "   Judge it on best_test_acc, NOT on the loss curve: bounding the head bounds the"
echo "   logits, so train loss cannot exceed ln(4) even if nothing has actually improved."

overall_rc=0
FAILED=()

for MODEL in "${MODELS[@]}"; do
  lookup_hparams "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${MODEL}/lookup"); continue; }
  case "$MODEL" in
    spdnet) need HIDDEN BATCH EPS LR || { overall_rc=4; FAILED+=("${MODEL}/hparams"); continue; } ;;
    eegnet) need BATCH LR            || { overall_rc=4; FAILED+=("${MODEL}/hparams"); continue; } ;;
    *)      echo "FATAL: unknown model '$MODEL'"; overall_rc=2; continue ;;
  esac

  lookup_rounds "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${MODEL}/rounds-lookup"); continue; }
  need ROUNDS || { overall_rc=4; FAILED+=("${MODEL}/rounds"); continue; }

  echo ""
  echo "############################################################"
  echo "# ${MODEL}  hp{hidden=${HIDDEN} batch=${BATCH} eps=${EPS} lr=${LR}}  T=${ROUNDS}  spc=${SUBJ_PER_CLIENT}"
  echo "############################################################"

  for PHASE in "${PHASES[@]}"; do
    if [ "$PHASE" = "dp" ]; then EPS_VALUES=("${DP_EPS_LIST[@]}"); else EPS_VALUES=("__none__"); fi

    for EPS_VAL in "${EPS_VALUES[@]}"; do

    # CLIPPING-MODE loop (joint / per-block). Both can run in one job so the baseline
    # and the treatment come from the SAME code on the SAME node.
    if [ "$PHASE" = "dp" ]; then PB_VALUES=("${DP_PER_BLOCK[@]}"); else PB_VALUES=(0); fi
    for PB in "${PB_VALUES[@]}"; do

      DP_ARGS=(); EPS_TAG=""; CLIP_TAG=""
      if [ "$PHASE" = "dp" ]; then
        DP_ARGS=(--dp-enabled --dp-target-eps "$EPS_VAL" --dp-target-delta "$DP_DELTA" \
                 --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H")
        EPS_TAG="/eps${EPS_VAL}"

        if [ "$PB" = "1" ]; then
          DP_ARGS+=(--dp-per-block-clip)
          CLIP_TAG="/pblock"          # keeps joint-clip results at their old paths
        fi
        # ablation only: reproduce the pre-fix dropout-off DP pass. Tagged so it can
        # never collide with the correct runs. A NO-OP for SPDNet (dropout p = 0
        # always); this knob concerns EEGNet only.
        if [ "$DP_DROPOUT" != "1" ]; then
          DP_ARGS+=(--dp-no-dropout)
          CLIP_TAG="${CLIP_TAG}/nodrop"
        fi
      fi

      # NOISE-ALLOCATION loop. Per-block mode only: with a joint clip there is a
      # single block (G=1), w = {all: 1}, and the allocation is inert -- so we run
      # exactly one (untagged) pass, which keeps the joint results at their old paths.
      if [ "$PHASE" = "dp" ] && [ "$PB" = "1" ]; then
        ALLOC_VALUES=("${DP_ALLOCS[@]}")
      else
        ALLOC_VALUES=("__none__")
      fi

      for ALLOC in "${ALLOC_VALUES[@]}"; do
        ALLOC_ARGS=(); ALLOC_TAG=""
        if [ "$ALLOC" != "__none__" ]; then
          case "$ALLOC" in
            manual:*)
              WH="${ALLOC#manual:}"
              ALLOC_ARGS=(--dp-block-alloc manual --dp-block-w-head "$WH")
              ALLOC_TAG="/alloc-wh${WH}" ;;
            *)
              ALLOC_ARGS=(--dp-block-alloc "$ALLOC")
              ALLOC_TAG="/alloc-${ALLOC}" ;;
          esac
        fi

      # MAX-NORM loop. Changes the MECHANISM (client.py:341 and dp_local_step both call
      # apply_constraints() after every step), so it MUST tag the output path: otherwise
      # a maxnorm-on run lands in the maxnorm-off directory and is_stale() sees a
      # complete, CURRENT fl_results.json and SKIPS it -- a silent no-op.
      # SPDNet only; EEGNet's head is max-normed at 0.25 unconditionally (hardcoded).
      if [ "$MODEL" = "spdnet" ]; then
        MN_VALUES=("${SPDNET_HEAD_MAXNORM[@]}")
      else
        MN_VALUES=("none")
      fi
      for MN in "${MN_VALUES[@]}"; do
        MN_ARGS=(); MN_TAG=""
        if [ "$MN" != "none" ]; then
          MN_ARGS=(--spdnet-classifier-max-norm "$MN")
          MN_TAG="/mn${MN}"           # keeps max-norm-OFF results at their old paths
        fi

      for FC in "${FC_MODES[@]}"; do
        FC_ARGS=()
        [ "$FC" = "localfc" ] && FC_ARGS=(--local-fc)

        for AGG in $(aggs_for "$MODEL"); do
          for SEED in "${SEEDS[@]}"; do
            OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/${PHASE}${EPS_TAG}${CLIP_TAG}${ALLOC_TAG}${MN_TAG}/${FC}/${AGG}/seed${SEED}"
            mkdir -p "$OUT"
            RESULT="$OUT/fl_results.json"
            ID="${MODEL}/${PHASE}${EPS_TAG}${CLIP_TAG}${ALLOC_TAG}${MN_TAG}/${FC}/${AGG} seed=${SEED}"

            if [ -z "${FORCE:-}" ] && [ -f "$RESULT" ] && ! is_stale "$RESULT"; then
              echo "-- ${ID} SKIP (found current results; FORCE=1 to rerun): $(date -Is) --"
              continue
            fi
            if [ -z "${FORCE:-}" ] && [ -f "$RESULT" ]; then
              echo "-- ${ID} RERUN (existing results predate the accountant/dropout/alloc fix) --"
            fi

            echo "-- ${ID} start: $(date -Is) -> $OUT/run.log --"

            MODEL_ARGS=(--model "$MODEL" --batch-size "$BATCH" --learning-rate "$LR")
            [ "$MODEL" = "spdnet" ] && MODEL_ARGS+=(--hidden-dim "$HIDDEN" --epsilon "$EPS")
            [ "${#MN_ARGS[@]}" -gt 0 ] && MODEL_ARGS+=("${MN_ARGS[@]}")

            python experiments/run_federated_experiment.py \
              --dataset "$DATASET" --task "$TASK" \
              --aggregation "$AGG" \
              --subjects-per-client "$SUBJ_PER_CLIENT" \
              --rounds "$ROUNDS" --local-epochs "$LOCAL_EPOCHS" \
              --client-fraction "$CLIENT_FRACTION" \
              --resample "$RESAMPLE" --seed "$SEED" \
              "${MODEL_ARGS[@]}" "${FC_ARGS[@]}" "${DP_ARGS[@]}" "${ALLOC_ARGS[@]}" \
              --experiment-name "federated_${DATASET}" \
              --save-dir "$OUT" > "$OUT/run.log" 2>&1
            rc=$?
            echo "-- ${ID} done (rc=$rc): $(date -Is) --"
            if [ "$rc" -ne 0 ]; then overall_rc=$rc; FAILED+=("${ID}"); fi
          done
        done
      done
      done      # MN (head max-norm)
      done
    done      # PB (clipping mode)
    done
  done
done

echo ""
echo "== federated ${DATASET} DONE (rc=$overall_rc): $(date -Is) =="
if [ "${#FAILED[@]}" -gt 0 ]; then
  printf '   FAILED/SKIPPED-INCOMPLETE: %s\n' "${FAILED[*]}"
fi
echo ""
echo "   SANITY CHECK on any DP fl_results.json -- dp_budget must show:"
echo "     certify.min_gap >= 0      (the composed PLD dominates the true step profile)"
echo "     realized_eps <= target    (never optimistic)"
echo "     target_delta >> noise_floor"
echo "     dropout_active=true       (false only in the --dp-no-dropout ablation)"
if [[ " ${DP_PER_BLOCK[*]} " == *" 1 "* ]]; then
  echo "     per_block_clip=true, n_blocks=2, C_blocks/sigma_blocks populated"
  echo "     block_alloc / block_w / block_dims / block_snr populated"
  echo "     sum_g block_w[g] == 1   and   mu0 IDENTICAL across every allocation"
  echo "   Per-block vs joint AT THE SAME target: realized_eps and mu0 must MATCH"
  echo "   (the budget is unchanged; only the noise DISTRIBUTION moves)."
  echo "   block_snr is the quantity the allocation trades: read it, not sigma_g."
fi
echo "   Do NOT compare against pre-rewrite reference values (e.g. the old mu0=1.1141)."
echo "   The new accountant is TIGHTER: at eps=20 sigma is ~unchanged, but at eps=1 it"
echo "   falls ~29% and mu0 rises accordingly. That is the fix, not a regression."
exit "$overall_rc"