#!/bin/bash
# file: condor/dp_fed/icassp_localfc.sh
#
# ICASSP CAMPAIGN -- the local-FC (personalised head) arm under record-level DP.
# Output -> fl_final/<dataset>/<armdir>/<tag>/<agg>/seed<S>/, the layout
# analysis/make_results.py already globs.  The head scope is part of the arm directory:
#
#     fullfc       spdnet            eegnet            eegnet_bnaffine
#     localfc      spdnet_localfc    eegnet_localfc    eegnet_bnaffine_localfc
#     localfc_dpt  spdnet_localfcdpt eegnet_localfcdpt eegnet_bnaffine_localfcdpt
#
# The fullfc row is the PREVIOUS campaign's tree, so those cells are skipped rather than
# re-run.  Do not set FORCE=1 on a listing that contains fullfc.
#
# THE QUESTION.  Keeping the classifier head client-local removes the coordinates of
# largest gradient norm from the vector that is clipped and published.  At the pinned
# C = 1 the clipping bites hard on SPDNet (per-sample norms ~11) and barely at all on
# EEGNet (~1), so the intervention should help SPDNet much more than EEGNet.  The 2x2
# design (architecture x head scope) at each budget is what tests that.
#
# THE DESIGN, cell by cell.
#   fullfc  head federated, inside the DP scope -- the CONTROL.  Identical to the
#           previous campaign (fl_final/<ds>/<model>/...), re-run here only if you want
#           everything under one tree; otherwise reuse those results and run localfc
#           alone (the default).
#   localfc head client-local, never uploaded, EXCLUDED from the DP scope.  The head is
#           PINNED at its data-independent initialisation for the whole of training
#           (--local-fc-mode frozen_init) and re-fitted on each client's own records
#           AFTER the last round.  Under DP the pinning is not optional: the head sits
#           above the federated trunk, so a head that moved on the private records would
#           carry them into the RELEASED gradients and Delta = 2C/B would fail.  The
#           re-fit is post-processing and costs nothing in the budget.  The SAME
#           treatment is used at MODE=inf, so the non-private cell is the same algorithm
#           minus the mechanism -- which is what makes it a usable ceiling.
#   localfc_dpt  head client-local and never uploaded, but INSIDE the DP scope: it trains
#           during the rounds from the CLIPPED AND NOISED gradient (--local-fc-mode
#           dp_trained).  This is FedPer under DP, and it is sound -- the head is a
#           function of the privatised stream, so the guarantee holds by post-processing.
#           What it gives up is the sensitivity benefit: the head is back in the jointly
#           clipped vector, so it consumes norm budget the trunk no longer gets.
#           THE DISCRIMINATING CELL.  localfc (pinned) vs localfc_dpt (trained under DP)
#           separates the two candidate explanations of the effect: if pinning wins, the
#           gain comes from REDUCED SENSITIVITY, which is the paper's claim; if training
#           the head wins, it comes from PERSONALISATION and the paper's story changes.
#           DP only -- without a mechanism it is just localfc at MODE=inftrained.
#
# MODES.
#   inf         TRUE non-DP: plain FL, no clip, no noise.  In localfc the head is pinned
#               during the rounds and re-fitted at the end, exactly as in the DP cells.
#               This is the arm's CEILING and the anchor of the decomposition.
#   inftrained  localfc ONLY, non-DP ONLY: the head trains during the rounds
#               (--local-fc-mode trained), i.e. ordinary personalised FL of the FedPer
#               kind.  It is NOT a ceiling for the DP cells -- it is a different
#               algorithm -- but 'inf' minus 'inftrained' prices the pinning on its own,
#               which is the question a reviewer asks first ("why not just train the head
#               during the rounds?").  The answer is that it breaks record-level DP; this
#               mode measures what it would have bought.
#   dp0         the DP mechanism at C = 1 with sigma = 0 (WOR sampler, floor(m_i/B)
#               steps, clipping, pinned head, frozen BN) -- realized eps = inf.
#   20.0 / 10.0 / 5.0   the privacy curve, delta = 1e-5.
#
#   The ladder, per (arm, fcmode):
#       inftrained -> inf   cost of PINNING the head            (localfc, non-DP only)
#       inf        -> dp0   cost of ADMISSION to the mechanism  (sampler + steps + clip)
#       dp0        -> eps*  cost of the NOISE
#   and localfc vs fullfc at a fixed mode is the effect under study.
#
# ARMS.  spdnet is projavg only (Section 'Riemannian aggregation rules' showed the three
# rules accuracy-equivalent, so the ICASSP paper fixes one).  EEGNet is run under BOTH
# BatchNorm treatments, which are the paper's variants (a) and (b):
#   eegnet_bna  --dp-bn-mode public_frozen     statistics public + frozen, affine pinned
#   eegnet_bnb  --dp-bn-mode public_trainable  statistics public + frozen, affine INSIDE
#               the DP scope (clipped and noised) while staying out of the aggregation
# Without DP the two coincide -- FedBN either way, statistics from the client's own
# batches and affine trained -- so bnb is not emitted at MODE=inf or inftrained; use the
# bna runs as the ceiling for both.
#
# CENTRALIZED RUNS ARE UNCHANGED.  local-FC is a federation-scope choice and has no
# meaning without clients; the centralized tables of the paper stand as they are.
#
# DEFAULT RUN COUNT (FCMODES="localfc"): per dataset per seed, spdnet 6 + eegnet_bna 6 +
# eegnet_bnb 4 = 16; x 3 datasets x 10 seeds = 480.
# THE DISCRIMINATING PASS, once the localfc arm is in (180 runs):
#     FCMODES="localfc_dpt" MODES="dp0 20.0" bash icassp_localfc.sh --list
# Leaner first pass that already answers the question at eps=20:
#     MODES="inf dp0 20.0" bash icassp_localfc.sh --list      # 240
# Add the control tree under the same root only if you want it:
#     FCMODES="fullfc localfc" bash icassp_localfc.sh --list
#
# MODES OF THIS SCRIPT (same shape as real_<ds>.sh):
#   bash icassp_localfc.sh --list                                "D ARM FC MODE S"
#   bash icassp_localfc.sh <DATASET> <ARM> <FCMODE> <MODE> <SEED>   run exactly one
#   bash icassp_localfc.sh                                       loop all (interactive!)
#
# REQUIRES the patched fl_config.py, dp_grad.py, dp_client.py,
# run_federated_experiment.py and the NEW federated/personalization.py.
# VERIFY ON ONE localfc DP RUN BEFORE QUEUEING, in fl_results.json:
#     config.fl_local_fc == true
#     config.local_fc_mode == "frozen_init"
#     personalized_metrics != null            <- the head was actually re-fitted
#     personalized_metrics.personalized_epoch_grid == FT_EPOCH_GRID
#         the head probe selects (weight decay, epochs) per client from a dozen
#         candidates, on validation LOSS. The epoch count is a regulariser, so it has to
#         be chosen -- but from a short grid: scoring every epoch on a forty-trial split
#         returns pinned heads, and one fixed budget favours whichever arm it happens
#         to suit.
# and in run.log, one line per client reading  norm freeze: ...  followed by the
# personalisation line.  If personalized_metrics is null the heads were never fitted and
# the reported accuracy is that of a RANDOM classifier.
#
# WHICH NUMBER TO REPORT.  Wherever the head is pinned (every localfc cell except
# inftrained), final_metrics measures the model BEFORE the heads are fitted, i.e. with a
# random classifier.  The headline number there is personalized_metrics
# (personalized_test_acc / personalized_test_f1).  In fullfc cells, in localfc at
# MODE=inftrained and in every localfc_dpt cell, the head was trained during the rounds
# and final_metrics is the number.
#
# CAVEAT TO STATE IN THE PAPER.  The learning rates were selected at eps=20 with a
# TRAINED head.  Pinning the head changes the trunk's gradient scale, so the retained
# rate is not necessarily optimal for the localfc arm.  Either re-screen the two
# neighbours on the sqrt(10) grid for BOTH fcmodes (symmetry matters more than the
# optimum), or state that the comparison is at a config selected for the control arm,
# which is the conservative direction for the local-FC claim.
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
ARMS=${ARMS:-"spdnet eegnet_bna eegnet_bnb"}
FCMODES=${FCMODES:-"localfc"}       # fullfc | localfc | localfc_dpt
MODES=${MODES:-"inftrained inf dp0 20.0 10.0 5.0"}

SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val
DP_ACCT_H=0.01
CLIP_C=1.0

# Post-training head personalisation (every cell whose head is PINNED).  The fit runs to
# convergence -- with the trunk frozen it is convex, and it costs nothing in the budget --
# under the cap below.  The learning rate and batch size are the run's own; only the
# weight decay is tuned, on each client's own validation split.
FT_EPOCH_GRID=${FT_EPOCH_GRID:-"25,50,100,200"}
FT_SELECTION=${FT_SELECTION:-wd_and_epochs}
FT_WDS=${FT_WDS:-"0,1e-3,1e-1"}

# per-dataset SPDNet config -- MUST match the previous campaign exactly.
#   dataset : spc  B   lr    hidden reeig  T
spd_cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 6e-2 16 8e-5 154" ;;
    Cho2017)      echo "2 32 1e-1 16 6e-5 106" ;;
    Weibo2014)    echo "2 96 3e-2 20 2e-5 172" ;;
    *) echo "" ;;
  esac
}

# per-dataset EEGNet config -- MUST match the previous campaign exactly.
#   dataset : spc  B   lr    T
eeg_cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 3e-3 236" ;;
    Cho2017)      echo "2 32 3e-3 207" ;;
    Weibo2014)    echo "2 64 3e-3 202" ;;
    *) echo "" ;;
  esac
}

# ---------------------------------------------------------------------------
#  combo enumeration.  eegnet_bnb is skipped at MODE=inf: with no DP the two
#  BatchNorm treatments are the same run.
# ---------------------------------------------------------------------------
emit_combos() {
  local d arm fc m s
  for d in "${DATASETS[@]}"; do
    for arm in ${ARMS}; do
      for fc in ${FCMODES}; do
        for m in ${MODES}; do
          # Without DP the two BatchNorm treatments are the same run (FedBN, statistics
          # from the client's own batches, affine trained).
          if [ "$arm" = eegnet_bnb ] && { [ "$m" = inf ] || [ "$m" = inftrained ]; }; then
            continue
          fi
          # 'inftrained' is a head-scope question: meaningless with a federated head.
          if [ "$fc" = fullfc ] && [ "$m" = inftrained ]; then
            continue
          fi
          # localfc_dpt is defined by the DP mechanism: without one it is localfc at
          # MODE=inftrained, which is already emitted.
          if [ "$fc" = localfc_dpt ] && { [ "$m" = inf ] || [ "$m" = inftrained ]; }; then
            continue
          fi
          for s in "${SEEDS[@]}"; do echo "$d $arm $fc $m $s"; done
        done
      done
    done
  done
}

# --- early dispatch: --list needs NO environment (runs on a submit node) ---
if [ "${1:-}" = "--list" ]; then
  emit_combos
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
# analysis/make_results.py globs {root}/{ds}/{arm}/{tag}/{agg}/seed*/fl_results.json, so
# the head scope is encoded in the ARM DIRECTORY rather than added as a sixth level.  The
# fullfc directories are deliberately the EXISTING ones (spdnet/, eegnet/,
# eegnet_bnaffine/), so those cells are skipped as already computed instead of being
# re-run -- and NEVER set FORCE=1 on a fullfc listing, it would overwrite the previous
# campaign.
RESULTS_ROOT="$BASE/fl_final"

# ===========================================================================
#  run_one  DATASET ARM FCMODE MODE SEED
# ===========================================================================
run_one() {
  local DATASET="$1" ARM="$2" FCMODE="$3" MODE="$4" SEED="$5"

  # ---- architecture ------------------------------------------------------
  local MODEL AGG SPC B LR T MODEL_ARGS BN_MODE
  case "$ARM" in
    spdnet)
      MODEL=spdnet; AGG=projavg; BN_MODE=""
      local HIDDEN REEIG
      read -r SPC B LR HIDDEN REEIG T <<< "$(spd_cfg "$DATASET")"
      [ -z "${T:-}" ] && { echo "FATAL: no SPDNet config for $DATASET"; return 1; }
      MODEL_ARGS=(--model spdnet --aggregation "$AGG"
                  --batch-size "$B" --learning-rate "$LR"
                  --hidden-dim "$HIDDEN" --epsilon "$REEIG")
      ;;
    eegnet_bna|eegnet_bnb)
      MODEL=eegnet; AGG=fedavg
      [ "$ARM" = eegnet_bna ] && BN_MODE=public_frozen || BN_MODE=public_trainable
      read -r SPC B LR T <<< "$(eeg_cfg "$DATASET")"
      [ -z "${T:-}" ] && { echo "FATAL: no EEGNet config for $DATASET"; return 1; }
      MODEL_ARGS=(--model eegnet --aggregation "$AGG"
                  --batch-size "$B" --learning-rate "$LR")
      ;;
    *) echo "FATAL: arm must be spdnet | eegnet_bna | eegnet_bnb, got '$ARM'"; return 1 ;;
  esac

  # ---- privacy mode ------------------------------------------------------
  local DP_ARGS=() TAG DP_ON=1 HEAD_MODE=frozen_init
  case "$MODE" in
    inf|none|None)
      TAG=epsinf; DP_ON=0
      ;;
    inftrained)
      TAG=epsinf_headtrained; DP_ON=0; HEAD_MODE=trained
      ;;
    dp0)
      TAG=epsinf_dp0
      DP_ARGS=(--dp-enabled --dp-target-eps 20.0 --dp-target-delta "$DP_DELTA"
               --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H"
               --dp-clip-C "$CLIP_C" --dp-sigma-override 0)
      ;;
    *)
      TAG="eps${MODE}"
      DP_ARGS=(--dp-enabled --dp-target-eps "$MODE" --dp-target-delta "$DP_DELTA"
               --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H"
               --dp-clip-C "$CLIP_C")
      ;;
  esac

  # BatchNorm treatment is a DP-path setting; it has no effect (and no flag) at MODE=inf.
  if [ "$DP_ON" = 1 ] && [ -n "$BN_MODE" ]; then
    DP_ARGS+=(--dp-bn-mode "$BN_MODE")
  fi

  # ---- head scope --------------------------------------------------------
  # localfc + DP  : head PINNED at init during the rounds, re-fitted after the last
  #                 release.  localfc + inf : head trains during the rounds (ceiling),
  #                 no post-hoc fit.  fullfc : head federated, nothing to add.
  local FC_ARGS=()
  case "$FCMODE" in
    localfc)
      FC_ARGS=(--local-fc --local-fc-mode "$HEAD_MODE")
      [ "$MODEL" = spdnet ] && FC_ARGS+=(--spdnet-federation-mode bimap_only)
      if [ "$HEAD_MODE" = frozen_init ]; then
        FC_ARGS+=(--local-fc-epoch-grid "$FT_EPOCH_GRID"
                  --local-fc-selection "$FT_SELECTION"
                  --local-fc-weight-decays "$FT_WDS")
      else
        # The head already trained during the rounds; no post-hoc fit, or the two would
        # compound and the cell would stop being the FedPer comparison it is meant to be.
        FC_ARGS+=(--local-fc-epoch-grid 0)
      fi
      ;;
    localfc_dpt)
      # Head local and never uploaded, but inside the DP scope: trained during the rounds
      # from the clipped and noised gradient.  No post-hoc fit, for the same reason.
      FC_ARGS=(--local-fc --local-fc-mode dp_trained --local-fc-epoch-grid 0)
      [ "$MODEL" = spdnet ] && FC_ARGS+=(--spdnet-federation-mode bimap_only)
      ;;
    fullfc) ;;
    *) echo "FATAL: fcmode must be fullfc | localfc | localfc_dpt, got '$FCMODE'"
       return 1 ;;
  esac

  # ---- run ---------------------------------------------------------------
  # arm directory = architecture arm + head scope; agg stays its own level.
  local ARMDIR
  case "$ARM" in
    spdnet)      ARMDIR=spdnet ;;
    eegnet_bna)  ARMDIR=eegnet ;;
    eegnet_bnb)  ARMDIR=eegnet_bnaffine ;;
  esac
  case "$FCMODE" in
    localfc)     ARMDIR="${ARMDIR}_localfc" ;;
    localfc_dpt) ARMDIR="${ARMDIR}_localfcdpt" ;;
  esac

  local OUT="$RESULTS_ROOT/${DATASET}/${ARMDIR}/${TAG}/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${ARMDIR}/${AGG} ${TAG} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} ${ARMDIR}/${AGG} ${TAG} seed=${SEED}  B=${B} lr=${LR} T=${T}  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    "${MODEL_ARGS[@]}" "${DP_ARGS[@]}" "${FC_ARGS[@]}" \
    --experiment-name "icassp_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

# ===========================================================================
#  dispatch
# ===========================================================================
if [ "$#" -eq 5 ]; then           # single run (condor job)
  run_one "$1" "$2" "$3" "$4" "$5"
  exit $?
fi

N=$(emit_combos | wc -l)
echo "=========================================================================="
echo " ICASSP local-FC campaign -> ${RESULTS_ROOT}   ${N} runs   $(date -Is)"
echo " arms=[${ARMS}]  fcmodes=[${FCMODES}]  modes=[${MODES}]  seeds=${#SEEDS[@]}"
echo " NB: ${N} sequential runs is a WALL risk -- prefer: --list | condor queue."
echo "=========================================================================="
rc=0; i=0
while read -r D ARM FC M S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$ARM" "$FC" "$M" "$S" || rc=$?
done < <(emit_combos)
echo "=========================================================================="
echo " ICASSP local-FC DONE rc=$rc  $(date -Is)"
echo " inftrained -> inf     : cost of PINNING the head (localfc, non-DP)"
echo " inf -> dp0            : cost of admission, per arm and per head scope"
echo " dp0 -> eps20/10/5     : cost of the noise"
echo " localfc vs fullfc @dp0 and @eps* : the effect under study (report personalized_*)"
echo " localfc vs localfc_dpt @eps*     : sensitivity benefit vs personalisation"
echo "=========================================================================="
exit "$rc"
