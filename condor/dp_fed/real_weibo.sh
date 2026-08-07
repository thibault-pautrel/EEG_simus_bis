#!/bin/bash
# file: condor/federated/real_weibo.sh
#
# REAL RUNS for Weibo2014 -- the final privacy-utility experiment at the SETTLED configs.
# Output -> fl_final/  (separate from fl_runs / fl_runs_sweep).
#
#   SPDNet (projavg/rlavg/retavg) : B=96 lr=3e-2  (interior-peak config, C=1, cosine)
#   EEGNet (fedavg)             : B=64 lr=3e-3
#   epsilon in { inf(=non-DP), 20, 10, 5 }   seeds x10   delta=1e-5
#
# RUN COUNT: spdnet 3agg x 4eps x 10 = 120 ; eegnet 1agg x 4eps x 10 = 40 ; TOTAL 160.
#
# !!! DO NOT run all 160 as ONE condor job -- it will hit the wall (as the lr-extend job
#     did). This script has THREE modes:
#
#   bash real_weibo.sh --list
#       print all 160 "MODEL AGG EPS SEED" combos (one per line) for condor queue.
#   bash real_weibo.sh MODEL AGG EPS SEED
#       run exactly ONE experiment (this is what each condor job calls).
#   bash real_weibo.sh
#       loop all 160 sequentially -- interactive / no-wall use ONLY.
#
#   CONDOR (one job per run):
#     real_weibo.sh --list > combos_weibo.txt
#     # in the .sub:
#     #   arguments = "/path/real_weibo.sh $(M) $(A) $(E) $(S)"
#     #   queue M, A, E, S from combos_weibo.txt
#
# NOTES
#  * epsilon=inf is TRUE non-DP (plain FL, no clip, no noise) at the SAME config, so the
#    curve's top anchor is a real ceiling. For SPDNet this is confound-free (no BatchNorm).
#    For EEGNet the inf point uses NORMAL BatchNorm (statistics from its own training
#    batches, affine trained) while the finite-eps points use the DP mechanism's
#    PUBLIC-CALIBRATED, FROZEN BN (statistics recomputed each round on the val split,
#    affine pinned at its init (1,0) and never trained). So the EEGNet inf->20 drop
#    includes TWO changes besides noise -- the statistics source and the dead affine --
#    and the epsinf_frozenbn anchor (real_eegnet_ceiling.sh) is what separates them.
#    Freezing the affine is a design choice, not a DP requirement: it could instead be
#    federated and trained from privatised gradients. Do not report the resulting gap as
#    if all of it were the price of privacy.
#  * The config was tuned at eps=20. At eps=10/5 (more noise) the lr optimum may shift
#    slightly; the fixed-config curve is the standard first cut. Re-tune per-eps only if a
#    reviewer asks.
set -uo pipefail

DATASET=Weibo2014
SUBJ_PER_CLIENT=2
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
EPS_LIST=(inf 20.0 10.0 5.0)
SPD_AGGS=(projavg rlavg retavg)
EEG_AGG=fedavg
FC_MODE=fullfc
SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val
DP_ACCT_H=0.01
CLIP_C=1.0

# fixed per (model) for THIS dataset
SPD_B=96;  SPD_LR=3e-2;  SPD_HIDDEN=20;  SPD_REEIG=2e-5;  SPD_T=172
EEG_B=64;  EEG_LR=3e-3;                                                  EEG_T=202

# --- early dispatch: --list needs NO environment (runs on a submit node) ---
if [ "${1:-}" = "--list" ]; then
  SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
  EPS_LIST=(inf 20.0 10.0 5.0); SPD_AGGS=(projavg rlavg retavg); EEG_AGG=fedavg
  for eps in "${EPS_LIST[@]}"; do for seed in "${SEEDS[@]}"; do
    for agg in "${SPD_AGGS[@]}"; do echo "spdnet $agg $eps $seed"; done
    echo "eegnet $EEG_AGG $eps $seed"
  done; done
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
#  run_one  MODEL AGG EPS SEED   -- one experiment
# ===========================================================================
run_one() {
  local MODEL="$1" AGG="$2" EPS="$3" SEED="$4"

  local B LR T MODEL_ARGS
  if [ "$MODEL" = spdnet ]; then
    B=$SPD_B; LR=$SPD_LR; T=$SPD_T
    MODEL_ARGS=(--model spdnet --batch-size "$B" --learning-rate "$LR" \
                --hidden-dim "$SPD_HIDDEN" --epsilon "$SPD_REEIG" \
                --lr-schedule "$SCHED" --lr-min "$LR_MIN")
  else
    B=$EEG_B; LR=$EEG_LR; T=$EEG_T
    MODEL_ARGS=(--model eegnet --batch-size "$B" --learning-rate "$LR" \
                --lr-schedule "$SCHED" --lr-min "$LR_MIN")
  fi

  # epsilon: 'inf' -> true non-DP (no dp flags); else DP at fixed C=1.
  local DP_ARGS=() EPS_TAG
  if [ "$EPS" = inf ] || [ "$EPS" = none ] || [ "$EPS" = None ]; then
    EPS_TAG=epsinf
  else
    EPS_TAG="eps${EPS}"
    DP_ARGS=(--dp-enabled --dp-target-eps "$EPS" --dp-target-delta "$DP_DELTA" \
             --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H" \
             --dp-clip-C "$CLIP_C")
  fi

  local OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/${EPS_TAG}/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${MODEL}/${AGG} ${EPS_TAG} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${MODEL}/${AGG} ${EPS_TAG} seed=${SEED}  B=${B} lr=${LR} T=${T}  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --aggregation "$AGG" \
    --subjects-per-client "$SUBJ_PER_CLIENT" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    "${MODEL_ARGS[@]}" "${DP_ARGS[@]}" \
    --experiment-name "final_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  return $rc
}

# ===========================================================================
#  combo enumeration (spdnet x 3 aggs, eegnet x 1 agg) x eps x seed
# ===========================================================================
emit_combos() {
  local eps seed agg
  for eps in "${EPS_LIST[@]}"; do
    for seed in "${SEEDS[@]}"; do
      for agg in "${SPD_AGGS[@]}"; do echo "spdnet $agg $eps $seed"; done
      echo "eegnet $EEG_AGG $eps $seed"
    done
  done
}

# ===========================================================================
#  dispatch
# ===========================================================================
if [ "$#" -eq 4 ]; then           # single run (condor job)
  run_one "$1" "$2" "$3" "$4"
  exit $?
fi

# no args -> loop everything sequentially (interactive only)
N=$(emit_combos | wc -l)
echo "=========================================================================="
echo " REAL RUNS ${DATASET}  ->  ${RESULTS_ROOT}   ${N} runs   $(date -Is)"
echo " eps=[${EPS_LIST[*]}]  seeds=[${SEEDS[*]}]  spdnet[${SPD_AGGS[*]}]@B${SPD_B}/lr${SPD_LR}  eegnet@B${EEG_B}/lr${EEG_LR}"
echo " NB: 160 sequential runs is a WALL risk -- prefer: --list | condor queue (see header)."
echo "=========================================================================="
overall_rc=0; i=0
while read -r M A E S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$M" "$A" "$E" "$S" || overall_rc=$?
done < <(emit_combos)
echo "=========================================================================="
echo " ${DATASET} DONE rc=$overall_rc  $(date -Is)"
echo " analyse across eps with a curve script over fl_final/${DATASET}/<model>/eps*/<agg>/seed*"
echo "=========================================================================="
exit "$overall_rc"