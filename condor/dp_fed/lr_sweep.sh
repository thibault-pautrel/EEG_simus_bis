#!/bin/bash
# file: condor/dp_fed/lr_sweep.sh
#
# SELECT THE FEDERATED LEARNING RATE FOR THE NEW CONFIGURATION.
# Output -> fl_final_v2/<dataset>/<model>/sweep_lr<LR>/<agg>/seed<S>/
#
# WHY.  The rates used so far came from a grid search run UNDER DIFFERENTIAL PRIVACY at
# eps = 20, with two or three subjects per client.  Carrying them into a non-private study
# with one subject per client is an inheritance that cannot be defended in review.  The
# centralised rate is not a substitute: centralised SPDNet trains at 3e-3 while federated
# SPDNet needed 6e-2 to 1e-1, because one local epoch followed by averaging dilutes the
# effective step.  Reusing 3e-3 would make SPDNet collapse for a tuning reason and
# manufacture the negative result the paper reports.
#
# ONLY THE RATE IS SWEPT.  Architecture (d, eps_R) and batch size come from the
# CENTRALISED table, so federated and centralised runs differ in the federation and in
# nothing else.  The rate is chosen on validation accuracy of the learned-trunk,
# shared-head arm, and every other arm then inherits it -- so no arm is tuned for itself
# and the learned-vs-random contrast is measured at identical settings.
#
# CONFIGURATION, fixed for the whole v2 campaign:
#   one subject per client   -> 9 / 52 / 10 clients, addressing the objection that three
#                               clients is not federated learning
#   full participation
#   centralised batch sizes  -> SPDNet 24 / 32 / 16, EEGNet 64 / 32 / 64
#   no DP anywhere
#
# 3 seeds only: this ranks rates, it does not report accuracy.
#
# MODES:
#   bash lr_sweep.sh --list                            "DATASET MODEL LR SEED"
#   bash lr_sweep.sh <DATASET> <MODEL> <LR> <SEED>     run exactly one
#
# 5 or 4 rates x 2 models x 3 datasets x 3 seeds = 81 runs.
set -uo pipefail

DATASETS=(Schirrmeister2017 BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123)
MODELS=${MODELS:-"spdnet eegnet"}
# SPDNet needs a much larger rate than centralised; EEGNet less so.  Both grids bracket
# the centralised 3e-3 so that "the centralised rate was best after all" remains a
# possible outcome rather than being excluded by construction.
LR_SPD=${LR_SPD:-"3e-3 1e-2 3e-2 6e-2 1e-1"}
LR_EEG=${LR_EEG:-"1e-3 3e-3 1e-2 3e-2"}

# WHICH PROTOCOL IS BEING SWEPT.  One rate per PROTOCOL, not per arm: within a protocol
# every arm inherits the same rate, so no arm is tuned for itself.  But federated and
# purely local are different optimisation problems and must not share a rate -- in
# federated training one local epoch followed by averaging dilutes the effective step,
# which is why the federated sweep lands at 0.03--0.06 while centralised training uses
# 3e-3.  Carrying the federated rate into the local arms would mis-tune the very bound the
# personalised federated arms are measured against, and the paper's conclusion would turn
# on an artefact.
SWEEP_ARM=${SWEEP_ARM:-shared}          # shared | local
case "$SWEEP_ARM" in
  shared) ARM_ARGS=(); PREFIX="sweep_lr" ;;
  local)  ARM_ARGS=(--local-only); PREFIX="sweep_local_lr" ;;
  *) echo "FATAL: SWEEP_ARM must be shared | local"; exit 1 ;;
esac

SPC=1                      # one subject per client, for the whole v2 campaign
# Restrict the sweep to a subset of subjects.  Selecting a rate is a ranking problem, not
# a measurement, so half a cohort is enough and halves the compute -- but these runs must
# then never be reported: their clients are not the campaign's.
SUBJECTS=${SUBJECTS:-}
# Plateau halving plus early stopping, mirroring the centralised protocol: the rate is
# halved after PATIENCE rounds without a new best validation accuracy, and the run stops
# after STOP such rounds.  T = 500 is a BUDGET, not a guarantee -- a run that reaches it
# without stopping has not plateaued, and check_convergence.py will say so.
SCHED=plateau
LR_MIN=1e-4
PATIENCE=${PATIENCE:-20}
PLATEAU_FACTOR=${PLATEAU_FACTOR:-0.5}
STOP=${STOP:-75}
ROUNDS=${ROUNDS:-500}

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
RESULTS_ROOT="$BASE/fl_final_v2"

#   dataset : B_spd  d  reeig  T_spd  B_eeg  T_eeg      (all from the centralised table)
cfg() {
  case "$1" in
    BNCI2014_001) echo "24 16 8e-5 154 64 236" ;;
    Cho2017)      echo "32 16 6e-5 106 32 207" ;;
    Weibo2014)    echo "16 20 2e-5 172 64 202" ;;
    Schirrmeister2017) echo "32 16 4e-6 154 64 236" ;;
    *) echo "" ;;
  esac
}

emit_combos() {
  local d m lr s
  for d in "${DATASETS[@]}"; do
    for m in ${MODELS}; do
      local grid; [ "$m" = spdnet ] && grid="$LR_SPD" || grid="$LR_EEG"
      for lr in $grid; do
        for s in "${SEEDS[@]}"; do echo "$d $m $lr $s"; done
      done
    done
  done
}

if [ "${1:-}" = "--list" ]; then emit_combos; exit 0; fi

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

run_one() {
  local DATASET="$1" MODEL="$2" LR="$3" SEED="$4"
  local BS D REEIG TS BE TE
  read -r BS D REEIG TS BE TE <<< "$(cfg "$DATASET")"
  [ -z "${TE:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  local AGG B T MODEL_ARGS
  if [ "$MODEL" = spdnet ]; then
    AGG=projavg; B="$BS"; T="$ROUNDS"
    MODEL_ARGS=(--model spdnet --aggregation projavg --hidden-dim "$D" --epsilon "$REEIG")
  elif [ "$MODEL" = eegnet ]; then
    AGG=fedavg;  B="$BE"; T="$ROUNDS"
    MODEL_ARGS=(--model eegnet --aggregation fedavg)
  else
    echo "FATAL: model must be spdnet | eegnet, got '$MODEL'"; return 1
  fi

  local OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/${PREFIX}${LR}/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${MODEL} ${SWEEP_ARM} lr=${LR} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} ${MODEL} ${SWEEP_ARM} lr=${LR} seed=${SEED}  B=${B} T=${T}  $(date -Is)"

  # Commas or spaces both work.  HTCondor's `environment` separates variables on
  # spaces, so a space-separated list has to be quoted as SUBJECTS='1 2 3'; commas
  # avoid the quoting question entirely and are what the .sub below uses.
  local SUBJ_ARG=()
  [ -n "$SUBJECTS" ] && SUBJ_ARG=(--subjects ${SUBJECTS//,/ })

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    "${SUBJ_ARG[@]}" \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    --lr-plateau-patience "$PATIENCE" --lr-plateau-factor "$PLATEAU_FACTOR" \
    --early-stop-patience "$STOP" \
    "${MODEL_ARGS[@]}" "${ARM_ARGS[@]}" \
    --experiment-name "sweep_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 4 ]; then run_one "$1" "$2" "$3" "$4"; exit $?; fi

N=$(emit_combos | wc -l)
echo "=== learning-rate sweep -> ${RESULTS_ROOT}   ${N} runs  $(date -Is) ==="
rc=0; i=0
while read -r D M LR S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$M" "$LR" "$S" || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc"
echo " then:  python3 analysis/pick_lr.py --root fl_final_v2 --arm ${SWEEP_ARM} --emit-sh"
exit "$rc"
