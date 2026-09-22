#!/bin/bash
# file: condor/dp_fed/lr_sweep_v3.sh
#
# SELECT THE FEDERATED LEARNING RATE UNDER THE v3 PROTOCOL.
# Output -> fl_final_v3/<dataset>/<model>/sweep_lr<LR>/<agg>/seed<S>/
#
# THE SWEEP RUNS THE STANDARD ARM, AND ONLY THAT ARM.  Trunk and head both shared, and
# for EEGNet with BatchNorm the normalisation shared too -- plain FedAvg over every
# parameter, with nothing kept on the client.  One rate per (dataset, model) is chosen
# there, and EVERY personalised arm then inherits it: FedPer, the personal-trunk arm, the
# FedBN arm, the purely local arm.  Tuning each arm for itself would give one of them an
# advantage the others do not get, and the trunk-versus-head comparison the paper rests on
# would be measuring the tuning rather than the split.
#
# WHY NOT REUSE THE v2 RATES.  They were selected on validation ACCURACY, with a patience
# of 75 and a budget of 500 rounds.  The protocol now selects on validation LOSS with a
# patience of 150, and a rate chosen under one rule is not the rate the other would have
# chosen.  Reusing them is the inheritance the campaign exists to remove.
#
# WHY NOT REUSE THE CENTRALISED RATE.  One local epoch followed by averaging dilutes the
# effective step: centralised SPDNet trains around 3e-3 while federated SPDNet has needed
# one to two orders of magnitude more.  Using the centralised rate federated would make
# the model collapse for a tuning reason and manufacture a negative result.
#
# ONLY THE RATE IS SWEPT.  Architecture and BATCH SIZE come from the centralised grid, so
# the federated and centralised runs differ in the federation and in nothing else.
# batch_of() below is therefore empty until condor/centralized/centralized_grid.sub has
# run and analysis/pick_centralized_hparams.py has been read.  A fallback would let the
# whole sweep run at a batch size nobody selected and the output would look normal.
#
# MODELS.  A model here is a directory name that fixes the architecture AND the scope of
# its normalisation, because those are different optimisation problems:
#   spdnet         SPDNet, ProjAvg on the Stiefel weights
#   eegnet         EEGNet with BatchNorm, FEDERATED (affine and running statistics
#                  aggregated).  The standard federated treatment, and the default.
#   eegnet_nonorm  EEGNet with no normalisation layer at all
#   eegnet_fedbn   EEGNet with BatchNorm kept LOCAL (FedBN).  Personalised normalisation,
#                  so it is an ablation against `eegnet`, not the standard.
#
# 3 seeds only: this ranks rates, it does not report accuracy, and these runs must never
# appear in a table.
#
# MODES:
#   bash lr_sweep_v3.sh --list                              "DATASET MODEL LR SEED"
#   bash lr_sweep_v3.sh <DATASET> <MODEL> <LR> <SEED>       run exactly one
#
# COUNT with the defaults: (5 + 5 + 6) rates x 4 datasets x 3 seeds = 192 runs.
set -uo pipefail

# Overridable so a partial campaign can be listed dataset by dataset.  Word splitting is
# what makes DATASETS="BNCI2014_001 Cho2017" work; the "${DATASETS[@]}" loop below is
# unchanged.
DATASETS=(${DATASETS:-Schirrmeister2017 BNCI2014_001 Cho2017 Weibo2014})
SEEDS=(7 42 123)
MODELS=${MODELS:-"spdnet eegnet eegnet_nonorm"}

# Grids.  Each brackets the rate its arm is expected to want and extends past it on both
# sides, so that a neighbouring value staying best remains a possible outcome rather than
# being excluded by construction.  A winner at an edge means widen and rerun, and
# pick_lr.py says so.
LR_SPD=${LR_SPD:-"3e-3 1e-2 3e-2 6e-2 1e-1"}
LR_EEG=${LR_EEG:-"1e-3 3e-3 1e-2 3e-2 1e-1"}
LR_NONORM=${LR_NONORM:-"1e-4 3e-4 1e-3 3e-3 1e-2 3e-2"}
LR_FEDBN=${LR_FEDBN:-"1e-3 3e-3 1e-2 3e-2 1e-1"}

# WHICH PROTOCOL IS BEING SWEPT.
#   shared  the standard arm, and what every arm of the campaign inherits.
#   local   the purely local arm.  Optional, and off by default: the campaign uses the
#           shared rate everywhere.  It exists because without averaging the effective
#           step is not diluted, so a rate tuned for the federated arm may mis-tune the
#           very bound the personalised arms are measured against.  If the local arm ends
#           up looking implausibly weak, run this before concluding anything from it.
SWEEP_ARM=${SWEEP_ARM:-shared}          # shared | local
case "$SWEEP_ARM" in
  shared) ARM_ARGS=(); PREFIX="sweep_lr" ;;
  local)  ARM_ARGS=(--local-only); PREFIX="sweep_local_lr" ;;
  *) echo "FATAL: SWEEP_ARM must be shared | local"; exit 1 ;;
esac

SPC=1                      # one subject per client, for the whole campaign
LOCAL_EPOCHS=1             # fixed for the whole campaign, never swept
# Restrict the sweep to a subset of subjects.  Ranking rates is not measuring accuracy, so
# half a cohort is enough and halves the compute -- but these runs must then never be
# reported: their clients are not the campaign's.
SUBJECTS=${SUBJECTS:-}

# ---- the protocol, identical centralised and federated ---------------------
SELECT=${SELECT:-val_loss}
SCHED=plateau
LR_MIN=${LR_MIN:-1e-4}
PATIENCE=${PATIENCE:-20}
PLATEAU_FACTOR=${PLATEAU_FACTOR:-0.5}
STOP=${STOP:-150}
ROUNDS=${ROUNDS:-3000}

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
RESULTS_ROOT="$BASE/fl_final_v3"

# SPDNet architecture, NOT swept:  dataset : d  eps_ReEig
arch() {
  case "$1" in
    BNCI2014_001)      echo "16 8e-5" ;;
    Cho2017)           echo "16 6e-5" ;;
    Weibo2014)         echo "20 2e-5" ;;
    Schirrmeister2017) echo "16 4e-6" ;;
    PhysionetMI)       echo "16 6e-5" ;;
    *) echo "" ;;
  esac
}

# BATCH SIZE PER (dataset, model).  FILL THIS IN from
#   python3 analysis/pick_centralized_hparams.py --root centralized_v3 \
#           --models spdnet eegnet eegnet_nonorm --emit-sh
# Empty on purpose: the v2 values were selected under the old protocol and are not the
# answer to this question.  `eegnet_fedbn` deliberately reads the `eegnet` row -- the two
# share an architecture and differ only in the federation SCOPE of the normalisation,
# which is not a centralised quantity, so giving them different batch sizes would make the
# arms differ in more than the thing being measured.
batch_of() {
  local key="$1/$2"
  [ "$2" = "eegnet_fedbn" ] && key="$1/eegnet"
  case "$key" in
    Schirrmeister2017/spdnet)        echo "24" ;;
    BNCI2014_001/spdnet)             echo "24" ;;
    Cho2017/spdnet)                  echo "32" ;;
    Weibo2014/spdnet)                echo "16" ;;
    Schirrmeister2017/eegnet)        echo "128" ;;
    BNCI2014_001/eegnet)             echo "32" ;;
    Cho2017/eegnet)                  echo "32" ;;
    Weibo2014/eegnet)                echo "16" ;;
    Schirrmeister2017/eegnet_nonorm) echo "16" ;;
    BNCI2014_001/eegnet_nonorm)      echo "128" ;;
    Cho2017/eegnet_nonorm)           echo "16" ;;
    Weibo2014/eegnet_nonorm)         echo "32" ;;
    PhysionetMI/spdnet)              echo "8" ;;
    PhysionetMI/eegnet)              echo "8" ;;
    *) echo "" ;;
  esac
}

emit_combos() {
  local d m lr s grid
  for d in "${DATASETS[@]}"; do
    for m in ${MODELS}; do
      case "$m" in
        spdnet)        grid="$LR_SPD" ;;
        eegnet)        grid="$LR_EEG" ;;
        eegnet_nonorm) grid="$LR_NONORM" ;;
        eegnet_fedbn)  grid="$LR_FEDBN" ;;
        *) echo "FATAL: unknown model '$m'" >&2; return 1 ;;
      esac
      for lr in $grid; do
        for s in "${SEEDS[@]}"; do echo "$d $m $lr $s"; done
      done
    done
  done
}

if [ "${1:-}" = "--list" ]; then emit_combos; exit $?; fi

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

# Model directory name -> architecture and normalisation scope.  ONE mapping, shared with
# federated_v3.sh, so a results directory can never disagree with the arm inside it.
model_args() {
  local MODEL="$1" DATASET="$2" D EPS
  case "$MODEL" in
    spdnet)
      read -r D EPS <<< "$(arch "$DATASET")"
      [ -z "${EPS:-}" ] && { echo "FATAL: no architecture row for $DATASET"; return 1; }
      AGG=projavg
      MODEL_ARGS=(--model spdnet --aggregation projavg
                  --hidden-dim "$D" --epsilon "$EPS") ;;
    eegnet)
      AGG=fedavg
      MODEL_ARGS=(--model eegnet --aggregation fedavg
                  --eegnet-norm-type batch --eegnet-norm-scope federated) ;;
    eegnet_fedbn)
      AGG=fedavg
      MODEL_ARGS=(--model eegnet --aggregation fedavg
                  --eegnet-norm-type batch --eegnet-norm-scope local) ;;
    eegnet_nonorm)
      AGG=fedavg
      MODEL_ARGS=(--model eegnet --aggregation fedavg --eegnet-norm-type none) ;;
    *) echo "FATAL: unknown model '$MODEL'"; return 1 ;;
  esac
  return 0
}

run_one() {
  local DATASET="$1" MODEL="$2" LR="$3" SEED="$4"

  local B; B="$(batch_of "$DATASET" "$MODEL")"
  if [ -z "$B" ]; then
    echo "FATAL: no centralised batch size for ${DATASET}/${MODEL}."
    echo "       Run condor/centralized/centralized_grid.sub first, then"
    echo "       python3 analysis/pick_centralized_hparams.py --root centralized_v3 \\"
    echo "               --models spdnet eegnet eegnet_nonorm --emit-sh"
    echo "       and fill batch_of() in this script."
    return 1
  fi

  local AGG MODEL_ARGS=()
  model_args "$MODEL" "$DATASET" || return 1

  local OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/${PREFIX}${LR}/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${MODEL} ${SWEEP_ARM} lr=${LR} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} ${MODEL} ${SWEEP_ARM} lr=${LR} seed=${SEED}"
  echo "      B=${B} T=${ROUNDS} select=${SELECT} stop=${STOP}  $(date -Is)"

  # Commas or spaces both work.  HTCondor's `environment` separates variables on spaces,
  # so a space-separated list has to be quoted as SUBJECTS='1 2 3'; commas avoid the
  # quoting question entirely and are what the .sub uses.
  local SUBJ_ARG=()
  [ -n "$SUBJECTS" ] && SUBJ_ARG=(--subjects ${SUBJECTS//,/ })

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    "${SUBJ_ARG[@]}" \
    --subjects-per-client "$SPC" \
    --rounds "$ROUNDS" --local-epochs "$LOCAL_EPOCHS" --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --selection-metric "$SELECT" \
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
echo "=== v3 learning-rate sweep -> ${RESULTS_ROOT}   ${N} runs  $(date -Is) ==="
rc=0; i=0
while read -r D M LR S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$M" "$LR" "$S" || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc"
echo " then:  python3 analysis/pick_lr.py --root fl_final_v3 --arm ${SWEEP_ARM} \\"
echo "                --models ${MODELS} --emit-sh"
exit "$rc"
