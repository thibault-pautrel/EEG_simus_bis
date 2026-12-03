#!/bin/bash
# file: condor/dp_fed/federated_v3.sh
#
# THE v3 FEDERATED CAMPAIGN -- the trunk x head factorial.
# Output -> fl_final_v3/<dataset>/<model>/<arm>/<agg>/seed<S>/
#
# THE DESIGN.  Federation can share the representation, the decision rule, both, or
# neither.  The paper asks what each half contributes, so the campaign is that 2x2, plus
# one control:
#
#                        shared head              personal head
#     shared trunk       shared                   fedper        (FedPer)
#     personal trunk     localtrunk               local         (purely local)
#
#   shared      everything aggregated.  For EEGNet with BatchNorm the normalisation is
#               aggregated too, which is the ordinary federated treatment.
#   fedper      the classifier stays on the client; the trunk is aggregated.
#   localtrunk  the mirror image: the representation stays on the client and only the
#               classifier is aggregated.  This is the arm that isolates the trunk, since
#               the head is then the only thing federation provides.  Without it the
#               campaign can say what a personal head buys on a shared representation, and
#               what nothing shared buys, but not the converse -- which is the question in
#               the title.
#   local       no broadcast and no aggregation.  The upper bound the personalised arms
#               aim at, with a LEARNED trunk, not a frozen one.
#   shared_rnd  the trunk is pinned at its random initialisation and only the head trains.
#               The control that separates "having a representation" from "learning one":
#               whatever the shared arm gains over this is what training the trunk bought.
#
# ONE RATE FOR EVERY ARM, chosen once on the `shared` arm (condor/dp_fed/lr_sweep_v3.sh,
# then analysis/pick_lr.py).  Tuning each arm for itself would hand one of them an
# advantage the others do not get, and the trunk-versus-head comparison would be measuring
# the tuning rather than the split.  The one place this is arguable is the purely local
# arm, where nothing is averaged so the effective step is not diluted; if that arm comes
# out implausibly weak, re-check it with SWEEP_ARM=local before drawing any conclusion.
#
# MODELS.  Directory names that fix architecture AND normalisation scope:
#   spdnet         SPDNet, ProjAvg
#   eegnet         BatchNorm aggregated -- the standard federated treatment
#   eegnet_nonorm  no normalisation layer at all
#   eegnet_fedbn   BatchNorm kept local (FedBN).  Personalised normalisation, hence an
#                  ablation against `eegnet` and not a model in its own right.  Only the
#                  arms where it can differ are emitted: with a personal trunk the
#                  normalisation is part of that trunk, so `localtrunk` and `local` would
#                  be bit-for-bit the same runs as `eegnet` under two different names.
#
# MODES:
#   bash federated_v3.sh --list                              "DATASET MODEL ARM SEED"
#   bash federated_v3.sh <DATASET> <MODEL> <ARM> <SEED>      run exactly one
#
# COUNT with the defaults: 3 models x 5 arms x 4 datasets x 10 seeds = 600, plus
# eegnet_fedbn's 3 arms x 4 x 10 = 120, so 720 jobs.
set -uo pipefail

# Overridable so a partial campaign can be listed dataset by dataset.  Word splitting is
# what makes DATASETS="BNCI2014_001 Cho2017" work; the "${DATASETS[@]}" loop below is
# unchanged.
DATASETS=(${DATASETS:-Schirrmeister2017 BNCI2014_001 Cho2017 Weibo2014})
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
MODELS=${MODELS:-"spdnet eegnet eegnet_nonorm eegnet_fedbn"}
ARMS=${ARMS:-"shared fedper localtrunk local shared_rnd"}

SPC=1                      # one subject per client: 9 / 52 / 10 / 14 clients
LOCAL_EPOCHS=1             # fixed for the whole campaign, never swept

# Scarce-data regime.  CAP>0 keeps only CAP TRAINING trials per client -- validation and
# test untouched -- and writes under a `_capCAP` arm name so the full-data runs stay
# intact.  It stays subject-dependent, with no cold start, and asks whether the shared
# representation earns its keep once each client's own data is too thin to carry a model
# by itself.  Subsets are stratified by class and drawn from (seed, client index) alone,
# so every arm sees exactly the same trials.
CAP=${CAP:-0}
CAP_SUFFIX=""; [ "$CAP" -gt 0 ] && CAP_SUFFIX="_cap${CAP}"

# Data-fraction sweep.  FRACS="0.25 0.5 0.75" makes --list emit a 5th column, and each
# run keeps that fraction of its TRAINING trials under an `_fracNN` arm name.  Subsets are
# stratified and nested across fractions.  Exclusive with CAP.
FRACS=${FRACS:-}
if [ -n "$FRACS" ] && [ "$CAP" -gt 0 ]; then echo "FATAL: CAP and FRACS are exclusive"; exit 1; fi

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

# BATCH SIZE, from the centralised grid.  Same table as lr_sweep_v3.sh: keep the two in
# step, or the campaign runs at a batch size the rate was not selected for.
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

# LEARNING RATE, from analysis/pick_lr.py --root fl_final_v3 --emit-sh.
# Empty on purpose: a hard-coded fallback would let 720 jobs run at a rate nobody selected
# and the results would look perfectly normal.
lr_of() {
  local key="$1/$2"
  case "$key" in
    Schirrmeister2017/spdnet)        echo "0.001" ;;
    BNCI2014_001/spdnet)             echo "0.06" ;;
    Cho2017/spdnet)                  echo "0.001" ;;
    Weibo2014/spdnet)                echo "0.003" ;;
    Schirrmeister2017/eegnet)        echo "0.1" ;;
    BNCI2014_001/eegnet)             echo "0.01" ;;
    Cho2017/eegnet)                  echo "0.01" ;;
    Weibo2014/eegnet)                echo "0.003" ;;
    # Schirrmeister2017/eegnet_nonorm) echo "" ;;
    BNCI2014_001/eegnet_nonorm)      echo "0.01" ;;
    Cho2017/eegnet_nonorm)           echo "0.003" ;;
    Weibo2014/eegnet_nonorm)         echo "0.01" ;;
    PhysionetMI/spdnet)              echo "0.01" ;;
    PhysionetMI/eegnet)              echo "0.003" ;;
    BNCI2014_001/eegnet)             echo "0.01" ;;
    BNCI2014_001/eegnet_fedbn)       echo "0.003" ;;
    Weibo2014/eegnet_fedbn)          echo "0.003" ;;
    Cho2017/eegnet_fedbn)            echo "0.01" ;;
    *) echo "" ;;
  esac
}

# With a personal trunk the normalisation IS part of that trunk, so the FedBN ablation and
# the standard model describe the same run.  Emitting both would put identical numbers in
# the table under two names.
arm_applies() {                     # $1 = model, $2 = arm
  case "$1/$2" in
    eegnet_fedbn/localtrunk|eegnet_fedbn/local) return 1 ;;
  esac
  return 0
}

emit_combos() {
  local d m a s f
  for d in "${DATASETS[@]}"; do
    for m in ${MODELS}; do
      for a in ${ARMS}; do
        arm_applies "$m" "$a" || continue
        for s in "${SEEDS[@]}"; do
          if [ -n "$FRACS" ]; then
            for f in $FRACS; do echo "$d $m $a $s $f"; done
          else
            echo "$d $m $a $s"
          fi
        done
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
# lr_sweep_v3.sh.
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

# Arm name -> the flags that define it.  --local-fc-epoch-grid 0 means the head trains
# during the rounds and is NOT re-fitted afterwards: this is FedPer, not a probe.
arm_args() {                        # $1 = arm, $2 = model
  case "$1" in
    shared)     ARM_ARGS=() ;;
    fedper)     ARM_ARGS=(--local-fc --local-fc-mode trained --local-fc-epoch-grid 0)
                # SPDNet aggregates the BiMap only, so the trunk it shares is the
                # representation and nothing else.
                [ "$2" = spdnet ] && ARM_ARGS+=(--spdnet-federation-mode bimap_only) ;;
    localtrunk) ARM_ARGS=(--local-trunk) ;;
    local)      ARM_ARGS=(--local-only) ;;
    shared_rnd) ARM_ARGS=(--freeze-trunk) ;;
    *) echo "FATAL: bad arm '$1'"; return 1 ;;
  esac
  return 0
}

run_one() {
  local DATASET="$1" MODEL="$2" ARM="$3" SEED="$4" FRAC="${5:-}"

  arm_applies "$MODEL" "$ARM" || {
    echo "SKIP  ${DATASET} ${MODEL} ${ARM}: identical to the eegnet run of the same arm"
    return 0; }

  local LR B
  LR="$(lr_of "$DATASET" "$MODEL")"
  if [ -z "$LR" ]; then
    echo "FATAL: no learning rate for ${DATASET}/${MODEL}. Run"
    echo "       bash lr_sweep_v3.sh --list  (then the sub), then"
    echo "       python3 analysis/pick_lr.py --root fl_final_v3 --emit-sh"
    echo "       and fill lr_of() in this script."
    return 1
  fi
  B="$(batch_of "$DATASET" "$MODEL")"
  if [ -z "$B" ]; then
    echo "FATAL: no centralised batch size for ${DATASET}/${MODEL}. Run"
    echo "       condor/centralized/centralized_grid.sub, then"
    echo "       python3 analysis/pick_centralized_hparams.py --root centralized_v3 \\"
    echo "               --emit-sh  and fill batch_of() in this script."
    return 1
  fi

  local AGG MODEL_ARGS=() ARM_ARGS=() CAP_ARGS=()
  model_args "$MODEL" "$DATASET" || return 1
  arm_args "$ARM" "$MODEL"       || return 1

  if [ "$CAP" -gt 0 ]; then
    CAP_ARGS=(--max-train-per-client "$CAP")
    # The centralised batch would exceed a capped client; keep about four steps an epoch.
    local BC=$(( CAP / 4 )); [ "$BC" -lt 8 ] && BC=8
    [ "$BC" -lt "$B" ] && B="$BC"
  fi

  local SUFFIX="$CAP_SUFFIX" FRAC_ARGS=()
  if [ -n "$FRAC" ]; then
    [ "$CAP" -gt 0 ] && { echo "FATAL: CAP and FRAC are exclusive"; return 1; }
    SUFFIX="_frac$(awk -v f="$FRAC" 'BEGIN{printf "%d", f*100+0.5}')"
    FRAC_ARGS=(--train-fraction-per-client "$FRAC")
  fi

  local OUT="$RESULTS_ROOT/${DATASET}/${MODEL}/${ARM}${SUFFIX}/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${MODEL}/${ARM}${SUFFIX} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} ${MODEL}/${ARM}${SUFFIX} seed=${SEED}"
  echo "      B=${B} lr=${LR} spc=${SPC} T=${ROUNDS} select=${SELECT}  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --subjects-per-client "$SPC" \
    --rounds "$ROUNDS" --local-epochs "$LOCAL_EPOCHS" --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --selection-metric "$SELECT" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    --lr-plateau-patience "$PATIENCE" --lr-plateau-factor "$PLATEAU_FACTOR" \
    --early-stop-patience "$STOP" \
    "${MODEL_ARGS[@]}" "${ARM_ARGS[@]}" "${CAP_ARGS[@]}" "${FRAC_ARGS[@]}" \
    --experiment-name "v3_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 4 ] || [ "$#" -eq 5 ]; then run_one "$@"; exit $?; fi

N=$(emit_combos | wc -l)
echo "=== v3 campaign -> ${RESULTS_ROOT}   ${N} runs   T=${ROUNDS}  $(date -Is) ==="
rc=0; i=0
while read -r D M A S F; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$M" "$A" "$S" ${F:+"$F"} || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc"
exit "$rc"
