#!/bin/bash
# file: condor/dp_fed/calibration_size.sh
#
# DOES FEDERATION EARN ITS KEEP WHEN CALIBRATION DATA IS SCARCE?
# Output -> fl_final/<dataset>/<armdir>/cap<CAP>/<agg>/seed<S>/
#
# THE OBJECTION THIS ANSWERS.  Our main results show a per-subject classifier trained
# alone, with no communication, matching or beating every federated configuration.  Read
# naively that says federation is useless.  It does not: every subject here contributes on
# the order of a thousand labelled trials, which is far more than a deployed BCI ever
# collects.  A new user gives a calibration session of a few dozen trials, and it is
# exactly there that pooling other subjects' data through a shared trunk is supposed to
# pay off.
#
# THE EXPERIMENT.  Keep only CAP training trials per client -- validation and test
# untouched, so accuracies stay comparable with the full-data runs -- and re-run the arms
# that matter, including the local reference.  If the federated arms overtake the local
# one as CAP shrinks, federation is vindicated in the regime it was designed for and the
# main result becomes a statement about data-rich benchmarks rather than about FL.  If
# they do not, that is a much stronger negative result and it should be reported as such.
#
# THE SUBSETS ARE SHARED ACROSS ARMS.  federated/subsample.py draws them from (seed,
# client index) alone, so a federated arm and the tangent reference at the same seed are
# fitted on exactly the same trials.  Without that the comparison would be worthless.
#
# ARMS (SPDNet only; the SPD block is what the paper is about):
#   shared      trunk learned, head aggregated -- standard FL
#   fedper      trunk learned, head local and trained every round
#   shared_rnd  trunk frozen at a random initialisation, head aggregated
#   fedper_rnd  trunk frozen, head local and trained every round
#   tangent     no network, no communication: per-subject tangent-space classifier
#               -- the local reference, and the one the others have to beat
#
# BATCH SIZE.  The usual batch (96 or 32) exceeds a 50-trial client, so the batch is
# capped at CAP/4 with a floor of 8.  Stated here because it is a real protocol change,
# not an implementation detail: the arms at CAP are compared to each other, not to the
# full-data numbers.
#
# MODES:
#   bash calibration_size.sh --list                        "DATASET CAP ARM SEED"
#   bash calibration_size.sh <DATASET> <CAP> <ARM> <SEED>   run exactly one
#   bash calibration_size.sh                               loop all (interactive ONLY)
#
# DEFAULT RUN COUNT: 2 caps x 3 arms x 3 datasets x 10 seeds = 180.
#
# RUN THEM TO CONVERGENCE, as every other arm now is:
#     MULT=5 bash calibration_size.sh --list > combos_cap_long.txt
# The federated arms then go under `cap<CAP>_long`; the tangent reference keeps its
# un-suffixed path and is skipped, since it has no rounds to extend.
#
# The cheapest pass that answers the question (60 runs):
#     CAPS="50" ARMS="shared fedper tangent" bash calibration_size.sh --list
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
CAPS=${CAPS:-"50 100"}
ARMS=${ARMS:-"shared fedper tangent"}
# Round budget multiplier.  MULT>1 writes the federated arms under a `_long` tag and
# leaves the first pass alone.  It is not optional here: capping a client at 50 trials
# also caps the batch at 12, so a round performs four optimisation steps instead of
# fourteen and the federated arms receive roughly three times fewer steps than in the
# full-data runs -- while the local reference is a convex fit run to convergence.  Without
# it the comparison is biased AGAINST federation, which is the opposite of the error we
# are trying to avoid.  The measured tail slopes at MULT=1 reach 3.17 points per ten
# rounds, so 3 is a floor and 5 is safer.
MULT=${MULT:-1}
# The suffix encodes the multiplier, so successive budgets live side by side:
# MULT=3 -> _long, MULT=9 -> _x9, and so on.  That is what turns the convergence question
# into something finite: rather than chase an absolute slope that halves every time the
# budget triples, we show that tripling the budget twice leaves every conclusion
# unchanged.  A reviewer can check that claim; an arbitrary tolerance they cannot.
SUFFIX=""
[ "$MULT" -eq 3 ] && SUFFIX="_long"
[ "$MULT" -gt 1 ] && [ "$MULT" -ne 3 ] && SUFFIX="_x${MULT}"

SCHED=cosine
LR_MIN=1e-4
FT_EPOCH_GRID=${FT_EPOCH_GRID:-"25,50,100,200"}
FT_SELECTION=${FT_SELECTION:-wd_and_epochs}
FT_WDS=${FT_WDS:-"0,1e-3,1e-1"}

BASE=/uds_data/listic/thibaultp/EEG_simus_bis

#   dataset : spc  lr    h  reeig  T
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 6e-2 16 8e-5 154" ;;
    Cho2017)      echo "2 1e-1 16 6e-5 106" ;;
    Weibo2014)    echo "2 3e-2 20 2e-5 172" ;;
    *) echo "" ;;
  esac
}

emit_combos() {
  local d cap arm s
  for d in "${DATASETS[@]}"; do
    for cap in ${CAPS}; do
      for arm in ${ARMS}; do
        for s in "${SEEDS[@]}"; do echo "$d $cap $arm $s"; done
      done
    done
  done
}

if [ "${1:-}" = "--list" ]; then
  emit_combos
  exit 0
fi

# --- environment ------------------------------------------------------------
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

run_one() {
  local DATASET="$1" CAP="$2" ARM="$3" SEED="$4"

  local SPC LR H REEIG T
  read -r SPC LR H REEIG T <<< "$(cfg "$DATASET")"
  [ -z "${T:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  # The usual batch exceeds a capped client; keep roughly four steps per epoch.
  local B=$(( CAP / 4 )); [ "$B" -lt 8 ] && B=8

  # ---- the local reference: no network, no communication -------------------
  # No SUFFIX here on purpose: the tangent fit has no notion of a round, so extending the
  # budget cannot change it.  It keeps writing to the un-suffixed path, which means a
  # MULT>1 pass finds it already there and skips it instead of recomputing the same
  # numbers into a second directory.
  if [ "$ARM" = tangent ]; then
    local OUT="$RESULTS_ROOT/${DATASET}/tangent_raw/cap${CAP}/seed${SEED}"
    mkdir -p "$OUT"
    if [ -z "${FORCE:-}" ] && [ -f "$OUT/tangent.json" ]; then
      echo "SKIP  ${DATASET} tangent cap=${CAP} seed=${SEED}"; return 0
    fi
    echo "RUN   ${DATASET} tangent cap=${CAP} seed=${SEED}  $(date -Is)"
    python3 analysis/tangent_baseline.py \
      --dataset "$DATASET" --seed "$SEED" --no-standardize \
      --max-train-per-client "$CAP" \
      --out "$OUT/tangent.json" > "$OUT/run.log" 2>&1
    local rc=$?
    echo "      done rc=$rc  $(date -Is)"
    [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
    return $rc
  fi

  # ---- the federated arms --------------------------------------------------
  local ARMDIR HEAD_ARGS=() TRUNK_ARGS=()
  case "$ARM" in
    shared)     ARMDIR=spdnet ;;
    shared_rnd) ARMDIR=spdnet_rnd;      TRUNK_ARGS=(--freeze-trunk) ;;
    fedper)     ARMDIR=spdnet_localfc
                HEAD_ARGS=(--local-fc --local-fc-mode trained
                           --local-fc-epoch-grid 0
                           --spdnet-federation-mode bimap_only) ;;
    fedper_rnd) ARMDIR=spdnet_localfc_rnd; TRUNK_ARGS=(--freeze-trunk)
                HEAD_ARGS=(--local-fc --local-fc-mode trained
                           --local-fc-epoch-grid 0
                           --spdnet-federation-mode bimap_only) ;;
    probe)      ARMDIR=spdnet_localfc_probe
                HEAD_ARGS=(--local-fc --local-fc-mode frozen_init
                           --local-fc-epoch-grid "$FT_EPOCH_GRID"
                           --local-fc-selection "$FT_SELECTION"
                           --local-fc-weight-decays "$FT_WDS"
                           --spdnet-federation-mode bimap_only) ;;
    *) echo "FATAL: arm must be shared | fedper | shared_rnd | fedper_rnd | probe | tangent, got '$ARM'"
       return 1 ;;
  esac

  local TL=$(( T * MULT ))
  local OUT="$RESULTS_ROOT/${DATASET}/${ARMDIR}/cap${CAP}${SUFFIX}/projavg/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${ARMDIR} cap=${CAP}${SUFFIX} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} ${ARMDIR} cap=${CAP}${SUFFIX} seed=${SEED}  B=${B} "
  echo "      T=${TL} (=${MULT}x${T})  $(date -Is)"

  # No DP flags: this is the non-private scarce-calibration study.
  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model spdnet --aggregation projavg \
    --subjects-per-client "$SPC" \
    --rounds "$TL" --local-epochs 1 --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --hidden-dim "$H" --epsilon "$REEIG" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    --max-train-per-client "$CAP" \
    "${TRUNK_ARGS[@]}" "${HEAD_ARGS[@]}" \
    --experiment-name "cap${CAP}${SUFFIX}_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 4 ]; then
  run_one "$1" "$2" "$3" "$4"
  exit $?
fi

N=$(emit_combos | wc -l)
echo "=========================================================================="
echo " scarce-calibration study -> ${RESULTS_ROOT}   ${N} runs   $(date -Is)"
echo " caps=[${CAPS}]  arms=[${ARMS}]  datasets=[${DATASETS[*]}]"
echo "=========================================================================="
rc=0; i=0
while read -r D CAP ARM S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$CAP" "$ARM" "$S" || rc=$?
done < <(emit_combos)
echo "=========================================================================="
echo " DONE rc=$rc  $(date -Is)"
echo " check the slopes first:  python3 analysis/check_convergence.py --cap"
echo " compare, per dataset and cap: shared / fedper against tangent."
echo " if the federated arms overtake tangent as the cap shrinks, federation is"
echo " vindicated in the regime it was designed for."
echo "=========================================================================="
exit "$rc"
