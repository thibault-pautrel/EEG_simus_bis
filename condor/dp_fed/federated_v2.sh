#!/bin/bash
# file: condor/dp_fed/federated_v2.sh
#
# THE v2 FEDERATED CAMPAIGN -- factorial and depth ablation, in one script.
# Output -> fl_final_v2/<dataset>/<armdir>/<tag>/<agg>/seed<S>/
#
# WHAT CHANGES FROM v1, AND WHY EACH CHANGE.
#   one subject per client   9 / 52 / 10 clients instead of 3 / 26 / 5.  Three clients is
#                            not federated learning in any meaningful sense, and a
#                            reviewer will say so.
#   centralised batch sizes  SPDNet 24 / 32 / 16, EEGNet 64 / 32 / 64, taken from the
#                            centralised table.  Federated and centralised runs then
#                            differ in the federation and in nothing else.
#   re-selected rate         the v1 rates came from a grid search run UNDER DP at
#                            eps = 20; that inheritance is indefensible in a non-private
#                            paper.  LR comes from lr_sweep.sh + pick_lr.py, chosen on
#                            validation for the learned-trunk shared-head arm and then
#                            INHERITED by every other arm, so no arm is tuned for itself.
#   full participation       every client every round.
#   centralised schedule     plateau halving plus early stopping on validation, and a
#                            budget of 500 rounds, exactly as centralised.  v1 carried the
#                            centralised EPOCH COUNT over as a round budget, which does not
#                            transfer -- one round with one local epoch is not one
#                            centralised epoch -- and left most cells still improving.
#   no DP anywhere.
#
# THE RATE IS NOT SWEPT PER ARM ON PURPOSE.  Tuning each arm separately would give the
# learned trunk an advantage the random one does not get, which is exactly the comparison
# the paper rests on.  One rate, chosen once, for all.
#
# ARMS.  Factorial: shared / fedper, crossed with a learned or frozen trunk, plus
# two purely local arms (no broadcast, no aggregation) that give the upper bound the
# personalised arms are trying to reach.  With one subject per client the per-client
# tangent baseline jumped from 61.6 to 71.2 on BNCI2014-001, so that bound has to be
# measured with a learned BiMap too -- otherwise the only local reference in the paper is
# one without a representation at all, and the comparison says nothing about the BiMap.
# Depth (SPDNet only): d1recal, d1narrow, d2, d2flat, crossed with the three head modes.
#
# MODES:
#   bash federated_v2.sh --list                              "DATASET MODEL ARM SEED"
#   bash federated_v2.sh <DATASET> <MODEL> <ARM> <SEED>      run exactly one
#
# COUNTS:  GROUP=factorial  2 models x 6 arms x 3 datasets x 10 seeds = 360
#          GROUP=depth      1 model  x 8 arms x 3 datasets x 10 seeds = 240
set -uo pipefail

DATASETS=(Schirrmeister2017 BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
GROUP=${GROUP:-factorial}

# The probe arms are NOT in the defaults.  They stay implemented, and can be re-enabled
# with ARMS="...", but they are out of the paper: their per-round accuracy is measured
# through a pinned random head, so they cannot be drawn on the same learning-curve axes as
# shared and FedPer, and `probe_rnd` trains nothing at all.  What is lost is the split
# between "having a personalised head" and "letting the representation adapt to it"; the
# random-trunk arms already isolate representation learning, which is the question the
# paper asks.
FACT_ARMS=${ARMS:-"shared fedper shared_rnd fedper_rnd local local_rnd"}
DEPTH_ARMS=${DEPTH_ARMS:-"d1recal_fed d1narrow_fed d2_fed d2flat_fed \
            d1recal_fedper d1narrow_fedper d2_fedper d2flat_fedper"}

SPC=1
# Scarce-data regime.  CAP>0 keeps only CAP TRAINING trials per client -- validation and
# test untouched -- and writes under a `_capCAP` tag so the full-data runs stay intact.
# This is the variable the paper is missing: it stays subject-dependent, with no cold
# start, and asks whether the shared representation earns its keep once each client's own
# data is too thin to carry a model by itself.  Subsets are stratified by class and drawn
# from (seed, client index) alone, so every arm and the tangent reference see exactly the
# same trials.
CAP=${CAP:-0}
CAP_SUFFIX=""; [ "$CAP" -gt 0 ] && CAP_SUFFIX="_cap${CAP}"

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
FT_EPOCH_GRID=${FT_EPOCH_GRID:-"25,50,100,200"}
FT_SELECTION=${FT_SELECTION:-wd_and_epochs}
FT_WDS=${FT_WDS:-"0,1e-3,1e-1"}

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
RESULTS_ROOT="$BASE/fl_final_v2"
CALIB_ROOT="$BASE/covariance_analysis"

#   dataset : B_spd  d  reeig  T_spd  B_eeg  T_eeg     (centralised table)
cfg() {
  case "$1" in
    BNCI2014_001) echo "24 16 8e-5 154 64 236" ;;
    Cho2017)      echo "32 16 6e-5 106 32 207" ;;
    Weibo2014)    echo "16 20 2e-5 172 64 202" ;;
    Schirrmeister2017) echo "32 16 4e-6 154 64 236" ;;
    *) echo "" ;;
  esac
}

# FILL THESE IN from `python3 analysis/pick_lr.py --root fl_final_v2 --emit-sh`.
# Left empty on purpose: a hard-coded fallback would let the campaign run at a rate nobody
# selected, and the result would look normal.
lr_of() {
  case "$1/$2" in
    # From analysis/pick_lr.py on the v2 sweep, selected on validation accuracy for the
    # learned-trunk shared-head arm and inherited by every other arm.
    # BNCI2014_001/spdnet was at the LOWER EDGE of the grid and every rate scored within
    # two points of every other, so it was re-swept downwards; fill it from that second
    # sweep before running anything.
    Schirrmeister2017/spdnet) echo "0.003" ;;
    Schirrmeister2017/eegnet) echo "0.01" ;;
    BNCI2014_001/spdnet) echo "0.003" ;;
    Cho2017/spdnet)      echo "0.06" ;;
    Weibo2014/spdnet)    echo "0.03" ;;
    BNCI2014_001/eegnet) echo "0.01" ;;
    Cho2017/eegnet)      echo "0.01" ;;
    Weibo2014/eegnet)    echo "0.01" ;;
    *) echo "" ;;
  esac
}

# Rate for the PURELY LOCAL arms, from `pick_lr.py --arm local`.  Separate on purpose:
# without averaging the effective step is not diluted, so the federated rate would
# mis-tune the very bound the personalised federated arms are measured against -- and the
# paper's conclusion would turn on an artefact.
lr_local_of() {
  case "$1/$2" in
    Schirrmeister2017/spdnet) echo "0.003" ;;
    Schirrmeister2017/eegnet) echo "0.003" ;;
    BNCI2014_001/spdnet) echo "0.01"  ;;
    Cho2017/spdnet)      echo "0.003" ;;
    Weibo2014/spdnet)    echo "0.003" ;;
    BNCI2014_001/eegnet) echo "0.01"  ;;
    Cho2017/eegnet)      echo "0.003" ;;
    Weibo2014/eegnet)    echo "0.003" ;;
    *) echo "" ;;
  esac
}

# eps_1 and eps_2 for the depth arms, from the covariance calibration.
read_eps() {
  CALIB="$CALIB_ROOT/$1/covariance_analysis.json" python3 - <<'PY'
import json, os, sys
p = os.environ["CALIB"]
if not os.path.exists(p):
    sys.exit(f"FATAL: {p} missing -- run condor/analysis/covariance_calibration.sh first")
r = json.load(open(p))["datasets"][0]; b = r.get("block2") or {}
e1, e2 = b.get("recommended_epsilon1_post"), b.get("recommended_epsilon2")
if e1 is None or e2 is None:
    sys.exit("FATAL: calibration has no post-congruence thresholds")
if not e2 > e1:
    sys.exit(f"FATAL: eps_2={e2:g} <= eps_1={e1:g}: the second ReEig would be the identity")
print(f"{e1:g} {e2:g}")
PY
}

emit_combos() {
  local d m a s arms models
  if [ "$GROUP" = depth ]; then models="spdnet"; arms="$DEPTH_ARMS";
  else models="spdnet eegnet"; arms="$FACT_ARMS"; fi
  for d in "${DATASETS[@]}"; do
    for m in $models; do
      for a in $arms; do
        for s in "${SEEDS[@]}"; do echo "$d $m $a $s"; done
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
  local DATASET="$1" MODEL="$2" ARM="$3" SEED="$4"

  local LR SWEEP_KIND
  case "$ARM" in
    local|local_rnd) LR=$(lr_local_of "$DATASET" "$MODEL"); SWEEP_KIND=local ;;
    *)               LR=$(lr_of       "$DATASET" "$MODEL"); SWEEP_KIND=shared ;;
  esac
  if [ -z "$LR" ]; then
    echo "FATAL: no ${SWEEP_KIND} learning rate for $DATASET/$MODEL. Run"
    echo "       SWEEP_ARM=${SWEEP_KIND} bash lr_sweep.sh --list  (then the sub), then"
    echo "       python3 analysis/pick_lr.py --root fl_final_v2 --arm ${SWEEP_KIND} --emit-sh"
    echo "       and fill the matching case block in this script."
    return 1
  fi

  local BS D REEIG TS BE TE
  read -r BS D REEIG TS BE TE <<< "$(cfg "$DATASET")"
  [ -z "${TE:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  local AGG B T MODEL_ARGS
  if [ "$MODEL" = spdnet ]; then
    AGG=projavg; B="$BS"; T="$ROUNDS"
    MODEL_ARGS=(--model spdnet --aggregation projavg --hidden-dim "$D" --epsilon "$REEIG")
  else
    AGG=fedavg;  B="$BE"; T="$ROUNDS"
    MODEL_ARGS=(--model eegnet --aggregation fedavg)
  fi
  local TL="$T"
  local CAP_ARGS=()
  if [ "$CAP" -gt 0 ]; then
    CAP_ARGS=(--max-train-per-client "$CAP")
    # The centralised batch would exceed a capped client; keep about four steps an epoch.
    local BC=$(( CAP / 4 )); [ "$BC" -lt 8 ] && BC=8
    [ "$BC" -lt "$B" ] && B="$BC"
  fi

  local ARMDIR TAG TRUNK_ARGS=() HEAD_ARGS=() DEPTH_ARGS=()

  head_args() {   # $1 = fed | fedper | probe
    case "$1" in
      fed)    HEAD_ARGS=() ;;
      fedper) HEAD_ARGS=(--local-fc --local-fc-mode trained --local-fc-epoch-grid 0) ;;
      probe)  HEAD_ARGS=(--local-fc --local-fc-mode frozen_init
                         --local-fc-epoch-grid "$FT_EPOCH_GRID"
                         --local-fc-selection "$FT_SELECTION"
                         --local-fc-weight-decays "$FT_WDS") ;;
    esac
    [ "$MODEL" = spdnet ] && [ "${#HEAD_ARGS[@]}" -gt 0 ] && \
      HEAD_ARGS+=(--spdnet-federation-mode bimap_only)
    case "$1" in
      fed)    ARMDIR="$MODEL" ;;
      *)      ARMDIR="${MODEL}_localfc" ;;
    esac
  }

  if [ "$GROUP" = depth ]; then
    local DEPTH="${ARM%%_*}" HEAD="${ARM##*_}"
    local E1 E2; read -r E1 E2 <<< "$(read_eps "$DATASET")" || return 1
    [ -z "${E2:-}" ] && { echo "FATAL: calibration missing"; return 1; }
    local H2=$(( D / 2 ))
    case "$DEPTH" in
      d1recal)  DEPTH_ARGS=(--hidden-dims "$D"       --epsilons "$E1") ;;
      d1narrow) DEPTH_ARGS=(--hidden-dims "$H2"      --epsilons "$E1") ;;
      d2)       DEPTH_ARGS=(--hidden-dims "${D},${H2}" --epsilons "${E1},${E2}") ;;
      d2flat)   DEPTH_ARGS=(--hidden-dims "${D},${H2}" --epsilons "${E1},${E1}"
                            --allow-flat-epsilons) ;;
      *) echo "FATAL: bad depth '$DEPTH'"; return 1 ;;
    esac
    head_args "$HEAD"
    TAG="epsinf_${DEPTH}"
    [ "$HEAD" = fedper ] && TAG="epsinf_${DEPTH}_headtrained"
  else
    case "$ARM" in
      shared)     head_args fed;    TAG=epsinf ;;
      fedper)     head_args fedper; TAG=epsinf_headtrained ;;
      probe)      head_args probe;  TAG=epsinf ;;
      shared_rnd) head_args fed;    TAG=rndtrunk;             TRUNK_ARGS=(--freeze-trunk) ;;
      fedper_rnd) head_args fedper; TAG=rndtrunk_headtrained; TRUNK_ARGS=(--freeze-trunk) ;;
      probe_rnd)  head_args probe;  TAG=rndtrunk;             TRUNK_ARGS=(--freeze-trunk)
                  TL=1 ;;   # nothing trains during the rounds; the horizon is irrelevant
      # Purely local: no broadcast, no aggregation. NOT a federated arm -- the upper
      # bound the personalised arms aim at, and the learned-representation counterpart
      # of the per-client tangent baseline. `local_rnd` isolates what the BiMap
      # contributes once federation is out of the picture entirely.
      local)      head_args fed;    TAG=localonly;            TRUNK_ARGS=(--local-only) ;;
      local_rnd)  head_args fed;    TAG=localonly_rndtrunk
                  TRUNK_ARGS=(--local-only --freeze-trunk) ;;
      *) echo "FATAL: bad arm '$ARM'"; return 1 ;;
    esac
  fi

  TAG="${TAG}${CAP_SUFFIX}"
  local OUT="$RESULTS_ROOT/${DATASET}/${ARMDIR}/${TAG}/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${ARMDIR}/${TAG} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} ${ARMDIR}/${TAG} arm=${ARM} seed=${SEED}"
  echo "      B=${B} lr=${LR} spc=${SPC} T=${TL}  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --subjects-per-client "$SPC" \
    --rounds "$TL" --local-epochs 1 --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    --lr-plateau-patience "$PATIENCE" --lr-plateau-factor "$PLATEAU_FACTOR" \
    --early-stop-patience "$STOP" \
    "${MODEL_ARGS[@]}" "${DEPTH_ARGS[@]}" "${TRUNK_ARGS[@]}" "${HEAD_ARGS[@]}" \
    "${CAP_ARGS[@]}" \
    --experiment-name "v2_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 4 ]; then run_one "$1" "$2" "$3" "$4"; exit $?; fi

N=$(emit_combos | wc -l)
echo "=== v2 ${GROUP} -> ${RESULTS_ROOT}   ${N} runs   rounds=${ROUNDS}  $(date -Is) ==="
rc=0; i=0
while read -r D M A S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$M" "$A" "$S" || rc=$?
done < <(emit_combos)
echo "DONE rc=$rc"
echo " then:  python3 analysis/check_convergence.py --root fl_final_v2"
exit "$rc"
