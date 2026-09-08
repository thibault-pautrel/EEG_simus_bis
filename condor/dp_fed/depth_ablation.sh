#!/bin/bash
# file: condor/dp_fed/depth_ablation.sh
#
# DOES DEPTH BUY ANYTHING IN AN SPD NETWORK?  Non-private, SPDNet only.
# Output -> fl_final/<dataset>/<armdir>/<tag>/projavg/seed<S>/
#
# THE QUESTION.  The campaign's headline is that a RANDOM BiMap plus a personalised probe
# matches the trained federated SPDNet.  The obvious objection is that the network has a
# SINGLE block, so of course one linear projection is nearly as good at random as learned;
# a deeper SPDNet would learn something.  This settles it -- and, because of a theoretical
# result, settles it with a built-in control.
#
# THE THEORY (Oswald & Massart, arXiv:2606.02490, Prop. 2 / Cor. 2).  ReEig is the
# identity on [eps, inf) and its image lies there, so after block 1 every eigenvalue is
# >= eps_1; by Poincare's separation theorem a semi-orthogonal congruence cannot leave the
# spectral interval, so the eigenvalues entering the second ReEig are still >= eps_1.  If
# eps_2 <= eps_1 the second ReEig is the identity and the two blocks collapse into one --
# ANALYTICALLY, not approximately.
#
# THE THREE ARMS.
#   d1      one block          the existing epsinf runs -- NOT re-run here.
#   d2flat  two blocks, eps_2 = eps_1     provably equivalent to d1.  The control: if it
#           does not match d1, something in the implementation is wrong, and the
#           comparison below cannot be trusted.
#   d2      two blocks, eps_2 > eps_1     the only configuration where depth can help.
#
# Reading:  d2flat == d1 validates the setup;  d2 - d1 is what depth is worth.
#
# HEADS.  fed (ordinary FL) and probe (head pinned, fitted after the last round), the two
# scopes the headline rests on.  Add fedper with HEADS if you want the third.
#
# THRESHOLDS come from condor/analysis/covariance_calibration.sh, which must have run
# first: eps_1 is the 15th percentile of the trace-normalised spectrum and eps_2 the same
# percentile of the post-block spectrum restricted to the eigenvalues left free by eps_1.
# Hard-coded fallbacks are deliberately ABSENT -- a wrong eps_2 silently reproduces d1.
#
# MODES:
#   bash depth_ablation.sh --list                          "DATASET DEPTH HEAD SEED"
#   bash depth_ablation.sh <DATASET> <DEPTH> <HEAD> <SEED>  run exactly one
#   bash depth_ablation.sh                                 loop all (interactive ONLY)
#
# 2 depths x 2 heads x 3 datasets x 10 seeds = 120 runs.
# The cheapest pass that answers the question:
#     DEPTHS="d2" HEADS="fed" bash depth_ablation.sh --list      # 30
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
DEPTHS=${DEPTHS:-"d2 d2flat"}
HEADS=${HEADS:-"fed probe"}

SCHED=cosine
LR_MIN=1e-4
FT_EPOCH_GRID=${FT_EPOCH_GRID:-"25,50,100,200"}
FT_SELECTION=${FT_SELECTION:-wd_and_epochs}
FT_WDS=${FT_WDS:-"0,1e-3,1e-1"}

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
CALIB_ROOT="$BASE/covariance_analysis"

#   dataset : spc  B   lr    h1  h2   T
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 6e-2 16 8  154" ;;
    Cho2017)      echo "2 32 1e-1 16 8  106" ;;
    Weibo2014)    echo "2 96 3e-2 20 10 172" ;;
    *) echo "" ;;
  esac
}

# eps_1 and eps_2 as calibrated, read from the analysis JSON.  No fallback on purpose.
read_eps() {
  CALIB="$CALIB_ROOT/$1/covariance_analysis.json" python3 - <<'PY'
import json, os, sys
p = os.environ["CALIB"]
if not os.path.exists(p):
    sys.exit(f"FATAL: {p} missing -- run condor/analysis/covariance_calibration.sh first")
r = json.load(open(p))["datasets"][0]
b = r.get("block2") or {}
e1, e2 = r.get("recommended_epsilon"), b.get("recommended_epsilon2")
if e1 is None or e2 is None:
    sys.exit("FATAL: the calibration has no epsilon_2 -- rerun it with --hidden-dim-block1")
if not e2 > e1:
    sys.exit(f"FATAL: eps_2={e2:g} <= eps_1={e1:g}: the second ReEig would be the "
             "identity and the two blocks would collapse into one.")
print(f"{e1:g} {e2:g}")
PY
}

emit_combos() {
  local d dep h s
  for d in "${DATASETS[@]}"; do
    for dep in ${DEPTHS}; do
      for h in ${HEADS}; do
        for s in "${SEEDS[@]}"; do echo "$d $dep $h $s"; done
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
  local DATASET="$1" DEPTH="$2" HEAD="$3" SEED="$4"

  local SPC B LR H1 H2 T
  read -r SPC B LR H1 H2 T <<< "$(cfg "$DATASET")"
  [ -z "${T:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  local E1 E2
  read -r E1 E2 <<< "$(read_eps "$DATASET")" || { echo "FATAL: calibration missing"; return 1; }
  [ -z "${E2:-}" ] && { echo "FATAL: could not read the calibrated thresholds"; return 1; }

  local EPS_ARGS DEPTH_TAG
  case "$DEPTH" in
    d2)     EPS_ARGS=(--epsilons "${E1},${E2}"); DEPTH_TAG=d2 ;;
    # eps_2 = eps_1: analytically equivalent to one block.  --allow-flat-epsilons is
    # required because the model refuses this schedule by default.
    d2flat) EPS_ARGS=(--epsilons "${E1},${E1}" --allow-flat-epsilons); DEPTH_TAG=d2flat ;;
    *) echo "FATAL: depth must be d2 | d2flat, got '$DEPTH'"; return 1 ;;
  esac

  local ARMDIR TAG HEAD_ARGS=()
  case "$HEAD" in
    fed)
      ARMDIR=spdnet; TAG="epsinf_${DEPTH_TAG}"
      ;;
    fedper)
      ARMDIR=spdnet_localfc; TAG="epsinf_${DEPTH_TAG}_headtrained"
      HEAD_ARGS=(--local-fc --local-fc-mode trained --local-fc-epoch-grid 0
                 --spdnet-federation-mode bimap_only)
      ;;
    probe)
      ARMDIR=spdnet_localfc; TAG="epsinf_${DEPTH_TAG}"
      HEAD_ARGS=(--local-fc --local-fc-mode frozen_init
                 --local-fc-epoch-grid "$FT_EPOCH_GRID"
                 --local-fc-selection "$FT_SELECTION"
                 --local-fc-weight-decays "$FT_WDS"
                 --spdnet-federation-mode bimap_only)
      ;;
    *) echo "FATAL: head must be fed | fedper | probe, got '$HEAD'"; return 1 ;;
  esac

  local OUT="$RESULTS_ROOT/${DATASET}/${ARMDIR}/${TAG}/projavg/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${ARMDIR}/${TAG} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} ${ARMDIR}/${TAG} (head=${HEAD}) seed=${SEED}  "
  echo "      ${H1},${H2}  eps=${EPS_ARGS[1]}  T=${T}  $(date -Is)"

  # NO DP flags: this is the non-private depth ablation.  --track-clipping records how
  # much each ReEig actually changes its input, so an inert nonlinearity is visible in
  # the log rather than inferred.
  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model spdnet --aggregation projavg \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    --hidden-dims "${H1},${H2}" "${EPS_ARGS[@]}" --track-clipping \
    "${HEAD_ARGS[@]}" \
    --experiment-name "depth_${DATASET}" \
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
echo " SPDNet depth ablation -> ${RESULTS_ROOT}   ${N} runs   $(date -Is)"
echo " depths=[${DEPTHS}]  heads=[${HEADS}]"
echo "=========================================================================="
rc=0; i=0
while read -r D DEP H S; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$D" "$DEP" "$H" "$S" || rc=$?
done < <(emit_combos)
echo "=========================================================================="
echo " DONE rc=$rc  $(date -Is)"
echo " d2flat vs d1 (epsinf)  : must match -- the collapse is analytic"
echo " d2     vs d1 (epsinf)  : what depth is actually worth"
echo "=========================================================================="
exit "$rc"
