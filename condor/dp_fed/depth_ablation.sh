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
#   d1       one block, eps calibrated on the INPUT covariance spectrum -- the existing
#            epsinf runs, NOT re-run here.  Measurement says that eps clamps 6.5% / 0.0% /
#            2.4% of the eigenvalues the ReEig actually sees on BNCI / Cho / Weibo: the
#            congruence removes the bottom tail before the threshold can act (Poincare
#            interlacing), so the whole campaign ran with an essentially INERT
#            nonlinearity -- a congruence followed by LogEig.
#   d1recal  one block, eps re-calibrated in the POST-CONGRUENCE frame, so the ReEig
#            really does rectify ~15%.  d1recal - d1 is what the nonlinearity is worth
#            when it is actually switched on.  If it is nothing, the SPD feature
#            extractor is a congruence whether or not ReEig fires -- a stronger statement
#            than "the nonlinearity never fires".
#   d1narrow one block straight to the FINAL width (d -> h2), eps re-calibrated.  This is
#            the correct control partner, and the reason it exists is worth stating.  With
#            eps_2 = eps_1 the second ReEig is the identity, so d2flat computes
#            W2^T g(W1^T X W1) W2 = W~^T g(W1^T X W1) W~ with W~ = W1 W2 semi-orthogonal:
#            the same CLASS of function as one block, but with output dimension h2, not
#            h1.  Comparing d2flat against d1recal (d -> h1) therefore compares two
#            different widths -- 36 features against 136 on BNCI -- and cannot be expected
#            to match.  d1narrow fixes the width, and only then is the collapse testable.
#   d2flat   two blocks, eps_2 = eps_1     provably equivalent to ONE BLOCK OF WIDTH h2,
#            i.e. to d1narrow.  If those two do not match, the implementation is wrong and
#            nothing else here can be read.
#   d2       two blocks, eps_2 > eps_1     the only schedule where depth can help.
#
# Reading:
#   d1recal  - d1        what the nonlinearity is worth once it fires
#   d2flat  == d1narrow  the analytic control -- same width, same function class
#   d2       - d1narrow  what depth is worth AT EQUAL FINAL WIDTH
#   d1narrow - d1recal   what the extra dimension reduction costs on its own, which is the
#                        confound d1narrow was added to remove.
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
# 4 depths x 2 heads x 3 datasets x 10 seeds = 240 runs.
#
# RUN THEM TO CONVERGENCE, as every other arm now is:
#     MULT=3 bash depth_ablation.sh --list > combos_depth_long.txt
# which writes under `epsinf_<depth>_long` and leaves the original runs untouched, so the
# truncated and converged versions can be compared -- the difference is itself an appendix
# line about how much the round budget was deciding.
# The pass that answers the depth question alone (120 runs):
#     MULT=3 HEADS="fed" bash depth_ablation.sh --list
# If the first three depths are already running, the missing control alone is 60 runs:
#     DEPTHS="d1narrow" bash depth_ablation.sh --list
# The cheapest self-contained pass (90 runs):
#     DEPTHS="d1recal d1narrow d2" HEADS="fed" bash depth_ablation.sh --list
set -uo pipefail

DATASETS=(BNCI2014_001 Cho2017 Weibo2014)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)
DEPTHS=${DEPTHS:-"d1recal d1narrow d2 d2flat"}
HEADS=${HEADS:-"fed probe"}
# Round budget multiplier.  MULT>1 writes under a `_long` tag and leaves the original runs
# alone.  It exists because the depth cells inherited $T$ from the centralised convergence
# epoch, like every other arm, and the convergence check shows the SPDNet cells were still
# improving when they stopped.  Reporting a truncated deep model would invite the one
# objection that matters here -- that two blocks bought nothing only because they were not
# trained long enough, deeper models being slower to converge.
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
# The POST-CONGRUENCE eps_1, not the input-frame one: when the BiMap reduces dimension
# the congruence already removes the bottom tail (Poincare interlacing), so a threshold
# calibrated on the input covariances clamps almost nothing and the ReEig is inert.
e1, e2 = b.get("recommended_epsilon1_post"), b.get("recommended_epsilon2")
if e1 is None or e2 is None:
    sys.exit("FATAL: the calibration has no post-congruence thresholds -- rerun "
             "covariance_calibration.sh with the patched analyze_covariances.py")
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

  local EPS_ARGS DEPTH_TAG DIMS="${H1},${H2}"
  case "$DEPTH" in
    # One block at the RE-CALIBRATED threshold: same architecture as the existing epsinf
    # runs, only the ReEig floor differs, so the difference isolates the nonlinearity.
    d1recal) EPS_ARGS=(--epsilons "${E1}"); DEPTH_TAG=d1recal; DIMS="${H1}" ;;
    # One block straight to the FINAL width: the width-matched partner of d2flat, without
    # which the collapse cannot be tested (d2flat outputs h2 features, d1recal h1).
    d1narrow) EPS_ARGS=(--epsilons "${E1}"); DEPTH_TAG=d1narrow; DIMS="${H2}" ;;
    d2)     EPS_ARGS=(--epsilons "${E1},${E2}"); DEPTH_TAG=d2 ;;
    # eps_2 = eps_1: analytically equivalent to one block.  --allow-flat-epsilons is
    # required because the model refuses this schedule by default.
    d2flat) EPS_ARGS=(--epsilons "${E1},${E1}" --allow-flat-epsilons); DEPTH_TAG=d2flat ;;
    *) echo "FATAL: depth must be d1recal | d1narrow | d2 | d2flat, got '$DEPTH'"
       return 1 ;;
  esac

  local ARMDIR TAG HEAD_ARGS=()
  case "$HEAD" in
    fed)
      ARMDIR=spdnet; TAG="epsinf_${DEPTH_TAG}${SUFFIX}"
      ;;
    fedper)
      ARMDIR=spdnet_localfc; TAG="epsinf_${DEPTH_TAG}_headtrained${SUFFIX}"
      HEAD_ARGS=(--local-fc --local-fc-mode trained --local-fc-epoch-grid 0
                 --spdnet-federation-mode bimap_only)
      ;;
    probe)
      ARMDIR=spdnet_localfc; TAG="epsinf_${DEPTH_TAG}${SUFFIX}"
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
  local TL=$(( T * MULT ))
  echo "RUN   ${DATASET} ${ARMDIR}/${TAG} (head=${HEAD}) seed=${SEED}  "
  echo "      dims=${DIMS}  eps=${EPS_ARGS[1]}  T=${TL} (=${MULT}x${T})  $(date -Is)"

  # NO DP flags: this is the non-private depth ablation.  --track-clipping records how
  # much each ReEig actually changes its input, so an inert nonlinearity is visible in
  # the log rather than inferred.
  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model spdnet --aggregation projavg \
    --subjects-per-client "$SPC" \
    --rounds "$TL" --local-epochs 1 --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    --hidden-dims "$DIMS" "${EPS_ARGS[@]}" --track-clipping \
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
echo " d1recal  vs d1 (epsinf) : what the ReEig nonlinearity is worth once it fires"
echo " d2flat   vs d1narrow    : must match -- the collapse is analytic, at equal width"
echo " d2       vs d1narrow    : what depth is worth at equal final width"
echo " d1narrow vs d1recal     : the cost of the extra dimension reduction alone"
echo "=========================================================================="
exit "$rc"
