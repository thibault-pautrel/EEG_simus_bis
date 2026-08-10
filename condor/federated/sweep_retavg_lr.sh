#!/bin/bash
# file: condor/federated/sweep_retavg_lr.sh
#
# LEARNING-RATE SWEEP FOR retavg -- find, per dataset, the largest lr at which the
# inverse polar retraction stays inside its domain.
# Output -> fl_sweep_retavg/<dataset>/<mode>/lr<LR>/seed<S>/
#
# WHY.  retavg (PriRFed Eq. 8) lifts each client by R_{W_t}^{-1}(W_i), which solves
# M S + S M^T = 2I with M = W_t^T W_i.  The unique SPD solution exists IFF M + M^T is
# positive definite, i.e. iff every principal angle between the global point and the
# client point is below 90 degrees.  A client that drifts past that during its local
# epoch is outside the neighbourhood on which the polar retraction is invertible, and
# geometry/stiefel.inverse_polar_retraction raises.  Observed at the settled configs:
#
#     BNCI2014_001  lr=6e-2   FAILS at round 1   (min eig -2.03e-02)
#     Cho2017       lr=1e-1   FAILS at round 1   (min eig -3.35e-01)
#     Weibo2014     lr=3e-2   succeeds under DP, FAILS at epsinf
#
# Note the Weibo pattern: clipping at C=1 BOUNDS the local update, so the DP runs drift
# LESS than the non-private ones.  epsinf is therefore the HARDER case, which is why
# this sweep covers it -- an lr chosen on the eps=20 runs alone could still fail on the
# ceiling and leave the curve without a top anchor.
#
# The settled learning rates were tuned for SPDNet as a model, shared across all three
# aggregation rules.  That is precisely the "tuned for our method, baseline run at our
# settings" objection a reviewer raises.  Retuning lr FOR retavg gives PriRFed its own
# best configuration and needs no fallback, no hybrid, and no asterisk.
#
# NO FALLBACK IS USED.  --retavg-on-domain-error defaults to 'raise', and this script
# does not override it: a configuration where the rule is undefined must fail loudly and
# be recorded as a failure, not silently become rlavg.  A missing fl_results.json IS the
# measurement.
#
# COST.  A failing run dies in round 1, in seconds.  Only the well-posed cells cost a
# full training run, so the effective cost is far below the nominal job count.
#
# GRID (default): 6 lr x 2 modes x 3 seeds x 3 datasets = 108 jobs.
#
# EVERYTHING IS ENV-OVERRIDABLE -- DATASETS, MODES, LRS, SEEDS -- and the override must
# be on the --list call, since condor never sees it:
#     DATASETS="Weibo2014" MODES="inf dp0 20.0 10.0 5.0" LRS="1e-2" \
#       SEEDS="7 42 123 400 800 1200 1600 2000 2400 2800" \
#       bash sweep_retavg_lr.sh --list > combos_retlr.txt
#
# WHY YOU WOULD DO THAT.  A 3-seed, 2-mode screen is NOT sufficient. Weibo2014 at 2e-2
# passed 3/3 in both swept modes and then lost 5 of 50 in the final campaign -- 3 seeds
# at epsinf and 2 at epsinf_dp0, a mode the default grid never tests. The domain boundary
# is stochastic in the seed, so the only reliable screen runs the SAME 10 seeds and the
# SAME 5 modes the final curve will use. That is 50 cells per lr, but a domain failure
# dies in round 1, so only the surviving lr costs real compute.
#
# STRATEGY for a full screen: go one lr at a time, DESCENDING, and stop at the first that
# reports SAFE. Anything lower is wasted compute.
#
# MODES:
#   bash sweep_retavg_lr.sh --list                          "DATASET MODE LR SEED"
#   bash sweep_retavg_lr.sh <DATASET> <MODE> <LR> <SEED>    run exactly one
#   bash sweep_retavg_lr.sh --report                        survival + accuracy table
#   bash sweep_retavg_lr.sh                                 loop all (interactive ONLY)
#
#   CONDOR (this is a SWEEP, so it lives in condor/federated/; the clean runs it feeds
#   -- real_retavg.sh -- live in condor/dp_fed/):
#     cd /uds_data/listic/thibaultp/EEG_simus_bis/condor/federated
#     bash sweep_retavg_lr.sh --list > combos_retlr.txt
#     condor_submit sweep_retavg_lr.sub
#     bash sweep_retavg_lr.sh --report
set -uo pipefail

DATASETS=${DATASETS:-"BNCI2014_001 Cho2017 Weibo2014"}
SEEDS=${SEEDS:-"7 42 123"}
# 'inf' = true non-DP; 'dp0' = DP mechanism at sigma=0; anything else = that epsilon.
# The FINAL curve uses all five, so a lr screened on a subset can still fail on the rest:
# that is exactly how Weibo2014 passed a 3-seed screen at 2e-2 and then lost 5 of 50.
MODES=${MODES:-"inf 20.0"}
# Descending from the largest settled value. Includes each dataset's own settled lr so
# the failure is recorded in the same table as the successes.
LRS=${LRS:-"1e-1 6e-2 3e-2 2e-2 1e-2 6e-3"}

SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val
DP_ACCT_H=0.01
CLIP_C=1.0
# Client participation. The retraction's domain depends on how far a client drifts from
# the AGGREGATE, and half participation changes which clients form that aggregate, so a
# rate validated at f=1.0 is not known to be safe at f=0.5. Screen separately, and keep
# the results in a separate tree so the two screens cannot be confused.
CLIENT_FRACTION=${CLIENT_FRACTION:-1.0}
RESULTS_SUFFIX=${RESULTS_SUFFIX:-}

# per-dataset SPDNet config -- everything EXCEPT lr matches the settled runs.
#   dataset : spc  B   hidden reeig  T
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 16 8e-5 154" ;;
    Cho2017)      echo "2 32 16 6e-5 106" ;;
    Weibo2014)    echo "2 96 20 2e-5 172" ;;
    *) echo "" ;;
  esac
}

if [ "${1:-}" = "--list" ]; then
  for d in ${DATASETS}; do
    for m in ${MODES}; do
      for l in ${LRS}; do
        for s in ${SEEDS}; do echo "$d $m $l $s"; done
      done
    done
  done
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
RESULTS_ROOT="$BASE/fl_sweep_retavg${RESULTS_SUFFIX}"

# --- report -----------------------------------------------------------------
if [ "${1:-}" = "--report" ]; then
  RESULTS_ROOT="$RESULTS_ROOT" LRS="$LRS" MODES="$MODES" SEEDS="$SEEDS" \
  DATASETS="$DATASETS" python - <<'PYEOF'
import json, os, glob, statistics as st
root = os.environ["RESULTS_ROOT"]
lrs = os.environ["LRS"].split(); modes = os.environ["MODES"].split()
seeds = os.environ["SEEDS"].split()
datasets = os.environ.get("DATASETS", "BNCI2014_001 Cho2017 Weibo2014").split()
n = len(seeds)

def tag_of(m):
    return "epsinf" if m == "inf" else ("epsinf_dp0" if m == "dp0" else f"eps{m}")

print("\nSURVIVAL (runs that completed / attempted) and mean test acc\n")
verdict = []
for ds in datasets:
    print(f"--- {ds}")
    print(f"    {'lr':>8s}" + "".join(f"{('mode ' + m):>20s}" for m in modes))
    for lr in lrs:
        row = f"    {lr:>8s}"
        ok = True
        for m in modes:
            tag = tag_of(m)
            fs = glob.glob(f"{root}/{ds}/{tag}/lr{lr}/seed*/fl_results.json")
            if len(fs) != n:
                ok = False
            if not fs:
                row += f"{'0/' + str(n) + ' DOMAIN FAIL':>20s}"
            else:
                a = [json.load(open(f))["final_metrics"]["global_test_acc"] for f in fs]
                row += f"{f'{len(a)}/{n}  {100*st.mean(a):.1f}%':>20s}"
        if ok:
            row += "   <-- SAFE (all modes, all seeds)"
            verdict.append((ds, lr))
        print(row)
    print()
if verdict:
    print("SAFE PICKS (largest lr clearing every mode at every seed):")
    for ds in datasets:
        cand = [lr for d, lr in verdict if d == ds]
        print(f"    {ds:14s} -> {cand[0] if cand else 'NONE in this grid -- go lower'}")
else:
    print("NO lr in this grid cleared every mode at every seed. Extend LRS downward.")
print()
print("Copy the pick into lr_for() in condor/dp_fed/real_retavg.sh.")
print("The screen is only as strong as the grid: a lr validated on 3 seeds and 2 modes")
print("can still fail on 10 seeds and 5 modes -- Weibo2014 at 2e-2 passed 3/3 in both")
print("swept modes and then lost 5 of 50 in the final campaign. Screen on the SAME")
print("seeds and the SAME modes the final curve will use.\n")
PYEOF
  exit 0
fi

run_one() {
  local DATASET="$1" MODE="$2" LR="$3" SEED="$4"
  local SPC B HIDDEN REEIG T
  read -r SPC B HIDDEN REEIG T <<< "$(cfg "$DATASET")"
  [ -z "${T:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  local DP_ARGS TAG
  if [ "$MODE" = inf ]; then
    TAG=epsinf; DP_ARGS=""
  elif [ "$MODE" = dp0 ]; then
    # DP mechanism with zero noise. Distinct from BOTH neighbours for the domain
    # question: it clips (so it drifts less than epsinf) but adds no noise (so it drifts
    # more than any finite eps). Weibo2014 lost seeds here that survived at eps=20.
    TAG=epsinf_dp0
    DP_ARGS="--dp-enabled --dp-target-eps 20.0 --dp-target-delta ${DP_DELTA} \
             --dp-warmup-source ${DP_WARMUP_SRC} --dp-accountant-h ${DP_ACCT_H} \
             --dp-clip-C ${CLIP_C} --dp-sigma-override 0"
  else
    TAG="eps${MODE}"
    DP_ARGS="--dp-enabled --dp-target-eps ${MODE} --dp-target-delta ${DP_DELTA} \
             --dp-warmup-source ${DP_WARMUP_SRC} --dp-accountant-h ${DP_ACCT_H} \
             --dp-clip-C ${CLIP_C}"
  fi

  local OUT="$RESULTS_ROOT/${DATASET}/${TAG}/lr${LR}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} retavg ${TAG} lr=${LR} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} retavg ${TAG} lr=${LR} seed=${SEED} f=${CLIENT_FRACTION}  $(date -Is)"

  # NOTE: --retavg-on-domain-error is deliberately NOT passed, so it stays at 'raise'.
  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model spdnet --aggregation retavg \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction "$CLIENT_FRACTION" \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --hidden-dim "$HIDDEN" --epsilon "$REEIG" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    $DP_ARGS \
    --experiment-name "sweep_retavg_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] && grep -q "not positive definite" "$OUT/run.log" 2>/dev/null; then
    echo "      DOMAIN FAILURE (expected at large lr): $(grep -o 'min eig [^)]*' "$OUT/run.log" | head -1)"
    return 0        # a domain failure is a RESULT, not a job error
  fi
  echo "      done rc=$rc  $(date -Is)"
  return $rc
}

if [ "$#" -eq 4 ]; then
  run_one "$1" "$2" "$3" "$4"; exit $?
fi

N=$(( $(echo ${DATASETS} | wc -w) * $(echo ${MODES} | wc -w) \
      * $(echo ${LRS} | wc -w) * $(echo ${SEEDS} | wc -w) ))
echo "=========================================================================="
echo " retavg lr sweep -> ${RESULTS_ROOT}   ${N} cells   $(date -Is)"
echo " lrs=[${LRS}]  modes=[${MODES}]  seeds=[${SEEDS}]"
echo "=========================================================================="
rc=0; i=0
for d in ${DATASETS}; do
  for m in ${MODES}; do
    for l in ${LRS}; do
      for s in ${SEEDS}; do
        i=$((i+1)); echo "[$i/$N]"; run_one "$d" "$m" "$l" "$s" || rc=$?
      done
    done
  done
done
echo "=========================================================================="
echo " sweep DONE rc=$rc  -- now:  bash sweep_retavg_lr.sh --report"
echo "=========================================================================="
exit "$rc"
