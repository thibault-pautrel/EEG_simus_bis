#!/bin/bash
# file: condor/federated/sweep_gn_groups.sh
#
# GROUPNORM GROUP-COUNT SWEEP for EEGNet.
# Output -> fl_sweep_gn/<dataset>/<tag>/g<G>/seed<S>/   (a SWEEP tree, never fl_final)
#
# WHY.  The GroupNorm arm was run at norm_groups=4, a value fixed without evidence.  It
# is the one hyperparameter of that arm that the mechanism argument predicts should
# matter, and it was never tested.
#
# The measured picture at g=4 is that GroupNorm removes most of the COST OF ADMISSION
# (14.16 -> 4.16p on BNCI, 9.73 -> 2.10p on Cho, 15.62 -> 6.93p on Weibo) and gives it
# all back as NOISE SENSITIVITY (7.06 -> 16.14p, 5.74 -> 12.24p, 13.97 -> 18.65p), for a
# conserved total.  The proposed mechanism: BatchNorm's frozen statistics are a FIXED
# rescaling, so when DP noise perturbs the convolution weights the activation scale is
# free to drift and the network absorbs it; GroupNorm recomputes sigma per sample at
# every forward, so it RENORMALISES the perturbed activations and feeds the perturbation
# back into the signal at full scale.
#
# If that is right, the noise sensitivity should fall as the statistics become more
# STABLE -- i.e. as more channels are pooled into each group.  At g=4 over widths
# (8, 16, 16) each group holds only 2-4 channels, which is about the least stable
# configuration available.  Fewer groups pool more channels:
#
#     g=1   LayerNorm over channels: one statistic over all of them (most stable)
#     g=2   4-8 channels per group
#     g=4   2-4 channels per group   <-- what was run
#     g=8   1-2 channels per group: InstanceNorm on the first block (least stable)
#
# models/eegnet._resolve_groups clamps the request down to a divisor of each width, so
# every value here is exact for the default F1=8, D=2 (widths 8, 16, 16).
#
# PREDICTION, stated in advance so the sweep can falsify it: noise cost DECREASING in
# channels-per-group, i.e. g=1 best and g=8 worst under DP.  If instead the noise cost
# is flat in g, the mechanism explanation above is wrong and the conserved total is a
# deeper property than "per-sample statistics are unstable".  Either outcome is worth
# knowing before the claim goes in the paper.
#
# MODES.  All three are needed, because the quantity of interest is a DECOMPOSITION, not
# an accuracy:
#     inf   -> the ceiling for THIS group count (GroupNorm changes the architecture, so
#              each g has its own ceiling and they cannot share one)
#     dp0   -> DP mechanism at sigma=0;   inf - dp0 = COST OF ADMISSION
#     20.0  -> dp0 - eps20               = COST OF NOISE   <-- the number under test
#
# DEFAULT GRID: BNCI2014_001 only, 4 group counts x 3 modes x 10 seeds = 120.
# BNCI first because it has by far the most headroom (43.3% against 25% chance at
# eps=20); Cho and Weibo sit near their floors and cannot resolve a few points.
# Extend with:  DATASETS="BNCI2014_001 Cho2017 Weibo2014" bash sweep_gn_groups.sh --list
#
# MODES OF USE:
#   bash sweep_gn_groups.sh --list                       "DATASET MODE GROUPS SEED"
#   bash sweep_gn_groups.sh <DATASET> <MODE> <G> <SEED>  run exactly one
#   bash sweep_gn_groups.sh --report                     decomposition per group count
#   bash sweep_gn_groups.sh                              loop all (interactive ONLY)
#
#   CONDOR:
#     cd /uds_data/listic/thibaultp/EEG_simus_bis/condor/federated
#     bash sweep_gn_groups.sh --list > combos_gng.txt
#     condor_submit sweep_gn_groups.sub
#     bash sweep_gn_groups.sh --report
#
# REQUIRES the patched models/eegnet.py, utils/config.py and
# experiments/run_federated_experiment.py (--eegnet-norm-{type,scope,groups}).
set -uo pipefail

DATASETS=${DATASETS:-"BNCI2014_001"}
SEEDS=${SEEDS:-"7 42 123 400 800 1200 1600 2000 2400 2800"}
MODES=${MODES:-"inf dp0 20.0"}
# NB: do NOT name this GROUPS -- bash has a builtin GROUPS array (the
# current user's group IDs), so the assignment is silently ignored and the
# loop degenerates to a single bogus value.
GN_GROUPS=${GN_GROUPS:-"1 2 4 8"}

NORM_SCOPE=local          # matches the BatchNorm arm's affine treatment; see eegnet.py
SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val         # inert for GroupNorm: nothing is calibrated on it
DP_ACCT_H=0.01
CLIP_C=1.0

# per-dataset EEGNet config -- identical to the eegnet/ and eegnet_gn_local/ runs, so
# the group count is the only thing that varies.
#   dataset : spc  B   lr    T
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 3e-3 236" ;;
    Cho2017)      echo "2 32 3e-3 207" ;;
    Weibo2014)    echo "2 64 3e-3 202" ;;
    *) echo "" ;;
  esac
}

if [ "${1:-}" = "--list" ]; then
  for d in ${DATASETS}; do
    for m in ${MODES}; do
      for g in ${GN_GROUPS}; do
        for s in ${SEEDS}; do echo "$d $m $g $s"; done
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
RESULTS_ROOT="$BASE/fl_sweep_gn"

# --- report -----------------------------------------------------------------
if [ "${1:-}" = "--report" ]; then
  RESULTS_ROOT="$RESULTS_ROOT" GN_GROUPS="$GN_GROUPS" MODES="$MODES" SEEDS="$SEEDS" \
  DATASETS="$DATASETS" BASE="$BASE" python - <<'ENDPY'
import json, os, glob, statistics as st

root = os.environ["RESULTS_ROOT"]; base = os.environ["BASE"]
groups = os.environ["GN_GROUPS"].split(); n = len(os.environ["SEEDS"].split())
acc = lambda p: json.load(open(p))["final_metrics"]["global_test_acc"]

def mean(pat):
    f = glob.glob(pat)
    return (100 * st.mean(list(map(acc, f))), len(f)) if f else (None, 0)

for ds in os.environ["DATASETS"].split():
    print(f"\n=== {ds}   [{n} seeds]   channels/group over widths (8,16,16)")
    print(f"    {'g':>3s}{'ch/grp':>9s}{'ceiling':>10s}{'dp0':>9s}{'eps20':>9s}"
          f"{'admission':>11s}{'noise':>9s}{'total':>9s}")
    rows = []
    for g in groups:
        gi = int(g)
        chg = "/".join(str(w // min(gi, w)) for w in (8, 16, 16))
        v = {}
        for tag in ("epsinf", "epsinf_dp0", "eps20.0"):
            v[tag], c = mean(f"{root}/{ds}/{tag}/g{g}/seed*/fl_results.json")
            if v[tag] is not None and c != n:
                v[tag] = None          # partial cell: never average it into a pick
        if None in v.values():
            print(f"    {g:>3s}{chg:>9s}   incomplete")
            continue
        adm = v["epsinf"] - v["epsinf_dp0"]; noi = v["epsinf_dp0"] - v["eps20.0"]
        rows.append((gi, noi, adm, v))
        print(f"    {g:>3s}{chg:>9s}{v['epsinf']:10.1f}{v['epsinf_dp0']:9.1f}"
              f"{v['eps20.0']:9.1f}{adm:10.2f}p{noi:8.2f}p{adm+noi:8.2f}p")

    # the reference the sweep exists to beat: BatchNorm, and GroupNorm at g=4
    for lbl, arm, d0 in (("EEGNet BatchNorm", "eegnet", "epsinf_frozenbn"),
                         ("GroupNorm g=4 (fl_final)", "eegnet_gn_local", "epsinf_dp0")):
        i, _ = mean(f"{base}/fl_final/{ds}/"
                    f"{'eegnet' if arm=='eegnet' else arm}/epsinf/fedavg/seed*/fl_results.json")
        d, _ = mean(f"{base}/fl_final/{ds}/{arm}/{d0}/fedavg/seed*/fl_results.json")
        e, _ = mean(f"{base}/fl_final/{ds}/{arm}/eps20.0/fedavg/seed*/fl_results.json")
        if None not in (i, d, e):
            print(f"    {'':>12s}{lbl:<26s}{i:6.1f}{d:9.1f}{e:9.1f}"
                  f"{i-d:10.2f}p{d-e:8.2f}p{i-e:8.2f}p")

    if len(rows) > 1:
        rows.sort()
        print("\n    PREDICTION was: noise cost DECREASING in channels/group, i.e.")
        print("    lowest at g=1 and highest at g=8.")
        noi = [r[1] for r in rows]
        mono = all(noi[k] <= noi[k+1] + 0.5 for k in range(len(noi)-1))
        print(f"    observed noise by g={[r[0] for r in rows]}: "
              f"{[round(x,2) for x in noi]}")
        print(f"    -> {'CONSISTENT with the mechanism' if mono else 'NOT monotone: the '
              'instability explanation does not hold; report the conserved total as an '
              'empirical regularity rather than a mechanism'}")
        best = min(rows, key=lambda r: r[3]['epsinf'] - r[3]['eps20.0'])
        print(f"    lowest TOTAL DP cost: g={best[0]} at "
              f"{best[3]['epsinf']-best[3]['eps20.0']:.2f}p")
ENDPY
  exit 0
fi

run_one() {
  local DATASET="$1" MODE="$2" G="$3" SEED="$4"
  local SPC B LR T
  read -r SPC B LR T <<< "$(cfg "$DATASET")"
  [ -z "${T:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  local DP_ARGS TAG
  if [ "$MODE" = inf ]; then
    TAG=epsinf; DP_ARGS=""
  elif [ "$MODE" = dp0 ]; then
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

  local OUT="$RESULTS_ROOT/${DATASET}/${TAG}/g${G}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} gn g=${G} ${TAG} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} gn g=${G} ${TAG} seed=${SEED}  B=${B} lr=${LR} T=${T}  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model eegnet --aggregation fedavg \
    --eegnet-norm-type group --eegnet-norm-scope "$NORM_SCOPE" \
    --eegnet-norm-groups "$G" \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    $DP_ARGS \
    --experiment-name "sweep_gn_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  [ "$rc" -ne 0 ] && tail -15 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 4 ]; then
  run_one "$1" "$2" "$3" "$4"; exit $?
fi

N=$(( $(echo ${DATASETS} | wc -w) * $(echo ${MODES} | wc -w) \
      * $(echo ${GN_GROUPS} | wc -w) * $(echo ${SEEDS} | wc -w) ))
echo "=========================================================================="
echo " GroupNorm group-count sweep -> ${RESULTS_ROOT}   ${N} runs   $(date -Is)"
echo " datasets=[${DATASETS}]  modes=[${MODES}]  groups=[${GN_GROUPS}]"
echo "=========================================================================="
rc=0; i=0
for d in ${DATASETS}; do
  for m in ${MODES}; do
    for g in ${GN_GROUPS}; do
      for s in ${SEEDS}; do
        i=$((i+1)); echo "[$i/$N]"; run_one "$d" "$m" "$g" "$s" || rc=$?
      done
    done
  done
done
echo "=========================================================================="
echo " sweep DONE rc=$rc  -- now:  bash sweep_gn_groups.sh --report"
echo "=========================================================================="
exit "$rc"
