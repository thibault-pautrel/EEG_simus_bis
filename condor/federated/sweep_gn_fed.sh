#!/bin/bash
# file: condor/federated/sweep_gn_fed.sh
#
# FEDERATED GRID SEARCH for EEGNet + GROUPNORM -- stage 3, after the centralized grid
# (centralized_gn_sweep.sh) and the T re-derivation.
# Output -> fl_sweep_gn_hp/<DATASET>/eegnet_gn_local/eps20.0/clipC1.0/
#               tune_b<B>_lr<LR>_cosine/fullfc/fedavg/seed<S>/
# A SWEEP tree of its own: never fl_final, and distinct from fl_sweep_gn/ (the group-count
# sweep) so the two cannot collide.
#
# PROTOCOL, matched to appendix app:grids-fed exactly:
#   eps = 20, delta = 1e-5, C = 1 pinned, cosine schedule with lr_min = 1e-4, full
#   participation, three seeds per cell.  EACH AXIS IS SWEPT AT THE INCUMBENT VALUE OF THE
#   OTHER, and the retained value is the one BEATING BOTH ITS NEIGHBOURS -- extend the grid
#   where the optimum lands at an edge.  Selection is on POOLED VALIDATION accuracy
#   (final_metrics.global_val_acc); the test column is printed but never selects.
#   The retained cell is then held fixed across eps in {20, 10, 5} and the non-private runs.
#
# WHY BOTH AXES.  An earlier plan held B at the BatchNorm value to keep q, tau, n_steps and
# mu0 identical between the arms.  That is stricter than the campaign applies anywhere else
# -- SPDNet and EEGNet already run at different batch sizes, and each arm's decomposition
# is computed against its OWN epsinf and dp0 anchors -- and it would leave GroupNorm the
# only arm not tuned by the protocol.  Sweep both.
#
# ORDER (this is the "incumbent" part, and it is not optional):
#   AXIS=lr  first, at the centralized batch size          -> retained lr
#   AXIS=b   second, at the retained lr                    -> retained B
# Put the outcome of each into cfg() before running the next.
#
# THE INCUMBENT CELL MUST BE RE-RUN.  The existing fl_final/<ds>/eegnet_gn_local/eps20.0/
# runs are at BatchNorm's T, which stage 2 replaces.  They are NOT reusable as a sweep
# cell -- this script writes its own tree and re-runs everything at the new T.
#
# BATCH SIZE IS BOUNDED BY THE CLIENT SIZES.  setup_dp refuses B > m_star (the smallest
# client) because a DP step consumes exactly B records and q = B/m_star.  A cell that trips
# this fails fast with a clear message; run_one detects it and says so rather than leaving
# you to read the log.
#
# RUN COUNT (defaults): AXIS=lr  3 datasets x 3 lr x 3 seeds = 27
#                       AXIS=b   3 datasets x 3 batch x 3 seeds = 27
#
# MODES:
#   AXIS=lr bash sweep_gn_fed.sh --list                     "DATASET B LR SEED"
#   bash sweep_gn_fed.sh <DATASET> <B> <LR> <SEED>          run exactly one
#   bash sweep_gn_fed.sh --report                           per-axis table + interior check
#   AXIS=lr bash sweep_gn_fed.sh                            loop the axis (interactive ONLY)
#
#   CONDOR:
#     AXIS=lr bash sweep_gn_fed.sh --list > combos_gnfed.txt
#     condor_submit sweep_gn_fed.sub          # queue D, B, L, S from combos_gnfed.txt
#
# REQUIRES the patched models/eegnet.py, federated/param_groups.py, aggregation.py,
# privacy/{dp_grad,dp_client,orchestration}.py, utils/config.py and
# experiments/run_federated_experiment.py.
# Verify BEFORE queueing:  python models/eegnet.py && python federated/param_groups.py
# and on one run confirm  dp_local_norm_frozen == 3  in the client metrics.  If it reads 0
# the GroupNorm affine is training on private data unaccounted -- stop and fix.
set -uo pipefail

# >>> FILL FROM STAGE 1 + STAGE 2 BEFORE RUNNING <<<
# dataset : spc  B_incumbent  LR_incumbent  T
#   spc   copied from the existing eegnet runs (unchanged: the client partition is not
#         being re-tuned, and changing it would move m_star and the whole accounting)
#   B     centralized retained batch size for AXIS=lr; the AXIS=lr winner's B for AXIS=b
#   LR    centralized retained lr for AXIS=lr; the AXIS=lr winner for AXIS=b
#   T     p75 over seeds of (final_epoch - 75) from centralized/<ds>/eegnet_gn/seed*/
#         -- i.e. centralized_gn_sweep.sh --report-T, NOT the BatchNorm 236/207/202
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 TODO TODO TODO" ;;
    Cho2017)      echo "2 TODO TODO TODO" ;;
    Weibo2014)    echo "2 TODO TODO TODO" ;;
    *) echo "" ;;
  esac
}

DATASETS=${DATASETS:-"BNCI2014_001 Cho2017 Weibo2014"}
SEEDS=${SEEDS:-"7 42 123"}
AXIS=${AXIS:-lr}                       # lr | b   -- which axis this invocation sweeps

# Grids.  EEGNet's federated lr range in the paper is [3e-4, 1e-1]; these are the
# sqrt(10)-spaced neighbours around the incumbent.  Widen at an edge, do not settle there.
LRS=${LRS:-"1e-3 3e-3 1e-2"}
BATCHES=${BATCHES:-"32 64 96"}         # bounded above by m_star; see the header

NORM_GROUPS=${NORM_GROUPS:-4}
NORM_SCOPE=local                       # the FedBN-matched arm
DP_EPS=20.0
DP_DELTA=1e-5
DP_WARMUP_SRC=val                      # inert for GroupNorm: nothing is calibrated on it
DP_ACCT_H=0.01
CLIP_C=1.0
SCHED=cosine
LR_MIN=1e-4
FC_MODE=fullfc
AGG=fedavg
CLIENT_FRACTION=1.0

# --- cell enumeration: one axis varies, the other sits at its incumbent -----
# Emitted fully resolved as "DATASET B LR SEED" so the single-run path stays dumb and the
# condor .sub keeps the same four-variable shape as every other script here.
emit_combos() {
  local d spc b lr t v s
  for d in ${DATASETS}; do
    read -r spc b lr t <<< "$(cfg "$d")"
    if [ -z "${t:-}" ] || [ "$b" = TODO ] || [ "$lr" = TODO ]; then
      echo "FATAL: cfg() for '$d' is not filled in -- see the header" >&2
      return 3
    fi
    if [ "$AXIS" = lr ]; then
      for v in ${LRS}; do for s in ${SEEDS}; do echo "$d $b $v $s"; done; done
    elif [ "$AXIS" = b ]; then
      for v in ${BATCHES}; do for s in ${SEEDS}; do echo "$d $v $lr $s"; done; done
    else
      echo "FATAL: AXIS must be 'lr' or 'b', got '$AXIS'" >&2; return 3
    fi
  done
}

# --- early dispatch: --list needs NO environment (runs on a submit node) ---
if [ "${1:-}" = "--list" ]; then
  emit_combos; exit $?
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
RESULTS_ROOT="$BASE/fl_sweep_gn_hp"

# --- report -----------------------------------------------------------------
if [ "${1:-}" = "--report" ]; then
  RESULTS_ROOT="$RESULTS_ROOT" DATASETS="$DATASETS" SEEDS="$SEEDS" python - <<'ENDPY'
import json, os, glob, re, statistics as st

root = os.environ["RESULTS_ROOT"]
n_seeds = len(os.environ["SEEDS"].split())
CELL = re.compile(r"tune_b(\d+)_lr([0-9.e+-]+)_")

print("Selection is on POOLED VALIDATION accuracy (global_val_acc).  The test column is")
print("printed for reference and never selects.  A retained value must beat BOTH its")
print("neighbours on the swept axis (app:grids-fed); an edge optimum means extend.\n")

for ds in os.environ["DATASETS"].split():
    cells = {}
    for p in glob.glob(f"{root}/{ds}/eegnet_gn_local/eps*/clipC*/tune_b*/"
                       f"*/*/seed*/fl_results.json"):
        m = CELL.search(p)
        if not m:
            continue
        try:
            r = json.load(open(p))
        except (OSError, json.JSONDecodeError):
            continue
        fm = r.get("final_metrics", {})
        if "global_val_acc" not in fm:
            continue
        cells.setdefault((int(m.group(1)), float(m.group(2))), []).append(
            (fm["global_val_acc"], fm.get("global_test_acc", float("nan"))))
    if not cells:
        print(f"=== {ds}: no results yet\n"); continue

    rows = [{"b": b, "lr": lr, "n": len(v),
             "val": 100 * st.mean(a for a, _ in v),
             "vsd": 100 * st.pstdev([a for a, _ in v]) if len(v) > 1 else 0.0,
             "test": 100 * st.mean(t for _, t in v)}
            for (b, lr), v in cells.items()]

    print(f"=== {ds}   EEGNet+GroupNorm federated, eps=20   [{len(rows)} cells]")
    print(f"    {'batch':>6}{'lr':>10}{'seeds':>7}{'val_acc':>17}{'test_acc':>10}")
    for r in sorted(rows, key=lambda r: (r["b"], r["lr"])):
        flag = "" if r["n"] == n_seeds else f"   (only {r['n']} seeds)"
        print(f"    {r['b']:>6}{r['lr']:>10.0e}{r['n']:>7}"
              f"{r['val']:>11.2f}+-{r['vsd']:<5.2f}{r['test']:>10.2f}{flag}")

    # Interior-peak check along whichever axis actually varies in this tree.
    for axis, key, other in (("lr", "lr", "b"), ("batch", "b", "lr")):
        vals = sorted({r[key] for r in rows})
        if len(vals) < 2:
            continue
        for held in sorted({r[other] for r in rows}):
            line = sorted((r for r in rows if r[other] == held and r["n"] == n_seeds),
                          key=lambda r: r[key])
            if len(line) < 2:
                continue
            best = max(line, key=lambda r: r["val"])
            pos = line.index(best)
            where = ("INTERIOR (beats both neighbours)" if 0 < pos < len(line) - 1
                     else "AT AN EDGE -- extend the grid before settling")
            shown = best[key] if key == "b" else f"{best[key]:.0e}"
            print(f"    {axis} sweep at {other}={held if other=='b' else f'{held:.0e}'}: "
                  f"best {axis}={shown} -> {where}")
    print()
ENDPY
  exit 0
fi

# ===========================================================================
#  run_one  DATASET B LR SEED
# ===========================================================================
run_one() {
  local DATASET="$1" B="$2" LR="$3" SEED="$4"
  local SPC B_INC LR_INC T
  read -r SPC B_INC LR_INC T <<< "$(cfg "$DATASET")"
  [ -z "${T:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }
  [ "$T" = TODO ] && { echo "FATAL: cfg() for $DATASET still has TODO -- fill in (B, lr, T)"; return 3; }

  local OUT="$RESULTS_ROOT/${DATASET}/eegnet_gn_${NORM_SCOPE}/eps${DP_EPS}/clipC${CLIP_C}"
  OUT="$OUT/tune_b${B}_lr${LR}_${SCHED}/${FC_MODE}/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} gn b=${B} lr=${LR} seed=${SEED}"
    return 0
  fi
  echo "RUN   ${DATASET} gn_${NORM_SCOPE} b=${B} lr=${LR} seed=${SEED}  spc=${SPC} T=${T}  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model eegnet --aggregation "$AGG" \
    --eegnet-norm-type group --eegnet-norm-scope "$NORM_SCOPE" \
    --eegnet-norm-groups "$NORM_GROUPS" \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction "$CLIENT_FRACTION" \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    --dp-enabled --dp-target-eps "$DP_EPS" --dp-target-delta "$DP_DELTA" \
    --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H" \
    --dp-clip-C "$CLIP_C" \
    --experiment-name "sweep_gn_fed_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  if [ "$rc" -ne 0 ] && grep -q "must not exceed the smallest client" "$OUT/run.log" 2>/dev/null; then
    echo "      !! B=${B} exceeds m_star on ${DATASET}: a DP step consumes exactly B"
    echo "         records and q = B/m_star. Drop this batch size from the grid."
    grep -o "batch_size B=[0-9]* > m_star=[0-9]*" "$OUT/run.log" | head -1
  fi
  [ "$rc" -ne 0 ] && tail -20 "$OUT/run.log"
  return $rc
}

# ===========================================================================
#  dispatch
# ===========================================================================
if [ "$#" -eq 4 ]; then
  run_one "$1" "$2" "$3" "$4"; exit $?
fi

N=$(emit_combos | wc -l) || exit 3
echo "=========================================================================="
echo " EEGNet+GroupNorm federated ${AXIS}-sweep at eps=${DP_EPS} -> ${RESULTS_ROOT}"
echo " ${N} runs   datasets=[${DATASETS}]  seeds=[${SEEDS}]"
[ "$AXIS" = lr ] && echo " sweeping lr=[${LRS}] at the incumbent batch size"
[ "$AXIS" = b  ] && echo " sweeping batch=[${BATCHES}] at the incumbent lr"
echo " NB: ${N} sequential runs is a WALL risk -- prefer: --list | condor queue."
echo "=========================================================================="
rc=0; i=0
while read -r d b l s; do
  i=$((i+1)); echo "[$i/$N]"
  run_one "$d" "$b" "$l" "$s" || rc=$?
done < <(emit_combos)
echo "=========================================================================="
echo " ${AXIS}-sweep DONE rc=$rc  $(date -Is)"
echo " now:  bash sweep_gn_fed.sh --report"
echo "=========================================================================="
exit "$rc"
