#!/bin/bash
# file: condor/dp_fed/real_prirfed.sh
#
# PriRFed END-TO-END: their aggregation (retavg) AT THEIR OWN NOISE LEVEL (sigma_A).
# Output -> fl_final/<dataset>/spdnet/eps20.0_prirfed/retavg/seed<S>/
#
# WHY. fl_final already contains retavg at OUR sigma, which is an AGGREGATION ablation:
# their lifting rule under our accounting. A reviewer can fairly object that this is not
# a comparison against PriRFed as a method, since half of it -- the accountant -- was
# replaced. These runs close that: retavg at sigma_A, the noise PriRFed would itself use
# to claim eps = 20. Three rungs then exist:
#
#     projavg / rlavg  @ sigma_B   ours
#     retavg           @ sigma_B   their aggregation, our accounting   (aggregation gap)
#     retavg           @ sigma_A   PriRFed entire                      (accounting gap)
#
# THE OUTCOME IS ARITHMETICALLY DETERMINED, and that is fine. Same mechanism, strictly
# more noise, monotonically worse accuracy. These runs discover nothing the sigma ratio
# does not already state -- their job is to make it legible. "4.9x the noise" means little
# to a reader; "43.3% -> <number>" does. The ANALYTICAL ratio stays the primary claim and
# the accuracy is its illustration.
#
# The measured ratio sigma_A/sigma_B is 4.91-5.31x across all three datasets and all three
# budgets, on the same accountant branch ('advanced') throughout. That stability is itself
# reportable: the gap is a property of the accounting, not of one configuration.
#
# !! sigma_A IS PER SEED, NOT PER DATASET. It varies by 2.4% / 5.5% / 9.5% across the ten
# seeds on BNCI / Cho / Weibo, because --seed also sets data_split_seed: the client
# training-set sizes shift, moving m_star and m_max, hence q and n_steps, hence sigma.
# This script therefore READS sigma_A out of the matching fl_final run for that exact
# (dataset, seed) rather than hard-coding a per-dataset value. A hard-coded sigma would be
# wrong by up to 10% on Weibo2014 and would not correspond to any budget PriRFed actually
# claims.
#
# !! DOMAIN RISK. retavg's inverse polar retraction is only defined while each client stays
# within 90 degrees (principal angle) of the aggregate, and 5x the noise means larger
# updates and more drift. The learning rates screened at sigma_B (3e-2 / 1.5e-2 / 1e-2)
# are NOT known to hold at sigma_A. If runs die with "not positive definite", THAT IS A
# RESULT, not a bug: PriRFed's own noise level would be incompatible with its own
# retraction's domain at every feasible learning rate. Report it rather than tuning around
# it, and say which rates were tried.
#
# EPSILON BOOKKEEPING FOR THE CAPTION. At sigma_A, *PriRFed* claims eps = 20. OUR
# accountant certifies some eps' < 20 for the identical run, and orchestration records it
# as dp_budget.realized_eps. So the caption should read "PriRFed at its own claimed
# eps = 20", and eps' can be reported alongside as the same advantage expressed in eps
# rather than in accuracy. Note also that setup_dp SKIPS the prirfed comparison block on
# an override run (sigma_source != "calibrated"), so these runs carry no sigma_A metadata
# of their own -- the provenance is the fl_final run this script reads it from.
#
# SCOPE: eps = 20 only, full participation, retavg only. 3 datasets x 10 seeds = 30 runs.
# The curve adds nothing: the ratio is flat in eps (4.91 -> 5.17 from eps 20 to 5), so the
# accounting gap is a property of the accountant and one point makes it concrete.
#
# MODES:
#   bash real_prirfed.sh --list                  "DATASET SEED"
#   bash real_prirfed.sh <DATASET> <SEED>        run exactly one
#   bash real_prirfed.sh --check                 print the sigma_A it would use, no runs
#   bash real_prirfed.sh                         loop all 30 (interactive ONLY)
set -uo pipefail

DATASETS=${DATASETS:-"BNCI2014_001 Cho2017 Weibo2014"}
SEEDS=${SEEDS:-"7 42 123 400 800 1200 1600 2000 2400 2800"}

# --- which campaign, and which of PriRFed's two sigmas ----------------------
# PARTICIPATION=full  -> fl_final,      f=1.0, retavg lr 3e-2 / 1.5e-2 / 1e-2
# PARTICIPATION=half  -> fl_final_half, f=0.5, retavg lr 2e-2 / 1.5e-2 / 1.5e-2
#   The retavg rates are screened PER participation fraction: its retraction's domain
#   depends on drift from the AGGREGATE, and half participation changes which clients
#   form it. Two of the three moved, in opposite directions.
#
# RHO_MODE=rho1  sigma_A(rho=1): PriRFed WITHOUT client-subsampling amplification. Sound
#                under an observable-participation threat model, and the SAME convention
#                as the full-participation table -- so "PriRFed entire" means the same
#                thing in both tables. 4.9-5.2x sigma_B.
# RHO_MODE=rho   sigma_A(rho): amplification GRANTED (their Theorem 7). Exists only at
#                partial participation. The a-fortiori row: even conceding the
#                amplification we argue is unavailable, their noise is still 3.0-3.6x
#                ours. Fails loudly at full participation, where the field is null.
PARTICIPATION=${PARTICIPATION:-full}
RHO_MODE=${RHO_MODE:-rho1}

case "$PARTICIPATION" in
  full) ROOT_NAME=fl_final;      CLIENT_FRACTION=1.0 ;;
  half) ROOT_NAME=fl_final_half; CLIENT_FRACTION=0.5 ;;
  *) echo "FATAL: PARTICIPATION must be 'full' or 'half'"; exit 1 ;;
esac
case "$RHO_MODE" in
  rho1) SIGMA_KEY=sigma_A_rho1; RATIO_KEY=sigma_ratio_rho1; TAG_SUFFIX=_prirfed ;;
  rho)  SIGMA_KEY=sigma_A_rho;  RATIO_KEY=sigma_ratio_rho;  TAG_SUFFIX=_prirfed_rho ;;
  *) echo "FATAL: RHO_MODE must be 'rho1' or 'rho'"; exit 1 ;;
esac

SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val
DP_ACCT_H=0.01
CLIP_C=1.0
SRC_TAG=eps20.0                       # the calibrated run sigma_A is read from
OUT_TAG="eps20.0${TAG_SUFFIX}"

#   dataset : spc  B   hidden reeig  T
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 16 8e-5 154" ;;
    Cho2017)      echo "2 32 16 6e-5 106" ;;
    Weibo2014)    echo "2 96 20 2e-5 172" ;;
    *) echo "" ;;
  esac
}

# retavg's own screened rates -- per participation fraction (see the header).
retavg_lr() {
  if [ "$PARTICIPATION" = half ]; then
    case "$1" in
      BNCI2014_001) echo "2e-2" ;;
      Cho2017)      echo "1.5e-2" ;;
      Weibo2014)    echo "1.5e-2" ;;
    esac
  else
    case "$1" in
      BNCI2014_001) echo "3e-2" ;;
      Cho2017)      echo "1.5e-2" ;;
      Weibo2014)    echo "1e-2" ;;
    esac
  fi
}

if [ "${1:-}" = "--list" ]; then
  for d in ${DATASETS}; do for s in ${SEEDS}; do echo "$d $s"; done; done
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
RESULTS_ROOT="$BASE/${ROOT_NAME}"

# sigma_A for THIS (dataset, seed), read from the matching calibrated run.
sigma_A_for() {
  local DATASET="$1" SEED="$2"
  python3 - "$RESULTS_ROOT/${DATASET}/spdnet/${SRC_TAG}/retavg/seed${SEED}/fl_results.json" \
           "$SIGMA_KEY" "$RATIO_KEY" <<'PYEOF'
import json, sys
path, skey, rkey = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    b = json.load(open(path))["dp_budget"]
except Exception as e:
    sys.exit(f"cannot read {path}: {type(e).__name__}")
p = b.get("prirfed")
if not p:
    sys.exit("no prirfed block (was the source run an override?)")
if p.get(skey) is None:
    # sigma_A_rho is null at full participation: with rho = 1 there is no amplification
    # to grant, so the row does not exist. Asking for it there is a config error.
    sys.exit(f"prirfed.{skey} is null -- RHO_MODE=rho needs partial participation")
print(f"{p[skey]:.10g} {b['sigma']:.10g} {p.get(rkey) or 0:.4g}")
PYEOF
}

if [ "${1:-}" = "--check" ]; then
  echo "participation=${PARTICIPATION} (f=${CLIENT_FRACTION})  key=${SIGMA_KEY}"
  echo "root=${ROOT_NAME}  out_tag=${OUT_TAG}"
  printf "%-14s %6s %14s %14s %8s\n" dataset seed sigma_B sigma_A ratio
  for d in ${DATASETS}; do for s in ${SEEDS}; do
    if out=$(sigma_A_for "$d" "$s" 2>&1); then
      read -r sa sb r <<< "$out"
      printf "%-14s %6s %14s %14s %8s\n" "$d" "$s" "$sb" "$sa" "${r}x"
    else
      printf "%-14s %6s   MISSING: %s\n" "$d" "$s" "$out"
    fi
  done; done
  exit 0
fi

run_one() {
  local DATASET="$1" SEED="$2"
  local SPC B HIDDEN REEIG T
  read -r SPC B HIDDEN REEIG T <<< "$(cfg "$DATASET")"
  [ -z "${T:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }
  local LR; LR="$(retavg_lr "$DATASET")"

  local out SIGMA_A SIGMA_B RATIO
  if ! out=$(sigma_A_for "$DATASET" "$SEED" 2>&1); then
    echo "FATAL: no sigma_A for ${DATASET} seed=${SEED} -- ${out}"
    echo "       the calibrated source run must exist first:"
    echo "       ${RESULTS_ROOT}/${DATASET}/spdnet/${SRC_TAG}/retavg/seed${SEED}/"
    return 3
  fi
  read -r SIGMA_A SIGMA_B RATIO <<< "$out"

  local OUT="$RESULTS_ROOT/${DATASET}/spdnet/${OUT_TAG}/retavg/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} prirfed seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} retavg@${SIGMA_KEY} seed=${SEED}  f=${CLIENT_FRACTION}  sigma_A=${SIGMA_A} (=${RATIO}x sigma_B=${SIGMA_B})  lr=${LR} T=${T}  $(date -Is)"
  # Record where the sigma came from: the run itself will not carry it, because setup_dp
  # skips the prirfed block on an override run.
  printf '%s=%s\nsigma_B=%s\nratio=%s\nparticipation=%s\nclient_fraction=%s\nsource=%s\n' \
    "$SIGMA_KEY" "$SIGMA_A" "$SIGMA_B" "$RATIO" "$PARTICIPATION" "$CLIENT_FRACTION" \
    "$RESULTS_ROOT/${DATASET}/spdnet/${SRC_TAG}/retavg/seed${SEED}/fl_results.json" \
    > "$OUT/sigma_provenance.txt"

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
    --dp-enabled --dp-target-eps 20.0 --dp-target-delta "$DP_DELTA" \
    --dp-warmup-source "$DP_WARMUP_SRC" --dp-accountant-h "$DP_ACCT_H" \
    --dp-clip-C "$CLIP_C" --dp-sigma-override "$SIGMA_A" \
    --experiment-name "prirfed_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  if [ "$rc" -ne 0 ] && grep -q "not positive definite" "$OUT/run.log" 2>/dev/null; then
    echo "      !! DOMAIN FAILURE at sigma_A. This is a RESULT: PriRFed's own noise level"
    echo "         is incompatible with its own retraction's domain at lr=${LR}."
    grep -o 'min eig [^)]*' "$OUT/run.log" | head -1
  fi
  [ "$rc" -ne 0 ] && tail -15 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 2 ]; then
  run_one "$1" "$2"; exit $?
fi

N=$(( $(echo ${DATASETS} | wc -w) * $(echo ${SEEDS} | wc -w) ))
echo "=========================================================================="
echo " PriRFed end-to-end (retavg @ ${SIGMA_KEY}, f=${CLIENT_FRACTION})"
echo "   -> ${RESULTS_ROOT}/*/spdnet/${OUT_TAG}/retavg/"
echo " ${N} runs   $(date -Is)"
echo "=========================================================================="
rc=0; i=0
for d in ${DATASETS}; do for s in ${SEEDS}; do
  i=$((i+1)); echo "[$i/$N]"; run_one "$d" "$s" || rc=$?
done; done
echo "=========================================================================="
echo " DONE rc=$rc  $(date -Is)"
echo " compare: eps20.0/retavg (their aggregation, our sigma) vs ${OUT_TAG}/retavg (both)"
echo " and report dp_budget.realized_eps -- the same gap expressed in eps, not accuracy."
echo "=========================================================================="
exit "$rc"