#!/bin/bash
# file: condor/dp_reports/clip_report.sh
#
# DP feasibility / sigma preview, RUN-FAITHFUL to the federated DP config.
# Answers "which target epsilons are reachable / not pure noise at the REAL per-model
# T?" BEFORE launching the eps sweep. For each (dataset, model) it sweeps the same
# DP_EPS_LIST federated.sh uses and prints, per eps, the calibrated sigma and clip C
# (full vs local-fc; per-block C_g / sigma_g when DP_PER_BLOCK=1).
#
# Faithfulness contract -- ALL of these must match federated.sh, or the previewed
# sigma is not the sigma you train with:
#   * SUBJ_PER_CLIENT (spc_for)  -> m_star -> q = B/m_star -> mu0 -> sigma
#   * DP_EPS_LIST                -> the eps grid
#   * DP_PER_BLOCK               -> joint C vs per-block C_g. The calibration DIFFERS:
#                                   per-block calibrates s at C_eff = sqrt(G), then adds
#                                   sigma_g = C_g * s; joint calibrates sigma at C.
#   * DP_DROPOUT                 -> C must be measured under the SAME forward the DP
#                                   steps use. eval() makes nn.Dropout the identity, so
#                                   a C measured without it is ~40% LOW on EEGNet and
#                                   every sample gets over-clipped.
#   * lookup_cell (HIDDEN BATCH EPS T), --target-delta, --warmup-source
#
# Override via env: DATASETS OUT_DIR SEEDS DELTA WARMUP DEVICE RESAMPLE
#                   DP_EPS_LIST_STR DP_PER_BLOCK DP_DROPOUT ACCT_H
set -eo pipefail

# --- environment (mirror federated.sh) --------------------------------------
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

# --- knobs (env-overridable) ------------------------------------------------
ALL_DATASETS="BNCI2014_001"
DATASETS="${DATASETS:-$ALL_DATASETS}"
[ -z "$DATASETS" ] && DATASETS="$ALL_DATASETS"
OUT_BASE="${OUT_DIR:-$BASE/summaries/clip_report}"
SEEDS="${SEEDS:-7 42}"
DELTA="${DELTA:-1e-5}"
WARMUP="${WARMUP:-val}"
DEVICE="${DEVICE:-cpu}"
RESAMPLE="${RESAMPLE:-128}"

# Accountant privacy-loss lattice spacing. The accountant now REFINES this internally
# to min(h, mu0/40): the discretisation slack is O(h) PER STEP and accumulates over the
# composition, so it must scale with mu0. It is no longer a speed/looseness dial (a
# coarse h once reported eps=1.97 where the truth was 1.38). Leave it at 0.01.
ACCT_H="${ACCT_H:-0.01}"

# DP_EPS_LIST MUST match federated.sh. Edit BOTH together.
# 20.0 alone was a smoke test: eps=20 at delta=1e-5 is a weak guarantee, and a paper
# reporting only it invites "so you never actually achieved DP". All four values below
# certify at every (dataset, model) cell at these T.
read -r -a DP_EPS_LIST <<< "${DP_EPS_LIST_STR:-20.0}"

# MUST match federated.sh. Verify with:
#   grep -nE '^DP_PER_BLOCK=|^DP_EPS_LIST=' condor/federated/federated.sh
DP_PER_BLOCK="${DP_PER_BLOCK:-1}"
DP_DROPOUT="${DP_DROPOUT:-1}"     # leave at 1 (the FLConfig dp_dropout_active default)

# --- capability check: is experiments/clip_report.py the PATCHED one? --------
HELP="$(python -m experiments.clip_report --help 2>&1 || true)"
for FLAG in --dp-per-block --no-dp-dropout; do
  case "$HELP" in
    *"$FLAG"*) ;;
    *) echo "FATAL: experiments/clip_report.py does not expose $FLAG -- it is the"
       echo "       UNPATCHED version. C would be measured with dropout OFF (~40% low"
       echo "       on EEGNet) and no per-block clips would be reported."
       exit 2 ;;
  esac
done

# --- per-(dataset, model) faithful config -----------------------------------
# Mirrors federated.sh lookup_hparams (HIDDEN BATCH EPS) and lookup_rounds (T).
# T entries (clean 500-epoch p75): BNCI 154/236, Cho 106/207, Weibo 172/202.
lookup_cell() {   # $1 = "dataset:model" -> sets HIDDEN BATCH EPS T (TODO if unset)
  HIDDEN=TODO; BATCH=TODO; EPS=TODO; T=TODO
  case "$1" in
    BNCI2014_001:spdnet)        HIDDEN=16; BATCH=24; EPS=8e-5; T=154 ;;
    BNCI2014_001:eegnet)                   BATCH=64;           T=236 ;;

    Cho2017:spdnet)             HIDDEN=16; BATCH=32; EPS=6e-5; T=106 ;;
    Cho2017:eegnet)                        BATCH=32;           T=207 ;;

    Weibo2014:spdnet)           HIDDEN=20; BATCH=16; EPS=2e-5; T=172 ;;
    Weibo2014:eegnet)                      BATCH=64;           T=202 ;;

    # Fill T from each dataset's aggregate_centralized.py output before previewing:
    Schirrmeister2017:spdnet)   HIDDEN=16; BATCH=32; EPS=4e-6; T=TODO ;;
    Schirrmeister2017:eegnet)              BATCH=64;           T=TODO ;;
    PhysionetMI:spdnet)         HIDDEN=16; BATCH=16; EPS=1e-4; T=TODO ;;
    PhysionetMI:eegnet)                    BATCH=32;           T=TODO ;;

    *) echo "FATAL: no clip_report cell for '$1' -- add a case row"; return 3 ;;
  esac
  return 0
}

# subjects-per-client -- MUST match federated.sh SUBJ_PER_CLIENT.
# WARNING: the previous header claimed "Weibo=2, others=3" while the code below gives
# Cho2017=2. One of the two was wrong. spc -> m_star -> q -> mu0 -> sigma, so a mismatch
# here silently invalidates EVERY number in this report. Reconcile against:
#   grep -n -A8 SUBJ_PER_CLIENT condor/federated/federated.sh
spc_for() { case "$1" in
  Weibo2014|Cho2017|Schirrmeister2017) echo 2 ;;
  BNCI2014_001|PhysionetMI)            echo 3 ;;
  *)                                   echo 3 ;;
esac; }

echo "== host =="; hostname
echo "== clip_report (run-faithful sigma preview) datasets=[${DATASETS}] START: $(date -Is) =="
echo "   DP_EPS_LIST = ${DP_EPS_LIST[*]}   delta=${DELTA}   seeds=[${SEEDS}]   warmup=${WARMUP}"
echo "   per_block=${DP_PER_BLOCK}   dropout=${DP_DROPOUT}   accountant_h=${ACCT_H}"
echo "   NOTE: EEGNet C is ~40% HIGHER than any pre-dropout-fix report; SPDNet C is"
echo "         UNCHANGED (spdnet_dropout=0.0 -> the fix is a no-op there)."

overall_rc=0; SKIPPED=(); FAILED=()
for DATASET in $DATASETS; do
  OUT="$OUT_BASE/${DATASET}"; mkdir -p "$OUT"
  LOG="$OUT/clip_report_${DATASET}.log"
  : > "$LOG"
  echo "########## ${DATASET} ##########" | tee -a "$LOG"
  SPC=$(spc_for "$DATASET")
  echo "   subjects-per-client = ${SPC}  (MUST equal federated.sh SUBJ_PER_CLIENT)" | tee -a "$LOG"

  for MODEL in spdnet eegnet; do
    lookup_cell "${DATASET}:${MODEL}" || { overall_rc=3; SKIPPED+=("${DATASET}/${MODEL}:lookup"); continue; }
    miss=""
    [ "$BATCH" = TODO ] && miss="$miss BATCH"
    [ "$T" = TODO ]     && miss="$miss T"
    if [ "$MODEL" = spdnet ]; then
      [ "$HIDDEN" = TODO ] && miss="$miss HIDDEN"
      [ "$EPS" = TODO ]    && miss="$miss EPS"
    fi
    if [ -n "$miss" ]; then
      echo "  [skip] ${DATASET}/${MODEL}: unfilled{${miss} } -- fill in lookup_cell" | tee -a "$LOG"
      SKIPPED+=("${DATASET}/${MODEL}:${miss}"); continue
    fi

    EXTRA=()
    [ "$MODEL" = spdnet ]     && EXTRA+=(--hidden-dim "$HIDDEN" --epsilon "$EPS")
    [ "$DP_PER_BLOCK" = "1" ] && EXTRA+=(--dp-per-block)
    [ "$DP_DROPOUT"  != "1" ] && EXTRA+=(--no-dp-dropout)

    for EPS_VAL in "${DP_EPS_LIST[@]}"; do
      # ONE OUTPUT DIR PER CELL. clip_report.py opens output_dir/clip_report.csv with
      # mode "w", and every python invocation is a FRESH process with a fresh all_rows.
      # A shared --output-dir therefore means each cell CLOBBERS the previous one and
      # only the last (model, eps) survives -- the old script's CSV contained a single
      # cell. Merged back into $OUT/clip_report.csv after the model loop.
      CELL="$OUT/cells/${MODEL}_eps${EPS_VAL}"; mkdir -p "$CELL"
      echo "" | tee -a "$LOG"
      echo "------ ${DATASET}/${MODEL}  target_eps=${EPS_VAL}  T=${T}  batch=${BATCH}  spc=${SPC} ------" | tee -a "$LOG"
      if python -m experiments.clip_report \
          --datasets "$DATASET" --models "$MODEL" \
          --subjects-per-client "$SPC" --batch-size "$BATCH" \
          "${EXTRA[@]}" --resample "$RESAMPLE" \
          --target-eps "$EPS_VAL" --target-delta "$DELTA" \
          --fl-rounds "$T" --epoch-budget "$T" \
          --seeds $SEEDS --dp-accountant-h "$ACCT_H" \
          --warmup-source "$WARMUP" --device "$DEVICE" \
          --output-dir "$CELL" 2>&1 | tee -a "$LOG"
      then :; else
        # The old `|| echo ...` made the pipeline SUCCEED, so overall_rc stayed 0 and a
        # failed cell looked like a clean run. Track it instead.
        echo "   [INFEASIBLE or error at eps=${EPS_VAL} for ${DATASET}/${MODEL}]" | tee -a "$LOG"
        FAILED+=("${DATASET}/${MODEL}@${EPS_VAL}"); overall_rc=1
      fi
    done
  done

  # --- merge per-cell CSVs; union of columns (spdnet/eegnet block keys differ) ---
  python - "$OUT" <<'PY' 2>&1 | tee -a "$LOG"
import csv, glob, os, sys
out = sys.argv[1]
rows = []
for p in sorted(glob.glob(os.path.join(out, "cells", "*", "clip_report.csv"))):
    with open(p) as f:
        rows.extend(csv.DictReader(f))
if not rows:
    print("   [merge] no per-cell CSVs found"); raise SystemExit(0)
fields = []
for r in rows:
    for k in r:
        if k not in fields:
            fields.append(k)
dest = os.path.join(out, "clip_report.csv")
with open(dest, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, restval="")
    w.writeheader(); w.writerows(rows)
n_cells = len(glob.glob(os.path.join(out, "cells", "*")))
print(f"   [merge] {len(rows)} rows from {n_cells} cells -> {dest}")
PY
done

echo ""
echo "== clip_report DONE (rc=$overall_rc): $(date -Is) =="
[ "${#SKIPPED[@]}" -gt 0 ] && printf '   SKIPPED (unfilled cells): %s\n' "${SKIPPED[*]}"
[ "${#FAILED[@]}"  -gt 0 ] && printf '   FAILED/INFEASIBLE: %s\n' "${FAILED[*]}"
echo "   merged CSV + log per dataset: $OUT_BASE/<dataset>/clip_report.csv"
echo "   READ:"
echo "     * per_block=1 -> judge SNR as sigma_g / C_g PER BLOCK, not the joint sigma/C."
echo "     * sigma_ratio = PriRFed Thm-7 accounting tax; ~5x at these T, and FLAT in eps."
echo "     * an INFEASIBLE line => that eps unreachable at T -> drop it from DP_EPS_LIST"
echo "       in BOTH this script and federated.sh."
exit "$overall_rc"