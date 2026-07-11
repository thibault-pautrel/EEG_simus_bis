#!/bin/bash
# file: condor/dp_reports/clip_report_batch_sweep.sh
#
# DP BATCH-SIZE SWEEP -- which B minimises the calibrated sigma at a given target
# eps, at the REAL per-model T?  No training: this only runs the clip/accountant
# preview, so the whole sweep is minutes, not GPU-hours.
#
# WHY.  sigma is pinned by the accountant through
#       mu0 = 2C / (B * sigma)     ->    sigma = 2C / (B * mu0),
# and B enters mu0 in two OPPOSING ways:
#       q        = B / m_star            (bigger B -> bigger per-step loss)
#       n_steps  = T * ceil(m_max / B)   (bigger B -> FEWER compositions)
# C itself is the median per-sample gradient norm and is INDEPENDENT of B.  So the
# comparison across B is clean and direct: at fixed (eps, delta, T), the B with the
# SMALLEST sigma is the one that injects the least noise per unit signal.  Read the
# sigma column and pick the minimum.  (For DP-SGD, large B usually wins by a lot;
# the batch tuned for the NON-private sweep is not the batch to train privately at.)
#
# The federated batch sizes (24/16/32/64) are kept in the grid as the reference row.
#
# Override via environment:  DATASETS  BATCHES  EPS_LIST  OUT_DIR  SEEDS  DELTA
#                            WARMUP  DEVICE  RESAMPLE  ACCT_H
set -eo pipefail

# --- environment (mirror clip_report.sh) ------------------------------------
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
DATASETS="${DATASETS:-BNCI2014_001}"
OUT_BASE="${OUT_DIR:-$BASE/summaries/clip_report_batch}"
SEEDS="${SEEDS:-7 42}"
DELTA="${DELTA:-1e-5}"
WARMUP="${WARMUP:-val}"
DEVICE="${DEVICE:-cpu}"
RESAMPLE="${RESAMPLE:-128}"
ACCT_H="${ACCT_H:-0.05}"     # looser grid: this is a PREVIEW; sigma rounds UP
                             # (conservative). Re-check the chosen B at h=0.01.

# Batch grid. The tuned non-private batch of each cell is appended automatically
# below, so it always appears as the reference row even if not listed here.
read -r -a BATCHES <<< "${BATCHES:-32 64 128 256 512}"

# Keep the eps list short: the B-ranking is the same at every eps, so 3 points are
# enough to see it (and to check which eps stay feasible at the chosen B).
read -r -a EPS_LIST <<< "${EPS_LIST:-10.0 5.0 1.0}"

# --- per-(dataset, model) faithful config (MIRRORS federated.sh) ------------
lookup_cell() {   # $1 = "dataset:model" -> HIDDEN BATCH_TUNED EPS T
  HIDDEN=TODO; BATCH_TUNED=TODO; EPS=TODO; T=TODO
  case "$1" in
    BNCI2014_001:spdnet)  HIDDEN=16; BATCH_TUNED=24; EPS=8e-5; T=154 ;;
    BNCI2014_001:eegnet)             BATCH_TUNED=64;           T=236 ;;
    Cho2017:spdnet)       HIDDEN=16; BATCH_TUNED=32; EPS=6e-5; T=106 ;;
    Cho2017:eegnet)                  BATCH_TUNED=32;           T=207 ;;
    Weibo2014:spdnet)     HIDDEN=20; BATCH_TUNED=16; EPS=2e-5; T=172 ;;
    Weibo2014:eegnet)                BATCH_TUNED=64;           T=202 ;;
    *) echo "FATAL: no cell for '$1' -- add a case row"; return 3 ;;
  esac
  return 0
}

spc_for() { case "$1" in
  Weibo2014|Cho2017|Schirrmeister2017) echo 2 ;;
  BNCI2014_001|PhysionetMI)            echo 3 ;;
  *) echo 3 ;;
esac; }

# --- HARD GUARD: B <= m_star, else setup_dp raises (q = B/m_star must be <= 1) --
# m_star = smallest client's TRAIN size = trials/subject * spc * 0.75.
#   BNCI  : 576 * 3 * 0.75 = 1296  (the clip report measured m*=1288)
#   Weibo : 560 * 2 * 0.75 =  840
#   Cho   : 200 * 2 * 0.75 =  300   <-- small! B=512 would crash here.
# A 10% margin absorbs the class-stratification jitter of the global split.
mstar_for() { case "$1" in
  BNCI2014_001) echo 1160 ;;
  Weibo2014)    echo  756 ;;
  Cho2017)      echo  270 ;;
  *)            echo  256 ;;
esac; }

echo "== host =="; hostname
echo "== clip_report BATCH SWEEP  datasets=[${DATASETS}]  START: $(date -Is) =="
echo "   batches = ${BATCHES[*]}   eps = ${EPS_LIST[*]}   delta=${DELTA}  seeds=[${SEEDS}]"
echo "   READ: C is B-independent; pick the B with the SMALLEST sigma."
echo ""

overall_rc=0; SKIPPED=()

for DATASET in $DATASETS; do
  SPC=$(spc_for "$DATASET")
  MSTAR=$(mstar_for "$DATASET")
  echo "########## ${DATASET}  (spc=${SPC}, m_star~${MSTAR}) ##########"

  for MODEL in spdnet eegnet; do
    lookup_cell "${DATASET}:${MODEL}" || { overall_rc=3; SKIPPED+=("${DATASET}/${MODEL}:lookup"); continue; }
    if [ "$BATCH_TUNED" = TODO ] || [ "$T" = TODO ]; then
      echo "  [skip] ${DATASET}/${MODEL}: unfilled cell"; SKIPPED+=("${DATASET}/${MODEL}"); continue
    fi

    EXTRA=()
    [ "$MODEL" = spdnet ] && EXTRA=(--hidden-dim "$HIDDEN" --epsilon "$EPS")

    # grid = requested batches + the tuned (reference) batch, deduped, ascending
    GRID=$(printf '%s\n' "${BATCHES[@]}" "$BATCH_TUNED" | sort -n -u)

    for BS in $GRID; do
      if [ "$BS" -gt "$MSTAR" ]; then
        echo "  [skip] ${DATASET}/${MODEL} B=${BS} > m_star~${MSTAR} (q=B/m_star must be <= 1)"
        continue
      fi

      TAG=""; [ "$BS" -eq "$BATCH_TUNED" ] && TAG="   <-- tuned (non-private) batch"
      OUT="$OUT_BASE/${DATASET}/${MODEL}/B${BS}"
      mkdir -p "$OUT"
      LOG="$OUT/clip_report.log"

      for EPS_VAL in "${EPS_LIST[@]}"; do
        echo ""
        echo "------ ${DATASET}/${MODEL}  B=${BS}  target_eps=${EPS_VAL}  T=${T}  spc=${SPC} ------${TAG}"
        python -m experiments.clip_report \
          --datasets "$DATASET" \
          --models "$MODEL" \
          --subjects-per-client "$SPC" \
          --batch-size "$BS" \
          "${EXTRA[@]}" \
          --resample "$RESAMPLE" \
          --target-eps "$EPS_VAL" --target-delta "$DELTA" \
          --fl-rounds "$T" --epoch-budget "$T" \
          --seeds $SEEDS \
          --dp-accountant-h "$ACCT_H" \
          --warmup-source "$WARMUP" --device "$DEVICE" \
          --output-dir "$OUT" 2>&1 | tee -a "$LOG" || \
          echo "   [INFEASIBLE or error: ${DATASET}/${MODEL} B=${BS} eps=${EPS_VAL} -- sweep continues]" | tee -a "$LOG"
      done
    done
  done
done

echo ""
echo "== BATCH SWEEP DONE (rc=$overall_rc): $(date -Is) =="
[ "${#SKIPPED[@]}" -gt 0 ] && printf '   SKIPPED: %s\n' "${SKIPPED[*]}"
echo "   CSVs: $OUT_BASE/<dataset>/<model>/B<batch>/clip_report.csv"
echo ""
echo "   Collate with:"
echo "     find $OUT_BASE -name clip_report.csv | xargs awk 'FNR==1 && NR!=1 {next} {print FILENAME\",\"\$0}'"
echo ""
echo "   INTERPRETATION"
echo "     * C does NOT depend on B -> comparing sigma across B is apples-to-apples."
echo "     * The B with the smallest sigma injects the least noise per unit signal."
echo "     * If a large B wins, the DP runs should use it: the batch tuned on the"
echo "       NON-private sweep was chosen for optimisation, not for the accountant."
echo "       Disclose the DP-specific batch in the paper (and, ideally, re-run the"
echo "       non-private FL baseline at that same B so the DP-vs-nonDP gap is not"
echo "       confounded by a batch-size change)."
exit "$overall_rc"
