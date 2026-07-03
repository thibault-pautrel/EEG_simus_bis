#!/bin/bash
# file: condor/dp_reports/clip_report.sh
#
# DP feasibility / sigma preview, RUN-FAITHFUL to the federated DP config, for ANY
# subset of datasets. Answers "which target epsilons are reachable / not pure noise
# at the REAL per-model T?" BEFORE launching the eps sweep. For each (dataset,model)
# it sweeps the same DP_EPS_LIST used by federated.sh and prints, per eps, the
# calibrated sigma and clip C (full vs local-fc). Read it as: sigma >> C => that eps
# is mostly noise; an INFEASIBLE line => that eps unreachable at this T (drop it).
#
# Pick datasets via the DATASETS knob (default = ALL_DATASETS; env overrides).
#
# Faithfulness (mirrors lookup_hparams + lookup_rounds + SUBJ_PER_CLIENT in federated.sh):
#   * --subjects-per-client per dataset (spc_for)  -> correct m_star/q; avoids B>m_star crash
#     MUST match federated.sh SUBJ_PER_CLIENT for that dataset (Weibo=2 -> 5 clients).
#   * spdnet driven with TUNED arch+batch: --hidden-dim H --epsilon E --batch-size B
#   * eegnet driven with its --batch-size  (no epsilon/hidden: irrelevant to it)
#   * --fl-rounds = per-(dataset,model) T; local_epochs=1 so --epoch-budget = T
#   * --target-delta 1e-5, --warmup-source val : match federated.sh
# sigma is what changes with T -> this MUST use the same T the DP runs will use.
#
# Override via environment:  DATASETS  OUT_DIR  SEEDS  DELTA  WARMUP  DEVICE  RESAMPLE
set -eo pipefail   # pipefail: a python failure is not masked by tee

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
ALL_DATASETS="BNCI2014_001 Weibo2014 Cho2017"
# For a bare `condor_submit`, this default is what runs. Change it (or set env
# DATASETS="...") to preview a different dataset.
DATASETS="${DATASETS:-$ALL_DATASETS}"
[ -z "$DATASETS" ] && DATASETS="$ALL_DATASETS"
OUT_BASE="${OUT_DIR:-$BASE/summaries/clip_report}"
SEEDS="${SEEDS:-7 42}"
DELTA="${DELTA:-1e-5}"
WARMUP="${WARMUP:-val}"
DEVICE="${DEVICE:-cpu}"
RESAMPLE="${RESAMPLE:-128}"
ACCT_H="${ACCT_H:-0.01}"     # accountant PLRV grid spacing; 0.05 = faster/looser (conservative,
                             # sigma rounds UP); 0.01 = tight. Fine for a feasibility preview.

# DP_EPS_LIST MUST match federated.sh. Edit BOTH together.
DP_EPS_LIST=(20.0 10.0 5.0 1.0)

# --- per-(dataset, model) faithful config -----------------------------------
# Mirrors federated.sh lookup_hparams (HIDDEN BATCH EPS) and lookup_rounds (T).
# T entries (clean 500-epoch p75): BNCI 154/236, Cho 106/207, Weibo 172/202;
# Schirr/Physionet still TODO.
lookup_cell() {   # $1 = "dataset:model"  -> sets HIDDEN BATCH EPS T (TODO if unset)
  HIDDEN=TODO; BATCH=TODO; EPS=TODO; T=TODO
  case "$1" in
    BNCI2014_001:spdnet)        HIDDEN=16; BATCH=24; EPS=8e-5; T=154 ;;
    BNCI2014_001:eegnet)                   BATCH=64;           T=236 ;;

    Cho2017:spdnet)             HIDDEN=16; BATCH=32; EPS=6e-5; T=106 ;;
    Cho2017:eegnet)                        BATCH=32;           T=207 ;;

    Weibo2014:spdnet)           HIDDEN=20; BATCH=16; EPS=2e-5; T=172 ;;   # clean 500ep p75 (was 193)
    Weibo2014:eegnet)                      BATCH=64;           T=202 ;;   # clean 500ep p75 (was 225 lower-bound)

    # Fill T from each dataset's aggregate_centralized.py output before previewing:
    Schirrmeister2017:spdnet)   HIDDEN=16; BATCH=32; EPS=4e-6; T=TODO ;;
    Schirrmeister2017:eegnet)              BATCH=64;           T=TODO ;;
    PhysionetMI:spdnet)         HIDDEN=16; BATCH=16; EPS=1e-4; T=TODO ;;
    PhysionetMI:eegnet)                    BATCH=32;           T=TODO ;;

    *) echo "FATAL: no clip_report cell for '$1' -- add a case row"; return 3 ;;
  esac
  return 0
}

# subjects-per-client per dataset -- MUST match federated.sh SUBJ_PER_CLIENT.
#   Weibo2014: 2 -> 10 subj / 2 = 5 clean clients.
#   others:    3 (default).
spc_for() { case "$1" in
  Weibo2014|Cho2017|Schirrmeister2017)                                     echo 2 ;;
  BNCI2014_001|PhysionetMI) echo 3 ;;
  *) echo 3 ;;
esac; }

echo "== host =="; hostname
echo "== clip_report (run-faithful sigma preview) datasets=[${DATASETS}] START: $(date -Is) =="
echo "   DP_EPS_LIST = ${DP_EPS_LIST[*]}   delta=${DELTA}   seeds=[${SEEDS}]   warmup=${WARMUP}"

overall_rc=0; SKIPPED=()
for DATASET in $DATASETS; do
  OUT="$OUT_BASE/${DATASET}"; mkdir -p "$OUT"
  LOG="$OUT/clip_report_${DATASET}.log"
  echo "" | tee "$LOG"
  echo "########## ${DATASET} ##########" | tee -a "$LOG"
  SPC=$(spc_for "$DATASET")
  echo "   subjects-per-client = ${SPC}" | tee -a "$LOG"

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
    [ "$MODEL" = spdnet ] && EXTRA=(--hidden-dim "$HIDDEN" --epsilon "$EPS")

    for EPS_VAL in "${DP_EPS_LIST[@]}"; do
      echo "" | tee -a "$LOG"
      echo "------ ${DATASET}/${MODEL}  target_eps=${EPS_VAL}  T=${T}  batch=${BATCH}  spc=${SPC} ------" | tee -a "$LOG"
      python -m experiments.clip_report \
        --datasets "$DATASET" \
        --models "$MODEL" \
        --subjects-per-client "$SPC" \
        --batch-size "$BATCH" \
        "${EXTRA[@]}" \
        --resample "$RESAMPLE" \
        --target-eps "$EPS_VAL" --target-delta "$DELTA" \
        --fl-rounds "$T" --epoch-budget "$T" \
        --seeds $SEEDS \
        --dp-accountant-h "$ACCT_H" \
        --warmup-source "$WARMUP" --device "$DEVICE" \
        --output-dir "$OUT" 2>&1 | tee -a "$LOG" || \
        echo "   [INFEASIBLE or error at eps=${EPS_VAL} for ${DATASET}/${MODEL} -- see above; sweep continues]" | tee -a "$LOG"
    done
  done
done

echo ""
echo "== clip_report DONE (rc=$overall_rc): $(date -Is) =="
if [ "${#SKIPPED[@]}" -gt 0 ]; then
  printf '   SKIPPED (unfilled cells): %s\n' "${SKIPPED[*]}"
fi
echo "   per-dataset CSVs + logs under: $OUT_BASE/<dataset>/"
echo "   READ: sigma rises as eps falls; sigma >> C => that eps is mostly noise;"
echo "         an INFEASIBLE line => that eps unreachable at T -> drop it from DP_EPS_LIST"
echo "         (in BOTH this script and federated.sh)."
exit "$overall_rc"