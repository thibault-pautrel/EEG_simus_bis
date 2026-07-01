#!/bin/bash
# file: condor/postprocess/clip_report.sh
#
# DP feasibility / sigma preview, RUN-FAITHFUL to the federated DP config, for ANY
# subset of datasets. Answers "which target epsilons are reachable / not pure noise
# at the REAL per-model T?" BEFORE launching the eps sweep. For each (dataset,model)
# it sweeps the same DP_EPS_LIST used by federated.sh and prints, per eps, the
# calibrated sigma and clip C (full vs local-fc). Read it as: sigma >> C => that eps
# is mostly noise; an INFEASIBLE line => that eps unreachable at this T (drop it).
#
# This is the multi-dataset sibling of aggregate_centralized.sh: pick datasets via
# the DATASETS knob (default all; set DATASETS="BNCI2014_001" for one).
#
# Faithfulness (mirrors lookup_hparams + lookup_rounds in federated.sh):
#   * --subjects-per-client per dataset  -> correct m_star/q; avoids B>m_star crash
#   * spdnet driven with TUNED arch+batch: --hidden-dim H --epsilon E --batch-size B
#     (C is eps/hidden-dependent for spdnet; sigma is B-dependent)
#   * eegnet driven with its --batch-size  (no epsilon/hidden: irrelevant to it)
#   * --fl-rounds = per-(dataset,model) T; local_epochs=1 so --epoch-budget = T
#   * --seeds 7 42 123 : per-seed C+sigma, matching each fl_results.json dp_budget
#   * --target-delta 1e-5, --warmup-source val : match federated.sh
# sigma is what changes with T -> this MUST use the same T the DP runs will use.
#
# Override via environment (or the .sub):
#   DATASETS   space-separated subset to run        (default: all 5; "" also = all)
#   OUT_DIR    where CSV/log go                      (default $BASE/summaries/clip_report)
#   SEEDS      seeds for per-seed C/sigma            (default "7 42 123")
#   DELTA, WARMUP, DEVICE, RESAMPLE                  (defaults 1e-5 / val / cpu / 128)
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
ALL_DATASETS="BNCI2014_001"
# To run ONE dataset under a bare `condor_submit clip_report.sub`, replace
# "$ALL_DATASETS" below with e.g. "BNCI2014_001" (env DATASETS still overrides if set).
DATASETS="${DATASETS:-$ALL_DATASETS}"          # empty -> handled below as "all"
[ -z "$DATASETS" ] && DATASETS="$ALL_DATASETS"
OUT_BASE="${OUT_DIR:-$BASE/summaries/clip_report}"
SEEDS="${SEEDS:-7 42 123 400 800 1200 1600 2000 2400 2800}"
DELTA="${DELTA:-1e-5}"
WARMUP="${WARMUP:-val}"
DEVICE="${DEVICE:-cpu}"
RESAMPLE="${RESAMPLE:-128}"

# DP_EPS_LIST MUST match federated.sh. Edit BOTH together.
DP_EPS_LIST=(50.0 30.0 20.0 15.0 10.0 8.0 6.0 3.0 2.0 1.0)

# --- per-(dataset, model) faithful config -----------------------------------
# Mirrors federated.sh lookup_hparams (HIDDEN BATCH EPS) and lookup_rounds (T).
# spdnet: needs HIDDEN, EPS, BATCH, T.   eegnet: needs BATCH, T (no eps/hidden).
# T entries: BNCI 154/236, Cho 106/207, Weibo 193/225; Schirr/Physionet still TODO.
lookup_cell() {   # $1 = "dataset:model"  -> sets HIDDEN BATCH EPS T (TODO if unset)
  HIDDEN=TODO; BATCH=TODO; EPS=TODO; T=TODO
  case "$1" in
    BNCI2014_001:spdnet)        HIDDEN=16; BATCH=24; EPS=8e-5; T=154 ;;
    BNCI2014_001:eegnet)                   BATCH=64;           T=236 ;;

    Cho2017:spdnet)             HIDDEN=16; BATCH=32; EPS=6e-5; T=106 ;;
    Cho2017:eegnet)                        BATCH=32;           T=207 ;;

    Weibo2014:spdnet)           HIDDEN=20; BATCH=16; EPS=2e-5; T=193 ;;
    Weibo2014:eegnet)                      BATCH=64;           T=225 ;;

    # Fill T from each dataset's aggregate_centralized.py output before previewing:
    Schirrmeister2017:spdnet)   HIDDEN=16; BATCH=32; EPS=4e-6; T=TODO ;;
    Schirrmeister2017:eegnet)              BATCH=64;           T=TODO ;;
    PhysionetMI:spdnet)         HIDDEN=16; BATCH=16; EPS=1e-4; T=TODO ;;
    PhysionetMI:eegnet)                    BATCH=32;           T=TODO ;;

    *) echo "FATAL: no clip_report cell for '$1' -- add a case row"; return 3 ;;
  esac
  return 0
}

# subjects-per-client per dataset (all 3 here; edit if a dataset federates differently)
spc_for() { case "$1" in
  BNCI2014_001|Cho2017|Weibo2014|Schirrmeister2017|PhysionetMI) echo 3 ;;
  *) echo 3 ;;
esac; }

echo "== host =="; hostname
echo "== clip_report (run-faithful sigma preview) datasets=[${DATASETS}] START: $(date -Is) =="
echo "   DP_EPS_LIST = ${DP_EPS_LIST[*]}   delta=${DELTA}   seeds=[${SEEDS}]   warmup=${WARMUP}"

# run clip_report once per (dataset, model, eps): the .py takes a single --target-eps,
# so the eps sweep is the shell loop. One CSV/log per dataset under OUT_BASE/<dataset>.
overall_rc=0; SKIPPED=()
for DATASET in $DATASETS; do
  OUT="$OUT_BASE/${DATASET}"; mkdir -p "$OUT"
  LOG="$OUT/clip_report_${DATASET}.log"
  echo "" | tee "$LOG"
  echo "########## ${DATASET} ##########" | tee -a "$LOG"
  SPC=$(spc_for "$DATASET")

  for MODEL in spdnet eegnet; do
    lookup_cell "${DATASET}:${MODEL}" || { overall_rc=3; SKIPPED+=("${DATASET}/${MODEL}:lookup"); continue; }
    # required knobs present? (spdnet needs HIDDEN+EPS too)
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

    # spdnet-only tuned arch flags; eegnet omits them
    EXTRA=()
    [ "$MODEL" = spdnet ] && EXTRA=(--hidden-dim "$HIDDEN" --epsilon "$EPS")

    for EPS_VAL in "${DP_EPS_LIST[@]}"; do
      echo "" | tee -a "$LOG"
      echo "------ ${DATASET}/${MODEL}  target_eps=${EPS_VAL}  T=${T}  batch=${BATCH}  spc=${SPC} ------" | tee -a "$LOG"
      # --epoch-budget = T because local_epochs = 1 (1 round = 1 epoch of exposure).
      # `|| echo` so an INFEASIBLE eps (calibrate_sigma raises) is reported and the
      # sweep continues to the next eps instead of aborting (set -e would abort).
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