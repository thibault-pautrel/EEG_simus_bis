#!/bin/bash
# file: condor/dp_fed/real_half.sh
#
# THE FULL CAMPAIGN AT HALF CLIENT PARTICIPATION.
# Output -> fl_final_half/   (mirrors fl_final/ exactly, so every analysis script works
#                             unchanged with --root fl_final_half)
#
# WHAT CHANGES: --client-fraction 0.5 instead of 1.0. Nothing else.
#
# WHAT THIS MEANS FOR THE PRIVACY BUDGET -- read before interpreting anything.
# setup_dp computes n_steps = T * local_epochs * ceil(m_max/B), with NO client_fraction
# term. So sigma, q, mu0 and the realized eps come out IDENTICAL to the full-participation
# runs. That is deliberate and it is sound: under half participation a client actually
# trains in only about T/2 rounds, so its records are composed over about half as many
# steps, and charging the full T*tau is a valid UPPER bound. It is simply not tight.
#
#   * The comparison is therefore "same epsilon, same sigma, half the participation",
#     which is the clean protocol comparison and needs no new analysis.
#   * A TIGHTER accounting -- charging ceil(T * f) * tau -- would require either a
#     deterministic participation schedule or a concentration argument over the random
#     one. That is a paper-level claim, not a flag. Do not quietly assume it.
#   * Client subsampling contributes NO amplification here either: participation is
#     observable to an honest-but-curious server. orchestration.py already refuses to
#     claim any, and that is unchanged.
#   * VERIFY, do not assume: sigma/q/n_steps in fl_final_half must equal fl_final at the
#     same (dataset, model, eps). If they differ, something else changed too.
#
# The PriRFed comparison block now emits its rho = s/N row (it was inert at full
# participation), so those numbers become live -- report the rho=1 row as the headline and
# the rho<1 row a-fortiori, exactly as at full participation.
#
# ROUNDS ARE UNCHANGED. T stays at the full-participation value, so each client performs
# about half as many local updates over the run. That is what "half participation" means
# as a protocol; do NOT double T to compensate, or the comparison confounds participation
# with compute budget. Expect worse utility -- that is the measurement.
#
# retavg HAS BEEN RE-SCREENED at f=0.5 and runs at 2e-2 / 1.5e-2 / 1.5e-2 (see
# retavg_lr() below). Two of the three moved relative to full participation, in opposite
# directions, so do not reuse the f=1.0 rates if you change the participation fraction
# again -- re-screen with:
#     cd ../federated
#     CLIENT_FRACTION=<f> RESULTS_SUFFIX=_<tag> MODES="inf dp0" \
#       SEEDS="7 42 123 400 800 1200 1600 2000 2400 2800" bash sweep_retavg_lr.sh --list
#
# GRID: 30 arm x mode combos per (dataset, seed) x 3 datasets x 10 seeds = 900 runs.
#   spdnet   {projavg,rlavg,retavg} x {inf,dp0,20,10,5}   = 15
#   eegnet   BatchNorm              x {inf,dp0,20,10,5}   =  5
#   eegnet   BN+affine              x {dp0,20,10,5}       =  4   (shares eegnet epsinf)
#   eegnet   BN-init                x {20}                =  1
#   eegnet   GroupNorm              x {inf,dp0,20,10,5}   =  5
#
# MODES:
#   bash real_half.sh --list                        "DATASET ARM MODE SEED"
#   bash real_half.sh <DATASET> <ARM> <MODE> <SEED> run exactly one
#   bash real_half.sh                               loop all (interactive ONLY)
#
#   Subset with env vars. RUN THE SPDNet BLOCK FIRST -- it contains retavg, the only arm
#   with a failure mode that a screen cannot fully rule out, so problems surface after 450
#   jobs rather than 900:
#     ARMS="spd_projavg spd_rlavg spd_retavg" bash real_half.sh --list   # 450
#     ARMS="eeg_bn eeg_bnaffine eeg_bninit eeg_gn" bash real_half.sh --list   # 450
#
#   Sanity-check one retavg run before queueing anything (the RUN line prints the lr,
#   which should read 2e-2 on BNCI2014_001):
#     bash real_half.sh BNCI2014_001 spd_retavg 20.0 7
set -uo pipefail

DATASETS=${DATASETS:-"BNCI2014_001 Cho2017 Weibo2014"}
SEEDS=${SEEDS:-"7 42 123 400 800 1200 1600 2000 2400 2800"}
ARMS=${ARMS:-"spd_projavg spd_rlavg spd_retavg eeg_bn eeg_bnaffine eeg_bninit eeg_gn"}

CLIENT_FRACTION=${CLIENT_FRACTION:-0.5}
SCHED=cosine
LR_MIN=1e-4
DP_DELTA=1e-5
DP_WARMUP_SRC=val
DP_ACCT_H=0.01
CLIP_C=1.0
NORM_GROUPS=4

# --- per-dataset configs, identical to the full-participation campaign -------
#   dataset : spc  spdB  spdLR  hidden reeig  spdT   eegB  eegLR  eegT
cfg() {
  case "$1" in
    BNCI2014_001) echo "3 96 6e-2 16 8e-5 154  96 3e-3 236" ;;
    Cho2017)      echo "2 32 1e-1 16 6e-5 106  32 3e-3 207" ;;
    Weibo2014)    echo "2 96 3e-2 20 2e-5 172  64 3e-3 202" ;;
    *) echo "" ;;
  esac
}

# retavg runs at its own rate: its inverse polar retraction is only defined while every
# client stays within 90 degrees (principal angle) of the aggregate, and the shared SPDNet
# rates violate that. These are the HALF-PARTICIPATION picks, screened separately at
# f=0.5 over 5 rates x 2 binding modes x 10 seeds (fl_sweep_retavg_half/), selected as the
# largest rate completing at EVERY seed in BOTH modes:
#
#     dataset          f=1.0    f=0.5    note
#     BNCI2014_001      3e-2     2e-2    tightened (3e-2 loses 2/10 at epsinf)
#     Cho2017         1.5e-2   1.5e-2    unchanged (3e-2 and 2e-2 both fail)
#     Weibo2014         1e-2   1.5e-2    LOOSENED
#
# The shift is not uniform -- BNCI tightens while Weibo loosens -- because the domain
# constraint is on each client's drift from the AGGREGATE, and half participation changes
# which clients form it. That is why these were screened rather than inherited.
#
# The env overrides exist for re-screening only. NOTE they will NOT reach a condor job:
# the .sub sets getenv = False, so an exported variable is invisible to the payload. Edit
# the defaults here, or add an `environment = "..."` line to the .sub -- do not rely on
# exporting in the submitting shell.
retavg_lr() {
  case "$1" in
    BNCI2014_001) echo "${HALF_RETAVG_LR_BNCI:-2e-2}" ;;
    Cho2017)      echo "${HALF_RETAVG_LR_CHO:-1.5e-2}" ;;
    Weibo2014)    echo "${HALF_RETAVG_LR_WEIBO:-1.5e-2}" ;;
  esac
}

modes_for() {
  case "$1" in
    spd_projavg|spd_rlavg|spd_retavg|eeg_bn|eeg_gn) echo "inf dp0 20.0 10.0 5.0" ;;
    eeg_bnaffine) echo "dp0 20.0 10.0 5.0" ;;
    eeg_bninit)   echo "20.0" ;;
    *) echo "" ;;
  esac
}

if [ "${1:-}" = "--list" ]; then
  for d in ${DATASETS}; do
    for a in ${ARMS}; do
      for m in $(modes_for "$a"); do
        for s in ${SEEDS}; do echo "$d $a $m $s"; done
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
RESULTS_ROOT="$BASE/fl_final_half"

# ===========================================================================
#  run_one  DATASET ARM MODE SEED
# ===========================================================================
run_one() {
  local DATASET="$1" ARM="$2" MODE="$3" SEED="$4"

  local SPC SB SLR HID REEIG ST EB ELR ET
  read -r SPC SB SLR HID REEIG ST EB ELR ET <<< "$(cfg "$DATASET")"
  [ -z "${ET:-}" ] && { echo "FATAL: no config for $DATASET"; return 1; }

  # arm -> model, aggregation, output directory, model-specific flags
  local MODEL AGG OUTARM B LR T ARM_ARGS=""
  case "$ARM" in
    spd_projavg|spd_rlavg|spd_retavg)
      MODEL=spdnet; OUTARM=spdnet; AGG="${ARM#spd_}"
      B=$SB; T=$ST; LR=$SLR
      [ "$AGG" = retavg ] && LR="$(retavg_lr "$DATASET")"
      ARM_ARGS="--hidden-dim $HID --epsilon $REEIG"
      ;;
    eeg_bn)       MODEL=eegnet; OUTARM=eegnet;          AGG=fedavg; B=$EB; LR=$ELR; T=$ET ;;
    eeg_bnaffine) MODEL=eegnet; OUTARM=eegnet_bnaffine; AGG=fedavg; B=$EB; LR=$ELR; T=$ET
                  ARM_ARGS="--dp-bn-mode public_trainable" ;;
    eeg_bninit)   MODEL=eegnet; OUTARM=eegnet_bninit;   AGG=fedavg; B=$EB; LR=$ELR; T=$ET
                  ARM_ARGS="--dp-bn-mode init_frozen" ;;
    eeg_gn)       MODEL=eegnet; OUTARM=eegnet_gn_local; AGG=fedavg; B=$EB; LR=$ELR; T=$ET
                  ARM_ARGS="--eegnet-norm-type group --eegnet-norm-scope local \
                            --eegnet-norm-groups $NORM_GROUPS" ;;
    *) echo "FATAL: unknown arm '$ARM'"; return 1 ;;
  esac

  # mode -> tag + DP flags. eeg_bn keeps the epsinf_frozenbn tag it has in fl_final, so
  # the analysis scripts find its sigma=0 anchor where they expect it.
  local TAG DP_ARGS=""
  case "$MODE" in
    inf) TAG=epsinf ;;
    dp0)
      TAG=epsinf_dp0
      [ "$ARM" = eeg_bn ] && TAG=epsinf_frozenbn
      DP_ARGS="--dp-enabled --dp-target-eps 20.0 --dp-target-delta ${DP_DELTA} \
               --dp-warmup-source ${DP_WARMUP_SRC} --dp-accountant-h ${DP_ACCT_H} \
               --dp-clip-C ${CLIP_C} --dp-sigma-override 0" ;;
    *)
      TAG="eps${MODE}"
      DP_ARGS="--dp-enabled --dp-target-eps ${MODE} --dp-target-delta ${DP_DELTA} \
               --dp-warmup-source ${DP_WARMUP_SRC} --dp-accountant-h ${DP_ACCT_H} \
               --dp-clip-C ${CLIP_C}" ;;
  esac
  # bninit / bnaffine differ from eeg_bn only once DP is on, so they have no epsinf of
  # their own; modes_for already excludes it for bnaffine and bninit.

  local OUT="$RESULTS_ROOT/${DATASET}/${OUTARM}/${TAG}/${AGG}/seed${SEED}"
  mkdir -p "$OUT"
  if [ -z "${FORCE:-}" ] && [ -f "$OUT/fl_results.json" ]; then
    echo "SKIP  ${DATASET} ${ARM} ${TAG} seed=${SEED}"; return 0
  fi
  echo "RUN   ${DATASET} ${ARM} ${TAG} seed=${SEED}  f=${CLIENT_FRACTION} B=${B} lr=${LR} T=${T}  $(date -Is)"

  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model "$MODEL" --aggregation "$AGG" \
    --subjects-per-client "$SPC" \
    --rounds "$T" --local-epochs 1 \
    --client-fraction "$CLIENT_FRACTION" \
    --resample 128 --seed "$SEED" \
    --batch-size "$B" --learning-rate "$LR" \
    --lr-schedule "$SCHED" --lr-min "$LR_MIN" \
    $ARM_ARGS $DP_ARGS \
    --experiment-name "half_${DATASET}" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  echo "      done rc=$rc  $(date -Is)"
  if [ "$rc" -ne 0 ] && grep -q "not positive definite" "$OUT/run.log" 2>/dev/null; then
    echo "      !! retavg DOMAIN FAILURE at half participation -- re-screen the lr."
    grep -o 'min eig [^)]*' "$OUT/run.log" | head -1
  fi
  [ "$rc" -ne 0 ] && tail -15 "$OUT/run.log"
  return $rc
}

if [ "$#" -eq 4 ]; then
  run_one "$1" "$2" "$3" "$4"; exit $?
fi

N=$(bash "$0" --list | wc -l)
echo "=========================================================================="
echo " HALF PARTICIPATION (f=${CLIENT_FRACTION}) -> ${RESULTS_ROOT}   ${N} runs"
echo " arms=[${ARMS}]  datasets=[${DATASETS}]"
echo " NB: ${N} sequential runs is a WALL risk -- prefer: --list | condor queue."
echo "=========================================================================="
rc=0; i=0
while read -r d a m s; do
  i=$((i+1)); echo "[$i/$N]"; run_one "$d" "$a" "$m" "$s" || rc=$?
done < <(bash "$0" --list)
echo "=========================================================================="
echo " half-participation campaign DONE rc=$rc  $(date -Is)"
echo " analyse with:  python3 analysis/make_results.py --root fl_final_half --out paper_figs_half"
echo "=========================================================================="
exit "$rc"
