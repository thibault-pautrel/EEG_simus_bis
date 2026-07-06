#!/bin/bash
# file: condor/centralized/centralized_pergroup.sh
#
# PERSONALIZED (per-client-group) centralized upper bound for local-FC.
# For each subject GROUP (same grouping as the FL clients: SUBJ_PER_CLIENT
# subjects per group), trains an INDEPENDENT centralized model on that group's
# own data and evaluates on that group's own test split. Pooling the per-group
# test predictions (sample-weighted) reproduces the FL server's global_test_acc
# metric -> the matched "fully local, no collaboration" ceiling that local-FC
# is bounded above by.
#
# Uses the UNMODIFIED run_centralized_experiment.py (only --subjects varies), so
# there is no change to the training/model code. After it finishes, run
# pool_pergroup.py to get the pooled upper-bound number.
#
#   The dataset + grouping are set below. Force rerun: FORCE=1.
#
# NOTE on matching: FL splits ONCE globally then distributes test indices by
# subject; per-group centralized splits WITHIN each group. Same test SUBJECTS,
# slightly different exact partition -> this is an upper BOUND, not a sample-for-
# sample match (that's fine and honest for a ceiling).
set -uo pipefail

# >>> dataset + grouping (match the FL run for this dataset) <<<
DATASET="BNCI2014_001"       # BNCI2014_001 | Weibo2014 | Cho2017 | Schirrmeister2017
SUBJ_PER_GROUP=3             # MUST equal the FL SUBJ_PER_CLIENT (BNCI->3, others->2)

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

# --- scope / fixed knobs (match centralized.sh) -----------------------------
TASK=all_classes
EPOCHS=500
RESAMPLE=128
MODELS=(spdnet eegnet)
SEEDS=(7 42 123 400 800 1200 1600 2000 2400 2800)

# per-dataset full subject list (from data/registry.py DATASET_CONFIGS)
subjects_for() { case "$1" in
  BNCI2014_001)       seq 1 9 ;;
  Weibo2014)          seq 1 10 ;;
  Cho2017)            seq 1 52 ;;
  Schirrmeister2017)  seq 1 14 ;;
  PhysionetMI)        seq 1 109 ;;   # (88,92,100 excluded in registry; harmless for grouping)
  *) return 1 ;;
esac; }

# hyperparameters -- identical table to centralized.sh
lookup_hparams() {
  HIDDEN=TODO; BATCH=TODO; EPS=TODO; LR=TODO
  case "$1" in
    BNCI2014_001:spdnet)        HIDDEN=16; BATCH=24; EPS=8e-5; LR=3e-3 ;;
    BNCI2014_001:eegnet)                   BATCH=64;           LR=3e-3 ;;
    Weibo2014:spdnet)           HIDDEN=20; BATCH=16; EPS=2e-5; LR=3e-3 ;;
    Weibo2014:eegnet)                      BATCH=64;           LR=3e-3 ;;
    Cho2017:spdnet)             HIDDEN=16; BATCH=32; EPS=6e-5; LR=3e-3 ;;
    Cho2017:eegnet)                        BATCH=32;           LR=3e-3 ;;
    Schirrmeister2017:spdnet)   HIDDEN=16; BATCH=32; EPS=4e-6; LR=3e-3 ;;
    Schirrmeister2017:eegnet)              BATCH=64;           LR=3e-3 ;;
    PhysionetMI:spdnet)         HIDDEN=16; BATCH=16; EPS=1e-4; LR=3e-3 ;;
    PhysionetMI:eegnet)                    BATCH=32;           LR=3e-3 ;;
    *) echo "FATAL: no hparam entry for '$1'"; return 3 ;;
  esac
  return 0
}
need() { for v in "$@"; do
  [ "${!v}" = "TODO" ] && { echo "[skip] $v TODO for ${DATASET}:${MODEL}"; return 1; }
done; return 0; }

# --- build groups: chunk the subject list into SUBJ_PER_GROUP-sized groups ---
# NOTE: the array is named 'pg_groups' (not GROUPS) deliberately -- a bare
# 'GROUPS' collided with an environment variable on some hosts, silently
# corrupting the array. Built element-by-element (no slice/mapfile/procsub) for
# maximum portability. pg_groups[k] holds a space-joined subject list.
pg_subj=( $(subjects_for "$DATASET") )
pg_nsubj=${#pg_subj[@]}
[ "$pg_nsubj" -gt 0 ] || { echo "FATAL: no subjects for $DATASET (unknown dataset?)"; exit 1; }

pg_groups=()
pg_gid=0
pg_idx=0
while [ "$pg_idx" -lt "$pg_nsubj" ]; do
  pg_chunk=""
  pg_j=0
  while [ "$pg_j" -lt "$SUBJ_PER_GROUP" ] && [ $(( pg_idx + pg_j )) -lt "$pg_nsubj" ]; do
    pg_s="${pg_subj[$(( pg_idx + pg_j ))]}"
    if [ -z "$pg_chunk" ]; then pg_chunk="$pg_s"; else pg_chunk="$pg_chunk $pg_s"; fi
    pg_j=$(( pg_j + 1 ))
  done
  pg_groups[$pg_gid]="$pg_chunk"
  pg_gid=$(( pg_gid + 1 ))
  pg_idx=$(( pg_idx + SUBJ_PER_GROUP ))
done

echo "== host =="; hostname
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || echo "(no GPU visible)"
echo "== per-group centralized ${DATASET} spg=${SUBJ_PER_GROUP} subjects=${pg_nsubj} -> ${#pg_groups[@]} groups START: $(date -Is) =="
for _g in "${!pg_groups[@]}"; do echo "   group${_g}: [${pg_groups[$_g]}]"; done

overall_rc=0; FAILED=()

for MODEL in "${MODELS[@]}"; do
  lookup_hparams "${DATASET}:${MODEL}" || { overall_rc=3; FAILED+=("${MODEL}/lookup"); continue; }
  case "$MODEL" in
    spdnet) need HIDDEN BATCH EPS LR || { overall_rc=4; FAILED+=("${MODEL}/hparams"); continue; } ;;
    eegnet) need BATCH LR            || { overall_rc=4; FAILED+=("${MODEL}/hparams"); continue; } ;;
  esac
  echo ""; echo "#### ${MODEL}  hp{hidden=${HIDDEN} batch=${BATCH} eps=${EPS} lr=${LR}} ####"

  for SEED in "${SEEDS[@]}"; do
    for gid in "${!pg_groups[@]}"; do
      GROUP="${pg_groups[$gid]}"
      gtag=$(echo "$GROUP" | tr ' ' '-')      # e.g. "1-2-3"
      OUT="$BASE/centralized_pergroup/${DATASET}/${MODEL}/seed${SEED}/group${gid}_s${gtag}"
      mkdir -p "$OUT"
      RESULT="$OUT/centralized_results.json"
      if [ -z "${FORCE:-}" ] && [ -f "$RESULT" ]; then
        echo "-- ${MODEL} seed=${SEED} group${gid}[$gtag] SKIP: $(date -Is) --"; continue
      fi
      echo "-- ${MODEL} seed=${SEED} group${gid}[$gtag] start: $(date -Is) --"
      if [ "$MODEL" = "spdnet" ]; then
        python experiments/run_centralized_experiment.py \
          --model spdnet --dataset "$DATASET" --subjects $GROUP --task "$TASK" \
          --hidden-dim "$HIDDEN" --batch-size "$BATCH" --epsilon "$EPS" --learning-rate "$LR" \
          --epochs "$EPOCHS" --resample "$RESAMPLE" --seed "$SEED" \
          --experiment-name "centralized_pergroup_${DATASET}" \
          --save-dir "$OUT" > "$OUT/run.log" 2>&1
      else
        python experiments/run_centralized_experiment.py \
          --model eegnet --dataset "$DATASET" --subjects $GROUP --task "$TASK" \
          --batch-size "$BATCH" --learning-rate "$LR" \
          --epochs "$EPOCHS" --resample "$RESAMPLE" --seed "$SEED" \
          --experiment-name "centralized_pergroup_${DATASET}" \
          --save-dir "$OUT" > "$OUT/run.log" 2>&1
      fi
      rc=$?
      [ "$rc" -ne 0 ] && { overall_rc=$rc; FAILED+=("${MODEL}/seed${SEED}/group${gid}"); }
    done
  done
done

echo ""
echo "== per-group centralized ${DATASET} DONE (rc=$overall_rc): $(date -Is) =="
[ "${#FAILED[@]}" -gt 0 ] && printf '   FAILED: %s\n' "${FAILED[*]}"

# --- auto-pool the upper bound, but ONLY on a clean, complete run -----------
# Guard: skip pooling if anything failed/was skipped-incomplete or rc!=0, so a
# preempted/partial job does not emit a misleading upper bound over fewer
# groups/seeds. On resume, the final (complete) run will pool. --expect-groups
# is the actual group count, so pool_pergroup flags any seed short of it.
POOL="$BASE/experiments/pool_pergroup.py"
if [ "$overall_rc" -eq 0 ] && [ "${#FAILED[@]}" -eq 0 ] && [ -f "$POOL" ]; then
  echo ""
  echo "== pooling upper bound (${#pg_groups[@]} groups): $(date -Is) =="
  python "$POOL" \
    --root "$BASE/centralized_pergroup" \
    --datasets "$DATASET" \
    --expect-groups "${#pg_groups[@]}"
  pool_rc=$?
  echo "== pool done (rc=$pool_rc) =="
  # don't let a pooling hiccup mask the training rc, but do surface it
  [ "$pool_rc" -ne 0 ] && echo "   [warn] pooling returned rc=$pool_rc (training was fine)"
else
  echo "   [skip pooling] run incomplete (rc=$overall_rc, ${#FAILED[@]} failed) or pooler missing."
  echo "   After the full run completes, pool manually:"
  echo "     python $POOL --root $BASE/centralized_pergroup --datasets $DATASET --expect-groups ${#pg_groups[@]}"
fi
exit "$overall_rc"