#!/bin/bash
# file: condor/centralized/pool_pergroup_only.sh
#
# POOLING ONLY -- reads the already-completed per-group centralized runs and
# writes the local-FC upper-bound summaries. It NEVER trains, NEVER deletes and
# NEVER touches any centralized_results.json: pool_pergroup.py only globs and
# reads them.
#
# The only files written are:
#     $ROOT/summary/<DATASET>/pergroup_upperbound.csv
# i.e. per-dataset subdirectories, so the pre-existing
#     $ROOT/summary/pergroup_upperbound.csv     (the earlier Weibo-only summary)
# is left untouched.
#
# Before pooling, each dataset is checked for completeness: the number of
# centralized_results.json found must equal  models x seeds x groups.  A dataset
# that is short is reported and SKIPPED, so a partial tree can never produce a
# misleading ceiling.
#
#   bash pool_pergroup_only.sh              # all three datasets
#   bash pool_pergroup_only.sh Cho2017      # or a subset
set -uo pipefail

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
ROOT="$BASE/centralized_pergroup"
POOL="$BASE/experiments/pool_pergroup.py"

cd "$BASE"                       || { echo "FATAL: cd $BASE";   exit 1; }
source "$BASE/venv/bin/activate" || { echo "FATAL: venv";       exit 1; }
export PYTHONUNBUFFERED=1

[ -d "$ROOT" ] || { echo "FATAL: no run tree at $ROOT"; exit 1; }
[ -f "$POOL" ] || { echo "FATAL: pooler not found at $POOL"; exit 1; }

# --- expected group count per dataset ---------------------------------------
# n_subjects / subjects_per_client, matching the FL clients exactly:
#   BNCI2014_001 :  9 subjects / 3 per client =  3 groups
#   Weibo2014    : 10 subjects / 2 per client =  5 groups
#   Cho2017      : 52 subjects / 2 per client = 26 groups
# All divide exactly -- no remainder group.
groups_for() { case "$1" in
  BNCI2014_001) echo 3  ;;
  Weibo2014)    echo 5  ;;
  Cho2017)      echo 26 ;;
  *) return 1 ;;
esac; }

N_MODELS=2                       # spdnet, eegnet
N_SEEDS=10                       # 7 42 123 400 800 1200 1600 2000 2400 2800

DATASETS=("$@")
[ "${#DATASETS[@]}" -eq 0 ] && DATASETS=(BNCI2014_001 Weibo2014 Cho2017)

echo "== pooling per-group upper bounds =="
echo "   root : $ROOT   (read-only)"
echo "   out  : $ROOT/summary/<dataset>/pergroup_upperbound.csv"
echo ""

overall_rc=0
SKIPPED=()

for DS in "${DATASETS[@]}"; do
  NG=$(groups_for "$DS") || { echo "[skip] $DS: unknown dataset"; SKIPPED+=("$DS"); overall_rc=1; continue; }
  [ -d "$ROOT/$DS" ]     || { echo "[skip] $DS: no directory $ROOT/$DS"; SKIPPED+=("$DS"); overall_rc=1; continue; }

  EXPECTED=$(( N_MODELS * N_SEEDS * NG ))
  FOUND=$(find "$ROOT/$DS" -name centralized_results.json | wc -l)

  printf '%-14s groups=%-3s expected=%-4s found=%-4s ' "$DS" "$NG" "$EXPECTED" "$FOUND"
  if [ "$FOUND" -ne "$EXPECTED" ]; then
    echo "INCOMPLETE -> skipped (no partial ceiling emitted)"
    SKIPPED+=("$DS ($FOUND/$EXPECTED)")
    overall_rc=1
    continue
  fi
  echo "complete"

  OUT_DIR="$ROOT/summary/$DS"
  mkdir -p "$OUT_DIR"
  python "$POOL" \
    --root "$ROOT" \
    --datasets "$DS" \
    --expect-groups "$NG" \
    --out-dir "$OUT_DIR"
  rc=$?
  [ "$rc" -ne 0 ] && { echo "   [warn] pooler returned rc=$rc for $DS"; overall_rc="$rc"; }
  echo ""
done

echo "== done (rc=$overall_rc) =="
if [ "${#SKIPPED[@]}" -gt 0 ]; then
  printf '   SKIPPED (incomplete or unknown): %s\n' "${SKIPPED[*]}"
fi
echo "   summaries:"
for DS in "${DATASETS[@]}"; do
  F="$ROOT/summary/$DS/pergroup_upperbound.csv"
  [ -f "$F" ] && echo "     $F"
done
exit "$overall_rc"
