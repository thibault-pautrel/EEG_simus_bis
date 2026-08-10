#!/bin/bash
# file: condor/dp_fed/verify_gn.sh
#
# PRE-FLIGHT for the GroupNorm arm.  Run this ONCE after deploying the patched files and
# BEFORE queueing the 120 (or 240) real runs.  Nothing here is an experiment: three
# 3-round smoke runs and a set of assertions, ~minutes.
#
# WHAT IT CHECKS, and why each one matters:
#
#   1. models/eegnet.py self-test
#      The federation-scope contract: `groupnorm_local_*` carries the LOCAL_NORM_TOKEN
#      and is matched as client-local, `groupnorm_fed_*` does not and is federated.  That
#      naming is the ONLY channel by which federated/aggregation.py -- which sees state
#      dicts and no module tree -- can learn the scope.  Also asserts the 'batch' arm is
#      key-for-key unchanged, so existing checkpoints still load.
#
#   2. federated/param_groups.py self-test
#      The module-tree identifier must agree with the state-dict one.  If they disagree,
#      a parameter can be local on receive and aggregated on send, or vice versa.
#
#   3. BatchNorm smoke (3 rounds)
#      Backward compatibility: the default path must be untouched, and this run is also
#      the MECHANISM REFERENCE for checks 4 and 5.
#
#   4. GroupNorm / local scope smoke (3 rounds)   <-- THE IMPORTANT ONE
#      dp_local_norm_frozen must be 3.  If it reads 0 the affine was never frozen, which
#      means it is being trained on the private batch OUTSIDE the accounting: the run
#      would complete, report a valid-looking (eps, delta), and be wrong.  This is the
#      one failure mode that is silent, so it is checked explicitly.
#
#   5. GroupNorm / federated scope smoke (3 rounds)
#      dp_local_norm_frozen must be 0 (nothing is local there) and the affine must be
#      inside the DP scope instead.
#
#   6. Mechanism parity across all three
#      n_steps, q, C, tau, B must be IDENTICAL: only the normalisation changes.  sigma
#      and mu0 are compared with a tolerance, not for equality -- sigma comes out of a
#      numerical root-find and is not bit-reproducible across runs (~1e-11 relative).
#
# Output -> verify_gn/ (a scratch tree; NOT fl_final, so nothing real is touched).
#
# MODES:
#   bash verify_gn.sh            everything (unit tests + 3 smoke runs + assertions)
#   bash verify_gn.sh --unit     only the two python self-tests (seconds, no data)
#
# Exits nonzero on the first failure, and prints what to look at.
set -uo pipefail

ONLY_UNIT=0
[ "${1:-}" = "--unit" ] && ONLY_UNIT=1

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

VERIFY_ROOT="$BASE/verify_gn"
DATASET=BNCI2014_001
SEED=7
ROUNDS=3

fail() { echo ""; echo "########## FAILED: $1"; echo "$2"; exit 1; }

echo "=========================================================================="
echo " GroupNorm pre-flight   $(date -Is)"
echo "=========================================================================="

# ---- 1 & 2: unit self-tests ------------------------------------------------
echo ""
echo "[1/6] models/eegnet.py  (federation-scope contract, all three arms)"
python models/eegnet.py > "$TMPDIR/verify_eegnet.log" 2>&1 \
  || fail "models/eegnet.py self-test" "$(tail -25 "$TMPDIR/verify_eegnet.log")"
tail -1 "$TMPDIR/verify_eegnet.log" | sed 's/^/      /'

echo ""
echo "[2/6] federated/param_groups.py  (module-tree identifier agrees)"
python federated/param_groups.py > "$TMPDIR/verify_pg.log" 2>&1 \
  || fail "federated/param_groups.py self-test" "$(tail -25 "$TMPDIR/verify_pg.log")"
tail -1 "$TMPDIR/verify_pg.log" | sed 's/^/      /'

if [ "$ONLY_UNIT" = "1" ]; then
  echo ""
  echo "=========================================================================="
  echo " UNIT CHECKS PASSED. Re-run without --unit for the smoke runs."
  echo "=========================================================================="
  exit 0
fi

# ---- 3-5: three 3-round smoke runs ----------------------------------------
smoke() {   # smoke <label> <extra args...>
  local LABEL="$1"; shift
  local OUT="$VERIFY_ROOT/${LABEL}"
  mkdir -p "$OUT"
  rm -f "$OUT/fl_results.json"
  python experiments/run_federated_experiment.py \
    --dataset "$DATASET" --task all_classes \
    --model eegnet --aggregation fedavg \
    --subjects-per-client 3 \
    --rounds "$ROUNDS" --local-epochs 1 \
    --client-fraction 1.0 \
    --resample 128 --seed "$SEED" \
    --batch-size 96 --learning-rate 3e-3 \
    --lr-schedule cosine --lr-min 1e-4 \
    --dp-enabled --dp-target-eps 20.0 --dp-target-delta 1e-5 \
    --dp-warmup-source val --dp-accountant-h 0.01 \
    --dp-clip-C 1.0 \
    "$@" \
    --experiment-name "verify_gn" \
    --save-dir "$OUT" > "$OUT/run.log" 2>&1
  local rc=$?
  [ "$rc" -ne 0 ] && fail "smoke run '$LABEL' (rc=$rc)" "$(tail -30 "$OUT/run.log")"
  [ -f "$OUT/fl_results.json" ] || fail "smoke run '$LABEL' produced no fl_results.json" \
    "$(tail -30 "$OUT/run.log")"
  echo "      ok -> $OUT"
}

echo ""
echo "[3/6] BatchNorm smoke (${ROUNDS} rounds) -- backward compatibility + mechanism reference"
smoke batch --eegnet-norm-type batch

echo ""
echo "[4/6] GroupNorm / LOCAL scope smoke (${ROUNDS} rounds)"
smoke gn_local --eegnet-norm-type group --eegnet-norm-scope local --eegnet-norm-groups 4

echo ""
echo "[5/6] GroupNorm / FEDERATED scope smoke (${ROUNDS} rounds)"
smoke gn_fed --eegnet-norm-type group --eegnet-norm-scope federated --eegnet-norm-groups 4

# ---- 6: assertions ---------------------------------------------------------
echo ""
echo "[6/6] assertions"
VERIFY_ROOT="$VERIFY_ROOT" python - <<'PYEOF'
import json, math, os, re, sys

root = os.environ["VERIFY_ROOT"]
bad = []

def budget(label):
    with open(f"{root}/{label}/fl_results.json") as f:
        return json.load(f)["dp_budget"]

def frozen_count(label):
    """local_norm_frozen as printed by the clients on their first DP round.

    Read off the run log rather than fl_results.json because client metrics are not
    propagated into the round history -- dp_client prints the counts precisely so this
    check is possible.
    """
    with open(f"{root}/{label}/run.log") as f:
        hits = re.findall(r"local_norm_frozen=(\d+)", f.read())
    return int(hits[0]) if hits else None


def bn_frozen_count(label):
    with open(f"{root}/{label}/run.log") as f:
        hits = re.findall(r"bn_frozen=(\d+)", f.read())
    return int(hits[0]) if hits else None

b, gl, gf = budget("batch"), budget("gn_local"), budget("gn_fed")

def check(cond, msg):
    print(f"      {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        bad.append(msg)

# --- backward compatibility: the default path is untouched -------------------
check(b["bn_source"] == "public:val", f'batch: bn_source == public:val (got {b["bn_source"]})')
check(b["n_bn_layers"] == 3,          f'batch: n_bn_layers == 3 (got {b["n_bn_layers"]})')
check(b.get("n_groupnorm_layers", 0) == 0, "batch: no GroupNorm layers")

# --- the GroupNorm arms use NO public data for normalisation -----------------
for name, x in (("gn_local", gl), ("gn_fed", gf)):
    check(x["bn_source"] == "per_sample:groupnorm",
          f'{name}: bn_source == per_sample:groupnorm (got {x["bn_source"]})')
    check(x["n_bn_layers"] == 0, f'{name}: n_bn_layers == 0 (got {x["n_bn_layers"]})')
    check(x.get("n_groupnorm_layers") == 3,
          f'{name}: n_groupnorm_layers == 3 (got {x.get("n_groupnorm_layers")})')

# --- THE CRITICAL ONE -------------------------------------------------------
# local scope: the affine is client-local, so it MUST be frozen. 0 here means it is
# being trained on the private batch outside the accounting -- silent, and fatal.
nl, nf, nb = frozen_count("gn_local"), frozen_count("gn_fed"), frozen_count("batch")
check(nl == 3, f"gn_local: local_norm_frozen == 3 (got {nl})  <-- affine frozen")
check(nf == 0, f"gn_fed:   local_norm_frozen == 0 (got {nf})  <-- affine federated")
check(nb == 0, f"batch:    local_norm_frozen == 0 (got {nb})  <-- no non-BN norm")
check(bn_frozen_count("batch") == 3,
      f"batch:    bn_frozen == 3 (got {bn_frozen_count('batch')})")
for name in ("gn_local", "gn_fed"):
    check(bn_frozen_count(name) == 0, f"{name}: bn_frozen == 0 (no BatchNorm present)")

# --- mechanism parity: only the normalisation changed -----------------------
for k in ("n_steps", "q", "C", "tau", "B", "m_star", "m_max", "T"):
    check(b[k] == gl[k] == gf[k],
          f"mechanism: {k} identical across arms ({b[k]}, {gl[k]}, {gf[k]})")
for k in ("sigma", "mu0"):
    ok = (math.isclose(b[k], gl[k], rel_tol=1e-6)
          and math.isclose(b[k], gf[k], rel_tol=1e-6))
    check(ok, f"mechanism: {k} agrees to 1e-6 (root-find is not bit-reproducible)")

print()
if bad:
    print(f"########## {len(bad)} ASSERTION(S) FAILED")
    for m in bad:
        print(f"    - {m}")
    sys.exit(1)
print("ALL ASSERTIONS PASSED")
PYEOF
rc=$?
[ "$rc" -ne 0 ] && exit "$rc"

echo ""
echo "=========================================================================="
echo " PRE-FLIGHT PASSED  $(date -Is)"
echo " Safe to queue the real runs:"
echo "   SCOPES=\"local\" bash real_eegnet_gn.sh --list > combos_gn.txt   # 120"
echo "   condor_submit real_eegnet_gn.sub"
echo " Scratch output is in ${VERIFY_ROOT} -- delete it whenever."
echo "=========================================================================="
exit 0