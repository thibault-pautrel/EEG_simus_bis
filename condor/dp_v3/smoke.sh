#!/bin/bash
# file: condor/dp_v3/smoke.sh
#
# Smoke tests of the DP-v3 code, before any campaign job.  One test per call:
#
#   bash smoke.sh central        3 cosine epochs, last epoch reported
#   bash smoke.sh central_guard  same run WITH early stopping: must be refused
#   bash smoke.sh fed            2 rounds, ProjAvg, non-private, last round reported
#   bash smoke.sh prirfed        2 rounds, RetAvg, DP with PriRFed accounting
#   bash smoke.sh --list         the four names, for smoke.sub
#
# Each test runs, then checks its own output, and ends with PASS or FAIL.
# Output: results/dp_v3_smoke/<test>/   (deleted at the start of each test)
set -uo pipefail

TESTS="central central_guard fed prirfed"
if [ "${1:-}" = "--list" ]; then for t in $TESTS; do echo "$t"; done; exit 0; fi
TEST="${1:?usage: smoke.sh <central|central_guard|fed|prirfed>}"

BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE"                          || { echo "FATAL: cd";   exit 1; }
source "$BASE/venv/bin/activate"    || { echo "FATAL: venv"; exit 1; }
export MNE_DATA=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_BNCI_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_GIGADB_PATH=/uds_data/listic/thibaultp/mne_data
export MNE_DATASETS_WEIBO_PATH=/uds_data/listic/thibaultp/mne_data
export TMPDIR=/uds_data/listic/thibaultp/tmp
export PYTHONUNBUFFERED=1

OUT="$BASE/results/dp_v3_smoke/$TEST"
rm -rf "$OUT" && mkdir -p "$OUT"
LOG="$OUT/run.log"

SPD=(--dataset BNCI2014_001 --task all_classes --resample 128 --seed 1
     --model spdnet --hidden-dim 16 --epsilon 8e-5)
CENTRAL=("${SPD[@]}" --batch-size 32 --learning-rate 3e-3 --lr-min 3e-5
         --lr-schedule cosine --epochs 3 --report last)
FED=("${SPD[@]}" --subjects-per-client 3 --rounds 2 --local-epochs 1
     --client-fraction 1 --batch-size 64 --lr-schedule cosine
     --early-stop-patience 0 --report last)

echo "SMOKE $TEST -> $OUT  $(date -Is)"
case "$TEST" in
  central)
    python experiments/run_centralized_experiment.py "${CENTRAL[@]}" \
      --early-stopping-patience 0 --save-dir "$OUT" > "$LOG" 2>&1 ;;
  central_guard)
    # No --early-stopping-patience: the default (150) must be refused.
    python experiments/run_centralized_experiment.py "${CENTRAL[@]}" \
      --save-dir "$OUT" > "$LOG" 2>&1 ;;
  fed)
    python experiments/run_federated_experiment.py "${FED[@]}" \
      --aggregation projavg --learning-rate 3e-2 --lr-min 3e-4 \
      --save-dir "$OUT" > "$LOG" 2>&1 ;;
  prirfed)
    python experiments/run_federated_experiment.py "${FED[@]}" \
      --aggregation retavg --learning-rate 1e-2 --lr-min 1e-4 \
      --dp-enabled --dp-target-eps 20 --dp-target-delta 1e-5 --dp-clip-C 1 \
      --dp-accounting prirfed --save-dir "$OUT" > "$LOG" 2>&1 ;;
  *) echo "FATAL: unknown test '$TEST' (see --list)"; exit 1 ;;
esac
rc=$?
echo "python exit code: $rc"

# ---- checks ---------------------------------------------------------------
python - "$TEST" "$OUT" "$rc" << 'PY'
import json, math, os, sys

test, out, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
log = open(os.path.join(out, "run.log"), errors="replace").read()
fails = []

def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)

def load(name):
    path = os.path.join(out, name)
    if not os.path.exists(path):
        check(False, f"{name} exists")
        return None
    return json.load(open(path))

if test == "central":
    check(rc == 0, "exit code 0")
    r = load("centralized_results.json")
    if r:
        t = r["training"]
        lrs = t.get("lr_history") or []
        check(len(lrs) == 3, f"3 epochs run (lr_history={lrs})")
        if len(lrs) == 3:
            check(math.isclose(lrs[0], 3e-3, rel_tol=1e-6)
                  and math.isclose(lrs[1], 1.515e-3, rel_tol=1e-3)
                  and math.isclose(lrs[2], 3e-5, rel_tol=1e-6),
                  "cosine rates 3e-3, 1.515e-3, 3e-5")
        check(t.get("report_rule") == "last", "report_rule == 'last'")
        check(t.get("lr_schedule") == "cosine", "lr_schedule == 'cosine'")
        v = t.get("final_val_loss")
        check(v is not None and math.isfinite(v), "final_val_loss is finite")
        check(len(t.get("test_acc_history") or []) == 3, "test_acc_history has 3 values")
        check("Evaluating the LAST epoch" in log, "last epoch evaluated, no reload")

elif test == "central_guard":
    check(rc != 0, "run refused (nonzero exit code)")
    check("report_rule='last' needs early_stopping_patience=0" in log,
          "refusal comes from the report_rule guard")

elif test == "fed":
    check(rc == 0, "exit code 0")
    r = load("fl_results.json")
    if r:
        lrs = r["round_history"].get("current_lr") or []
        check(len(lrs) == 2, f"2 rounds run (current_lr={lrs})")
        if len(lrs) == 2:
            check(math.isclose(lrs[0], 3e-2, rel_tol=1e-6)
                  and math.isclose(lrs[1], 3e-4, rel_tol=1e-6),
                  "cosine rates 3e-2, 3e-4")
        check(r.get("report_rule") == "last", "report_rule == 'last'")
        last, final = r.get("last_round_metrics") or {}, r.get("final_metrics") or {}
        check(final.get("round") == 2 and last.get("round") == 2,
              "reported metrics are those of round 2")
        v = last.get("global_val_loss")
        check(v is not None and math.isfinite(v), "last-round global_val_loss is finite")
        check(r["fl_info"]["n_clients"] == 3, "3 clients on BNCI2014_001")

elif test == "prirfed":
    check(rc == 0, "exit code 0")
    r = load("fl_results.json")
    if r:
        b = r.get("dp_budget") or {}
        check(b.get("sigma_source") == "prirfed_thm7", "sigma set by PriRFed Theorem 7")
        check(b.get("dp_accounting") == "prirfed", "dp_accounting == 'prirfed'")
        check(b.get("C") == 1.0, "clip C == 1")
        e = b.get("realized_eps")
        check(e is not None and e <= 20 + 1e-6, f"PriRFed eps <= 20 (got {e})")
        eo = b.get("realized_eps_ours")
        check(eo is not None and eo < 20, f"our certified eps < 20 at that sigma (got {eo})")
        check(r.get("report_rule") == "last", "report_rule == 'last'")
        print(f"  info  sigma={b.get('sigma')}  eps_prirfed={e}  eps_ours={eo}")

print(("FAIL " if fails else "PASS ") + test)
sys.exit(1 if fails else 0)
PY
status=$?
[ "$status" -ne 0 ] && { echo "--- tail of run.log ---"; tail -20 "$LOG"; }
exit "$status"
