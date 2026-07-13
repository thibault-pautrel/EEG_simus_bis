#!/usr/bin/env python
"""
Summarise the Stage-4 tuning sweep.

    cd /uds_data/listic/thibaultp/EEG_simus_bis
    python tune_report.py

Reads every fl_runs/.../tune_*/fullfc/projavg/seed*/fl_results.json and prints
  (a) a per-cell table with the accountant fields (to prove the budget never moved), and
  (b) the mean +/- spread over seeds, which is the ONLY number worth reading.

A config that wins on one seed and loses on the other two has not won.
"""
import json, glob, os, re, math
from collections import defaultdict

ROOT = "fl_runs/BNCI2014_001/spdnet/dp/eps20.0"
rows = []
for f in sorted(glob.glob(f"{ROOT}/tune_*/fullfc/projavg/seed*/fl_results.json")):
    try:
        d = json.load(open(f))
    except Exception:
        print(f"[unreadable] {f}");  continue
    cfg, b, t = d["config"], d["dp_budget"], d["training"]
    rh = d.get("round_history", {})
    cell = f.split("/")[-5]                    # tune_b24_lr3e-3_cosine (was [-4] = "fullfc" -- BUG)
    seed = int(re.search(r"seed(\d+)", f).group(1))
    lrs  = rh.get("current_lr", [cfg["learning_rate"]])
    rows.append(dict(
        cell=cell, seed=seed,
        B=cfg["batch_size"], lr=cfg["learning_rate"], sched=cfg.get("lr_schedule", "none"),
        tau=b["tau"], n=b["n_steps"], sigma=b["sigma"], mu0=b["mu0"], eps=b["realized_eps"],
        acc=t["best_test_acc"], br=t["best_round"],
        lr_end=lrs[-1],
        final_loss=d["final_metrics"]["avg_train_loss"],
    ))

if not rows:
    raise SystemExit(f"no results under {ROOT}/tune_* -- wrong cwd?")

# ---- (a) budget check -- MUST be keyed on (B, seed) --------------------------
# tau, n_steps, sigma and mu0 all depend on m_star / m_max = the CLIENT SPLIT SIZES,
# and the split is SEEDED. seed 7 gives [1299,1300,1288] -> m_max=1300 -> tau=55;
# another seed gives another split -> another tau. So these fields differ BY SEED and
# that is correct. The invariant that must hold is realized_eps ~ the target.
print("=" * 104)
print("BUDGET CHECK -- sigma/tau/n_steps vary with the SEEDED SPLIT (m_star, m_max).")
print("               The invariant is realized_eps: B must change sigma, never the budget.")
print("=" * 104)
seen = {}
for r in rows:
    seen.setdefault((r["B"], r["seed"]), (r["tau"], r["n"], r["sigma"], r["mu0"], r["eps"]))
print(f"{'B':>5}{'seed':>6}{'tau':>6}{'n_steps':>9}{'sigma':>10}{'mu0':>9}{'realized_eps':>14}")
bad = 0
for (B, sd), (tau, n, s, mu0, eps) in sorted(seen.items()):
    flag = ""
    if abs(eps - 20.0) > 0.05:
        flag = "   <-- BUDGET MOVED, STOP"; bad += 1
    print(f"{B:>5}{sd:>6}{tau:>6}{n:>9}{s:>10.5f}{mu0:>9.4f}{eps:>14.4f}{flag}")
print(f"  -> {'ALL CELLS MEET THE TARGET (eps ~ 20).' if not bad else f'{bad} CELL(S) OFF TARGET.'}")

# ---- (b) the regression test ------------------------------------------------
reg = [r for r in rows if r["cell"] == "tune_b24_lr3e-3" and r["seed"] == 7]
if reg:
    a = reg[0]["acc"]
    ok = abs(a - 0.386889) < 1e-6
    print(f"\nREGRESSION TEST  tune_b24_lr3e-3 seed7 = {a:.6f}   "
          f"{'PASS (== 0.386889)' if ok else 'FAIL -- expected 0.386889. The tuning path changed the mechanism. STOP.'}")

# ---- (c) mean over seeds -----------------------------------------------------
g = defaultdict(list)
for r in rows:
    g[(r["B"], r["lr"], r["sched"])].append(r)

print("\n" + "=" * 104)
print("MEAN OVER SEEDS  (this is the number. n=778 -> 1 SE on a single seed is 2.45 pts;")
print("                  3 paired seeds bring the SE on a difference of means to ~1.4 pts)")
print("=" * 104)
print(f"{'B':>5}{'lr':>7}{'sched':>8}{'seeds':>7}{'mean acc':>10}{'std':>7}"
      f"{'min':>8}{'max':>8}{'best_round (per seed)':>26}")
print("-" * 104)
summary = []
for (B, lr, sched), rs in sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
    accs = [r["acc"] for r in rs]
    m = sum(accs) / len(accs)
    sd = math.sqrt(sum((a - m) ** 2 for a in accs) / max(1, len(accs) - 1)) if len(accs) > 1 else 0.0
    brs = ",".join(str(r["br"]) for r in sorted(rs, key=lambda r: r["seed"]))
    summary.append((m, sd, B, lr, sched, len(accs)))
    print(f"{B:>5}{lr:>7.0e}{sched:>8}{len(accs):>7}{m:>10.4f}{sd:>7.4f}"
          f"{min(accs):>8.4f}{max(accs):>8.4f}{brs:>26}")

# ---- (c2) the lr x schedule INTERACTION -- the whole story is here -----------
print("\n" + "=" * 104)
print("lr x SCHEDULE INTERACTION  (mean best_test_acc over seeds, per batch size)")
print("  Cosine buys you the RIGHT TO USE A HIGH lr: high lr = fast early DRIFT (good)")
print("  + fast late DIFFUSION (bad, ~ lr*sqrt(n*d), independent of sigma). Decay kills")
print("  the diffusion and keeps the drift. At LOW lr there is no diffusion to kill, so")
print("  decaying merely makes you too slow to arrive -- and cosine HURTS.")
print("=" * 104)
Bs  = sorted({r["B"] for r in rows})
lrs = sorted({r["lr"] for r in rows})
for B in Bs:
    print(f"\n  B = {B}")
    print(f"    {'lr':>8}{'none':>10}{'cosine':>10}{'cosine effect':>16}")
    for lr in lrs:
        def m(sch):
            v = [r["acc"] for r in rows if r["B"] == B and abs(r["lr"] - lr) < 1e-12 and r["sched"] == sch]
            return sum(v)/len(v) if v else None
        a, c = m("none"), m("cosine")
        if a is None and c is None:
            continue
        ds = f"{(c-a)*100:+.2f} pts" if (a is not None and c is not None) else ""
        print(f"    {lr:>8.0e}{(f'{a:.4f}' if a else '--'):>10}"
              f"{(f'{c:.4f}' if c else '--'):>10}{ds:>16}")
    at_edge = [r for r in rows if r["B"] == B and abs(r["lr"] - max(lrs)) < 1e-12]
    if at_edge:
        best = max((r["acc"] for r in rows if r["B"] == B))
        edge_best = max(r["acc"] for r in at_edge)
        if abs(edge_best - best) < 1e-9:
            print(f"    !! the winner at B={B} sits at the TOP of the lr grid ({max(lrs):.0e}).")
            print(f"    !! You are at the boundary -- extend the grid before concluding.")

print("\n" + "=" * 104)
print("RANKED BY MEAN")
print("=" * 104)
base = next((m for m, _, B, lr, s, _ in summary if B == 24 and abs(lr - 3e-3) < 1e-9 and s == "none"), None)
for m, sd, B, lr, sched, k in sorted(summary, reverse=True):
    delta = f"{(m - base)*100:+6.2f} pts vs current" if base else ""
    star = "  <- CURRENT CONFIG" if (B == 24 and abs(lr - 3e-3) < 1e-9 and sched == "none") else ""
    print(f"  B={B:<4} lr={lr:<7.0e} {sched:<7} {m:.4f} +/- {sd:.4f} ({k} seeds)  {delta}{star}")

print("\nREAD IT LIKE THIS:")
print("  * Compare B COLUMNS at each B's OWN BEST lr -- never cell by cell. At B=192 there")
print("    are 1078 optimiser steps, not 8470, so lr=3e-3 there is a step-size failure")
print("    wearing a batch-size costume.")
print("  * cosine must raise the MEAN ACCURACY, not merely flatten the loss curve.")
print("    best_test_acc is val-selected, so post-peak decay was already being discarded.")
print("  * a gap smaller than ~1.4 pts (mean of 3 paired seeds) is not a result.")