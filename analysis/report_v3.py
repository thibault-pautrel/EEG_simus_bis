#!/usr/bin/env python3
# file: analysis/report_v3.py
"""
Read the v3 final runs: centralised references and the trunk x head campaign.

WHAT IS REPORTED.  `final_metrics.global_test_acc` federated, `test_metrics.accuracy`
centralised.  Both are the SELECTED point -- the round or epoch reaching the best
validation loss -- so the two sides are the same estimator on two disjoint splits.
Never the last round: see federated/server.py.

A cell with fewer than 10 seeds is marked with a star.  Standard library only.
"""
import glob, json, statistics as st

DS = ["BNCI2014_001", "Cho2017", "Weibo2014", "Schirrmeister2017"]
MD = ["spdnet", "eegnet", "eegnet_nonorm"]
# Order matters: the 2x2 factorial first, then the frozen-trunk control.  shared_rnd sits
# last because it is not a cell of the factorial, it is what `shared` is measured against.
ARMS = ["shared", "fedper", "localtrunk", "local", "shared_rnd"]
CHANCE = {"BNCI2014_001": 25.0, "Cho2017": 50.0,
          "Weibo2014": 14.3, "Schirrmeister2017": 25.0}


def read(pat, dig):
    out = []
    for p in glob.glob(pat):
        try:
            v = dig(json.load(open(p)))
            if isinstance(v, (int, float)):
                out.append(100.0 * float(v))
        except Exception:
            pass
    return out


def cen(d, m):
    return read(f"centralized_v3/{d}/{m}/seed*/centralized_results.json",
                lambda c: (c.get("test_metrics") or {}).get("accuracy"))


def fed(d, m, a):
    return read(f"fl_final_v3/{d}/{m}/{a}/*/seed*/fl_results.json",
                lambda c: (c.get("final_metrics") or {}).get("global_test_acc"))


def fmt(v, n=10):
    if not v:
        return "    --    "
    s = f"{st.mean(v):5.1f}" + (f"±{st.stdev(v):4.1f}" if len(v) > 1 else "     ")
    return s + ("*" if len(v) != n else " ")


print("Test accuracy, mean ± sd over seeds.  * = incomplete cell.")
print("CEN = centralised reference, same data and same protocol, no federation.\n")
head = f"{'dataset / model':32s}{'CEN':>11}"
for a in ARMS:
    head += f"{a:>11}"
print(head)
print("-" * len(head))
for d in DS:
    print(f"{d}   (chance {CHANCE[d]:.1f})")
    for m in MD:
        row = f"  {m:30s}{fmt(cen(d, m)):>11}"
        for a in ARMS:
            row += f"{fmt(fed(d, m, a)):>11}"
        print(row)
    print()

print("seeds present per cell")
for d in DS:
    for m in MD:
        c = len(cen(d, m))
        f = [len(fed(d, m, a)) for a in ARMS]
        if c != 10 or any(x != 10 for x in f):
            print(f"  {d}/{m:16s} CEN {c:>2}  " +
                  "  ".join(f"{a} {n:>2}" for a, n in zip(ARMS, f)))
