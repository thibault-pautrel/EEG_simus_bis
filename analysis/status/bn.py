import glob, json, statistics as st

# Does the localtrunk advantage of EEGNet come from the personal TRUNK, or merely from
# the BatchNorm staying local?  eegnet_fedbn keeps BN on the client while still sharing
# the trunk, so it splits the two: whatever it recovers over `eegnet` is normalisation,
# whatever localtrunk keeps over it is the trunk.
def acc(d, m, arm):
    v = [100 * json.load(open(p))["final_metrics"]["global_test_acc"]
         for p in glob.glob(f"fl_final_v3/{d}/{m}/{arm}/*/seed*/fl_results.json")]
    return (st.mean(v), len(v)) if v else (None, 0)

print(f"{'':16s}{'BN shared':>22}{'BN local':>22}")
print(f"{'dataset':16s}{'shared':>11}{'fedper':>11}{'shared':>11}{'fedper':>11}"
      f"{'localtrunk':>12}")
for d in ("BNCI2014_001", "Weibo2014"):
    row = f"{d:16s}"
    for m in ("eegnet", "eegnet_fedbn"):
        for a in ("shared", "fedper"):
            v, n = acc(d, m, a)
            row += f"{v:>11.1f}" if v else f"{'--':>11}"
    v, n = acc(d, "eegnet", "localtrunk")
    row += f"{v:>12.1f}" if v else f"{'--':>12}"
    print(row)

print()
print("decomposition of the localtrunk advantage over shared")
for d in ("BNCI2014_001", "Weibo2014"):
    sh, _ = acc(d, "eegnet", "shared")
    bn, _ = acc(d, "eegnet_fedbn", "shared")
    lt, _ = acc(d, "eegnet", "localtrunk")
    if None in (sh, bn, lt):
        continue
    print(f"  {d:18s} total {lt-sh:>+6.1f}  = normalisation {bn-sh:>+6.1f}"
          f"  + trunk {lt-bn:>+6.1f}")
