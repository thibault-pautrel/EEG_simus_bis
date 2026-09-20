import glob, json, collections
bad = collections.Counter(); tot = collections.Counter()
for p in glob.glob("fl_final_v3/*/*/*/*/seed*/fl_results.json"):
    q = p.split("/")
    if q[3].startswith("sweep"):
        continue
    k = f"{q[1]}/{q[2]}/{q[3]}"
    tot[k] += 1
    r = (json.load(open(p)).get("selection") or {}).get("round")
    if isinstance(r, int) and r <= 5:
        bad[k] += 1
for k in sorted(tot):
    if bad[k]:
        print(f"{k:50s} {bad[k]:>2}/{tot[k]} seeds selected at round <= 5")
print(sum(bad.values()), "dead seeds out of", sum(tot.values()))
