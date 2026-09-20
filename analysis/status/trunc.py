import glob, json, collections
c, tot = collections.Counter(), collections.Counter()
for p in glob.glob("centralized_v3/*/*/seed*/centralized_results.json"):
    q = p.split("/"); k = f"CEN {q[1]}/{q[2]}"
    t = json.load(open(p))["training"]; tot[k] += 1
    if t.get("hit_budget"): c[k] += 1
for p in glob.glob("fl_final_v3/*/*/*/*/seed*/fl_results.json"):
    q = p.split("/")
    if q[3].startswith("sweep"): continue
    k = f"FED {q[1]}/{q[2]}/{q[3]}"; tot[k] += 1
    if (json.load(open(p)).get("selection") or {}).get("hit_budget"): c[k] += 1
for k in sorted(tot):
    if c[k]: print(f"{k:52s} {c[k]:>3}/{tot[k]}")
print(sum(c.values()), "truncated out of", sum(tot.values()))
