import glob, json, statistics as st, collections

# Per cell: when the selected round falls, and how long the run lasted.  A cell whose
# selected rounds are spread over an order of magnitude is a cell where the schedule,
# not the model, decided where training stopped.
rows = collections.defaultdict(list)
for p in glob.glob("fl_final_v3/*/*/*/*/seed*/fl_results.json"):
    q = p.split("/")
    if q[3].startswith("sweep"):
        continue
    s = json.load(open(p)).get("selection") or {}
    r, n = s.get("round"), s.get("n_rounds_run")
    if isinstance(r, int) and isinstance(n, int):
        rows[f"{q[1]}/{q[2]}/{q[3]}"].append((r, n))

print(f"{'cell':46s}{'n':>3}{'sel min':>9}{'median':>8}{'max':>7}{'ran max':>9}  flag")
for k in sorted(rows):
    v = rows[k]
    sel = sorted(r for r, _ in v)
    ran = max(n for _, n in v)
    flag = ""
    if sel[0] <= 5:
        flag = "DEAD seed(s)"
    elif sel[-1] and sel[0] and sel[-1] >= 10 * sel[0]:
        flag = "wide spread"
    print(f"{k:46s}{len(v):>3}{sel[0]:>9}{int(st.median(sel)):>8}"
          f"{sel[-1]:>7}{ran:>9}  {flag}")
