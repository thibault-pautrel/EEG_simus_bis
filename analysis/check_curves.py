# file: analysis/check_curves.py
# Why do the curves look higher than the table?  Per (dataset, model, arm), mean over seeds of:
#   sel        test acc at the selected round (best pooled val loss)
#   last       test acc at the last round
#   max_seed   best test acc over rounds, per seed, then averaged (optimistic, test-selected)
#   curve_pk   peak of the mean curve (seeds held at their last value, as in the figures)
#   last_pc    mean per-client test acc at the last round (in case the curves plot it)
import glob, json, os
import numpy as np
import pandas as pd

root = os.environ.get("ROOT", "fl_final_v3")
rows, curves = [], {}
for p in glob.glob(f"{root}/*/*/*/*/seed*/fl_results.json"):
    d, m, a = p.split("/")[-6:-3]
    if "_frac" in a or "_cap" in a:
        continue
    r = json.load(open(p))
    acc = r["round_history"]["global_test_acc"]
    lr = r.get("last_round_metrics", {})
    rows.append(dict(dataset=d, model=m, arm=a, sel=r["selection"]["global_test_acc"],
                     last=lr.get("global_test_acc"), max_seed=max(acc),
                     last_pc=lr.get("avg_test_acc")))
    curves.setdefault((d, m, a), []).append(acc)

df = pd.DataFrame(rows).groupby(["dataset", "model", "arm"]).mean(numeric_only=True)
pk = {}
for k, cs in curves.items():
    T = max(len(c) for c in cs)
    held = np.array([c + [c[-1]] * (T - len(c)) for c in cs])   # hold last value
    pk[k] = held.mean(axis=0).max()
df["curve_pk"] = pd.Series(pk)
pd.set_option("display.width", 160)
print((100 * df).round(2).to_string())