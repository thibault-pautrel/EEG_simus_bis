"""Numbers for the ICASSP 2027 author response (paper 14031), on the v3 splits, 10 seeds.

    python analysis/rebuttal_stats.py            # from the repository root

Reads fl_final_v3/ (federated arms, EEGNet FedBN), centralized_v3/ (single-head centralised),
centralized_v3_multihead/ (one head per subject) and tangent_v3/ (TS+LR per subject).

1. Pooled test accuracy (as Table 3), mean ± sd over seeds, for every arm.
2. Wilcoxon signed-rank tests across subjects, on per-subject accuracies averaged over the
   seeds. Against the single-head centralised model, which has no per-subject accuracies,
   the test runs over seeds, paired by split.
3. Per-subject view: spread across subjects, worst subject, the hardest quartile, and how
   the gains vary with subject difficulty. The quartile is ranked on the accuracy averaged
   over all arms: ranking on one arm would favour every other arm against it (regression
   to the mean).
"""
import json

import numpy as np
from scipy.stats import spearmanr, wilcoxon

SEEDS = [7, 42, 123, 400, 800, 1200, 1600, 2000, 2400, 2800]
DATASETS = ["BNCI2014_001", "Weibo2014", "Cho2017"]


def load(path):
    return json.load(open(path))


def fl(ds, model, arm):
    """Pooled accuracy per seed, and per-subject accuracy (seeds x subjects)."""
    agg = "projavg" if model == "spdnet" else "fedavg"
    acc, per = [], []
    for s in SEEDS:
        r = load(f"fl_final_v3/{ds}/{model}/{arm}/{agg}/seed{s}/fl_results.json")
        subj = [c[0] for c in r["fl_info"]["client_subjects"]]
        assert subj == sorted(subj)
        acc.append(r["selection"]["global_test_acc"])
        per.append(r["final_metrics"]["per_client_test_acc"])
    return 100 * np.array(acc), 100 * np.array(per)


def central(root, ds, model):
    acc, per = [], []
    for s in SEEDS:
        r = load(f"{root}/{ds}/{model}/seed{s}/centralized_results.json")
        acc.append(r["test_metrics"]["accuracy"])
        p = {int(k): v for k, v in r["test_metrics"].get("per_subject_accuracy", {}).items()}
        per.append([p[k] for k in sorted(p)])
    return 100 * np.array(acc), 100 * np.array(per)


def tslr(ds, ref):
    acc, per = [], []
    for s in SEEDS:
        r = load(f"tangent_v3/{ds}/{ref}/seed{s}/tangent.json")[0]
        assert r["seed"] == s and r["subjects_per_client"] == 1
        acc.append(r["personalised_acc"])
        per.append(r["personalised_per_client"])
    return 100 * np.array(acc), 100 * np.array(per)


def arms(ds):
    a = {"CEN SPDNet": central("centralized_v3", ds, "spdnet"),
         "CEN EEGNet": central("centralized_v3", ds, "eegnet"),
         "multi-head SPDNet": central("centralized_v3_multihead", ds, "spdnet"),
         "multi-head EEGNet": central("centralized_v3_multihead", ds, "eegnet"),
         "TS+LR riemann": tslr(ds, "riemann"),
         "TS+LR identity": tslr(ds, "identity")}
    for m, name in (("spdnet", "SPDNet"), ("eegnet", "EEGNet")):
        for arm, label in (("shared", "FL"), ("fedper", "FedPer"), ("local", "local")):
            a[f"{label} {name}"] = fl(ds, m, arm)
    a["FedBN+FedPer EEGNet"] = fl(ds, "eegnet_fedbn", "fedper")
    a["FedBN+FL EEGNet"] = fl(ds, "eegnet_fedbn", "shared")
    return a


TESTS = [("FedPer SPDNet", "FL SPDNet"), ("FedPer SPDNet", "local SPDNet"),
         ("FedPer EEGNet", "FL EEGNet"), ("FedPer EEGNet", "local EEGNet"),
         ("multi-head SPDNet", "CEN SPDNet"), ("multi-head EEGNet", "CEN EEGNet"),
         ("multi-head SPDNet", "FedPer SPDNet"), ("multi-head EEGNet", "FedPer EEGNet"),
         ("multi-head SPDNet", "local SPDNet"), ("multi-head EEGNet", "local EEGNet"),
         ("FedBN+FedPer EEGNet", "FedPer EEGNet"), ("FedBN+FedPer EEGNet", "local EEGNet"),
         ("TS+LR riemann", "FedPer SPDNet"), ("TS+LR riemann", "local SPDNet"),
         ("TS+LR riemann", "local EEGNet")]
GAINS = [("FedPer SPDNet", "FL SPDNet"), ("FedPer SPDNet", "local SPDNet"),
         ("multi-head SPDNet", "local SPDNet"), ("FedPer EEGNet", "FL EEGNet"),
         ("FedBN+FedPer EEGNet", "local EEGNet")]


def paired(a, b):
    """Mean difference, Wilcoxon p, count of positive pairs, number of pairs."""
    (xa, pa), (xb, pb) = a, b
    if pa.size and pb.size:                          # across subjects
        x, y = pa.mean(0), pb.mean(0)
    else:                                            # across seeds
        x, y = xa, xb
    d = x - y
    return d.mean(), wilcoxon(x, y).pvalue, int((d > 0).sum()), len(d)


for ds in DATASETS:
    a = arms(ds)
    print(f"\n==================== {ds}")
    print("Pooled test accuracy, mean ± sd over seeds")
    for k, (acc, _) in a.items():
        print(f"  {k:22s} {acc.mean():5.1f} ± {acc.std(ddof=1):4.1f}")

    print("Wilcoxon (across subjects, or across seeds against CEN)")
    for x, y in TESTS:
        d, p, pos, n = paired(a[x], a[y])
        print(f"  {x:20s} - {y:15s} {d:+5.1f}  p={p:.3f}  ({pos}/{n} higher)")

    per = {k: v[1].mean(0) for k, v in a.items() if v[1].size}
    n = len(per["local SPDNet"])
    chance = {"BNCI2014_001": 25.0, "Weibo2014": 100 / 7, "Cho2017": 50.0}[ds]
    difficulty = np.mean(list(per.values()), axis=0)
    hard = np.argsort(difficulty)[:max(2, round(n / 4))]
    rest = np.setdiff1d(np.arange(n), hard)
    print(f"Per subject ({n} subjects, chance {chance:.1f}%, hardest quartile: "
          f"{sorted(int(i) + 1 for i in hard)})")
    print(f"  {'arm':22s} {'mean':>5s} {'sd':>5s} {'worst':>6s} {'hard':>5s} {'<chance+10':>10s}")
    for k, v in per.items():
        print(f"  {k:22s} {v.mean():5.1f} {v.std(ddof=1):5.1f} {v.min():6.1f} "
              f"{v[hard].mean():5.1f} {int((v < chance + 10).sum()):>10d}")
    for x, y in GAINS:
        d = per[x] - per[y]
        rho = spearmanr(d, difficulty)
        print(f"  {x} - {y}: hard {d[hard].mean():+5.1f}, others {d[rest].mean():+5.1f}, "
              f"Spearman(gain, accuracy) = {rho.statistic:+.2f} (p={rho.pvalue:.2f})")
