import glob, json, statistics as st

DS = ["BNCI2014_001", "Cho2017", "Weibo2014", "Schirrmeister2017"]
MD = ["spdnet", "eegnet", "eegnet_nonorm"]
CH = {"BNCI2014_001": 25.0, "Cho2017": 50.0,
      "Weibo2014": 14.3, "Schirrmeister2017": 25.0}


def acc(d, m, a):
    v = []
    for p in glob.glob(f"fl_final_v3/{d}/{m}/{a}/*/seed*/fl_results.json"):
        try:
            v.append(100 * json.load(open(p))["final_metrics"]["global_test_acc"])
        except Exception:
            pass
    return v


# What the LEARNED trunk buys over a frozen random one, at identical settings: same rate,
# same batch, same schedule, only the trunk differs.  This is the number that answers
# "does the representation learn anything", which the shared-vs-centralised gap does not.
print(f"{'dataset / model':34s}{'chance':>8}{'rnd':>8}{'shared':>9}{'gain':>8}{'n':>5}")
for d in DS:
    for m in MD:
        r, s = acc(d, m, "shared_rnd"), acc(d, m, "shared")
        if not r or not s:
            continue
        print(f"{d+'/'+m:34s}{CH[d]:>8.1f}{st.mean(r):>8.1f}{st.mean(s):>9.1f}"
              f"{st.mean(s)-st.mean(r):>+8.1f}{min(len(r), len(s)):>5}")
