#!/usr/bin/env python3
# file: experiments/sweeps/diag_failed.py
"""
List the FAILED runs of one or more stages, with their exit code and the end of their
log, then count the exit codes.  Meant to tell a machine failure (killed process,
lost node) from an error in the code before rerunning with --retry-failed.

    python experiments/sweeps/diag_failed.py final_fed final_priv priv_T_ablation
    python experiments/sweeps/diag_failed.py final_priv --lines 10

Exit codes: 137 or 9 = killed (often memory), 1 = Python error (see the log),
no log = the job never really started on its machine.
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.sweeps.protocol import ROOT, STAGES, selector  # noqa: E402

RESULT_FILE = {"central": "centralized_results.json", "fed": "fl_results.json"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="+", choices=list(STAGES))
    p.add_argument("--lines", type=int, default=3, help="log lines shown per run")
    a = p.parse_args()

    sel = selector()
    codes, n = Counter(), 0
    for stage in a.stages:
        for job in STAGES[stage][0](sel):
            if os.path.exists(os.path.join(job.out, RESULT_FILE[job.entry])):
                continue
            code_path = os.path.join(job.out, "exit_code")
            if not os.path.exists(code_path):
                continue                              # pending, not failed
            code = open(code_path).read().strip()
            if code in ("", "0"):
                continue
            n += 1
            codes[code] += 1
            print(f"== [{stage}] {os.path.relpath(job.out, ROOT)}   exit={code}")
            log = os.path.join(job.out, "run.log")
            if os.path.exists(log):
                with open(log, errors="replace") as f:
                    tail = f.readlines()[-a.lines:]
                for line in tail:
                    print("   " + line.rstrip()[:160])
            else:
                print("   (no run.log)")
    print(f"\n{n} failed run(s).  Exit codes: " +
          ", ".join(f"{c} x{k}" for c, k in codes.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
