#!/usr/bin/env python3
# file: experiments/sweeps/make_jobs.py
"""
Write the Condor job list of one stage, one run per line:  <out_dir> <entry> <args...>

    python experiments/sweeps/make_jobs.py --stage central_sweep
    condor_submit condor/dp_v3/campaign.sub JOBS=condor/dp_v3/jobs/central_sweep.txt

--pending-only drops the runs whose result file already exists, and the runs that
already FAILED (non-zero exit_code), which a deterministic rerun would only fail again:
an infeasible RetAvg rate, for example.  --retry-failed puts the failed runs back, for
a failure that came from the machine rather than from the run.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.sweeps.protocol import JOBS_DIR, STAGES, selector  # noqa: E402

RESULT_FILE = {"central": "centralized_results.json", "fed": "fl_results.json"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=list(STAGES))
    p.add_argument("--out", default=None, help="Default: <JOBS_DIR>/<stage>.txt")
    p.add_argument("--pending-only", action="store_true")
    p.add_argument("--retry-failed", action="store_true",
                   help="with --pending-only, keep the runs that failed")
    args = p.parse_args()

    gen, _ = STAGES[args.stage]
    jobs = list(gen(selector()))
    outs = [j.out for j in jobs]
    if len(set(outs)) != len(outs):
        raise RuntimeError("two jobs of this stage share an output directory")
    if args.pending_only:
        def failed(j):
            path = os.path.join(j.out, "exit_code")
            if not os.path.exists(path):
                return False
            with open(path) as f:
                return f.read().strip() not in ("", "0")
        n_failed = sum(1 for j in jobs if failed(j)
                       and not os.path.exists(os.path.join(j.out, RESULT_FILE[j.entry])))
        jobs = [j for j in jobs
                if not os.path.exists(os.path.join(j.out, RESULT_FILE[j.entry]))
                and (args.retry_failed or not failed(j))]
        if n_failed and not args.retry_failed:
            print(f"{n_failed} failed run(s) left out (add --retry-failed to rerun them)")

    path = args.out or os.path.join(JOBS_DIR, f"{args.stage}.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for j in jobs:
            f.write(j.line() + "\n")
    print(f"{args.stage}: {len(jobs)} jobs -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())