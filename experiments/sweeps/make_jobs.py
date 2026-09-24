#!/usr/bin/env python3
# file: experiments/sweeps/make_jobs.py
"""
Write the Condor job list of one stage, one run per line:  <out_dir> <entry> <args...>

    python experiments/sweeps/make_jobs.py --stage central_sweep
    condor_submit condor/dp_v3/campaign.sub JOBS=condor/dp_v3/jobs/central_sweep.txt

--pending-only drops the runs whose result file already exists (for a resubmission).
run_job.sh skips them anyway, so this only shortens the queue.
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
    args = p.parse_args()

    gen, _ = STAGES[args.stage]
    jobs = list(gen(selector()))
    outs = [j.out for j in jobs]
    if len(set(outs)) != len(outs):
        raise RuntimeError("two jobs of this stage share an output directory")
    if args.pending_only:
        jobs = [j for j in jobs
                if not os.path.exists(os.path.join(j.out, RESULT_FILE[j.entry]))]

    path = args.out or os.path.join(JOBS_DIR, f"{args.stage}.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for j in jobs:
            f.write(j.line() + "\n")
    print(f"{args.stage}: {len(jobs)} jobs -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
