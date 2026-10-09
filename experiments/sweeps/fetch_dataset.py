#!/usr/bin/env python3
# file: experiments/sweeps/fetch_dataset.py
"""
Download a MOABB dataset ONCE, subject by subject, with retries, before any job needs
it.  Jobs that each download the data at start overload the server (HTTP 502) and write
the same files concurrently.

    python experiments/sweeps/fetch_dataset.py --dataset PhysionetMI

Uses the same data directory as condor/dp_v3/run_job.sh.  Files already present are
checked against their published hash by MNE's fetcher and downloaded again when they
are incomplete.  Rerun it until it reports no missing subject.
"""
import argparse
import os
import sys
import time
from pathlib import Path

DATA = "/uds_data/listic/thibaultp/mne_data"
EEGBCI = "/mustfs/MUST-DATA/listic/thibaultp/EEG_simus_bis/mne_data"   # PhysionetMI
for var in ("MNE_DATA", "MNE_DATASETS_BNCI_PATH", "MNE_DATASETS_GIGADB_PATH",
            "MNE_DATASETS_WEIBO_PATH"):
    os.environ.setdefault(var, DATA)
for var in ("MNE_DATASETS_EEGBCI_PATH", "MNE_DATASETS_PHYSIONET_MI_PATH"):
    os.environ.setdefault(var, EEGBCI)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.registry import get_moabb_class, get_subjects  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--wait", type=float, default=30.0, help="seconds between retries")
    a = p.parse_args()

    ds = get_moabb_class(a.dataset)()
    missing = []
    for s in get_subjects(a.dataset):
        for attempt in range(1, a.retries + 1):
            try:
                ds.data_path(s)
                print(f"subject {s:3d}: ok", flush=True)
                break
            except Exception as e:                      # noqa: BLE001
                print(f"subject {s:3d}: attempt {attempt} failed ({type(e).__name__}: "
                      f"{str(e)[:100]})", flush=True)
                time.sleep(a.wait)
        else:
            missing.append(s)
    print(f"\n{a.dataset}: {len(missing)} subject(s) missing" +
          (f": {missing}" if missing else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
