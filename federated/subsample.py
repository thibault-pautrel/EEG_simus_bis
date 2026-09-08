# file: federated/subsample.py
"""
Cap the number of training trials each client keeps.

WHY.  Our federated arms are evaluated in a regime where every subject contributes on the
order of a thousand labelled trials -- generous enough that a per-subject classifier
trained alone is already competitive, which is exactly what the results show.  That is not
the regime federation is meant for.  In deployment a new user provides a short calibration
session of a few dozen trials, and it is there that a shared trunk is supposed to pay off.
This module reproduces that regime by keeping only `cap` training trials per client.

WHAT IS AND IS NOT TOUCHED.  Only the training split.  Validation and test are left whole,
so accuracy stays comparable with the full-data runs and the probe's hyperparameter
selection keeps the same validation set it had.

REPRODUCIBILITY ACROSS ARMS.  The subset drawn for a given (seed, client index) is the
same in every arm and in the tangent baseline, because the draw depends only on those two
numbers.  Without that, a federated arm and its local reference would be fitted on
different trials and the comparison would be meaningless.
"""
from __future__ import annotations

import random
from typing import Any, Sequence


def subset_indices(n: int, cap: int, seed: int, client_index: int) -> Sequence[int]:
    """Indices kept for one client.  Deterministic in (seed, client_index)."""
    if cap <= 0 or n <= cap:
        return range(n)
    rng = random.Random(1000 * int(seed) + int(client_index))
    return sorted(rng.sample(range(n), int(cap)))


def cap_client_train(clients: Sequence[Any], cap: int, seed: int,
                     verbose: bool = True) -> None:
    """Rebuild every client's train loader on a fixed-size random subset, in place.

    `n_samples` is updated too: it drives the aggregation weights and, under DP, the
    subsampling rate, so leaving it stale would silently mis-weight the whole run.
    """
    if cap <= 0:
        return
    from torch.utils.data import DataLoader, Subset

    for i, c in enumerate(clients):
        loader = getattr(c, "train_loader", None)
        if loader is None:
            continue
        ds = loader.dataset
        idx = subset_indices(len(ds), cap, seed, i)
        if len(idx) == len(ds):
            continue
        batch = min(int(getattr(loader, "batch_size", 32) or 32), len(idx))
        c.train_loader = DataLoader(Subset(ds, list(idx)), batch_size=batch,
                                    shuffle=True, drop_last=False)
        if hasattr(c, "n_samples"):
            c.n_samples = len(idx)
        if verbose:
            print(f"[cap] client {i}: train {len(ds)} -> {len(idx)} trials "
                  f"(batch {batch})")
