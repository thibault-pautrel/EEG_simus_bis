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
from typing import Any, Dict, List, Optional, Sequence


def dataset_labels(ds) -> Optional[List[int]]:
    """Labels of a Dataset, following one level of Subset wrapping.

    RawEEGDataset, CovarianceDataset and SPDMatrixDataset all expose `.y`; a Subset wraps
    one of them and carries `.indices`.  Returns None when neither applies, in which case
    the caller falls back to an unstratified draw.
    """
    y = getattr(ds, "y", None)
    if y is not None:
        return [int(v) for v in y]
    base, idx = getattr(ds, "dataset", None), getattr(ds, "indices", None)
    if base is not None and idx is not None:
        yb = getattr(base, "y", None)
        if yb is not None:
            return [int(yb[i]) for i in idx]
    return None


def subset_indices(n: int, cap: int, seed: int, client_index: int,
                   labels: Optional[Sequence[int]] = None) -> Sequence[int]:
    """Indices kept for one client.  Deterministic in (seed, client_index).

    STRATIFIED BY CLASS when labels are given, which is not a refinement but a
    requirement: Weibo2014 has seven classes, so an unstratified draw of twenty trials
    would leave some clients with a class entirely absent from training.  Those classes
    could never be predicted, and the accuracy would collapse for a reason that has
    nothing to do with the question being asked.  The split the datasets already use is
    stratified; the cap has to be as well, or the two disagree.

    Classes are given floor(cap/K) trials each, and the remainder is handed out to the
    largest classes first, so the draw stays close to the original class proportions
    while guaranteeing every present class at least one trial (as long as cap >= K).
    """
    if cap <= 0 or n <= cap:
        return range(n)
    rng = random.Random(1000 * int(seed) + int(client_index))
    if labels is None or len(labels) != n:
        return sorted(rng.sample(range(n), int(cap)))

    by_class: dict = {}
    for i, c in enumerate(labels):
        by_class.setdefault(c, []).append(i)
    classes = sorted(by_class, key=lambda c: (-len(by_class[c]), c))
    K = len(classes)
    base, extra = divmod(int(cap), K)

    kept: List[int] = []
    short = 0
    for j, c in enumerate(classes):
        want = base + (1 if j < extra else 0)
        pool = by_class[c]
        take = min(want, len(pool))
        short += want - take
        kept.extend(rng.sample(pool, take))
    # A class with fewer trials than its quota leaves a shortfall; fill it from whatever
    # is left so the client still ends up with exactly `cap` trials.
    if short:
        rest = [i for i in range(n) if i not in set(kept)]
        kept.extend(rng.sample(rest, min(short, len(rest))))
    return sorted(kept)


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
        labels = dataset_labels(ds)
        if labels is None and verbose:
            print(f"[cap] client {i}: labels not readable, falling back to an "
                  "UNSTRATIFIED draw -- check for missing classes before trusting "
                  "these runs")
        idx = subset_indices(len(ds), cap, seed, i, labels)
        if len(idx) == len(ds):
            continue
        batch = min(int(getattr(loader, "batch_size", 32) or 32), len(idx))
        c.train_loader = DataLoader(Subset(ds, list(idx)), batch_size=batch,
                                    shuffle=True, drop_last=False)
        if hasattr(c, "n_samples"):
            c.n_samples = len(idx)
        if verbose:
            msg = f"[cap] client {i}: train {len(ds)} -> {len(idx)} trials (batch {batch})"
            if labels is not None:
                kept = [labels[j] for j in idx]
                counts = {c: kept.count(c) for c in sorted(set(labels))}
                msg += f"  classes {counts}"
            print(msg)
