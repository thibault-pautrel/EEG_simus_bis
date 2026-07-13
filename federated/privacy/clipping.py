# file: federated/privacy/clipping.py
"""
The clip constant C, by the global median heuristic.

C is a single scalar, set ONCE before training to the MEDIAN of the per-sample
TANGENT gradient norms over the federated parameters, pooled across all clients.
Every client and the accountant then use that same C.

What is measured is the norm of the PROJECTED per-sample gradient -- the quantity the
mechanism actually clips (federated/privacy/dp_grad.py) -- over the federated scope
only: BatchNorm is always local (FedBN) and excluded, and so is the classifier head in
'bimap_only' mode.

FOUR THINGS THAT MAKE THIS SOUND (or not)

  Fixed, never recalibrated.  C is a hyperparameter, exactly as the convergence theorem
  assumes.  Its selection has the same status as the learning rate's -- standard DP-SGD
  practice; say so in the limitations.

  Data-dependent, hence measured on PUBLIC data.  The median of per-sample gradient
  norms is a function of the data, so measuring it on the private training records
  would be an unaccounted release.  `source` defaults to 'val': a held-out split that
  never enters a gradient, treated as public calibration data.  Setting source='train'
  voids that part of the guarantee (the caller warns).

  Measured at initialisation.  The pipeline has no non-private warmup phase, so C is
  taken on the freshly initialised global model, not at steady state.  The guarantee is
  unaffected (C is fixed and public either way), but the VALUE may be poorly scaled
  relative to the gradients it will meet later in training.  This is a deliberate
  simplification -- state it.

  Dropout must match training.  The DP pass keeps dropout live, and dropout fattens the
  per-sample gradient-norm distribution; a C measured on a deterministic forward would
  under-set the clip and over-clip nearly every sample.  Both default to True here and
  in dp_grad, so they agree by construction.  A no-op for SPDNet, which has no dropout.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from federated.privacy.dp_grad import (
    FedParam, federated_param_groups, per_sample_fed_norms,
)

__all__ = ["collect_fed_norms", "estimate_global_clip_median"]


def _loader_for(client: Any, source: str):
    return {"train": client.train_loader,
            "val": client.val_loader,
            "test": client.test_loader}.get(source, client.val_loader)


def collect_fed_norms(model: nn.Module, loader, criterion: nn.Module,
                      groups: Sequence[FedParam], device: torch.device,
                      max_samples: Optional[int] = 512,
                      *, dropout: bool = True) -> List[float]:
    """Per-sample federated tangent gradient norms over (up to `max_samples` of) a loader."""
    norms: List[float] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        norms.extend(per_sample_fed_norms(model, x, y, criterion, groups,
                                          dropout=dropout))
        if max_samples is not None and len(norms) >= max_samples:
            break
    return norms


def estimate_global_clip_median(clients: Sequence[Any], model: nn.Module,
                                criterion: nn.Module, device: torch.device,
                                *, federate_classifier: bool,
                                source: str = "val",
                                max_per_client: Optional[int] = 512,
                                dropout: bool = True) -> float:
    """C = median of the per-sample federated gradient norms, pooled across clients.

    Args:
        clients: the FL clients (each exposing train/val/test loaders).
        model: the CURRENT global model (shared architecture and weights).
        federate_classifier: True in 'full' mode (the head is in the DP scope), False in
            'bimap_only' (the head is local, so its gradients are excluded from C).
        source: the split to measure on.  'val' (default) keeps C off the private
            training records; 'train' voids that part of the guarantee.
        max_per_client: cap on the number of per-sample norms collected per client.
        dropout: must match DP training (both default True).

    Returns:
        The pooled median norm -- a single global C, used by every client.
    """
    groups = federated_param_groups(model, federate_classifier=federate_classifier)
    if not groups:
        raise ValueError("No federated parameters found for clip estimation.")

    pooled: List[float] = []
    for client in clients:
        pooled.extend(collect_fed_norms(
            model, _loader_for(client, source), criterion, groups, device,
            max_per_client, dropout=dropout))

    if not pooled:
        raise ValueError(
            f"No per-sample gradient norms collected from the '{source}' split: the "
            "clip constant cannot be estimated. Check that the clients' splits are "
            "non-empty, or pin C with --dp-clip-C.")
    return float(np.median(pooled))