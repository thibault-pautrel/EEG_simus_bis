# file: federated/privacy/clipping.py
"""
Global median-heuristic clip constant C for DP-FedRie.

C is set once, at warmup, to the MEDIAN of the per-sample JOINT gradient norms
over the FEDERATED parameters only (BiMap tangent grads [+ FC in 'full' mode];
BN and, in 'bimap_only', the FC head are excluded).  Norms are pooled across all
clients -> a single GLOBAL C used by every client and by the accountant.

This is data-dependent and therefore a heuristic OUTSIDE the formal (eps, delta)
budget unless computed on public / held-out data; the theorem treats C as fixed.
The warmup source is configurable (`source`: 'train' | 'val' | 'test') so C can
be measured off held-out data when a formal guarantee on C is required.

Measured on the CURRENT global model: call after any non-private warmup rounds
(C at random init is not representative of steady state).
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
            "test": client.test_loader}.get(source, client.train_loader)


def collect_fed_norms(model: nn.Module, loader, criterion: nn.Module,
                      groups: Sequence[FedParam], device: torch.device,
                      max_samples: Optional[int] = 512) -> List[float]:
    """Per-sample federated grad norms over (up to max_samples of) a loader."""
    model.eval()
    norms: List[float] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        norms.extend(per_sample_fed_norms(model, x, y, criterion, groups))
        if max_samples is not None and len(norms) >= max_samples:
            break
    return norms


def estimate_global_clip_median(clients: Sequence[Any], model: nn.Module,
                                criterion: nn.Module, device: torch.device,
                                *, federate_classifier: bool,
                                source: str = "train",
                                max_per_client: Optional[int] = 512) -> float:
    """Global C = median of pooled per-sample federated grad norms across clients.

    Args:
        clients: FL clients (each exposes train/val/test loaders).
        model: the CURRENT global model (shared architecture).
        federate_classifier: True for 'full' (FC in scope), False for 'bimap_only'.
        source: warmup data split ('train' default; 'val'/'test' to stay off the
                training records and keep C formally outside the budget).
        max_per_client: cap on per-sample norms collected per client.
    """
    groups = federated_param_groups(model, federate_classifier=federate_classifier)
    if not groups:
        raise ValueError("No federated parameters found for clip estimation.")
    pooled: List[float] = []
    for c in clients:
        pooled.extend(collect_fed_norms(model, _loader_for(c, source), criterion,
                                        groups, device, max_per_client))
    if not pooled:
        raise ValueError("No per-sample gradient norms collected for clip median.")
    return float(np.median(pooled))
