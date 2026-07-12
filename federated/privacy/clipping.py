# file: federated/privacy/clipping.py
"""
Global median-heuristic clip constants for DP-FedRie.

Joint mode (default).  A single C is set once, at warmup, to the MEDIAN of the
per-sample JOINT gradient norms over the FEDERATED parameters only (BiMap tangent
grads [+ FC in 'full' mode]; BN and, in 'bimap_only', the FC head are excluded).
Norms are pooled across all clients -> a single GLOBAL C used by every client and
by the accountant.

Per-block mode (config.dp_per_block_clip).  One clip PER BLOCK,
C_g = median of the pooled per-sample ||grad_g||, with blocks = {trunk, head} as
given by federated_blocks().  The noise is then sigma_g = C_g * s, so the trunk is
no longer perturbed at a scale set by the head's gradient magnitude.  The budget is
unchanged: mu0 = (2/B) sqrt(sum_g (C_g/sigma_g)^2) = 2 sqrt(G)/(B s), i.e. the
existing accountant called at C_eff = sqrt(G).  See privacy/orchestration.py.

In BOTH modes the clips are FIXED HYPERPARAMETERS, measured once before the run and
held constant thereafter -- as the convergence theorem assumes.  Their selection has
the same status as the learning rate's (standard DP-SGD practice; state it in the
limitations).

This is data-dependent and therefore a heuristic OUTSIDE the formal (eps, delta)
budget unless computed on public / held-out data; the theorem treats C as fixed.
The warmup source is configurable (`source`: 'train' | 'val' | 'test') so C can
be measured off held-out data when a formal guarantee on C is required.

Measured on the CURRENT global model: call after any non-private warmup rounds
(C at random init is not representative of steady state).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from federated.privacy.dp_grad import (
    FedParam, federated_param_groups, federated_blocks,
    per_sample_fed_norms, per_sample_block_norms,
)

__all__ = ["collect_fed_norms", "estimate_global_clip_median",
           "estimate_block_clip_medians"]


def _loader_for(client: Any, source: str):
    return {"train": client.train_loader,
            "val": client.val_loader,
            "test": client.test_loader}.get(source, client.train_loader)


def collect_fed_norms(model: nn.Module, loader, criterion: nn.Module,
                      groups: Sequence[FedParam], device: torch.device,
                      max_samples: Optional[int] = 512,
                      *, dropout: bool = False) -> List[float]:
    """Per-sample federated grad norms over (up to max_samples of) a loader.

    `dropout` MUST match the setting used at DP training time
    (config.dp_dropout_active): C is a quantile of the per-sample gradient-norm
    distribution, and dropout fattens that distribution (~+40% on EEGNet).
    Measuring C on a deterministic forward and then clipping stochastic gradients
    against it under-sets the clip and over-clips every sample.  A no-op for models
    whose dropout probability is 0 (e.g. SPDNet at spdnet_dropout=0.0).
    """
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
                                source: str = "train",
                                max_per_client: Optional[int] = 512,
                                dropout: bool = False) -> float:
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
                                        groups, device, max_per_client,
                                        dropout=dropout))
    if not pooled:
        raise ValueError("No per-sample gradient norms collected for clip median.")
    return float(np.median(pooled))


def estimate_block_clip_medians(clients: Sequence[Any], model: nn.Module,
                                criterion: nn.Module, device: torch.device,
                                *, federate_classifier: bool, per_block: bool,
                                source: str = "val",
                                max_per_client: Optional[int] = 512, dropout: bool = False
                                ) -> Dict[str, float]:
    """Global per-BLOCK clips: C_g = median of the pooled per-sample ||grad_g||.

    Returns {block_key: C_g}.  With per_block=False this returns {"all": C} whose
    value is numerically identical to estimate_global_clip_median (same norms, same
    median), so the default path is unchanged.

    Measured ONCE, on the current global model, on `source` (default 'val': a
    held-out split, treated as public calibration data).  There is no
    recalibration during training: C_g is a fixed hyperparameter, as the theorem
    assumes.

    Args:
        clients: FL clients (each exposes train/val/test loaders).
        model: the CURRENT global model (shared architecture).
        federate_classifier: True for 'full' (head in DP scope), False for
            'bimap_only' (head local -> only the trunk block exists, G = 1).
        per_block: False -> one joint clip; True -> {trunk, head}.
        source: calibration split ('val' by default -- keeps C off the private
            training records).
        max_per_client: cap on per-sample norms collected per client.
        dropout: must match config.dp_dropout_active -- see collect_fed_norms.
    """
    groups = federated_param_groups(model, federate_classifier=federate_classifier)
    if not groups:
        raise ValueError("No federated parameters found for clip estimation.")
    blocks = federated_blocks(model, groups, per_block=per_block)
    keys = sorted(set(blocks))

    pooled: Dict[str, List[float]] = {k: [] for k in keys}
    for c in clients:
        loader = _loader_for(c, source)
        seen = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            for row in per_sample_block_norms(model, x, y, criterion, groups, blocks,
                                              dropout=dropout):
                for k in keys:
                    pooled[k].append(row[k])
            seen += int(x.shape[0])
            if max_per_client is not None and seen >= max_per_client:
                break
    for k in keys:
        if not pooled[k]:
            raise ValueError(f"No per-sample gradient norms collected for block '{k}'.")
    return {k: float(np.median(pooled[k])) for k in keys}