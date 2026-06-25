# file: federated/aggregation.py
"""
Federated aggregation for SPDNet (Stiefel BiMap weights) and EEGNet.

Three strategies, selected by ``config.fl_aggregation``:

  * fedavg  : extrinsic (Euclidean) average of every parameter, with NO
              Stiefel projection.  For SPDNet this leaves the averaged BiMap
              weight OFF the manifold (the average of column-orthonormal
              matrices is not orthonormal) — this is the intended naive
              baseline.  For EEGNet it is plain FedAvg.
  * projavg : W_{t+1} = uf( (1/k) sum_i W_i )                     [RFedProj]
  * rlavg   : W_{t+1} = uf( W_t + (1/k) sum_i P_{W_t}(W_i - W_t) ) [RFedRL]

Only ``projavg`` and ``rlavg`` re-impose the Stiefel constraint; ``fedavg``
does not.  Non-Stiefel weights (classifier, conv, …) are always averaged in
Euclidean space.

BatchNorm parameters and buffers are NEVER aggregated — they are kept strictly
local to each client (FedBN).  Clients protect their own BN state on receive /
evaluate (see federated/client.py), and the server simply omits BN keys from
the aggregated state dict, so its global BN is never broadcast.

Convention (verified against yetanotherspdnet): a BiMap weight is a TALL matrix
``W`` of shape ``(n_in, n_out)`` with ``n_in >= n_out`` and ``W^T W = I``; the
layer computes ``Sigma -> W^T Sigma W``.  All Stiefel geometry lives in
geometry/stiefel.py.

References: McMahan et al. (2017); Absil et al. (2008); Li et al. (FedBN, 2021).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from geometry.stiefel import (
    polar_projection, lifting, retraction, inverse_polar_retraction,
)

__all__ = [
    "polar_projection", "lifting", "retraction", "inverse_polar_retraction",
    "fedavg_aggregate", "projavg_aggregate", "rlavg_aggregate", "retavg_aggregate",
    "identify_stiefel_keys", "identify_batchnorm_keys",
    "extract_stiefel_matrices_from_model", "extract_stiefel_matrices_from_models",
]


# --------------------------------------------------------------------------- #
#  Key / matrix identification
# --------------------------------------------------------------------------- #
def identify_stiefel_keys(state_dict: Dict[str, torch.Tensor]) -> set:
    """State-dict keys that are BiMap Stiefel weights ('...bimap.weight')."""
    return {k for k in state_dict
            if "bimap" in k.lower() and k.endswith(".weight")}


def identify_batchnorm_keys(state_dict: Dict[str, torch.Tensor]) -> set:
    """BatchNorm params + buffers, to be EXCLUDED from aggregation (FedBN).

    Catches keys whose module is a BatchNorm layer (name contains 'batchnorm' /
    'batch_norm' / '.bn'), plus any weight/bias/running_*/num_batches_tracked
    whose sibling carries running_mean / running_var (the structural signature
    of a normalization layer).  SPDNet BiMap and classifier weights have no such
    sibling and are therefore never matched.
    """
    bn_keys = set()
    suffixes = ("running_mean", "running_var", "num_batches_tracked", "weight", "bias")
    for key in state_dict:
        kl = key.lower()
        if "batchnorm" in kl or "batch_norm" in kl or ".bn" in kl:
            bn_keys.add(key)
        elif any(key.endswith(f".{s}") for s in suffixes):
            base = key.rsplit(".", 1)[0]
            if f"{base}.running_mean" in state_dict or f"{base}.running_var" in state_dict:
                bn_keys.add(key)
    return bn_keys


def extract_stiefel_matrices_from_model(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Read the BiMap weights, keyed by '<module>.weight' (matches state_dict)."""
    out: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if "BiMap" in type(module).__name__:
            key = f"{name}.weight" if name else "weight"
            out[key] = module.weight.detach().clone()
    return out


def extract_stiefel_matrices_from_models(models: List[nn.Module]) -> List[Dict[str, torch.Tensor]]:
    return [extract_stiefel_matrices_from_model(m) for m in models]


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def _normalize_weights(weights: Optional[List[float]], n: int) -> List[float]:
    if n == 0:
        raise ValueError("No client updates to aggregate")
    if weights is None:
        return [1.0 / n] * n
    total = float(sum(weights))
    if total == 0.0:
        return [1.0 / n] * n
    return [w / total for w in weights]


def safe_weighted_average(tensors: List[torch.Tensor], weights: List[float]) -> torch.Tensor:
    result = tensors[0].clone() * weights[0]
    for t, w in zip(tensors[1:], weights[1:]):
        result = result + t.clone() * w
    return result


def _deep_copy_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return OrderedDict((k, v.clone()) for k, v in sd.items())


# --------------------------------------------------------------------------- #
#  fedavg — extrinsic Euclidean average, NO Stiefel projection (BN excluded)
# --------------------------------------------------------------------------- #
def fedavg_aggregate(
    client_state_dicts: List[Dict[str, torch.Tensor]],
    weights: Optional[List[float]] = None,
) -> Dict[str, torch.Tensor]:
    """Weighted Euclidean average of every non-BatchNorm parameter.

    Stiefel (BiMap) weights are averaged like any other tensor and are NOT
    re-projected, so the aggregated weight is the extrinsic mean and generally
    lies off the Stiefel manifold (the intended naive baseline for SPDNet).
    BatchNorm parameters/buffers are excluded (kept local — FedBN).
    """
    n = len(client_state_dicts)
    weights = _normalize_weights(weights, n)
    sds = [_deep_copy_state_dict(sd) for sd in client_state_dicts]
    bn_keys = identify_batchnorm_keys(sds[0])

    agg = OrderedDict()
    for name in sds[0]:
        if name in bn_keys:
            continue
        agg[name] = safe_weighted_average([sd[name] for sd in sds], weights)
    return agg


# --------------------------------------------------------------------------- #
#  projavg (RFedProj) — uf of the extrinsic average of Stiefel weights
# --------------------------------------------------------------------------- #
def projavg_aggregate(
    client_stiefel_matrices: List[Dict[str, torch.Tensor]],
    client_state_dicts: List[Dict[str, torch.Tensor]],
    weights: Optional[List[float]] = None,
) -> Dict[str, torch.Tensor]:
    """W_{t+1} = uf( sum_i w_i W_i ) for Stiefel keys; Euclidean average for the
    rest.  BatchNorm keys excluded (FedBN)."""
    n = len(client_stiefel_matrices)
    weights = _normalize_weights(weights, n)
    stiefel_keys = set(client_stiefel_matrices[0]) if client_stiefel_matrices else set()
    bn_keys = identify_batchnorm_keys(client_state_dicts[0])

    agg = OrderedDict()
    for name in stiefel_keys:
        avg = safe_weighted_average(
            [client_stiefel_matrices[i][name] for i in range(n)], weights)
        agg[name] = polar_projection(avg)
    for name in client_state_dicts[0]:
        if name in bn_keys or name in stiefel_keys:
            continue
        agg[name] = safe_weighted_average(
            [client_state_dicts[i][name] for i in range(n)], weights)
    return agg


# --------------------------------------------------------------------------- #
#  rlavg (RFedRL) — retraction at W_t of the averaged tangent (lifting)
# --------------------------------------------------------------------------- #
def rlavg_aggregate(
    client_stiefel_matrices: List[Dict[str, torch.Tensor]],
    client_state_dicts: List[Dict[str, torch.Tensor]],
    global_model: nn.Module,
    weights: Optional[List[float]] = None,
) -> Dict[str, torch.Tensor]:
    """W_{t+1} = uf( W_t + sum_i w_i P_{W_t}(W_i - W_t) ) for Stiefel keys;
    Euclidean average for the rest.  W_t is the current global BiMap weight.
    BatchNorm keys excluded (FedBN)."""
    n = len(client_stiefel_matrices)
    weights = _normalize_weights(weights, n)
    global_stiefel = extract_stiefel_matrices_from_model(global_model)
    stiefel_keys = set(global_stiefel)
    bn_keys = identify_batchnorm_keys(client_state_dicts[0])

    agg = OrderedDict()
    for name in stiefel_keys:
        base = global_stiefel[name].clone()
        tangent = torch.zeros_like(base)
        for i, w in enumerate(weights):
            tangent = tangent + w * lifting(base, client_stiefel_matrices[i][name].clone())
        agg[name] = retraction(base, tangent)
    for name in client_state_dicts[0]:
        if name in bn_keys or name in stiefel_keys:
            continue
        agg[name] = safe_weighted_average(
            [client_state_dicts[i][name] for i in range(n)], weights)
    return agg


# --------------------------------------------------------------------------- #
#  retavg (PriRFed, Huang et al. 2026 Eq. 8) — retraction of the averaged
#  INVERSE-retractions of the uploaded local iterates.  COMPARISON BASELINE.
# --------------------------------------------------------------------------- #
def retavg_aggregate(
    client_stiefel_matrices: List[Dict[str, torch.Tensor]],
    client_state_dicts: List[Dict[str, torch.Tensor]],
    global_model: nn.Module,
    weights: Optional[List[float]] = None,
) -> Dict[str, torch.Tensor]:
    """W_{t+1} = R_{W_t}( sum_i w_i R_{W_t}^{-1}(W_i) )  for Stiefel keys;
    Euclidean average for the rest.  W_t is the current global BiMap weight.
    BatchNorm keys excluded (FedBN).

    This is PriRFed's RetAvg aggregation (their Eq. 8), the inverse-retraction
    counterpart of RLAvg's first-order lifting.  RLAvg lifts displacements by the
    orthogonal projector P_{W_t}(W_i - W_t); RetAvg lifts them by the EXACT inverse
    polar retraction R_{W_t}^{-1}(W_i), then retracts the average back.  It is kept
    SELECTABLE alongside fedavg/projavg/rlavg purely as a baseline; the projection-
    only paths are unaffected.

    Cost vs the projection rules (per round, k clients, BiMap dim p): RetAvg solves
    k continuous Lyapunov equations (one per client per Stiefel key, O(p^3) each)
    for the inverse retractions, versus k cheap tangent projections for RLAvg and a
    single sum for ProjAvg, plus one shared final polar factor (uf) for all three.
    """
    n = len(client_stiefel_matrices)
    weights = _normalize_weights(weights, n)
    global_stiefel = extract_stiefel_matrices_from_model(global_model)
    stiefel_keys = set(global_stiefel)
    bn_keys = identify_batchnorm_keys(client_state_dicts[0])

    agg = OrderedDict()
    for name in stiefel_keys:
        base = global_stiefel[name].clone()
        tangent = torch.zeros_like(base)
        for i, w in enumerate(weights):
            tangent = tangent + w * inverse_polar_retraction(
                base, client_stiefel_matrices[i][name].clone())
        agg[name] = retraction(base, tangent)
    for name in client_state_dicts[0]:
        if name in bn_keys or name in stiefel_keys:
            continue
        agg[name] = safe_weighted_average(
            [client_state_dicts[i][name] for i in range(n)], weights)
    return agg