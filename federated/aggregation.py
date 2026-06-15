# file: federated/aggregation.py
"""
Federated aggregation for SPDNet (Stiefel BiMap weights) and EEGNet.

Option B constraint model: BiMap weights are *unparametrized* Stiefel-valued
parameters (state-dict key ``...bimap.weight``), kept orthonormal by explicit
``uf`` projection after each local optimizer step.  Aggregation therefore reads
and writes these raw weights directly:

  * FedAvg  : Euclidean-average all parameters; re-project Stiefel keys with uf
              (the average of orthonormal matrices is not orthonormal).
  * ProjAvg : W_{t+1} = uf( (1/k) sum_i W_i )                     [RFedProj]
  * RLAvg   : W_{t+1} = uf( W_t + (1/k) sum_i P_{W_t}(W_i - W_t) ) [RFedRL]

Non-Stiefel parameters (classifier, etc.) use weighted Euclidean averaging.
BatchNorm handling for EEGNet is unchanged (skip / simple / aggregate).

Stiefel geometry lives in geometry/stiefel.py (isolated + unit-tested).

References:
    McMahan et al. (2017); Absil et al. (2008).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from geometry.stiefel import polar_projection, tangent_projection, lifting, retraction

__all__ = [
    "polar_projection", "tangent_projection", "lifting", "retraction",
    "fedavg_aggregate", "projavg_aggregate", "rlavg_aggregate",
    "projavg_aggregate_from_matrices", "rlavg_aggregate_from_matrices",
    "identify_stiefel_keys", "extract_stiefel_matrices_from_model",
    "extract_stiefel_matrices_from_models", "get_aggregation_fn",
]


# --------------------------------------------------------------------------- #
#  Key identification
# --------------------------------------------------------------------------- #
def identify_stiefel_keys(state_dict: Dict[str, torch.Tensor]) -> set:
    """State-dict keys that are BiMap Stiefel weights (Option B: '...bimap.weight')."""
    return {k for k in state_dict
            if "bimap" in k.lower() and k.endswith(".weight")}


def extract_stiefel_matrices_from_model(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Read the (already-orthonormal) BiMap weights, keyed by '<module>.weight'."""
    out: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if "BiMap" in type(module).__name__:
            key = f"{name}.weight" if name else "weight"
            out[key] = module.weight.detach().clone()
    return out


def extract_stiefel_matrices_from_models(models: List[nn.Module]) -> List[Dict[str, torch.Tensor]]:
    return [extract_stiefel_matrices_from_model(m) for m in models]


def identify_batchnorm_keys(state_dict: Dict[str, torch.Tensor]) -> set:
    """Identify BatchNorm-related keys (params + running stats)."""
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


def categorize_batchnorm_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, set]:
    cats = {k: set() for k in ("running_mean", "running_var", "weight", "bias", "num_batches_tracked")}
    for key in identify_batchnorm_keys(state_dict):
        for suf in cats:
            if key.endswith(f".{suf}"):
                cats[suf].add(key)
                break
    return cats


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def _normalize_weights(weights: Optional[List[float]], n: int) -> List[float]:
    if weights is None:
        return [1.0 / n] * n
    total = float(sum(weights))
    return [w / total for w in weights]


def safe_weighted_average(tensors: List[torch.Tensor], weights: List[float]) -> torch.Tensor:
    result = tensors[0].clone() * weights[0]
    for t, w in zip(tensors[1:], weights[1:]):
        result = result + t.clone() * w
    return result


def deep_copy_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return OrderedDict((k, v.clone()) for k, v in sd.items())


# --------------------------------------------------------------------------- #
#  FedAvg
# --------------------------------------------------------------------------- #
def fedavg_aggregate(
    client_state_dicts: List[Dict[str, torch.Tensor]],
    weights: Optional[List[float]] = None,
    bn_mode: str = "aggregate",
) -> Dict[str, torch.Tensor]:
    """Weighted Euclidean average; Stiefel keys re-projected with uf.

    BatchNorm modes (EEGNet): 'skip' (FedBN), 'simple', 'aggregate'
    (law of total variance for running_var, RMS for gamma).
    """
    n = len(client_state_dicts)
    if n == 0:
        raise ValueError("No client state dicts provided")
    weights = _normalize_weights(weights, n)
    sds = [deep_copy_state_dict(sd) for sd in client_state_dicts]

    stiefel_keys = identify_stiefel_keys(sds[0])
    bn_keys = identify_batchnorm_keys(sds[0])
    bn_cat = categorize_batchnorm_keys(sds[0]) if bn_mode == "aggregate" else {}

    global_means = {}
    if bn_mode == "aggregate":
        for name in bn_cat["running_mean"]:
            global_means[name] = safe_weighted_average([sd[name] for sd in sds], weights)

    agg = OrderedDict()
    for name in sds[0]:
        if name not in bn_keys:
            a = safe_weighted_average([sd[name] for sd in sds], weights)
            if name in stiefel_keys:
                a = polar_projection(a)          # re-project averaged Stiefel weight
            agg[name] = a
        elif bn_mode == "skip":
            continue
        elif bn_mode == "simple":
            agg[name] = safe_weighted_average([sd[name] for sd in sds], weights)
        elif bn_mode == "aggregate":
            if name in bn_cat["weight"]:
                acc = torch.zeros_like(sds[0][name])
                for i, w in enumerate(weights):
                    acc = acc + w * (sds[i][name].clone() ** 2)
                agg[name] = torch.sqrt(acc)
            elif name in bn_cat["num_batches_tracked"]:
                acc = sds[0][name].clone()
                for i in range(1, n):
                    acc = acc + sds[i][name].clone()
                agg[name] = acc
            elif name in bn_cat["running_mean"]:
                agg[name] = global_means[name]
            elif name in bn_cat["running_var"]:
                mean_key = name.replace(".running_var", ".running_mean")
                if mean_key in global_means:
                    gmean = global_means[mean_key]
                    within = torch.zeros_like(sds[0][name])
                    between = torch.zeros_like(sds[0][name])
                    for i, w in enumerate(weights):
                        within = within + w * sds[i][name].clone()
                        d = sds[i][mean_key].clone() - gmean
                        between = between + w * (d ** 2)
                    agg[name] = within + between
                else:
                    agg[name] = safe_weighted_average([sd[name] for sd in sds], weights)
            else:  # bias
                agg[name] = safe_weighted_average([sd[name] for sd in sds], weights)
        else:
            raise ValueError(f"Unknown bn_mode: {bn_mode!r}")
    return agg


# --------------------------------------------------------------------------- #
#  ProjAvg (RFedProj) / RLAvg (RFedRL)
# --------------------------------------------------------------------------- #
def projavg_aggregate_from_matrices(
    client_stiefel_matrices: List[Dict[str, torch.Tensor]],
    client_state_dicts: List[Dict[str, torch.Tensor]],
    global_model: nn.Module,
    weights: Optional[List[float]] = None,
    skip_bn: bool = True,
) -> Dict[str, torch.Tensor]:
    """RFedProj: uf of the (weighted) average of client Stiefel weights."""
    n = len(client_stiefel_matrices)
    weights = _normalize_weights(weights, n)
    stiefel_keys = set(client_stiefel_matrices[0]) if client_stiefel_matrices else set()
    bn_keys = identify_batchnorm_keys(client_state_dicts[0]) if skip_bn else set()

    agg = OrderedDict()
    for name in stiefel_keys:
        avg = safe_weighted_average([client_stiefel_matrices[i][name] for i in range(n)], weights)
        agg[name] = polar_projection(avg)
    for name in client_state_dicts[0]:
        if name in bn_keys or name in stiefel_keys:
            continue
        agg[name] = safe_weighted_average([client_state_dicts[i][name] for i in range(n)], weights)
    return agg


def rlavg_aggregate_from_matrices(
    client_stiefel_matrices: List[Dict[str, torch.Tensor]],
    client_state_dicts: List[Dict[str, torch.Tensor]],
    global_model: nn.Module,
    weights: Optional[List[float]] = None,
    skip_bn: bool = True,
) -> Dict[str, torch.Tensor]:
    """RFedRL: retraction at W_t of the averaged tangent (lifting) of clients."""
    n = len(client_stiefel_matrices)
    weights = _normalize_weights(weights, n)
    global_stiefel = extract_stiefel_matrices_from_model(global_model)
    stiefel_keys = set(global_stiefel)
    bn_keys = identify_batchnorm_keys(client_state_dicts[0]) if skip_bn else set()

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
        agg[name] = safe_weighted_average([client_state_dicts[i][name] for i in range(n)], weights)
    return agg


def projavg_aggregate(client_models, global_model, weights=None, skip_bn=True):
    stief = extract_stiefel_matrices_from_models(client_models)
    sds = [deep_copy_state_dict(m.state_dict()) for m in client_models]
    return projavg_aggregate_from_matrices(stief, sds, global_model, weights, skip_bn)


def rlavg_aggregate(client_models, global_model, weights=None, skip_bn=True):
    stief = extract_stiefel_matrices_from_models(client_models)
    sds = [deep_copy_state_dict(m.state_dict()) for m in client_models]
    return rlavg_aggregate_from_matrices(stief, sds, global_model, weights, skip_bn)


def get_aggregation_fn(strategy: str):
    fns = {"fedavg": fedavg_aggregate, "projavg": projavg_aggregate, "rlavg": rlavg_aggregate}
    if strategy not in fns:
        raise ValueError(f"Unknown aggregation strategy: {strategy}. Available: {list(fns)}")
    return fns[strategy]
