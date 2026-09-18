# file: federated/aggregation.py
"""
Federated aggregation for SPDNet (Stiefel BiMap weights) and EEGNet.

Four rules, selected by config.fl_aggregation.  Writing w_i for the (normalised)
client weights, W_i for the client BiMap weights and W_t for the current global one:

    fedavg    sum_i w_i W_i                                  NO projection
    projavg   uf( sum_i w_i W_i )                            [RFedProj]
    rlavg     uf( W_t + sum_i w_i P_{W_t}(W_i - W_t) )       [RFedRL]
    retavg    R_{W_t}( sum_i w_i R_{W_t}^{-1}(W_i) )         [PriRFed, comparison]

Only the last three re-impose the Stiefel constraint.  `fedavg` deliberately does
not: the extrinsic mean of column-orthonormal matrices is not orthonormal, so for
SPDNet the aggregated BiMap weight is left OFF the manifold.  That is the intended
naive baseline, not a bug.  (The clients re-project it after their first optimiser
step, since the BiMap weight is unparametrized and SPDNet.project_stiefel() runs after
every step.)  For EEGNet, whose parameters are all Euclidean, fedavg is plain FedAvg
and the three Riemannian rules coincide with it.

Non-Stiefel parameters (classifier, conv, ...) are averaged in Euclidean space under
every rule.

BATCHNORM IS LOCAL BY DEFAULT, AND FEDERATED ONLY WHEN ITS NAME SAYS SO.
Under the default naming (`batchnorm_*`) it is kept strictly local to each client
(FedBN): clients protect their own BN state on receive and on evaluate
(federated/client.py), and the server omits BN keys from the aggregated dict entirely,
so its own BN state -- which is frozen at initialisation and never valid -- is never
broadcast.

A layer whose name carries FED_NORM_TOKEN (`batchnorm_fed_*`, built by models/eegnet.py
at norm_type='batch', norm_scope='federated') is the opposite arm: its affine AND its
running statistics are averaged like any other tensor, which is plain FedAvg and is what
FedBN is defined against.  The scope has to live in the NAME because this module sees
state dicts and never a module tree; federated/param_groups.py applies the same token to
the module tree, and the two must agree.

CONVENTION (matching yetanotherspdnet and geometry/stiefel.py): a BiMap weight is a
TALL matrix W of shape (n_in, n_out) with n_in >= n_out and W^T W = I; the layer
computes Sigma -> W^T Sigma W.  All the Stiefel geometry lives in geometry/stiefel.py.

References: McMahan et al. (2017); Absil et al. (2008); Li et al. (FedBN, 2021);
Huang et al. (PriRFed, 2026).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from federated.param_groups import FED_NORM_TOKEN, LOCAL_NORM_TOKEN
from geometry.stiefel import (
    inverse_polar_retraction, lifting, polar_projection, retraction,
)

__all__ = [
    # re-exported so callers need only one import
    "polar_projection", "lifting", "retraction", "inverse_polar_retraction",
    # aggregation rules
    "fedavg_aggregate", "projavg_aggregate", "rlavg_aggregate", "retavg_aggregate",
    # key / matrix identification
    "identify_stiefel_keys", "identify_batchnorm_keys",
    "extract_stiefel_matrices_from_model", "extract_stiefel_matrices_from_models",
]


# --------------------------------------------------------------------------- #
#  Key / matrix identification
# --------------------------------------------------------------------------- #
def identify_stiefel_keys(state_dict: Dict[str, torch.Tensor]) -> set:
    """State-dict keys holding a BiMap Stiefel weight ('...bimap.weight')."""
    return {k for k in state_dict
            if "bimap" in k.lower() and k.endswith(".weight")}


def identify_batchnorm_keys(state_dict: Dict[str, torch.Tensor]) -> set:
    """Normalisation keys to be EXCLUDED from aggregation (FedBN).

    Four tests, because only the state dict is available here (federated/param_groups.py
    does the same job by module type AND name, and is authoritative):

      * the key's module name carries FED_NORM_TOKEN, which means the layer is
        explicitly FEDERATED and its keys are aggregated like any other tensor.  This is
        tested FIRST and returns nothing: `batchnorm_fed_*` also matches the 'batchnorm'
        substring below, so the order is what separates the shared-BatchNorm arm from
        FedBN, or
      * the key's module name looks like a normalisation layer ('batchnorm',
        'batch_norm', '.bn'), or
      * the key's module name carries the explicit local-norm token 'norm_local' --
        how a non-BatchNorm normalisation declares that it is client-local.  The FedGN
        arm names its layers `groupnorm_local_*`; the federated variant is named
        `groupnorm_fed_*`, matches nothing here, and is therefore AGGREGATED and inside
        the DP scope.  Without this test a GroupNorm affine would be federated by
        default, silently breaking the FedBN parity of the two arms, or
      * the key is a weight/bias/running_*/num_batches_tracked whose SIBLING keys
        include running_mean or running_var -- the structural signature of a
        normalisation layer.

    SPDNet's BiMap weight and the classifier have no such sibling, so they are never
    matched.  This also keeps the integer `num_batches_tracked` buffer out of the
    weighted average, where it has no meaning.
    """
    bn_keys = set()
    suffixes = ("running_mean", "running_var", "num_batches_tracked", "weight", "bias")
    for key in state_dict:
        lowered = key.lower()
        if FED_NORM_TOKEN in lowered:
            continue
        if ("batchnorm" in lowered or "batch_norm" in lowered or ".bn" in lowered
                or LOCAL_NORM_TOKEN in lowered):
            bn_keys.add(key)
        elif any(key.endswith(f".{s}") for s in suffixes):
            base = key.rsplit(".", 1)[0]
            if f"{base}.running_mean" in state_dict or f"{base}.running_var" in state_dict:
                bn_keys.add(key)
    return bn_keys


def extract_stiefel_matrices_from_model(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Read the BiMap weights off a model, keyed as in the state dict."""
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
    """Client weights summing to 1; uniform when none are given (or they sum to 0)."""
    if n == 0:
        raise ValueError("No client updates to aggregate")
    if weights is None:
        return [1.0 / n] * n
    total = float(sum(weights))
    if total == 0.0:
        return [1.0 / n] * n
    return [w / total for w in weights]


def _weighted_average(tensors: List[torch.Tensor], weights: List[float]) -> torch.Tensor:
    # Integer buffers are counters, not parameters.  `num_batches_tracked` enters the
    # aggregated dict as soon as its BatchNorm is federated, and a weighted mean of it
    # would come back as a float and be truncated on load.  Keep the first client's
    # value: the key stays present, so the server can still load the dict strictly, and
    # the dtype is preserved.  It only feeds the forward when momentum is None, which is
    # not the case for any layer built here.
    if not tensors[0].is_floating_point():
        return tensors[0].clone()
    result = tensors[0].clone() * weights[0]
    for t, w in zip(tensors[1:], weights[1:]):
        result = result + t.clone() * w
    return result


def _euclidean_keys(state_dict: Dict[str, torch.Tensor], bn_keys: set,
                    stiefel_keys: set) -> List[str]:
    """Keys averaged in Euclidean space, in a deterministic order."""
    return [k for k in state_dict if k not in bn_keys and k not in stiefel_keys]


# --------------------------------------------------------------------------- #
#  fedavg -- extrinsic Euclidean average, NO Stiefel projection
# --------------------------------------------------------------------------- #
def fedavg_aggregate(
    client_state_dicts: List[Dict[str, torch.Tensor]],
    weights: Optional[List[float]] = None,
) -> Dict[str, torch.Tensor]:
    """Weighted Euclidean average of every parameter outside the local-norm set.

    Stiefel (BiMap) weights are averaged like any other tensor and are NOT re-projected,
    so for SPDNet the result is the extrinsic mean and generally lies off the manifold --
    the naive baseline.  For EEGNet this is plain FedAvg.
    """
    n = len(client_state_dicts)
    weights = _normalize_weights(weights, n)
    bn_keys = identify_batchnorm_keys(client_state_dicts[0])

    agg = OrderedDict()
    for name in client_state_dicts[0]:
        if name in bn_keys:
            continue
        agg[name] = _weighted_average([sd[name] for sd in client_state_dicts], weights)
    return agg


# --------------------------------------------------------------------------- #
#  projavg (RFedProj) -- uf of the extrinsic average
# --------------------------------------------------------------------------- #
def projavg_aggregate(
    client_stiefel_matrices: List[Dict[str, torch.Tensor]],
    client_state_dicts: List[Dict[str, torch.Tensor]],
    weights: Optional[List[float]] = None,
) -> Dict[str, torch.Tensor]:
    """W_{t+1} = uf( sum_i w_i W_i ) on the Stiefel keys; Euclidean average elsewhere.

    Needs no base point: the polar factor of the extrinsic average is well defined
    wherever that average has full column rank, which holds unless the clients'
    subspaces are pathologically opposed.
    """
    n = len(client_stiefel_matrices)
    weights = _normalize_weights(weights, n)
    stiefel_keys = set(client_stiefel_matrices[0]) if client_stiefel_matrices else set()
    bn_keys = identify_batchnorm_keys(client_state_dicts[0])

    agg = OrderedDict()
    for name in sorted(stiefel_keys):
        avg = _weighted_average([m[name] for m in client_stiefel_matrices], weights)
        agg[name] = polar_projection(avg)
    for name in _euclidean_keys(client_state_dicts[0], bn_keys, stiefel_keys):
        agg[name] = _weighted_average([sd[name] for sd in client_state_dicts], weights)
    return agg


# --------------------------------------------------------------------------- #
#  rlavg (RFedRL) -- retraction of the averaged first-order liftings
# --------------------------------------------------------------------------- #
def rlavg_aggregate(
    client_stiefel_matrices: List[Dict[str, torch.Tensor]],
    client_state_dicts: List[Dict[str, torch.Tensor]],
    global_model: nn.Module,
    weights: Optional[List[float]] = None,
) -> Dict[str, torch.Tensor]:
    """W_{t+1} = uf( W_t + sum_i w_i P_{W_t}(W_i - W_t) ); Euclidean average elsewhere.

    Each client displacement is lifted to the tangent space at the current global point
    by the orthogonal projector P_{W_t}, averaged there, and retracted back.  W_t is
    read off the global model, so this rule -- unlike projavg -- depends on the base
    point.
    """
    n = len(client_stiefel_matrices)
    weights = _normalize_weights(weights, n)
    global_stiefel = extract_stiefel_matrices_from_model(global_model)
    stiefel_keys = set(global_stiefel)
    bn_keys = identify_batchnorm_keys(client_state_dicts[0])

    agg = OrderedDict()
    for name in sorted(stiefel_keys):
        base = global_stiefel[name].clone()
        tangent = torch.zeros_like(base)
        for w, matrices in zip(weights, client_stiefel_matrices):
            tangent = tangent + w * lifting(base, matrices[name].clone())
        agg[name] = retraction(base, tangent)
    for name in _euclidean_keys(client_state_dicts[0], bn_keys, stiefel_keys):
        agg[name] = _weighted_average([sd[name] for sd in client_state_dicts], weights)
    return agg


# --------------------------------------------------------------------------- #
#  retavg (PriRFed, Huang et al. 2026, Eq. 8) -- COMPARISON BASELINE
# --------------------------------------------------------------------------- #
def retavg_aggregate(
    client_stiefel_matrices: List[Dict[str, torch.Tensor]],
    client_state_dicts: List[Dict[str, torch.Tensor]],
    global_model: nn.Module,
    weights: Optional[List[float]] = None,
) -> Dict[str, torch.Tensor]:
    """W_{t+1} = R_{W_t}( sum_i w_i R_{W_t}^{-1}(W_i) ); Euclidean average elsewhere.

    The inverse-retraction counterpart of rlavg: where rlavg lifts a displacement by the
    orthogonal projector P_{W_t}(W_i - W_t) -- a FIRST-ORDER approximation -- retavg
    lifts it by the EXACT inverse polar retraction R_{W_t}^{-1}(W_i), then retracts the
    average back.

    Cost.  Per round, per Stiefel key, per client, the inverse retraction solves a
    continuous Lyapunov equation (O(p^3) in the BiMap output dimension p), against a
    single cheap tangent projection for rlavg and a single sum for projavg; all three
    then share one polar factor.  That gap is what `agg_seconds` in the round history
    measures.  Kept purely as a baseline; the projection-only rules are unaffected.
    """
    n = len(client_stiefel_matrices)
    weights = _normalize_weights(weights, n)
    global_stiefel = extract_stiefel_matrices_from_model(global_model)
    stiefel_keys = set(global_stiefel)
    bn_keys = identify_batchnorm_keys(client_state_dicts[0])

    agg = OrderedDict()
    for name in sorted(stiefel_keys):
        base = global_stiefel[name].clone()
        tangent = torch.zeros_like(base)
        for w, matrices in zip(weights, client_stiefel_matrices):
            tangent = tangent + w * inverse_polar_retraction(
                base, matrices[name].clone())
        agg[name] = retraction(base, tangent)
    for name in _euclidean_keys(client_state_dicts[0], bn_keys, stiefel_keys):
        agg[name] = _weighted_average([sd[name] for sd in client_state_dicts], weights)
    return agg