# file: federated/privacy/dp_grad.py
"""
Per-sample Riemannian gradient privatisation primitives for DP-FedRie.

Implements Eq. (rec-noisy-grad) of the draft on the FEDERATED parameters only:

    g_tilde = (1/B) sum_{l in B} clip_C( grad f(x; z_l) )  +  P_x xi ,
              xi ~ N(0, sigma^2 I)                         (noise on the AVERAGE)

where the per-sample gradient is first projected onto the tangent space at the
current iterate (P_x = Stiefel tangent projection for BiMap weights, identity for
Euclidean parameters), the JOINT flat norm across all federated parameters is
clipped to C, the clipped per-sample gradients are averaged, and tangent Gaussian
noise P_x xi is added.  sigma is the std added to the *averaged* gradient, so the
accountant's mu0 = 2C/(B sigma) holds exactly.

Scope.  BatchNorm parameters/buffers are always local (FedBN) and excluded; the
classifier head is excluded too when `federate_classifier=False` ("bimap_only"
mode), where it is trained by a plain non-private step (local, never released).

Per-sample gradients are obtained by microbatching with torch.autograd.grad,
which (i) composes with yetanotherspdnet's custom autograd (ReEig/LogEig/BiMap),
unlike functorch.vmap, and (ii) leaves p.grad untouched so the caller's ordinary
batched backward (for the local, non-private parameters) is preserved.  Call with
the model in eval() so BatchNorm uses frozen running stats and the per-sample
forward is deterministic (well-defined sensitivity).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from geometry.stiefel import tangent_projection

__all__ = [
    "FedParam",
    "federated_param_groups",
    "tangent_noise",
    "per_sample_fed_norms",
    "privatized_fed_grads",
    "dp_local_step",
]

# (state-dict name, parameter tensor, is_stiefel) for one federated parameter.
FedParam = Tuple[str, nn.Parameter, bool]


def _is_bimap(module: nn.Module) -> bool:
    return "bimap" in type(module).__name__.lower()


def federated_param_groups(model: nn.Module,
                           federate_classifier: bool = True) -> List[FedParam]:
    """Parameters under DP scope: everything except BN (always local) and,
    when `federate_classifier=False`, the classifier head (kept local).

    `is_stiefel` is True for BiMap weights (tangent projection applies); False
    for Euclidean parameters (projection is the identity).
    """
    from federated.param_groups import (
        identify_bn_param_names, identify_classifier_param_names,
    )
    local = set(identify_bn_param_names(model))
    if not federate_classifier:
        local |= set(identify_classifier_param_names(model))

    groups: List[FedParam] = []
    for mod_name, module in model.named_modules():
        stiefel = _is_bimap(module)
        for p_name, p in module.named_parameters(recurse=False):
            full = f"{mod_name}.{p_name}" if mod_name else p_name
            if full in local or not p.requires_grad:
                continue
            groups.append((full, p, stiefel))
    return groups


def tangent_noise(W: torch.Tensor, sigma: float, is_stiefel: bool,
                  generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """P_x xi with xi ~ N(0, sigma^2 I) ambient; P_x = Stiefel tangent proj or identity."""
    xi = torch.randn(W.shape, generator=generator, dtype=W.dtype) * sigma   # CPU RNG
    xi = xi.to(W.device)
    return tangent_projection(W.detach(), xi) if is_stiefel else xi


def _per_sample_tangent_grads(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                              criterion: nn.Module, groups: Sequence[FedParam]
                              ) -> List[List[torch.Tensor]]:
    """Per-sample tangent gradients for each federated parameter (microbatched)."""
    params = [p for (_, p, _) in groups]
    out: List[List[torch.Tensor]] = []
    B = x.shape[0]
    for i in range(B):
        loss_i = criterion(model(x[i:i + 1]), y[i:i + 1])
        grads = torch.autograd.grad(loss_i, params, retain_graph=False)
        tg = [tangent_projection(p.detach(), g) if st else g
              for (_, p, st), g in zip(groups, grads)]
        out.append(tg)
    return out


def per_sample_fed_norms(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                         criterion: nn.Module, groups: Sequence[FedParam]
                         ) -> List[float]:
    """JOINT flat per-sample gradient norms over the federated parameters.

    These are the quantities whose median sets the global clip constant C
    (federated parameters only, by construction)."""
    norms: List[float] = []
    for tg in _per_sample_tangent_grads(model, x, y, criterion, groups):
        flat = torch.sqrt(sum((t * t).sum() for t in tg))
        norms.append(float(flat))
    return norms


def privatized_fed_grads(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                         criterion: nn.Module, groups: Sequence[FedParam],
                         C: float, sigma: float,
                         generator: Optional[torch.Generator] = None
                         ) -> Dict[str, torch.Tensor]:
    """g_tilde per federated parameter: per-sample tangent clip -> average -> +P_x xi.

    Returns {name: g_tilde}; does NOT write into p.grad (the caller assigns, after
    its ordinary batched backward has set the local parameters' grads).

    C = inf disables clipping (scale 1); sigma = 0 disables noise.  With C=inf and
    sigma=0 this returns the plain tangent minibatch gradient of the federated
    parameters (used only as an internal reduction check — the DP client
    short-circuits to the non-private path in that regime).
    """
    params = [p for (_, p, _) in groups]
    B = x.shape[0]
    accum = [torch.zeros_like(p) for p in params]
    finite_C = math.isfinite(C)

    for tg in _per_sample_tangent_grads(model, x, y, criterion, groups):
        if finite_C:
            flat = torch.sqrt(sum((t * t).sum() for t in tg))
            scale = torch.clamp(C / (flat + 1e-12), max=1.0)
        else:
            scale = 1.0
        for k, t in enumerate(tg):
            accum[k] = accum[k] + scale * t

    out: Dict[str, torch.Tensor] = {}
    for k, (name, p, st) in enumerate(groups):
        g_bar = accum[k] / B
        if sigma > 0:
            g_bar = g_bar + tangent_noise(p, sigma, st, generator)
        out[name] = g_bar
    return out


def dp_local_step(model: nn.Module, optimizer: "torch.optim.Optimizer",
                  x: torch.Tensor, y: torch.Tensor, criterion: nn.Module,
                  groups: Sequence[FedParam], C: float, sigma: float,
                  generator: Optional[torch.Generator] = None,
                  apply_constraints: bool = False) -> float:
    """One DP local optimisation step (Eq. local-step on the federated params).

    Control flow:
      (a) ordinary batched backward in TRAIN mode -> updates BN running stats and
          sets p.grad for ALL params; the LOCAL (non-private) params keep these
          ordinary gradients (BN affine, and the classifier in 'bimap_only').
      (b) per-sample privatised gradients in EVAL mode (BN frozen -> deterministic
          per-sample forward, well-defined sensitivity) for the FEDERATED params.
      (c) overwrite federated p.grad with g_tilde, then optimizer.step() (the
          optimiser state updates data-independently from g_tilde), then the
          manifold retraction / max-norm constraint.

    Local params are never released to the server, so they carry no privacy cost
    under HBC and are trained by the plain optimiser.  Returns (batch loss,
    train-mode logits); the logits are the caller's accuracy source, so BN
    running stats update exactly once per step (no second forward).
    """
    # (a) ordinary backward: local-param grads + BN running-stat update.
    # Capture the train-mode logits so the caller can compute accuracy without a
    # second forward (which would update BN running stats a second time per step).
    model.train()
    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()

    # (b) privatised federated grads, BN frozen
    was_training = model.training
    model.eval()
    g_tilde = privatized_fed_grads(model, x, y, criterion, groups, C, sigma, generator)
    if was_training:
        model.train()

    # (c) override federated grads; local grads from (a) are left intact
    for (name, p, _) in groups:
        p.grad = g_tilde[name].detach().clone()
    optimizer.step()

    if apply_constraints and hasattr(model, "apply_constraints"):
        model.apply_constraints()
    if hasattr(model, "project_stiefel"):          # SPDNet Option B retraction
        model.project_stiefel()
    return float(loss.detach()), logits.detach()