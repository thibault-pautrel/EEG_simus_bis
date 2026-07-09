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

------------------------------------------------------------------------------
BATCHNORM SENSITIVITY FIX (record-level DP correctness)
------------------------------------------------------------------------------
`dp_local_step` runs the per-sample forward in eval() so a microbatch is
normalised against RUNNING stats, not batch stats.  But those running stats must
be DATA-INDEPENDENT of the private batch for the Delta = 2C/B sensitivity to
hold: if a train-mode forward updates them on the private batch (default BN
momentum 0.1), then substituting one in-batch record perturbs the running mean/
var and hence *every* subsequent per-sample gradient, and the exact
|| avg_clip(D) - avg_clip(D') || <= 2C/B decomposition (one term changes) breaks.

`calibrate_and_freeze_bn` populates every standard BN layer's running stats from a
PUBLIC / held-out split (the same split used for the median clip C), then freezes
them (eval + momentum 0) so no private batch can move them.  Call it once per
round before the DP step loop (the caller does).  Models without standard BN
(e.g. SPDNet with use_batch_norm=False) are a no-op.

------------------------------------------------------------------------------
OPTIONAL VECTORISED PER-SAMPLE GRADS (Euclidean models only, e.g. EEGNet)
------------------------------------------------------------------------------
For models whose federated params are all Euclidean (no Stiefel / no custom
autograd), the B-way Python microbatch loop is replaced by a single
torch.func.vmap(grad(...)) pass when `vectorized=True`.  This is only taken once
BN is frozen (so the model is a pure function of its params), and it is
self-validated against the loop on first use per model (numerically identical
grads => use vmap thereafter; otherwise fall back silently to the loop).  SPDNet
always uses the loop.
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
    "calibrate_and_freeze_bn",
    "calibrate_and_freeze_local_fc",
]

# (state-dict name, parameter tensor, is_stiefel) for one federated parameter.
FedParam = Tuple[str, nn.Parameter, bool]

_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)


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


# --------------------------------------------------------------------------- #
#  BatchNorm freeze on public data  (record-level DP correctness)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def calibrate_and_freeze_bn(model: nn.Module, loader, device: torch.device,
                            *, max_batches: Optional[int] = None,
                            freeze_affine: bool = True) -> int:
    """Populate standard BatchNorm running stats from `loader` (public data), then
    FREEZE them (eval mode, momentum 0) so no private batch can move them.

    Dropout is disabled during the pass (whole model in eval, only the BN layers
    switched to train so they accumulate stats), giving deterministic statistics.
    A cumulative moving average (momentum=None) yields the exact mean/var over the
    pass, independent of prior BN history.

    freeze_affine (default True): also set the BN scale/shift (weight, bias) to
    requires_grad=False for the private phase.  Those affine params are local
    (FedBN, never released) but they shape the RELEASED federated gradients through
    the shared forward, so training them on the private batch carries private
    information into g_tilde along a path the 2C/B accounting does not model -- the
    same leak class as the running stats, one layer up.  Frozen on the public
    split they are data-independent within the private phase.  For EEGNet in
    full-FC mode BN is then the ONLY local state, so freezing it fully (stats +
    affine) makes the per-sample sensitivity 2C/B rigorous on the same footing as
    SPDNet.  Pass freeze_affine=False to keep the old behaviour (affine trained on
    private data), in which case the EEGNet DP claim is NOT fully justified.

    Returns the number of BN layers frozen (0 if the model has no standard BN, in
    which case this is a no-op -- e.g. SPDNet with use_batch_norm=False).

    IMPORTANT: `loader` MUST be a public / held-out split (val).  Calibrating on
    the private training split would defeat the purpose; the caller guards this.
    """
    bns = [m for m in model.modules() if isinstance(m, _BN_TYPES)]
    if not bns:
        return 0

    # Peek that the loader yields at least one batch before we reset anything;
    # otherwise a client with an empty public split would get running stats reset
    # to (0, 1) and frozen, destroying utility.  In that case leave BN untouched.
    it = iter(loader)
    try:
        first = next(it)
    except StopIteration:
        return 0

    prev_mode = model.training
    prev_momentum = [bn.momentum for bn in bns]
    model.eval()                          # dropout OFF; everything eval ...
    for bn in bns:
        bn.reset_running_stats()          # running_mean=0, running_var=1, count=0
        bn.momentum = None                # cumulative average -> exact mean/var
        bn.train()                        # ... except BN, which updates stats

    seen = 0
    batch = first
    while True:
        x = batch[0].to(device, non_blocking=True)
        model(x)
        seen += 1
        if max_batches is not None and seen >= max_batches:
            break
        try:
            batch = next(it)
        except StopIteration:
            break

    for bn, mom in zip(bns, prev_momentum):
        bn.eval()
        bn.momentum = 0.0                 # frozen: a later train-mode fwd cannot move stats
        if freeze_affine:
            if bn.weight is not None:
                bn.weight.requires_grad_(False)
            if bn.bias is not None:
                bn.bias.requires_grad_(False)
    model.train(prev_mode)
    return len(bns)


def calibrate_and_freeze_local_fc(model: nn.Module, fc_param_names: Sequence[str],
                                  loader, criterion: nn.Module, device: torch.device,
                                  *, epochs: int = 5, lr: float = 1e-3,
                                  max_batches: Optional[int] = None) -> int:
    """Personalise the LOCAL classifier head on PUBLIC (held-out) data, then freeze
    it for the private phase.  Use ONLY in local-FC ('bimap_only') DP runs.

    Why this exists.  In local-FC mode the head is local (never released) but it
    sits on top of the federated feature extractor, so d loss / d(federated params)
    backpropagates THROUGH it -- a head trained on the private train split therefore
    leaks that split into the released gradients, exactly as BN affine does.  The
    clean fix keeps the head public-measurable: train it on the client's public
    split (still client-specific personalisation, just not on private data), then
    set requires_grad=False so the private phase cannot move it.  Utility is
    typically a little lower than private-data personalisation; the guarantee is
    the point.  Returns the number of head parameters frozen.

    If instead you restrict DP claims to full-FC (federate the head), do NOT call
    this -- there is no local head to worry about.
    """
    names = set(fc_param_names)
    head = [p for n, p in model.named_parameters() if n in names]
    if not head:
        return 0

    it = iter(loader)
    try:
        next(it)
    except StopIteration:
        return 0

    for p in head:
        p.requires_grad_(True)
    opt = torch.optim.Adam(head, lr=lr)
    was_training = model.training
    model.eval()                          # freeze extractor + dropout; only the head learns
    for _ in range(epochs):
        for b_i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad()
            criterion(model(x), y).backward()   # grads reach only the requires_grad head
            opt.step()
            if max_batches is not None and b_i + 1 >= max_batches:
                break
    for p in head:
        p.requires_grad_(False)           # frozen: private phase cannot move the head
    model.train(was_training)
    return len(head)


def tangent_noise(W: torch.Tensor, sigma: float, is_stiefel: bool,
                  generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """P_x xi with xi ~ N(0, sigma^2 I) ambient; P_x = Stiefel tangent proj or identity."""
    xi = torch.randn(W.shape, generator=generator, dtype=W.dtype) * sigma   # CPU RNG
    xi = xi.to(W.device)
    return tangent_projection(W.detach(), xi) if is_stiefel else xi


# --------------------------------------------------------------------------- #
#  Per-sample tangent gradients (microbatch loop, or vmap for Euclidean models)
# --------------------------------------------------------------------------- #
def _euclidean_only(groups: Sequence[FedParam]) -> bool:
    return all(not st for (_, _, st) in groups)


def _per_sample_tangent_grads_loop(model: nn.Module, x: torch.Tensor,
                                   y: torch.Tensor, criterion: nn.Module,
                                   groups: Sequence[FedParam]
                                   ) -> List[List[torch.Tensor]]:
    """Reference microbatched per-sample tangent grads (works for SPDNet + EEGNet)."""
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


def _per_sample_grads_vmap(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                           criterion: nn.Module, groups: Sequence[FedParam]
                           ) -> List[List[torch.Tensor]]:
    """Vectorised per-sample grads for EUCLIDEAN federated params via torch.func.

    Requires BN frozen (buffers constant) so the model is a pure function.  No
    tangent projection is applied (Euclidean groups only -> P_x = identity), so
    this is numerically identical to the loop when both are valid.
    """
    from torch.func import functional_call, grad, vmap

    fed_names = [n for (n, _, _) in groups]
    params_all = dict(model.named_parameters())
    buffers = {n: b.detach() for n, b in model.named_buffers()}
    diff = {n: params_all[n].detach() for n in fed_names}
    fixed = {n: p.detach() for n, p in params_all.items() if n not in diff}

    def loss_i(dparams, xi, yi):
        merged = {**fixed, **dparams}
        logits = functional_call(model, (merged, buffers), (xi.unsqueeze(0),))
        return criterion(logits, yi.unsqueeze(0))

    g = vmap(grad(loss_i), in_dims=(None, 0, 0))(diff, x, y)   # {name: (B, *shape)}
    B = x.shape[0]
    return [[g[n][i] for n in fed_names] for i in range(B)]


def _vmap_matches_loop(model, x, y, criterion, groups, *, rtol=1e-4, atol=1e-6) -> bool:
    """One-shot self-validation: vmap grads == loop grads on this batch."""
    try:
        gl = _per_sample_tangent_grads_loop(model, x, y, criterion, groups)
        gv = _per_sample_grads_vmap(model, x, y, criterion, groups)
    except Exception:
        return False
    if len(gl) != len(gv):
        return False
    for a_row, b_row in zip(gl, gv):
        for a, b in zip(a_row, b_row):
            if not torch.allclose(a, b, rtol=rtol, atol=atol):
                return False
    return True


def _per_sample_tangent_grads(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                              criterion: nn.Module, groups: Sequence[FedParam],
                              *, vectorized: bool = False
                              ) -> List[List[torch.Tensor]]:
    """Per-sample tangent gradients for each federated parameter.

    Uses the vmap fast path only for Euclidean-only groups with `vectorized=True`,
    validated against the loop once per model.  Everything else (SPDNet, or first
    validation failure) uses the microbatch loop.
    """
    if not (vectorized and _euclidean_only(groups)):
        return _per_sample_tangent_grads_loop(model, x, y, criterion, groups)

    state = getattr(model, "_dp_vmap_ok", None)
    if state is None:                                  # decide once, cache on model
        state = _vmap_matches_loop(model, x, y, criterion, groups)
        try:
            model._dp_vmap_ok = bool(state)
        except Exception:
            pass
    if state:
        return _per_sample_grads_vmap(model, x, y, criterion, groups)
    return _per_sample_tangent_grads_loop(model, x, y, criterion, groups)


def per_sample_fed_norms(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                         criterion: nn.Module, groups: Sequence[FedParam],
                         *, vectorized: bool = False) -> List[float]:
    """JOINT flat per-sample gradient norms over the federated parameters.

    These are the quantities whose median sets the global clip constant C
    (federated parameters only, by construction)."""
    norms: List[float] = []
    for tg in _per_sample_tangent_grads(model, x, y, criterion, groups,
                                        vectorized=vectorized):
        flat = torch.sqrt(sum((t * t).sum() for t in tg))
        norms.append(float(flat))
    return norms


def privatized_fed_grads(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                         criterion: nn.Module, groups: Sequence[FedParam],
                         C: float, sigma: float,
                         generator: Optional[torch.Generator] = None,
                         *, vectorized: bool = False
                         ) -> Dict[str, torch.Tensor]:
    """g_tilde per federated parameter: per-sample tangent clip -> average -> +P_x xi.

    Returns {name: g_tilde}; does NOT write into p.grad (the caller assigns, after
    its ordinary batched backward has set the local parameters' grads).

    C = inf disables clipping (scale 1); sigma = 0 disables noise.  With C=inf and
    sigma=0 this returns the plain tangent minibatch gradient of the federated
    parameters (used only as an internal reduction check -- the DP client
    short-circuits to the non-private path in that regime).
    """
    params = [p for (_, p, _) in groups]
    B = x.shape[0]
    accum = [torch.zeros_like(p) for p in params]
    finite_C = math.isfinite(C)

    for tg in _per_sample_tangent_grads(model, x, y, criterion, groups,
                                        vectorized=vectorized):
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
                  apply_constraints: bool = False,
                  *, vectorized: bool = False) -> float:
    """One DP local optimisation step (Eq. local-step on the federated params).

    Control flow:
      (a) ordinary batched backward in TRAIN mode -> updates BN running stats and
          sets p.grad for ALL params; the LOCAL (non-private) params keep these
          ordinary gradients (BN affine, and the classifier in 'bimap_only').
          NOTE: BN running stats are FROZEN for the round (momentum 0, calibrated
          on public data by calibrate_and_freeze_bn), so this train-mode forward
          does NOT move them -- only the local params' grads are affected, and
          those are never released.
      (b) per-sample privatised gradients in EVAL mode (BN frozen -> deterministic
          per-sample forward against public running stats, well-defined 2C/B
          sensitivity) for the FEDERATED params.
      (c) overwrite federated p.grad with g_tilde, then optimizer.step() (the
          optimiser state updates data-independently from g_tilde), then the
          manifold retraction / max-norm constraint.

    Local params are never released to the server, so they carry no privacy cost
    under HBC and are trained by the plain optimiser.  Returns (batch loss,
    train-mode logits); the logits are the caller's accuracy source, so BN
    running stats update exactly once per step (no second forward).
    """
    # (a) ordinary backward: local-param grads + (with frozen BN) no stat update.
    model.train()
    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()

    # (b) privatised federated grads, BN frozen
    was_training = model.training
    model.eval()
    g_tilde = privatized_fed_grads(model, x, y, criterion, groups, C, sigma,
                                   generator, vectorized=vectorized)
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