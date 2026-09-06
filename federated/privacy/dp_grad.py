# file: federated/privacy/dp_grad.py
"""
Per-sample Riemannian gradient privatisation.

THE MECHANISM (one local step, on the FEDERATED parameters only)

    g~ = (1/B) sum_{l in Batch} clip_C( P_x grad f(x; z_l) )  +  P_x xi,
    xi ~ N(0, sigma^2 I) ambient,

with P_x the orthogonal projection onto the tangent space at the CURRENT iterate
(Stiefel tangent projection for BiMap weights, identity for Euclidean parameters).
sigma is the std added to the AVERAGED gradient, so under substitution adjacency
Delta = 2C/B and mu0 = 2C/(B*sigma) exactly, which is what the accountant consumes.

THREE POINTS THAT ARE EASY TO GET WRONG

1. Clip AFTER the projection, not before.  P_x is an orthogonal projector evaluated at
   the current iterate -- fixed, and identical for neighbouring datasets -- so clipping
   the projected vector leaves Delta = 2C/B untouched.  But the normal component is
   discarded by P_x anyway, so clipping the ambient gradient first would spend clip
   budget shrinking a component that is thrown away, and hence shrink the tangent
   component that is kept.  Clipping after strictly dominates at equal (eps, delta).

2. The per-sample forward must be DETERMINISTIC IN THE DATA.  That is why it runs in
   eval(): BatchNorm then reads frozen running statistics instead of batch statistics.
   If a train-mode forward updated them on the private batch, substituting one record
   would perturb the running mean/var and hence EVERY per-sample gradient in the batch,
   and the one-summand decomposition behind || avg clip(D) - avg clip(D') || <= 2C/B
   would collapse.  DPFLClient calls calibrate_and_freeze_bn(): the running statistics
   are reset and recomputed on a PUBLIC held-out split, then frozen at momentum 0, and the
   affine is frozen at its initial (1, 0) via requires_grad=False.  So the transform is
   data-independent GIVEN that split, which is what the (eps, delta) claim assumes.
   (freeze_bn_at_init() is the no-public-data alternative -- statistics at (0, 1), hence
   ~the identity.  It is defined but NOT used by any code path; wire it to a flag before
   citing it.  Both make the affine non-trainable, since it is local but shapes the
   released gradients through the shared forward.)

3. Dropout stays ON despite eval().  eval() would silently turn nn.Dropout into the
   identity, so a DP EEGNet run at dropout_rate=0.5 would train at 0 while its
   non-private baseline trains at 0.5 -- part of the measured DP gap would be a
   REGULARISATION gap, not a privacy gap.  Keeping the masks is free: they are
   data-independent randomness (they live in the scaffold R, not in the privatised
   stream), a one-record substitution still moves exactly one summand of the average,
   so Delta = 2C/B is unchanged.  _forward_mode() therefore puts the model in eval()
   and switches ONLY the dropout layers back to train().  A no-op for SPDNet, which has
   no dropout.

SCOPE.  BatchNorm is always local (FedBN) and excluded.  The classifier head is
excluded too in 'bimap_only' mode (federate_classifier=False), where it is local and
never released.

PER-SAMPLE GRADIENTS.  By default a microbatch loop with torch.autograd.grad: it
composes with yetanotherspdnet's custom autograd (ReEig / LogEig / BiMap), which
torch.func.vmap does not, and it leaves p.grad untouched so the caller's ordinary
batched backward for the local parameters survives.  For models whose federated
parameters are all Euclidean (EEGNet) the loop is replaced by a single vmap pass when
`vectorized=True`, self-validated against the loop once per model.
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
    "freeze_bn_at_init",
    "calibrate_and_freeze_local_fc",
    "freeze_local_fc_at_init",
    "assert_dp_safe_norm_layers",
    "assert_bn_frozen",
    "bn_buffer_fingerprint",
    "freeze_local_norm_at_init",
]

# (state-dict name, parameter tensor, is_stiefel) for one federated parameter.
FedParam = Tuple[str, nn.Parameter, bool]

_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
_DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
                  nn.AlphaDropout, nn.FeatureAlphaDropout)


def _is_bimap(module: nn.Module) -> bool:
    return "bimap" in type(module).__name__.lower()


# --------------------------------------------------------------------------- #
#  Forward mode for the per-sample pass
# --------------------------------------------------------------------------- #
class _forward_mode:
    """eval() everywhere (BatchNorm frozen), dropout optionally left ACTIVE.

    eval() is what makes the per-sample forward deterministic in the data, hence what
    makes Delta = 2C/B well defined.  Dropout is kept live in training (point 3 of the
    module docstring) and switched off only for the vmap self-validation, which must be
    deterministic to be meaningful.  Restores every module's training flag on exit.
    """

    def __init__(self, model: nn.Module, dropout: bool):
        self.model = model
        self.dropout = bool(dropout)
        self._saved: List[Tuple[nn.Module, bool]] = []

    def __enter__(self) -> nn.Module:
        self._saved = [(m, m.training) for m in self.model.modules()]
        self.model.eval()
        if self.dropout:
            for m in self.model.modules():
                if isinstance(m, _DROPOUT_TYPES):
                    m.train()
        return self.model

    def __exit__(self, *exc):
        for module, was_training in self._saved:
            module.training = was_training
        return False


# --------------------------------------------------------------------------- #
#  Scope
# --------------------------------------------------------------------------- #
def federated_param_groups(model: nn.Module,
                           federate_classifier: bool = True,
                           bn_affine_local: bool = True) -> List[FedParam]:
    """Parameters inside the DP scope.

    Everything except BatchNorm (local by default, FedBN) and -- when
    federate_classifier=False ('bimap_only') -- the classifier head.  Parameters with
    requires_grad=False are excluded, which is how the frozen BN affine and the frozen
    local head drop out of the scope automatically.

    bn_affine_local=False puts the BN AFFINE (gamma, beta) into the scope, so it is
    clipped and noised like any other federated parameter and therefore trains under DP.
    The BN BUFFERS are unaffected -- they are not parameters, they stay frozen on the
    public split, and param_groups/aggregation/client still treat them as local, so FedBN
    is preserved.  This is the dp_bn_mode='public_trainable' arm: exactly ONE variable
    away from the default, namely whether the affine may learn.

    `is_stiefel` is True for BiMap weights (the tangent projection applies) and False
    for Euclidean parameters (P_x is the identity).
    """
    from federated.param_groups import (
        identify_bn_param_names, identify_classifier_param_names,
    )

    local = set(identify_bn_param_names(model)) if bn_affine_local else set()
    if not federate_classifier:
        local |= set(identify_classifier_param_names(model))

    groups: List[FedParam] = []
    for mod_name, module in model.named_modules():
        is_stiefel = _is_bimap(module)
        for p_name, p in module.named_parameters(recurse=False):
            full = f"{mod_name}.{p_name}" if mod_name else p_name
            if full in local or not p.requires_grad:
                continue
            groups.append((full, p, is_stiefel))
    return groups


def assert_dp_safe_norm_layers(model: nn.Module) -> None:
    """Refuse to run DP with a normalisation layer we cannot freeze.

    calibrate_and_freeze_bn only knows about the standard torch BatchNorm types.  Any
    OTHER module carrying running buffers -- notably SPDNet's BatchNormSPDMean, whose
    running Frechet mean is a plain nn.Module attribute invisible to isinstance() --
    would keep updating those buffers on private data.  A one-record substitution would
    then perturb the running statistic and hence every per-sample gradient in the batch,
    the single-summand decomposition behind Delta = 2C/B would collapse, and the
    accounted budget would simply be wrong.  Fail loudly rather than report an unsound
    number.
    """
    bad: List[str] = []
    for name, module in model.named_modules():
        if isinstance(module, _BN_TYPES):
            continue
        tname = type(module).__name__.lower()
        if "batchnorm" in tname or "runningmean" in tname:
            bad.append(f"{name or '<root>'} ({type(module).__name__})")
            continue
        for b_name, buf in module.named_buffers(recurse=False):
            if buf is not None and ("running" in b_name or "mean" in b_name):
                bad.append(f"{name or '<root>'}.{b_name} ({type(module).__name__})")
    if bad:
        raise ValueError(
            "DP is enabled but the model carries normalisation state that "
            "calibrate_and_freeze_bn cannot freeze: " + ", ".join(sorted(set(bad)))
            + ". Its running statistics would be updated on the PRIVATE batch, which "
            "breaks the Delta = 2C/B per-sample sensitivity and invalidates the "
            "accounted (eps, delta). Disable it (e.g. --use-batch-norm off for SPDNet).")


# --------------------------------------------------------------------------- #
#  Freezing the local state on public data
# --------------------------------------------------------------------------- #
@torch.no_grad()
def calibrate_and_freeze_bn(model: nn.Module, loader, device: torch.device,
                            *, max_batches: Optional[int] = None,
                            freeze_affine: bool = True) -> int:
    """Recompute the BatchNorm running statistics on `loader`, then FREEZE them.

    freeze_affine=True (DEFAULT) additionally pins gamma, beta at their current values --
    which, since nothing ever trains them under DP, means their INITIAL (1, 0) for the
    whole run.  That is the published-EEGNet arm.

    freeze_affine=False leaves the affine trainable.  It is then picked up by
    federated_param_groups(bn_affine_local=False) and lands INSIDE the DP scope, so its
    updates come from clipped-and-noised per-sample gradients like any other federated
    parameter -- fully accounted, no extra public data, and no train-mode forward on the
    private batch (nothing local requires grad).  The STATISTICS stay frozen either way,
    which is what the 2C/B sensitivity actually needs: they are the only part of the BN
    state that would otherwise depend on the private batch.  Freezing the affine as well
    is a design choice, not a DP requirement, and dp_bn_mode='public_trainable' exists to
    measure what that choice costs.

    The pass runs the whole model in eval() with only the BN layers in train mode, at
    momentum=None (cumulative average), so the statistics are the exact mean/variance
    over the pass and carry no history.  Afterwards the BN layers are put back in eval()
    with momentum 0 -- no later train-mode forward can move them -- and their affine
    parameters are set requires_grad=False, which also drops them out of
    federated_param_groups().

    `loader` MUST be the public / held-out split (the caller passes it).  Both the
    statistics and the affine parameters shape the RELEASED gradients through the shared
    forward, so both must be independent of the private batches for the 2C/B sensitivity
    to hold.

    Returns the number of BN layers frozen; 0 (a no-op) for models without standard BN,
    e.g. SPDNet.
    """
    bns = [m for m in model.modules() if isinstance(m, _BN_TYPES)]
    if not bns:
        return 0

    # Peek before resetting: a client with an empty public split would otherwise have
    # its statistics reset to (0, 1) and frozen there, destroying utility.
    it = iter(loader)
    try:
        batch = next(it)
    except StopIteration:
        # FAIL CLOSED. Returning 0 here would leave the affine trainable at default
        # momentum; has_local_grads then becomes True, dp_local_step takes its
        # train-mode branch on the PRIVATE batch, and the running statistics move --
        # breaking Delta = 2C/B silently, with a valid-looking (eps, delta) still
        # reported.
        raise RuntimeError(
            f"public split is empty but the model carries {len(bns)} BatchNorm "
            "layer(s). They would stay trainable with live running statistics and the "
            "private batch would update them, voiding the per-sample sensitivity. "
            "Raise --local-val-size or use a model without BatchNorm.")

    was_training = model.training
    model.eval()
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None          # cumulative average -> exact mean/var over the pass
        bn.train()

    seen = 0
    while True:
        model(batch[0].to(device, non_blocking=True))
        seen += 1
        if max_batches is not None and seen >= max_batches:
            break
        try:
            batch = next(it)
        except StopIteration:
            break

    # Restore the MODEL flag first, then freeze the BN layers: model.train(True) is
    # recursive and would otherwise put the BN modules it just finished freezing straight
    # back into train mode. Momentum 0 means the statistics could not move either way,
    # but a train-mode BN normalises with BATCH statistics, which would make every
    # per-sample gradient depend on the whole batch. Nothing downstream should have to
    # remember to call model.eval() for this function's postcondition to hold.
    model.train(was_training)
    for bn in bns:
        bn.eval()
        bn.momentum = 0.0           # frozen: a train-mode forward cannot move the stats
        if freeze_affine:
            if bn.weight is not None:
                bn.weight.requires_grad_(False)
            if bn.bias is not None:
                bn.bias.requires_grad_(False)
    return len(bns)


def freeze_local_fc_at_init(model: nn.Module, fc_param_names: Sequence[str]) -> int:
    """Pin the local head at its initialisation.  NO data of any kind is touched.

    The 'frozen_init' counterpart of calibrate_and_freeze_local_fc, and the only head
    treatment that uses no public split.  The head is local and never released, but it
    sits above the federated trunk, so d loss / d(federated params) backpropagates
    THROUGH it: a head that moved on the private records would carry them into the
    released gradients along a path the accounting does not model.  Pinned at an
    initialisation drawn independently of the data, it cannot.

    The personalisation is not lost, only deferred: each client re-fits the head on its
    own records AFTER the last release (federated/personalization.py), which is
    post-processing of an already-private model and free in the budget.

    Returns the number of head parameters pinned.
    """
    names = set(fc_param_names)
    n = 0
    for name, p in model.named_parameters():
        if name in names:
            p.requires_grad_(False)
            n += 1
    return n


def calibrate_and_freeze_local_fc(model: nn.Module, fc_param_names: Sequence[str],
                                  loader, criterion: nn.Module, device: torch.device,
                                  *, epochs: int = 5, lr: float = 1e-3,
                                  max_batches: Optional[int] = None) -> int:
    """Personalise the LOCAL head on public data, then freeze it.  local-FC mode only.

    In 'bimap_only' the head is local and never released, but it sits above the
    federated trunk, so d loss / d(federated params) backpropagates THROUGH it: a head
    trained on the private split would leak that split into the released gradients,
    exactly as the BN affine parameters would.  Training it on the client's public split
    keeps the personalisation while making the head data-independent within the private
    phase.  Returns the number of head parameters frozen.

    Not called in full-FC mode: there is no local head.
    """
    names = set(fc_param_names)
    head = [p for n, p in model.named_parameters() if n in names]
    if not head:
        return 0

    try:
        next(iter(loader))
    except StopIteration:
        return 0

    for p in head:
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(head, lr=lr)

    was_training = model.training
    model.eval()                    # freeze the extractor and dropout; only the head learns
    for _ in range(epochs):
        for i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            criterion(model(x), y).backward()      # grads reach only the head
            optimizer.step()
            if max_batches is not None and i + 1 >= max_batches:
                break
    for p in head:
        p.requires_grad_(False)     # the private phase cannot move it
    model.train(was_training)
    return len(head)


@torch.no_grad()
def freeze_bn_at_init(model: nn.Module) -> int:
    """Freeze every BatchNorm as a DATA-INDEPENDENT transform: running stats at init
    (mean 0, var 1), affine at init (weight 1, bias 0), eval() with momentum 0, affine
    requires_grad=False.

    No forward pass, no data of any kind: this is the 'no public split' BN mode. Because
    the transform depends on no records, the per-sample gradients decouple and Delta=2C/B
    holds without treating any split as public. It also makes affine NON-trainable on
    purpose -- a trainable LOCAL affine would be updated on the raw private batch, escape
    the released-output conditioning of adaptive composition, and break the sensitivity
    bound. Frozen is the only sound 'local' choice.

    Consequence: with stats (0,1) and affine (1,0), BN reduces to x / sqrt(1+eps) ~ x, so
    the network runs effectively unnormalised. Returns the number of BN layers frozen;
    0 (a no-op) for models without standard BN, e.g. SPDNet.
    """
    bns = [m for m in model.modules() if isinstance(m, _BN_TYPES)]
    for bn in bns:
        bn.reset_running_stats()          # running_mean <- 0, running_var <- 1
        bn.eval()
        bn.momentum = 0.0                 # a stray train-mode forward cannot move them
        if bn.weight is not None:
            bn.weight.fill_(1.0)
            bn.weight.requires_grad_(False)
        if bn.bias is not None:
            bn.bias.zero_()
            bn.bias.requires_grad_(False)
    return len(bns)


def assert_bn_frozen(model: nn.Module, *, where: str = "",
                     check_affine: bool = True) -> int:
    """Verify that every BatchNorm really is frozen.  Returns the layer count.

    The Delta = 2C/B argument needs the per-sample forward to be deterministic in the
    private data, which needs BN in eval() with momentum 0 and a non-trainable affine.
    That is a PRECONDITION, and nothing used to check it -- a refactor that reordered the
    freeze, or a public loader that silently yielded nothing, would produce a run that
    looks fine and reports a budget it does not satisfy.  Checking costs microseconds.
    """
    bad: List[str] = []
    n = 0
    for name, m in model.named_modules():
        if not isinstance(m, _BN_TYPES):
            continue
        n += 1
        if m.training:
            bad.append(f"{name}: training=True")
        if m.momentum not in (0.0, 0):
            bad.append(f"{name}: momentum={m.momentum}")
        if not check_affine:
            continue            # dp_bn_mode='public_trainable': the affine is federated
        for attr in ("weight", "bias"):
            p = getattr(m, attr, None)
            if p is not None and p.requires_grad:
                bad.append(f"{name}.{attr}: requires_grad=True")
    if bad:
        raise RuntimeError(
            f"BatchNorm is not frozen{' at ' + where if where else ''}: "
            + "; ".join(bad)
            + ". The per-sample forward is not deterministic in the data and the "
              "reported (eps, delta) does not hold.")
    return n


@torch.no_grad()
def freeze_local_norm_at_init(model: nn.Module) -> int:
    """Freeze every CLIENT-LOCAL non-BatchNorm normalisation affine at init (1, 0).

    The FedGN counterpart of the affine half of calibrate_and_freeze_bn, and frozen for
    the identical reason: the affine is local and never released, but it sits in the
    shared forward, so d loss / d(federated params) flows through it.  A local affine
    trained on the raw private batch would carry that batch into g~ along a path the
    accounting does not model.  Frozen is the only sound 'local' choice; the alternative
    is to federate it, which puts it inside the DP scope instead (norm_scope='federated').

    Unlike BatchNorm, freezing costs the LAYER nothing here: GroupNorm recomputes its
    statistics per sample at every forward, so with affine (1, 0) it is still a full
    standardisation.  Nothing is calibrated and NO public split is touched -- which is
    the whole point of the arm.

    Returns the number of modules frozen; 0 for the BatchNorm arm (handled by
    calibrate_and_freeze_bn), 0 for federated-scope GroupNorm (nothing is local), and 0
    for SPDNet.
    """
    from federated.param_groups import LOCAL_NORM_TOKEN

    n = 0
    for mod_name, module in model.named_modules():
        if isinstance(module, _BN_TYPES):
            continue                                   # calibrate_and_freeze_bn's job
        if LOCAL_NORM_TOKEN not in mod_name.lower():
            continue                                   # federated: stays in the DP scope
        w = getattr(module, "weight", None)
        b = getattr(module, "bias", None)
        if w is None and b is None:
            continue                                   # affine=False: nothing to freeze
        if w is not None:
            w.fill_(1.0)
            w.requires_grad_(False)
        if b is not None:
            b.zero_()
            b.requires_grad_(False)
        n += 1
    return n


def bn_buffer_fingerprint(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Snapshot of the BatchNorm running statistics, for a before/after comparison.

    running_mean and running_var ONLY.  num_batches_tracked is deliberately excluded:
    it is incremented by any train-mode forward even at momentum 0, so in local-FC mode
    -- where dp_local_step does take its train-mode branch -- including it would raise a
    false alarm about a counter that carries no data.  The statistics are what the
    sensitivity argument depends on, and they are what this checks.

    Cheap (two small tensors per BN layer) and taken once per round, so it costs nothing
    measurable against a full local epoch.
    """
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if "running_" in k}


# --------------------------------------------------------------------------- #
#  Noise
# --------------------------------------------------------------------------- #
def tangent_noise(W: torch.Tensor, sigma: float, is_stiefel: bool,
                  generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """P_x xi with xi ~ N(0, sigma^2 I) ambient; P_x = Stiefel tangent projection or id.

    The noise is drawn in the AMBIENT space and then projected, which is what makes the
    mechanism geometry-free: the sensitivity vector already lies in the tangent space
    (the clipped gradients are tangent at the same iterate for D and D'), so the
    projected noise is i.i.d. N(0, sigma^2) in any orthonormal basis of that tangent
    space and mu0 = 2C/(B*sigma) is unchanged.  Projecting the noise only removes the
    normal component, which carries no signal.
    """
    xi = torch.randn(W.shape, generator=generator, dtype=W.dtype) * sigma   # CPU stream
    xi = xi.to(W.device)
    return tangent_projection(W.detach(), xi) if is_stiefel else xi


# --------------------------------------------------------------------------- #
#  Per-sample tangent gradients
# --------------------------------------------------------------------------- #
def _euclidean_only(groups: Sequence[FedParam]) -> bool:
    return all(not is_stiefel for (_, _, is_stiefel) in groups)


def _per_sample_tangent_grads_loop(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                                   criterion: nn.Module, groups: Sequence[FedParam],
                                   ) -> List[List[torch.Tensor]]:
    """Reference microbatched per-sample TANGENT gradients (SPDNet and EEGNet).

    The projection happens HERE, before the caller clips: what is clipped is the tangent
    component (point 1 of the module docstring).
    """
    params = [p for (_, p, _) in groups]
    out: List[List[torch.Tensor]] = []
    for i in range(x.shape[0]):
        loss_i = criterion(model(x[i:i + 1]), y[i:i + 1])
        grads = torch.autograd.grad(loss_i, params, retain_graph=False)
        out.append([tangent_projection(p.detach(), g) if is_stiefel else g
                    for (_, p, is_stiefel), g in zip(groups, grads)])
    return out


def _per_sample_grads_vmap(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                           criterion: nn.Module, groups: Sequence[FedParam],
                           ) -> List[List[torch.Tensor]]:
    """Vectorised per-sample grads for EUCLIDEAN federated parameters (torch.func).

    Only valid once BN is frozen, so the model is a pure function of its parameters.  No
    tangent projection is applied because the caller only takes this path when every
    group is Euclidean (P_x = identity), so it is numerically identical to the loop.

    randomness='different' is required, not cosmetic: vmap over a function that draws
    random numbers (a live dropout layer) raises under the default 'error', and would
    share ONE mask across the whole batch under 'same' -- which is neither what the loop
    does nor what the non-private baseline does.
    """
    from torch.func import functional_call, grad, vmap

    fed_names = [n for (n, _, _) in groups]
    all_params = dict(model.named_parameters())
    buffers = {n: b.detach() for n, b in model.named_buffers()}
    differentiable = {n: all_params[n].detach() for n in fed_names}
    fixed = {n: p.detach() for n, p in all_params.items() if n not in differentiable}

    def loss_i(dparams, xi, yi):
        logits = functional_call(model, ({**fixed, **dparams}, buffers), (xi.unsqueeze(0),))
        return criterion(logits, yi.unsqueeze(0))

    grads = vmap(grad(loss_i), in_dims=(None, 0, 0),
                 randomness="different")(differentiable, x, y)     # {name: (B, *shape)}
    return [[grads[n][i] for n in fed_names] for i in range(x.shape[0])]


def _vmap_matches_loop(model, x, y, criterion, groups, *, rtol=1e-4, atol=1e-6) -> bool:
    """One-shot self-validation: do the vmap grads reproduce the loop on this model?

    Run with DROPOUT OFF, always.  With dropout live the two passes draw different masks,
    the gradients never agree, the check fails, and the fast path is abandoned for the
    B-way Python loop -- a large slowdown on every DP step caused entirely by the
    validator rather than by any real disagreement.  The property under test (does
    torch.func reproduce the microbatch loop on this architecture?) is a property of the
    deterministic computation graph, so testing it deterministically is also correct.
    """
    try:
        with _forward_mode(model, dropout=False):
            loop = _per_sample_tangent_grads_loop(model, x, y, criterion, groups)
            vec = _per_sample_grads_vmap(model, x, y, criterion, groups)
    except Exception:
        return False
    if len(loop) != len(vec):
        return False
    return all(torch.allclose(a, b, rtol=rtol, atol=atol)
               for row_a, row_b in zip(loop, vec)
               for a, b in zip(row_a, row_b))


def _per_sample_tangent_grads(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                              criterion: nn.Module, groups: Sequence[FedParam],
                              *, vectorized: bool = False, dropout: bool = True,
                              ) -> List[List[torch.Tensor]]:
    """Per-sample tangent gradients, one list of tensors per sample.

    BatchNorm is always in eval() (frozen statistics -> deterministic in the data);
    dropout is live unless explicitly disabled.  The vmap fast path is taken only for
    Euclidean-only groups with vectorized=True, after a one-off deterministic validation
    against the loop, cached on the model.
    """
    if not (vectorized and _euclidean_only(groups)):
        with _forward_mode(model, dropout):
            return _per_sample_tangent_grads_loop(model, x, y, criterion, groups)

    ok = getattr(model, "_dp_vmap_ok", None)
    if ok is None:                                   # decide once, cache on the model
        ok = _vmap_matches_loop(model, x, y, criterion, groups)      # dropout OFF
        try:
            model._dp_vmap_ok = bool(ok)
        except Exception:
            pass

    with _forward_mode(model, dropout):
        if ok:
            return _per_sample_grads_vmap(model, x, y, criterion, groups)
        return _per_sample_tangent_grads_loop(model, x, y, criterion, groups)


def per_sample_fed_norms(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                         criterion: nn.Module, groups: Sequence[FedParam],
                         *, vectorized: bool = False, dropout: bool = True,
                         ) -> List[float]:
    """Joint flat per-sample TANGENT gradient norms over the federated parameters.

    Their pooled median is the clip constant C (federated/privacy/clipping.py).  These
    are norms of the PROJECTED gradients -- the quantity the mechanism actually clips --
    so the median heuristic is calibrated against the right distribution.

    `dropout` must match DP training (it does: both default to True).  Dropout fattens
    the per-sample norm distribution, so a C measured on a deterministic forward would
    under-set the clip and over-clip every sample.  A no-op wherever the dropout
    probability is 0 (SPDNet).
    """
    norms: List[float] = []
    for tg in _per_sample_tangent_grads(model, x, y, criterion, groups,
                                        vectorized=vectorized, dropout=dropout):
        norms.append(float(torch.sqrt(sum((t * t).sum() for t in tg))))
    return norms


# --------------------------------------------------------------------------- #
#  The mechanism
# --------------------------------------------------------------------------- #
def privatized_fed_grads(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                         criterion: nn.Module, groups: Sequence[FedParam],
                         C: float, sigma: float,
                         generator: Optional[torch.Generator] = None,
                         *, vectorized: bool = False, dropout: bool = True,
                         ) -> Dict[str, torch.Tensor]:
    """g~ per federated parameter: per-sample tangent clip -> average -> + P_x xi.

        g~ = (1/B) sum_l clip_C( P_x grad f(x; z_l) ) + P_x xi,  xi ~ N(0, sigma^2 I)

    The clip is on the JOINT flat norm across all federated parameters, applied to the
    already-projected gradients, so the per-sample contribution to the average is bounded
    by C/B in the tangent metric and Delta = 2C/B under substitution.

    C = inf disables clipping (scale 1); sigma = 0 disables the noise -- with both, this
    returns the plain tangent minibatch gradient (an internal reduction check; the DP
    client short-circuits to the non-private path in that regime).

    Returns {parameter name: g~}.  Does NOT write into p.grad: the caller assigns, after
    its own batched backward has set the local parameters' gradients.
    """
    params = [p for (_, p, _) in groups]
    B = x.shape[0]
    accum = [torch.zeros_like(p) for p in params]
    clipping = math.isfinite(C)

    for tg in _per_sample_tangent_grads(model, x, y, criterion, groups,
                                        vectorized=vectorized, dropout=dropout):
        if clipping:
            flat = torch.sqrt(sum((t * t).sum() for t in tg))
            scale = torch.clamp(C / (flat + 1e-12), max=1.0)
        else:
            scale = 1.0
        for i, t in enumerate(tg):
            accum[i] = accum[i] + scale * t

    out: Dict[str, torch.Tensor] = {}
    for i, (name, p, is_stiefel) in enumerate(groups):
        g = accum[i] / B
        if sigma > 0:
            g = g + tangent_noise(p, sigma, is_stiefel, generator)     # + P_x xi
        out[name] = g
    return out


def dp_local_step(model: nn.Module, optimizer: torch.optim.Optimizer,
                  x: torch.Tensor, y: torch.Tensor, criterion: nn.Module,
                  groups: Sequence[FedParam], C: float, sigma: float,
                  generator: Optional[torch.Generator] = None,
                  apply_constraints: bool = False,
                  *, vectorized: bool = False) -> Tuple[float, torch.Tensor]:
    """One DP local optimisation step.  Returns (batch loss, logits).

    (a) Ordinary batched backward for the LOCAL (non-private) parameters -- in practice
        only the 'bimap_only' head, since the BN affine parameters are frozen.  SKIPPED
        when nothing local requires grad (the full-FC configuration), where it would only
        compute gradients that (c) immediately overwrites; a no_grad forward then supplies
        the logits the caller reports accuracy from.  The BN running statistics are frozen
        for the round, so this train-mode forward cannot move them.

    (b) Per-sample privatised gradients for the FEDERATED parameters, with BatchNorm in
        eval() and dropout live.

    (c) Overwrite the federated p.grad with g~ and step.  Everything downstream --
        the optimiser state, the Stiefel re-projection, EEGNet's max-norm -- is
        post-processing of an already-private gradient and is free in the budget.
    """
    fed_ids = {id(p) for (_, p, _) in groups}
    has_local_grads = any(p.requires_grad and id(p) not in fed_ids
                          for p in model.parameters())

    optimizer.zero_grad(set_to_none=False)

    if has_local_grads:
        model.train()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
    else:
        with _forward_mode(model, dropout=True), torch.no_grad():
            logits = model(x)
            loss = criterion(logits, y)

    g_tilde = privatized_fed_grads(model, x, y, criterion, groups, C, sigma,
                                   generator, vectorized=vectorized, dropout=True)

    for (name, p, _) in groups:
        p.grad = g_tilde[name].detach().clone()
    optimizer.step()

    if apply_constraints and hasattr(model, "apply_constraints"):
        model.apply_constraints()
    if hasattr(model, "project_stiefel"):
        model.project_stiefel()

    return float(loss.detach()), logits.detach()