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

------------------------------------------------------------------------------
PER-BLOCK CLIPPING  (optional; config.dp_per_block_clip)
------------------------------------------------------------------------------
The federated parameters carry an orthogonal block decomposition (here G = 2:
"trunk" = BiMap/conv feature extractor, "head" = classifier).  With a single joint
clip, C is dominated by whichever block has the largest gradients -- the head --
while the noise is ISOTROPIC, so the trunk is perturbed at a scale set by the
head's sensitivity rather than its own.  Per-block clipping fixes this:

    g_tilde_g = (1/B) sum_l clip_{C_g}( grad f(x; z_l)_g )  +  P_x xi_g ,
    xi_g ~ N(0, sigma_g^2 I_{d_g}),          g = 1..G

The release is then an ANISOTROPIC Gaussian mechanism with covariance
Sigma = diag(sigma_g^2 I_{d_g}).  Its GDP parameter is the sensitivity measured in
the Sigma-metric:

    mu0 = sup ||Sigma^{-1/2}(theta(D) - theta(D'))||
        = (2/B) * sqrt( sum_g (C_g / sigma_g)^2 ).

Blockwise clipping bounds each block's per-sample contribution by C_g, so the
sensitivities add IN QUADRATURE.

NOISE ALLOCATION IS A FREE PARAMETER.  Write r_g := C_g / sigma_g.  The budget
constrains only the RADIUS of r:

    mu0 = (2/B) * sqrt( sum_g r_g^2 )   =>   sum_g r_g^2 = R^2,  R = B*mu0/2,

so ANY point on that sphere is admissible at the SAME (eps, delta).  Parametrise it
as r_g = R * sqrt(w_g) with sum_g w_g = 1, i.e.

    sigma_g = C_g * s / sqrt(w_g),        s := 1/R = 2/(B*mu0),

which gives, identically in w,

    mu0 = (2/B) * sqrt( sum_g (sqrt(w_g)/s)^2 ) = 2/(B*s) = mu0_from_clip(1, B, s).

The existing accountant is therefore reused verbatim at C_eff = 1 and NEVER SEES THE
ALLOCATION (see federated/privacy/orchestration.py).  accountant.py,
prirfed_accountant.py and verify_accountant.py are untouched.

The per-coordinate SNR of block g is

    SNR_g = C_g / (sigma_g * sqrt(d_g)) = sqrt(w_g / d_g) / s,

with d_g the block's EFFECTIVE (tangent, for Stiefel) dimension -- see block_dims().
So w is exactly the dial that trades SNR between the trunk and the head.

  * w_g = 1/G          'equal_sensitivity'.  This is the legacy sigma_g = C_g * s
                       rule (it sets r_trunk = r_head).  It splits the sensitivity
                       budget evenly between blocks, which STARVES whichever block
                       carries the learning signal whenever the clips are very
                       unequal (on SPDNet, C_head/C_trunk ~ 7).
  * w_g ∝ d_g          'equal_snr'.  Equal per-coordinate SNR across blocks: a
                       block's noise is charged to its DIMENSION, not to its
                       gradient scale.  Recommended default.
  * w_head -> 1        recovers the noise SHAPE of the joint clip.

config.dp_per_block_clip = False (default) reduces every path below to a single
block "all" with float C and sigma -- the joint-clip behaviour, bit-for-bit.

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
DROPOUT UNDER DP  (regularisation confound -- see _forward_mode)
------------------------------------------------------------------------------
The per-sample pass must run with BatchNorm in eval() (frozen stats -> the
per-sample forward is deterministic in the data, so Delta = 2C/B is well
defined).  Putting the WHOLE model in eval() to get that also turns nn.Dropout
into the identity -- so a DP EEGNet run trains at an effective dropout of 0 while
its non-private baseline trains at dropout=0.5.  Part of the reported DP-vs-nonDP
gap is then a REGULARISATION gap, not a privacy gap: the two arms differ in two
things at once.

Dropout masks are DATA-INDEPENDENT randomness, so they do not have to be
sacrificed.  Write the per-sample gradient of record l as a function of (z_l, r_l)
with r_l the mask: a one-record substitution still moves exactly ONE summand of
the average, so || avg clip(D) - avg clip(D') || <= 2C/B is untouched.
Conditionally on r = (r_1..r_B) the release is mu0-GDP, and r is independent of
the data, so r joins the data-independent scaffold R alongside the client
selection S_t, the minibatch draws and the noise xi -- Prop. (geom-free) goes
through verbatim.  `_forward_mode(model, dropout=True)` therefore puts the model
in eval() and then switches ONLY the dropout layers back to train().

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
    "federated_blocks",
    "block_dims",
    "tangent_noise",
    "per_sample_fed_norms",
    "per_sample_block_norms",
    "privatized_fed_grads",
    "dp_local_step",
    "calibrate_and_freeze_bn",
    "calibrate_and_freeze_local_fc",
    "assert_dp_safe_norm_layers",
]

# (state-dict name, parameter tensor, is_stiefel) for one federated parameter.
FedParam = Tuple[str, nn.Parameter, bool]

_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
_DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
                  nn.AlphaDropout, nn.FeatureAlphaDropout)


def _is_bimap(module: nn.Module) -> bool:
    return "bimap" in type(module).__name__.lower()


class _forward_mode:
    """Context manager: eval() everywhere, dropout optionally left ACTIVE.

    eval() is mandatory for the per-sample pass -- it is what makes BatchNorm read
    frozen running stats instead of batch stats, hence what makes the per-sample
    forward deterministic in the data and Delta = 2C/B well defined.

    But eval() also silently disables nn.Dropout.  Keeping dropout ON is BOTH sound
    (its masks are data-independent randomness: they live in the scaffold R, not in
    the privatised stream Gamma -- see the module docstring) AND necessary for a
    like-for-like comparison, since the non-private baseline trains with dropout.

    Restores every module's original training flag on exit.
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
        for m, was in self._saved:
            m.training = was
        return False


def _has_active_dropout(model: nn.Module) -> bool:
    return any(isinstance(m, _DROPOUT_TYPES) and m.p > 0.0 for m in model.modules())


def assert_dp_safe_norm_layers(model: nn.Module) -> None:
    """Refuse to run DP with a normalisation layer whose running statistics are
    updated on the PRIVATE batch.

    `calibrate_and_freeze_bn` only knows about `_BN_TYPES`.  Any OTHER module that
    carries running buffers -- notably SPDNet's `BatchNormSPDMean`, whose running
    Frechet mean is a plain `nn.Module` and is invisible to `isinstance(m, _BN_TYPES)`
    -- would keep updating those buffers on private data.  A one-record substitution
    then perturbs the running statistic and hence EVERY per-sample gradient in the
    batch, so the single-summand decomposition behind Delta = 2C/B collapses and the
    accounted budget is simply wrong.

    Rather than silently produce an unsound number, fail loudly.  Call once, before
    the DP phase, when config.dp_enabled.
    """
    bad = []
    for name, m in model.named_modules():
        if isinstance(m, _BN_TYPES):
            continue
        tname = type(m).__name__.lower()
        if "batchnorm" in tname or "runningmean" in tname:
            bad.append(f"{name or '<root>'} ({type(m).__name__})")
            continue
        for bname, buf in m.named_buffers(recurse=False):
            if buf is not None and ("running" in bname or "mean" in bname):
                bad.append(f"{name or '<root>'}.{bname} ({type(m).__name__})")
    if bad:
        raise ValueError(
            "DP is enabled but the model carries normalisation state that "
            "calibrate_and_freeze_bn cannot freeze: " + ", ".join(sorted(set(bad)))
            + ". Its running statistics would be updated on the PRIVATE batch, "
            "which breaks the Delta = 2C/B per-sample sensitivity and invalidates "
            "the accounted (eps, delta). Disable it (e.g. --use-batch-norm off for "
            "SPDNet) or extend calibrate_and_freeze_bn to cover it.")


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


def federated_blocks(model: nn.Module, groups: Sequence[FedParam],
                     *, per_block: bool) -> List[str]:
    """Block key for each federated group (one entry per group, same order).

    per_block=False -> ["all", ...]   single joint clip: the current behaviour.
    per_block=True  -> "head" for classifier params, "trunk" for everything else.

    The split is architecture-agnostic and consistent with clip_report's
    'local-fc' mode: there, federate_classifier=False drops the classifier from
    the DP scope, so the reported C_local IS the median of the TRUNK-block norms.
    For SPDNet the trunk is the BiMap (Stiefel); for EEGNet it is the conv stack
    (Euclidean).  BN never appears in `groups` (always local, FedBN).

    In local-FC mode the classifier is not federated at all, so every group is
    "trunk" and G collapses to 1 -- per-block clipping then reduces exactly to the
    joint clip on the trunk (C_eff = sqrt(1) = 1), which is the correct behaviour.
    """
    if not per_block:
        return ["all"] * len(groups)
    from federated.param_groups import identify_classifier_param_names
    head = set(identify_classifier_param_names(model))
    return ["head" if name in head else "trunk" for (name, _, _) in groups]


def block_dims(groups: Sequence[FedParam], blocks: Sequence[str]) -> Dict[str, int]:
    """Effective NOISE dimension of each block.

    For a STIEFEL block the ambient draw xi ~ N(0, sigma^2 I_{n x p}) is projected by
    P_x onto T_W St(n, p), whose dimension is

        dim T_W St(n, p) = n*p - p(p+1)/2                  (NOT the ambient n*p).

    By orthonormal invariance the projected noise is i.i.d. N(0, sigma^2) in ANY
    orthonormal basis of the tangent space, so the TANGENT dimension is the one the
    per-coordinate SNR

        SNR_g = C_g / (sigma_g * sqrt(d_g))

    is measured against -- and hence the one any dimension-aware noise allocation must
    use.  Example: BiMap W in St(22, 16) -> 22*16 - 16*17/2 = 352 - 136 = 216, not 352.
    Using the ambient dimension instead biases the 'equal_snr' allocation by ~35% on
    SPDNet.  Euclidean blocks (classifier, conv) contribute their plain numel().
    """
    if len(blocks) != len(groups):
        raise ValueError(f"blocks has {len(blocks)} entries for {len(groups)} "
                         "federated groups; expected one per group")
    dims: Dict[str, int] = {}
    for (_, p, is_stiefel), b in zip(groups, blocks):
        if is_stiefel:
            # Convention (aggregation.py / spdnet.py): TALL weight, (n_in, n_out),
            # n_in >= n_out, W^T W = I_{n_out}.
            n, k = int(p.shape[0]), int(p.shape[1])
            d_g = n * k - k * (k + 1) // 2          # dim T_W St(n, k)
        else:
            d_g = int(p.numel())
        dims[b] = dims.get(b, 0) + d_g
    return dims


def _as_block_dict(v, keys: Sequence[str], what: str) -> Dict[str, float]:
    """Accept a scalar (broadcast to every block) or a {block_key: value} dict."""
    if isinstance(v, dict):
        missing = [k for k in keys if k not in v]
        if missing:
            raise ValueError(f"{what}: missing block(s) {missing} (have {sorted(v)})")
        return {k: float(v[k]) for k in keys}
    return {k: float(v) for k in keys}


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

    Requires BN frozen (buffers constant) so the model is a pure function of its
    parameters.  No tangent projection is applied (Euclidean groups only ->
    P_x = identity), so this is numerically identical to the loop when both are valid.

    randomness='different' is REQUIRED, not cosmetic: vmap over a function that
    draws random numbers (an active dropout layer) raises outright under the default
    randomness='error', and would silently share ONE mask across the whole batch
    under 'same' -- which is not what the microbatch loop does, and not what the
    non-private baseline does either.  'different' gives each sample its own mask,
    matching the loop.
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

    g = vmap(grad(loss_i), in_dims=(None, 0, 0),
             randomness="different")(diff, x, y)               # {name: (B, *shape)}
    B = x.shape[0]
    return [[g[n][i] for n in fed_names] for i in range(B)]


def _vmap_matches_loop(model, x, y, criterion, groups, *, rtol=1e-4, atol=1e-6) -> bool:
    """One-shot self-validation: vmap grads == loop grads on this batch.

    Run with DROPOUT OFF, always.  With dropout live the loop and the vmap pass draw
    DIFFERENT masks, so the two gradient sets never agree, the check returns False,
    and the fast path is silently abandoned in favour of the B-way Python loop --
    a ~64x slowdown on every DP step, caused entirely by the validator rather than by
    any real disagreement.  The property being validated (does torch.func reproduce
    the microbatch loop on this architecture?) is a property of the deterministic
    computation graph, so testing it deterministically is also the correct test.
    """
    try:
        with _forward_mode(model, dropout=False):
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
                              *, vectorized: bool = False, dropout: bool = False
                              ) -> List[List[torch.Tensor]]:
    """Per-sample tangent gradients for each federated parameter.

    Runs the forward under `_forward_mode(model, dropout)`: BN always frozen/eval
    (deterministic in the data -> Delta = 2C/B well defined), dropout ACTIVE iff
    `dropout=True` (masks are data-independent scaffold randomness, so they cost
    nothing in the budget -- see the module docstring).

    Uses the vmap fast path only for Euclidean-only groups with `vectorized=True`,
    validated against the loop once per model.  Everything else (SPDNet, or a first
    validation failure) uses the microbatch loop.  The validation itself is run
    deterministically -- see _vmap_matches_loop.
    """
    if not (vectorized and _euclidean_only(groups)):
        with _forward_mode(model, dropout):
            return _per_sample_tangent_grads_loop(model, x, y, criterion, groups)

    state = getattr(model, "_dp_vmap_ok", None)
    if state is None:                                  # decide once, cache on model
        state = _vmap_matches_loop(model, x, y, criterion, groups)   # dropout OFF
        try:
            model._dp_vmap_ok = bool(state)
        except Exception:
            pass
    with _forward_mode(model, dropout):
        if state:
            return _per_sample_grads_vmap(model, x, y, criterion, groups)
        return _per_sample_tangent_grads_loop(model, x, y, criterion, groups)


def per_sample_fed_norms(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                         criterion: nn.Module, groups: Sequence[FedParam],
                         *, vectorized: bool = False, dropout: bool = False
                         ) -> List[float]:
    """JOINT flat per-sample gradient norms over the federated parameters.

    These are the quantities whose median sets the global clip constant C
    (federated parameters only, by construction).

    `dropout` should MATCH the setting used at DP training time (dp_local_step's
    `dropout_active`): C is a quantile of the per-sample gradient-norm distribution,
    and that distribution is not the same with dropout on and off.  Measuring C on a
    deterministic forward and then clipping stochastic gradients against it
    mis-calibrates the clip -- typically too low, since dropout fattens the norm
    distribution.  Passing the flag through costs nothing and keeps the two
    consistent.  (Measuring C on the PUBLIC split is what makes it data-independent;
    the dropout setting is orthogonal to that.)
    """
    norms: List[float] = []
    for tg in _per_sample_tangent_grads(model, x, y, criterion, groups,
                                        vectorized=vectorized, dropout=dropout):
        flat = torch.sqrt(sum((t * t).sum() for t in tg))
        norms.append(float(flat))
    return norms


def per_sample_block_norms(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                           criterion: nn.Module, groups: Sequence[FedParam],
                           blocks: Sequence[str], *, vectorized: bool = False,
                           dropout: bool = False) -> List[Dict[str, float]]:
    """Per-sample gradient norms, ONE PER BLOCK, for each sample of the batch.

    Returns [{block_key: ||grad_g||}, ...], one dict per sample.  The median of
    the pooled block-g norms is the clip constant C_g (see privacy/clipping.py).

    With blocks == ["all"]*len(groups) the single value per sample is exactly the
    joint norm returned by per_sample_fed_norms.
    """
    keys = sorted(set(blocks))
    out: List[Dict[str, float]] = []
    for tg in _per_sample_tangent_grads(model, x, y, criterion, groups,
                                        vectorized=vectorized, dropout=dropout):
        row: Dict[str, float] = {}
        for k in keys:
            sq = sum((t * t).sum() for t, b in zip(tg, blocks) if b == k)
            row[k] = float(torch.sqrt(sq))
        out.append(row)
    return out


def privatized_fed_grads(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                         criterion: nn.Module, groups: Sequence[FedParam],
                         C, sigma,
                         generator: Optional[torch.Generator] = None,
                         *, vectorized: bool = False,
                         blocks: Optional[Sequence[str]] = None,
                         dropout: bool = False,
                         ) -> Dict[str, torch.Tensor]:
    """g_tilde per federated parameter: per-sample BLOCKWISE clip -> average -> +P_x xi.

    Returns {name: g_tilde}; does NOT write into p.grad (the caller assigns, after
    its ordinary batched backward has set the local parameters' grads).

    C, sigma
        float  -> a single joint block (`blocks=None`): the historical behaviour,
                  numerically identical to the pre-per-block implementation.
        dict   -> {block_key: value}, used together with `blocks` (one key per
                  federated group, from federated_blocks()).

    Per-block mode implements, for each block g,

        g_tilde_g = (1/B) sum_l clip_{C_g}( grad f(x; z_l)_g )  +  P_x xi_g ,
        xi_g ~ N(0, sigma_g^2 I_{d_g}),

    an anisotropic Gaussian mechanism with covariance diag(sigma_g^2 I_{d_g}) whose
    GDP parameter is mu0 = (2/B) sqrt( sum_g (C_g/sigma_g)^2 ).  Under the allocation
    sigma_g = C_g * s / sqrt(w_g) set by orchestration.setup_dp (sum_g w_g = 1) this
    equals 2/(B s) = mu0_from_clip(1, B, s) for EVERY admissible w, which is why the
    existing accountant is reused unchanged and never sees the allocation.

    C = inf disables clipping for that block (scale 1); sigma = 0 disables its noise.
    With a single block, C=inf and sigma=0 this returns the plain tangent minibatch
    gradient of the federated parameters (an internal reduction check -- the DP
    client short-circuits to the non-private path in that regime).
    """
    if blocks is None:
        blocks = ["all"] * len(groups)
    if len(blocks) != len(groups):
        raise ValueError(f"blocks has {len(blocks)} entries for {len(groups)} "
                         "federated groups; expected one per group")
    keys = sorted(set(blocks))
    Cd = _as_block_dict(C, keys, "C")
    Sd = _as_block_dict(sigma, keys, "sigma")

    params = [p for (_, p, _) in groups]
    B = x.shape[0]
    accum = [torch.zeros_like(p) for p in params]

    for tg in _per_sample_tangent_grads(model, x, y, criterion, groups,
                                        vectorized=vectorized, dropout=dropout):
        # One clip scale PER BLOCK, from that block's OWN per-sample norm.  This is
        # the whole point: the trunk's scale no longer depends on the head's
        # gradient magnitude.
        scale = {}
        for k in keys:
            if math.isfinite(Cd[k]):
                sq = sum((t * t).sum() for t, b in zip(tg, blocks) if b == k)
                flat = torch.sqrt(sq)
                scale[k] = torch.clamp(Cd[k] / (flat + 1e-12), max=1.0)
            else:
                scale[k] = 1.0
        for idx, t in enumerate(tg):
            accum[idx] = accum[idx] + scale[blocks[idx]] * t

    out: Dict[str, torch.Tensor] = {}
    for idx, (name, p, st) in enumerate(groups):
        g_bar = accum[idx] / B
        sigma_g = Sd[blocks[idx]]
        if sigma_g > 0:
            g_bar = g_bar + tangent_noise(p, sigma_g, st, generator)   # P_x xi_g
        out[name] = g_bar
    return out


def dp_local_step(model: nn.Module, optimizer: "torch.optim.Optimizer",
                  x: torch.Tensor, y: torch.Tensor, criterion: nn.Module,
                  groups: Sequence[FedParam], C, sigma,
                  generator: Optional[torch.Generator] = None,
                  apply_constraints: bool = False,
                  *, vectorized: bool = False,
                  blocks: Optional[Sequence[str]] = None,
                  dropout_active: bool = True,
                  ) -> Tuple[float, torch.Tensor]:
    """One DP local optimisation step (Eq. local-step on the federated params).

    Control flow:
      (a) ordinary batched backward for the LOCAL (non-private) parameters -- BN
          affine, and the classifier in 'bimap_only' mode.  SKIPPED entirely when no
          local parameter requires grad (the full-FC + frozen-BN configuration): the
          backward would then compute gradients that are immediately overwritten in
          (c), so it is a wasted backward pass per step.  A no_grad forward still
          supplies the logits the caller reports accuracy from.
          NOTE: BN running stats are FROZEN for the round (momentum 0, calibrated on
          public data by calibrate_and_freeze_bn), so this train-mode forward does
          NOT move them; only the local params' grads are affected, and those are
          never released.
      (b) per-sample privatised gradients with BN in eval() -- frozen stats, so the
          per-sample forward is deterministic in the data and a one-record
          substitution moves exactly ONE summand of the average.  Sensitivity 2C/B
          for a single joint clip; for per-block clips (`blocks` given, C/sigma
          dicts) the release is an anisotropic Gaussian with
          mu0 = (2/B) sqrt(sum_g (C_g/sigma_g)^2).
      (c) overwrite federated p.grad with g_tilde, then optimizer.step() (the
          optimiser state updates data-independently from g_tilde), then the manifold
          retraction / max-norm constraint.

    dropout_active (default True)
        Keep nn.Dropout SAMPLING during the per-sample pass in (b), instead of
        letting eval() silently turn it into the identity.  This is what makes the
        DP arm train under the SAME regulariser as its non-private baseline: with
        dropout inert, a DP EEGNet run at dropout_rate=0.5 actually trains at 0, and
        part of the measured DP-vs-nonDP gap is regularisation, not privacy.

        It is free in the budget.  The masks are data-independent randomness: with
        the per-sample gradient of record l a function of (z_l, r_l), a one-record
        substitution still moves exactly one summand, so Delta = 2C/B is unchanged;
        conditionally on r the release is mu0-GDP, and r is independent of the data,
        so r sits in the scaffold R with the client selection, minibatch draws and
        noise, and Prop. (geom-free) is untouched.

        Set False to reproduce the old (dropout-disabled) behaviour exactly.

    Local params are never released to the server, so they carry no privacy cost
    under HBC and are trained by the plain optimiser.  Returns (batch loss,
    logits); the logits are the caller's accuracy source.
    """
    fed_ids = {id(p) for (_, p, _) in groups}
    has_local_grads = any(p.requires_grad and id(p) not in fed_ids
                          for p in model.parameters())

    optimizer.zero_grad(set_to_none=False)

    if has_local_grads:
        # (a) ordinary backward -> grads for the local params only (BN affine, or the
        #     'bimap_only' head).  The federated grads it also computes are discarded
        #     in (c).
        model.train()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
    else:
        # Nothing local is trainable: the (a) backward would be pure waste.  Take the
        # logits from a no_grad forward in the SAME mode as the private pass, so the
        # reported training loss/accuracy describe the model that is actually being
        # trained.
        with _forward_mode(model, dropout_active), torch.no_grad():
            logits = model(x)
            loss = criterion(logits, y)

    # (b) privatised federated grads: BN frozen (eval), dropout live iff requested.
    g_tilde = privatized_fed_grads(model, x, y, criterion, groups, C, sigma,
                                   generator, vectorized=vectorized, blocks=blocks,
                                   dropout=dropout_active)

    # (c) override federated grads; local grads from (a) are left intact
    for (name, p, _) in groups:
        p.grad = g_tilde[name].detach().clone()
    optimizer.step()

    if apply_constraints and hasattr(model, "apply_constraints"):
        model.apply_constraints()
    if hasattr(model, "project_stiefel"):          # SPDNet Option B retraction
        model.project_stiefel()
    return float(loss.detach()), logits.detach()