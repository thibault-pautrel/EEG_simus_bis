# file: models/eegnet.py
"""
EEGNet for EEG motor-imagery classification.

Faithful to the original Keras implementation, including the two max-norm constraints
(depthwise spatial conv at 1.0, dense layer at norm_rate) and the dropout in both
blocks.  Those are part of the published architecture and apply in EVERY arm --
centralized, federated, and DP.

Architecture:
    Block 1  temporal conv -> norm -> depthwise spatial conv -> norm -> ELU -> avgpool -> dropout
    Block 2  separable conv (depthwise + pointwise) -> norm -> ELU -> avgpool -> dropout
    Head     flatten -> Linear(n_classes)

NORMALISATION: TWO INDEPENDENT AXES
-----------------------------------
`norm_type`  WHAT the layer computes:  'batch' | 'group' | 'none'.
`norm_scope` WHETHER its parameters are federated or kept client-local (FedBN-style).

They are separate on purpose.  Conflating them is exactly how this ablation goes wrong:
GroupNorm matches neither `identify_batchnorm_keys` nor `param_groups._is_bn`, so unless
the scope is made explicit its affine is silently FEDERATED while the BatchNorm arm keeps
FedBN -- an unintended second difference between the two arms, on top of the intended one.

norm_type='batch', norm_scope='local'  (DEFAULT -- the published EEGNet under FedBN)
    nn.BatchNorm2d, modules named `batchnorm_{slot}`.  Parameters and running statistics
    stay on the client and are never aggregated.  Under DP the statistics are calibrated
    on the public split and the affine is frozen at its initial (1, 0) -- see
    dp_grad.calibrate_and_freeze_bn.

norm_type='batch', norm_scope='federated'   (THE SHARED-BATCHNORM ARM)
    nn.BatchNorm2d, modules named `batchnorm_fed_{slot}`.  Affine AND running statistics
    are aggregated like any other tensor, i.e. plain FedAvg: the ordinary federated
    treatment of BatchNorm, and the thing FedBN is defined against.  It is a MEASUREMENT,
    not a recommendation.  Averaging per-subject running statistics is expected to cost
    accuracy, and how much it costs is the number this arm exists to produce.  Forbidden
    under DP (dp_grad.assert_dp_safe_norm_layers): batch statistics make every per-sample
    gradient depend on the whole batch and break Delta = 2C/B whatever the scope is.

norm_type='none'  (NO NORMALISATION AT ALL)
    nn.Identity in all three slots, modules named `identity_{slot}`, contributing no
    parameters and no buffers to the state dict.  norm_scope is irrelevant and forced to
    'local'.  This removes the federation question for normalisation entirely, which is
    what makes it the clean control for the two arms above: whatever separates them
    cannot be attributed to anything else.  EEGNet without normalisation is markedly more
    sensitive to the learning rate and the batch size, so BOTH have to be re-tuned rather
    than inherited.

norm_type='group'  (ABLATION -- NOT the published EEGNet; report it as such)
    nn.GroupNorm.  Statistics are computed WITHIN EACH SAMPLE (over a group of channels
    and the spatial axes), so the forward is a per-record map: substituting one record
    perturbs exactly one summand of the averaged clipped gradient, Delta = 2C/B holds with
    no freezing of the statistics, and no public split is needed for them.  This is the
    standard DP-compatible substitution for BatchNorm (Opacus' ModuleValidator does the
    same).  train() and eval() are identical, so the DP per-sample forward and the
    ordinary batched forward agree exactly.

    norm_scope='local'  (DEFAULT)  modules named `groupnorm_local_{slot}`.
        The FedBN-MATCHED arm, and the one to compare against norm_type='batch'.  The
        affine is never aggregated and never leaves the client, exactly like the
        BatchNorm affine.  Non-privately it trains on the client's own data
        (personalisation, as FedBN gives); under DP it is frozen at (1, 0) by
        dp_grad.freeze_local_norm_at_init, exactly as the BatchNorm affine is.  The ONLY
        remaining difference from the 'batch' arm is what the normalisation computes.

    norm_scope='federated'  modules named `groupnorm_fed_{slot}`.
        The best-practice DP arm.  The affine is aggregated like any other parameter and
        sits INSIDE the DP scope, so it actually trains under DP from privatised
        gradients -- which the BatchNorm affine never does.  No local normalisation state
        remains, so this arm is not FedBN and forgoes that personalisation.  Compare it
        against 'local' to isolate the federation scope.

HOW THE SCOPE IS ENFORCED -- READ BEFORE RENAMING ANYTHING
    federated/aggregation.py sees only state dicts, never a module tree, so the scope has
    to be readable from the KEY NAME.  The convention is one token:

        LOCAL_NORM_TOKEN = "norm_local"

    `batchnorm_*` is caught by the existing BatchNorm substrings; `groupnorm_local_*`
    contains "norm_local" and is caught by that token; `groupnorm_fed_*` matches neither
    and is therefore federated.  federated/param_groups.py applies the same token, and
    dp_grad.federated_param_groups inherits its decision from param_groups, so the
    federation scope and the DP scope cannot disagree.

    Renaming these modules silently changes BOTH scopes.  The __main__ block asserts the
    whole contract against local copies of both matchers; run it in CI.

`norm_groups` is the requested group count, clamped down to the largest divisor of the
channel count.  The default 4 divides all three EEGNet widths at F1=8, D=2 (8, 16, 16).
norm_groups=1 is LayerNorm over channels; norm_groups=C is InstanceNorm.

Dropout.  The DP per-sample pass runs the model in eval() (which, under 'batch', is what
freezes BN), and eval() would silently turn dropout into the identity -- so a DP run at
dropout_rate=0.5 would train at 0 while its non-private baseline trains at 0.5, and part
of the measured DP gap would be a REGULARISATION gap.  dp_grad._forward_mode therefore
switches the dropout layers back on.  The masks are data-independent randomness, so this
is free in the privacy budget.

BACKWARD COMPATIBILITY.  norm_type defaults to 'batch' and that path is key-for-key
identical to the previous version: same module names, same state-dict keys, same
initialisation order, same RNG consumption.  Existing checkpoints load unchanged.

Reference: Lawhern et al. (2018), "EEGNet: a compact convolutional neural network for
EEG-based brain-computer interfaces".  https://github.com/vlawhern/arl-eegmodels
GroupNorm: Wu and He (2018).  FedBN: Li et al. (2021).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

__all__ = ["EEGNet", "create_eegnet", "NORM_TYPES", "NORM_SCOPES",
           "LOCAL_NORM_TOKEN", "FED_NORM_TOKEN"]

NORM_TYPES = ("batch", "group", "none")
NORM_SCOPES = ("local", "federated")

# Single source of truth for the two scope markers.  Mirrored by
# federated/aggregation.py and federated/param_groups.py.
#
# THE FED TOKEN IS TESTED FIRST, EVERYWHERE.  `batchnorm_fed_temporal` carries both the
# 'batchnorm' substring and the FED token, and it is a torch BatchNorm, so a matcher that
# looked at the type or at the 'batchnorm' substring first would classify the
# shared-BatchNorm arm as FedBN and the run would look perfectly normal.
LOCAL_NORM_TOKEN = "norm_local"
FED_NORM_TOKEN = "norm_fed"


def _resolve_groups(num_channels: int, requested: int) -> int:
    """Largest divisor of `num_channels` that is <= `requested` (>= 1).

    GroupNorm requires num_channels % num_groups == 0.  EEGNet's three widths are F1,
    F1*D and F2, which the caller may change, so clamping to a valid divisor is more
    useful than raising -- and it is deterministic, so two runs at the same config always
    get the same grouping.
    """
    if num_channels < 1:
        raise ValueError(f"num_channels must be >= 1, got {num_channels}")
    g = max(1, min(int(requested), int(num_channels)))
    while num_channels % g != 0:
        g -= 1
    return g


class EEGNet(nn.Module):
    """EEGNet.

    Args:
        n_classes: number of output classes.
        n_channels: number of EEG channels.
        n_timepoints: number of temporal samples.
        dropout_rate: dropout probability (paper: 0.5).
        kern_length: temporal convolution kernel length (~500 ms at the sampling rate).
        F1: number of temporal filters.
        D: depth multiplier for the spatial filters.
        F2: number of pointwise filters (default F1 * D).
        norm_rate: max-norm bound on the dense layer (paper: 0.25).
        pool1: first temporal average-pooling size.
        pool2: second temporal average-pooling size.
        separable_kernel: depthwise temporal kernel in the separable conv.
        dropout_type: 'Dropout' or 'SpatialDropout2D'.
        norm_type: 'batch' (default, the published architecture), 'group', or 'none'
            (no normalisation layer at all).
        norm_scope: 'local' (default, FedBN-style) or 'federated'.  Forced to 'local'
            for norm_type='none', which has no parameters to federate.
        norm_groups: requested GroupNorm group count; ignored unless norm_type='group'.

    Input:  (batch, 1, n_channels, n_timepoints) or (batch, n_channels, n_timepoints)
    Output: (batch, n_classes)
    """

    def __init__(
        self,
        n_classes: int,
        n_channels: int,
        n_timepoints: int,
        dropout_rate: float = 0.5,
        kern_length: int = 64,
        F1: int = 8,
        D: int = 2,
        F2: Optional[int] = None,
        norm_rate: float = 0.25,
        pool1: int = 4,
        pool2: int = 8,
        separable_kernel: int = 16,
        dropout_type: str = 'Dropout',
        norm_type: str = 'batch',
        norm_scope: str = 'local',
        norm_groups: int = 4,
    ):
        super().__init__()

        F2 = F1 * D if F2 is None else F2

        norm_type = str(norm_type).lower()
        norm_scope = str(norm_scope).lower()
        if norm_type not in NORM_TYPES:
            raise ValueError(f"norm_type must be one of {NORM_TYPES}, got {norm_type!r}")
        if norm_scope not in NORM_SCOPES:
            raise ValueError(f"norm_scope must be one of {NORM_SCOPES}, got {norm_scope!r}")
        # norm_type='batch' with norm_scope='federated' is the SHARED-BATCHNORM arm and
        # is allowed on purpose: it is the ordinary federated treatment of BatchNorm, the
        # baseline FedBN is defined against.  It is still refused under DP, by
        # dp_grad.assert_dp_safe_norm_layers rather than here, because the reason there
        # is the sensitivity bound and not the federation scope.
        if norm_type == 'none':
            norm_scope = 'local'      # nn.Identity has no state: nothing to federate

        self.n_classes = n_classes
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.F1, self.D, self.F2 = F1, D, F2
        self.norm_rate = norm_rate
        self.pool1, self.pool2 = pool1, pool2
        self.separable_kernel = separable_kernel
        self.norm_type = norm_type
        self.norm_scope = norm_scope
        self.norm_groups = int(norm_groups)

        dt = dropout_type.lower()
        if "spatial" in dt:
            dropout_class = nn.Dropout2d
        elif dt == "dropout":
            dropout_class = nn.Dropout
        else:
            raise ValueError("dropout_type must be 'Dropout' or 'SpatialDropout2D'")

        # ---- Block 1: temporal conv -> depthwise spatial conv ----
        self.conv_temporal = nn.Conv2d(1, F1, kernel_size=(1, kern_length),
                                       padding='same', bias=False)
        self._norm_temporal_attr = self._make_norm("temporal", F1)

        self.conv_spatial = nn.Conv2d(F1, F1 * D, kernel_size=(n_channels, 1),
                                      groups=F1, bias=False)
        self._norm_spatial_attr = self._make_norm("spatial", F1 * D)
        self.activation_1 = nn.ELU()
        self.pool_1 = nn.AvgPool2d(kernel_size=(1, pool1))
        self.dropout_1 = dropout_class(dropout_rate)

        # ---- Block 2: separable conv (depthwise + pointwise) ----
        self.conv_separable_depth = nn.Conv2d(
            F1 * D, F1 * D, kernel_size=(1, separable_kernel),
            padding='same', groups=F1 * D, bias=False)
        self.conv_separable_point = nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False)
        self._norm_separable_attr = self._make_norm("separable", F2)
        self.activation_2 = nn.ELU()
        self.pool_2 = nn.AvgPool2d(kernel_size=(1, pool2))
        self.dropout_2 = dropout_class(dropout_rate)

        # ---- Head ----
        self._calculate_feature_dim()
        self.classifier = nn.Linear(self.feature_dim, n_classes)

        self._initialize_weights()

    # ------------------------------------------------------------------ #
    #  Normalisation construction
    # ------------------------------------------------------------------ #
    def _make_norm(self, slot: str, num_features: int) -> str:
        """Register the norm layer under a TYPE- and SCOPE-dependent attribute name.

        Returns the attribute name so the forward can fetch it with getattr.  The module
        is stored only once, via setattr -- holding a second reference in another
        attribute would register it twice and duplicate its state-dict keys.

        The name is load-bearing (see the module docstring): it is the only channel by
        which federated/aggregation.py, which sees state dicts and no module tree, can
        learn the federation scope.
        """
        if self.norm_type == "none":
            attr = f"identity_{slot}"                         # no parameters, no buffers
            module: nn.Module = nn.Identity()
        elif self.norm_type == "batch" and self.norm_scope == "local":
            attr = f"batchnorm_{slot}"                        # matched: local (FedBN)
            module = nn.BatchNorm2d(num_features)
        elif self.norm_type == "batch":
            attr = f"batchnorm_fed_{slot}"                    # FED token: aggregated
            module = nn.BatchNorm2d(num_features)
        elif self.norm_scope == "local":
            attr = f"groupnorm_local_{slot}"                  # matched: local (FedGN)
            module = nn.GroupNorm(
                num_groups=_resolve_groups(num_features, self.norm_groups),
                num_channels=num_features, affine=True)
        else:
            attr = f"groupnorm_fed_{slot}"                    # unmatched: federated
            module = nn.GroupNorm(
                num_groups=_resolve_groups(num_features, self.norm_groups),
                num_channels=num_features, affine=True)
        setattr(self, attr, module)
        return attr

    @property
    def norm_temporal(self) -> nn.Module:
        return getattr(self, self._norm_temporal_attr)

    @property
    def norm_spatial(self) -> nn.Module:
        return getattr(self, self._norm_spatial_attr)

    @property
    def norm_separable(self) -> nn.Module:
        return getattr(self, self._norm_separable_attr)

    def norm_module_names(self) -> tuple:
        """The three normalisation attribute names, in forward order."""
        return (self._norm_temporal_attr, self._norm_spatial_attr,
                self._norm_separable_attr)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _calculate_feature_dim(self):
        """Flattened width after the two blocks, measured rather than derived."""
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            self.feature_dim = self._forward_features(dummy).numel()

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Feature extractor; expects 4-D input (B, 1, C, T)."""
        x = self.conv_temporal(x)
        x = self.norm_temporal(x)
        x = self.conv_spatial(x)
        x = self.norm_spatial(x)
        x = self.activation_1(x)
        x = self.pool_1(x)
        x = self.dropout_1(x)

        x = self.conv_separable_depth(x)
        x = self.conv_separable_point(x)
        x = self.norm_separable(x)
        x = self.activation_2(x)
        x = self.pool_2(x)
        x = self.dropout_2(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)                      # (B, C, T) -> (B, 1, C, T)
        elif x.dim() != 4:
            raise ValueError("EEGNet expects (B, C, T) or (B, 1, C, T)")
        x = self._forward_features(x)
        return self.classifier(x.view(x.size(0), -1))

    def apply_constraints(self):
        """Max-norm constraints, as in the original Keras model.

        Called after every optimiser step by both training loops.  Row-wise (per output
        channel / per class): the depthwise spatial conv at 1.0, the dense layer at
        norm_rate.  Independent of norm_type and norm_scope.

        Under DP this is a deterministic, data-independent map applied to an
        ALREADY-PRIVATE iterate, i.e. post-processing: it is free in the budget.
        """
        with torch.no_grad():
            self.conv_spatial.weight.data = torch.renorm(
                self.conv_spatial.weight.data, p=2, dim=0, maxnorm=1.0)
            self.classifier.weight.data = torch.renorm(
                self.classifier.weight.data, p=2, dim=0, maxnorm=self.norm_rate)

    def extra_repr(self) -> str:
        if self.norm_type == "none":
            return "norm=none (no normalisation layer)"
        if self.norm_type == "batch":
            return ("norm=batch (local, FedBN)" if self.norm_scope == "local"
                    else "norm=batch (FEDERATED: affine and running statistics shared)")
        return (f"norm=group (groups<={self.norm_groups}, "
                f"{'local, FedGN' if self.norm_scope == 'local' else 'federated'})")


def create_eegnet(
    n_classes: int,
    n_channels: int,
    n_timepoints: int,
    sampling_rate: Optional[int] = None,
    F1: int = 8,
    D: int = 2,
    F2: Optional[int] = None,
    dropout_rate: float = 0.5,
    dropout_type: str = 'Dropout',
    kern_length: Optional[int] = None,
    separable_kernel: Optional[int] = None,
    pool1: int = 4,
    pool2: int = 8,
    norm_type: str = 'batch',
    norm_scope: str = 'local',
    norm_groups: int = 4,
    **kwargs,
) -> EEGNet:
    """Build an EEGNet, sizing the temporal kernels from the sampling rate.

    kern_length defaults to a ~500 ms window at `sampling_rate` (the paper's rule), and
    separable_kernel to a ~500 ms window at the POST-POOLING rate, fs / pool1.  Both fall
    back to the paper's raw sample counts (64, 16) when no sampling rate is given.

    This is why the sampling rate has to be the one the data was actually loaded at: the
    runs resample to 128 Hz by default, so kern_length = 64 samples = 500 ms.

    norm_type='group', norm_type='none' and norm_scope='federated' are ABLATIONS, not
    the published EEGNet; see the module docstring for what each changes in the federated
    and DP paths.
    """
    if kern_length is None:
        if sampling_rate is not None:
            kern_length = max(int(round(0.5 * sampling_rate)), 32)
            print(f"[EEGNet] fs={sampling_rate} Hz -> temporal kernel {kern_length} "
                  f"samples (~{kern_length / sampling_rate * 1000:.0f} ms)")
        else:
            kern_length = 64
            print(f"[EEGNet] no sampling rate given; temporal kernel {kern_length} samples")

    if separable_kernel is None:
        if sampling_rate is not None:
            separable_kernel = max(int(round(sampling_rate / (2 * pool1))), 8)
            post_pool_fs = sampling_rate / pool1
            print(f"[EEGNet] separable kernel {separable_kernel} samples "
                  f"(~{separable_kernel / post_pool_fs * 1000:.0f} ms post-pool)")
        else:
            separable_kernel = 16

    if str(norm_type).lower() == "none":
        print("[EEGNet] ABLATION: NO normalisation layer (nn.Identity in all three "
              "slots). Learning rate and batch size must be re-tuned, not inherited "
              "from the BatchNorm configuration.")
    elif str(norm_type).lower() == "batch" and str(norm_scope).lower() == "federated":
        print("[EEGNet] ABLATION: BatchNorm with a FEDERATED scope -- affine AND running "
              "statistics are aggregated (plain FedAvg), so this is NOT FedBN.")

    if str(norm_type).lower() == "group":
        widths = (F1, F1 * D, F1 * D if F2 is None else F2)
        resolved = tuple(_resolve_groups(w, norm_groups) for w in widths)
        scope = str(norm_scope).lower()
        print(f"[EEGNet] ABLATION: GroupNorm instead of BatchNorm "
              f"(groups={resolved} for widths {widths}, scope={scope}"
              + (", FedGN: affine local, never aggregated, frozen under DP)"
                 if scope == "local"
                 else ", affine federated and inside the DP scope)"))

    return EEGNet(
        n_classes=n_classes,
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        dropout_rate=dropout_rate,
        kern_length=kern_length,
        F1=F1,
        D=D,
        F2=F1 * D if F2 is None else F2,
        pool1=pool1,
        pool2=pool2,
        separable_kernel=separable_kernel,
        dropout_type=dropout_type,
        norm_type=norm_type,
        norm_scope=norm_scope,
        norm_groups=norm_groups,
        **kwargs,
    )


if __name__ == "__main__":
    # Local copies of the two identification routines, so this file alone proves the
    # federation-scope contract without importing the federated package.
    def identify_local_norm_keys(state_dict):
        """federated/aggregation.py, patched."""
        keys = set()
        suffixes = ("running_mean", "running_var", "num_batches_tracked", "weight", "bias")
        for key in state_dict:
            lowered = key.lower()
            if FED_NORM_TOKEN in lowered:
                continue
            if ("batchnorm" in lowered or "batch_norm" in lowered or ".bn" in lowered
                    or LOCAL_NORM_TOKEN in lowered):
                keys.add(key)
            elif any(key.endswith(f".{s}") for s in suffixes):
                base = key.rsplit(".", 1)[0]
                if (f"{base}.running_mean" in state_dict
                        or f"{base}.running_var" in state_dict):
                    keys.add(key)
        return keys

    def is_local_norm(mod_name, module):
        """federated/param_groups.py, patched."""
        if FED_NORM_TOKEN in mod_name.lower():
            return False
        if LOCAL_NORM_TOKEN in mod_name.lower():
            return True
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                               nn.SyncBatchNorm)):
            return True
        return "batchnorm" in type(module).__name__.lower()

    # ---- 1. forward pass at each geometry, all three arms -------------------
    arms = [("batch", "local"), ("batch", "federated"), ("group", "local"),
            ("group", "federated"), ("none", "local")]
    configs = [('BNCI2014_001', 128, 22, 512), ('Weibo2014', 128, 14, 512),
               ('Cho2017', 128, 64, 512), ('Schirrmeister2017', 128, 128, 512)]
    for nt, ns in arms:
        for name, fs, n_ch, n_t in configs:
            m = create_eegnet(n_classes=2, n_channels=n_ch, n_timepoints=n_t,
                              sampling_rate=fs, norm_type=nt, norm_scope=ns)
            out = m(torch.randn(2, 1, n_ch, n_t))
            assert out.shape == (2, 2) and torch.isfinite(out).all()
        print(f"  [{nt}/{ns}] forward ok on all {len(configs)} geometries")

    def mk(nt, ns):
        return create_eegnet(n_classes=4, n_channels=22, n_timepoints=512,
                             sampling_rate=128, norm_type=nt, norm_scope=ns)

    bn, gl, gf = mk("batch", "local"), mk("group", "local"), mk("group", "federated")

    # ---- 2. backward compatibility: the 'batch' keys are UNCHANGED ---------
    bn_keys = set(bn.state_dict())
    for slot in ("temporal", "spatial", "separable"):
        for sfx in ("weight", "bias", "running_mean", "running_var",
                    "num_batches_tracked"):
            assert f"batchnorm_{slot}.{sfx}" in bn_keys, f"missing batchnorm_{slot}.{sfx}"
    assert not any(k.startswith(("groupnorm", "_norm")) for k in bn_keys)

    # ---- 3. GroupNorm arms: right keys, no buffers, no BatchNorm left ------
    for model, prefix in ((gl, "groupnorm_local_"), (gf, "groupnorm_fed_")):
        keys = set(model.state_dict())
        for slot in ("temporal", "spatial", "separable"):
            assert f"{prefix}{slot}.weight" in keys and f"{prefix}{slot}.bias" in keys
        assert not any("batchnorm" in k for k in keys)
        assert not any("running" in k for k in keys)
        assert not any(isinstance(mm, nn.modules.batchnorm._BatchNorm)
                       for mm in model.modules())
    # Identical parameter counts: the arms differ only in normalisation bookkeeping.
    assert (sum(p.numel() for p in bn.parameters())
            == sum(p.numel() for p in gl.parameters())
            == sum(p.numel() for p in gf.parameters()))

    # ---- 4. THE FEDERATION-SCOPE CONTRACT ---------------------------------
    # BatchNorm: all 15 keys local (FedBN), unchanged.
    assert len(identify_local_norm_keys(bn.state_dict())) == 15
    # GroupNorm local: the 6 affine keys are local -- matched to FedBN.
    assert identify_local_norm_keys(gl.state_dict()) == {
        f"groupnorm_local_{s}.{p}" for s in ("temporal", "spatial", "separable")
        for p in ("weight", "bias")}
    # GroupNorm federated: nothing local -- affine aggregated and inside the DP scope.
    assert identify_local_norm_keys(gf.state_dict()) == set()
    # param_groups must agree with aggregation on every arm.
    for model, expect in ((bn, True), (gl, True), (gf, False)):
        got = any(is_local_norm(n, m) for n, m in model.named_modules())
        assert got is expect, f"param_groups/aggregation disagree for {model.extra_repr()}"

    # ---- 5. GroupNorm is mode-independent (DP forward == ordinary forward) -
    for model in (gl, gf):
        model.eval()
        for mm in model.modules():
            if isinstance(mm, (nn.Dropout, nn.Dropout2d)):
                mm.p = 0.0
        x = torch.randn(4, 1, 22, 512)
        with torch.no_grad():
            y_eval = model(x)
            model.train()
            y_train = model(x)
        assert torch.allclose(y_eval, y_train, atol=1e-6)

    # ---- 6. a frozen affine still normalises -------------------------------
    # Be precise about the comparison.  The DEPLOYED BatchNorm DP path is
    # calibrate_and_freeze_bn, which FILLS the running statistics from the client's
    # public val split -- so BatchNorm under DP does normalise, with a dead affine and
    # with statistics measured on a different split from the private batches.  Only
    # freeze_bn_at_init (defined, never called) degenerates to ~the identity.  GroupNorm
    # with a frozen affine standardises per sample, exactly, with no public data.  The
    # asymmetry is therefore (i) BatchNorm needs the public split and GroupNorm does not,
    # and (ii) BatchNorm's statistics can mismatch the private batches -- NOT that
    # BatchNorm stops normalising.
    gl.eval()
    with torch.no_grad():
        z = gl.norm_temporal(torch.randn(4, 8, 22, 64) * 50.0 + 10.0)
    assert abs(float(z.mean())) < 1e-3 and abs(float(z.std()) - 1.0) < 5e-2, \
        "frozen GroupNorm should still standardise"

    # ---- 7. max-norm constraints, dropout, group resolution ---------------
    with torch.no_grad():
        bn.conv_spatial.weight.mul_(10.0)
        bn.classifier.weight.mul_(10.0)
    bn.apply_constraints()
    assert (bn.conv_spatial.weight.data.flatten(1).norm(dim=1) <= 1.0 + 1e-5).all()
    rows = bn.classifier.weight.data.norm(dim=1)
    assert (rows <= bn.norm_rate + 1e-5).all()
    for m_ in (bn, gl, gf):
        assert any(isinstance(mm, (nn.Dropout, nn.Dropout2d)) for mm in m_.modules())
    assert _resolve_groups(8, 4) == 4 and _resolve_groups(16, 4) == 4
    assert _resolve_groups(6, 4) == 3 and _resolve_groups(5, 4) == 1
    assert _resolve_groups(8, 32) == 8

    # ---- 8. batch + federated: the SHARED-BATCHNORM arm --------------------
    # This used to raise.  It is now an arm, and the assertion that matters is that the
    # FED token beats both the 'batchnorm' substring and the BatchNorm type in BOTH
    # matchers: if it did not, this arm would silently collapse back into FedBN.
    bf = mk("batch", "federated")
    bf_keys = set(bf.state_dict())
    for slot in ("temporal", "spatial", "separable"):
        for sfx in ("weight", "bias", "running_mean", "running_var",
                    "num_batches_tracked"):
            assert f"batchnorm_fed_{slot}.{sfx}" in bf_keys, f"missing {slot}.{sfx}"
    assert identify_local_norm_keys(bf.state_dict()) == set()
    assert not any(is_local_norm(n, m) for n, m in bf.named_modules())
    assert bf(torch.randn(2, 1, 22, 512)).shape == (2, 4)
    # Same parameter count as the FedBN arm: the two differ in scope, nothing else.
    assert (sum(p.numel() for p in bf.parameters())
            == sum(p.numel() for p in bn.parameters()))

    # ---- 9. norm_type='none': no normalisation state at all ---------------
    nonorm = mk("none", "local")
    assert nonorm(torch.randn(2, 1, 22, 512)).shape == (2, 4)
    nonorm_keys = set(nonorm.state_dict())
    assert not any(k.startswith(("batchnorm", "groupnorm")) for k in nonorm_keys)
    assert not any("running" in k for k in nonorm_keys)
    assert identify_local_norm_keys(nonorm.state_dict()) == set()
    assert not any(is_local_norm(n, m) for n, m in nonorm.named_modules())
    # The three Identity slots carry no affine, so this model has 6 parameters fewer
    # than the normalised ones per slot pair (weight + bias per slot).
    assert (sum(p.numel() for p in bn.parameters())
            - sum(p.numel() for p in nonorm.parameters())
            == 2 * (bn.F1 + bn.F1 * bn.D + bn.F2))
    # eval() and train() agree exactly: there is no mode-dependent layer left but dropout.
    nonorm.eval()
    for mm in nonorm.modules():
        if isinstance(mm, (nn.Dropout, nn.Dropout2d)):
            mm.p = 0.0
    x = torch.randn(4, 1, 22, 512)
    with torch.no_grad():
        y_eval = nonorm(x)
        nonorm.train()
        y_train = nonorm(x)
    assert torch.allclose(y_eval, y_train, atol=1e-6)

    print(f"models/eegnet.py: ok (max-norm rows <= {float(rows.max()):.3f}; "
          f"all five arms validated, federation-scope contract holds)")