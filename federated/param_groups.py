# file: federated/param_groups.py
"""
Type-based identification of the parameter groups that are NOT federated.

Two groups are kept local, and both must be identified reliably:

  BatchNorm (by default, FedBN).  Its parameters and buffers are not aggregated.  Under
  DP they are additionally frozen on public data, because the running statistics and
  the affine parameters both shape the RELEASED gradients through the shared forward.
  The one exception is a normalisation layer whose NAME carries FED_NORM_TOKEN
  (`batchnorm_fed_*`, `groupnorm_fed_*`): that is the shared-normalisation arm, where
  the layer is federated like any other parameter.  The token is tested FIRST, before
  the type and before the 'batchnorm' substring, or that arm would silently be FedBN.

  The classifier head (local-FC / 'bimap_only' only).  Kept local, stripped from the
  uploaded state dict, and excluded from the DP scope.

These helpers inspect MODULE TYPES, which is robust.  The string-matching
`identify_batchnorm_keys` in federated/aggregation.py does the same job for the
aggregation step, where only a state dict is available and no module tree exists.  Both
must agree; the type-based one is authoritative.

Neutral home: importing these from the privacy module would couple the non-private
client to it.  federated/client.py and federated/privacy/dp_grad.py both import here.
"""

from __future__ import annotations

from typing import Set

import torch.nn as nn

__all__ = [
    "identify_bn_param_names",
    "identify_bn_buffer_names",
    "identify_classifier_param_names",
    "LOCAL_NORM_TOKEN",
    "FED_NORM_TOKEN",
]

# Mirrors models.eegnet.LOCAL_NORM_TOKEN.  A module whose NAME contains this token is
# CLIENT-LOCAL regardless of its type.  It exists because a non-BatchNorm normalisation
# -- GroupNorm in the FedGN arm -- is otherwise indistinguishable from a federated one:
# both are nn.GroupNorm, neither registers a running buffer, and the module tree carries
# no other signal.  federated/aggregation.py applies the same token to state-dict KEYS,
# where no module tree exists.  models/eegnet.py names its layers accordingly:
# `groupnorm_local_*` carries the token, `groupnorm_fed_*` does not.
LOCAL_NORM_TOKEN = "norm_local"

# The counterpart, and it WINS.  A module whose NAME carries this token is inside the
# FEDERATED scope even when it is a torch BatchNorm.  models/eegnet.py builds
# `batchnorm_fed_*` at norm_type='batch', norm_scope='federated': the shared-BatchNorm
# arm, where the affine AND the running statistics are aggregated (plain FedAvg), which
# is exactly what FedBN is defined against.  Order matters: `batchnorm_fed_temporal`
# carries the 'batchnorm' substring and is an nn.BatchNorm2d, so testing the type or the
# substring first would put that arm back under FedBN and the run would look normal.
FED_NORM_TOKEN = "norm_fed"

# Torch normalisation layers whose running statistics must stay local under FedBN.
_BN_TYPES = (
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.SyncBatchNorm,
)


def _is_local_norm(mod_name: str, module: nn.Module) -> bool:
    """True for a normalisation layer that must stay CLIENT-LOCAL.

    Four tests, in order:

      * the module NAME carries FED_NORM_TOKEN -- an explicit declaration that the layer
        is FEDERATED, which overrides everything below it.  `batchnorm_fed_*` is the
        shared-BatchNorm arm and `groupnorm_fed_*` the shared-GroupNorm one.
      * the module NAME carries LOCAL_NORM_TOKEN -- an explicit declaration of scope,
        used by the FedGN arm (`groupnorm_local_*`).
      * a torch BatchNorm type -- always local (FedBN).
      * a custom class whose name contains 'batchnorm' (e.g. yetanotherspdnet's
        BatchNormSPDMean), which does not subclass the torch types.  DP runs reject such
        layers outright (dp_grad.assert_dp_safe_norm_layers): they cannot be frozen, so
        their running Frechet mean would be updated on the private batch.  This fallback
        exists for the NON-private path, where SPD batch norm is allowed and stays local.
    """
    lowered = mod_name.lower()
    if FED_NORM_TOKEN in lowered:
        return False
    if LOCAL_NORM_TOKEN in lowered:
        return True
    if isinstance(module, _BN_TYPES):
        return True
    return "batchnorm" in type(module).__name__.lower()


def _is_bn(module: nn.Module) -> bool:
    """Name-free alias, for callers that hold only the module."""
    return _is_local_norm("", module)


def identify_bn_param_names(model: nn.Module) -> Set[str]:
    """{'<module>.weight', '<module>.bias'} for every normalisation layer."""
    names: Set[str] = set()
    for mod_name, module in model.named_modules():
        if _is_local_norm(mod_name, module):
            for p_name, _ in module.named_parameters(recurse=False):
                names.add(f"{mod_name}.{p_name}" if mod_name else p_name)
    return names


def identify_bn_buffer_names(model: nn.Module) -> Set[str]:
    """running_mean / running_var / num_batches_tracked buffer names."""
    names: Set[str] = set()
    for mod_name, module in model.named_modules():
        if _is_local_norm(mod_name, module):
            for b_name, buf in module.named_buffers(recurse=False):
                if buf is not None:
                    names.add(f"{mod_name}.{b_name}" if mod_name else b_name)
    return names


def identify_classifier_param_names(model: nn.Module) -> Set[str]:
    """Classifier-head parameter names ({weight, bias}).

    Architecture-agnostic: prefers a submodule literally named 'classifier' (both EEGNet
    and SPDNet have one); otherwise falls back to the last nn.Linear in the module tree.
    """
    names: Set[str] = set()

    for mod_name, module in model.named_modules():
        if mod_name.split(".")[-1] == "classifier" and isinstance(module, nn.Linear):
            for p_name, _ in module.named_parameters(recurse=False):
                names.add(f"{mod_name}.{p_name}")
            return names

    last_linear = None
    for mod_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_linear = (mod_name, module)
    if last_linear is not None:
        mod_name, module = last_linear
        for p_name, _ in module.named_parameters(recurse=False):
            names.add(f"{mod_name}.{p_name}" if mod_name else p_name)
    return names


if __name__ == "__main__":
    class _Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 4, 3)
            self.bn = nn.BatchNorm2d(4)
            self.classifier = nn.Linear(4, 2)

    model = _Toy()
    assert identify_bn_param_names(model) == {"bn.weight", "bn.bias"}
    assert identify_bn_buffer_names(model) == {
        "bn.running_mean", "bn.running_var", "bn.num_batches_tracked"}
    assert identify_classifier_param_names(model) == {
        "classifier.weight", "classifier.bias"}

    # The BiMap weight must NEVER be mistaken for a normalisation or head parameter:
    # it is the one thing that has to stay in the federated (and DP) scope.
    class _ToySPD(nn.Module):
        def __init__(self):
            super().__init__()
            self.bimap = nn.Linear(8, 4, bias=False)     # stands in for a BiMap
            self.classifier = nn.Linear(4, 2)

    spd = _ToySPD()
    assert identify_bn_param_names(spd) == set()
    assert "bimap.weight" not in identify_classifier_param_names(spd)

    # GroupNorm: scope is declared by the module NAME, not the type.  Getting this wrong
    # silently moves the affine between the local set and the DP scope, so it is asserted.
    class _ToyGN(nn.Module):
        def __init__(self):
            super().__init__()
            self.groupnorm_local_a = nn.GroupNorm(4, 8)     # client-local (FedGN)
            self.groupnorm_fed_b = nn.GroupNorm(4, 8)       # federated, in the DP scope
            self.classifier = nn.Linear(8, 2)

    gn = _ToyGN()
    assert identify_bn_param_names(gn) == {"groupnorm_local_a.weight",
                                           "groupnorm_local_a.bias"}, \
        identify_bn_param_names(gn)
    assert identify_bn_buffer_names(gn) == set()

    # A BatchNorm carrying the FED token is FEDERATED: the name beats the type.  This is
    # the assertion that keeps the shared-BatchNorm arm from degenerating into FedBN.
    class _ToyFedBN(nn.Module):
        def __init__(self):
            super().__init__()
            self.batchnorm_fed_a = nn.BatchNorm2d(4)
            self.classifier = nn.Linear(4, 2)

    fbn = _ToyFedBN()
    assert identify_bn_param_names(fbn) == set(), identify_bn_param_names(fbn)
    assert identify_bn_buffer_names(fbn) == set(), identify_bn_buffer_names(fbn)

    print("federated/param_groups.py: ok")