# file: federated/param_groups.py
"""
Type-based identification of the parameter groups that are NOT federated.

Two groups are kept local, and both must be identified reliably:

  BatchNorm (always, FedBN).  Its parameters and buffers are never aggregated.  Under
  DP they are additionally frozen on public data, because the running statistics and
  the affine parameters both shape the RELEASED gradients through the shared forward.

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
]

# Torch normalisation layers whose running statistics must stay local under FedBN.
_BN_TYPES = (
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.SyncBatchNorm,
)


def _is_bn(module: nn.Module) -> bool:
    """True for a normalisation layer.

    Custom SPD batch-norm modules (e.g. yetanotherspdnet's BatchNormSPDMean) do not
    subclass the torch types, so fall back to matching the class name.  Note that DP runs
    reject such layers outright (dp_grad.assert_dp_safe_norm_layers): they cannot be
    frozen, so their running Frechet mean would be updated on the private batch.  This
    fallback exists for the NON-private path, where SPD batch norm is allowed and simply
    stays local.
    """
    if isinstance(module, _BN_TYPES):
        return True
    return "batchnorm" in type(module).__name__.lower()


def identify_bn_param_names(model: nn.Module) -> Set[str]:
    """{'<module>.weight', '<module>.bias'} for every normalisation layer."""
    names: Set[str] = set()
    for mod_name, module in model.named_modules():
        if _is_bn(module):
            for p_name, _ in module.named_parameters(recurse=False):
                names.add(f"{mod_name}.{p_name}" if mod_name else p_name)
    return names


def identify_bn_buffer_names(model: nn.Module) -> Set[str]:
    """running_mean / running_var / num_batches_tracked buffer names."""
    names: Set[str] = set()
    for mod_name, module in model.named_modules():
        if _is_bn(module):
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

    print("federated/param_groups.py: ok")