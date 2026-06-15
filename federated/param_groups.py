# file: federated/param_groups.py
"""
Type-based identification of parameter groups (BatchNorm, classifier head).

Neutral home for helpers that were previously defined in federated/dp.py and
imported back into the non-DP client — which coupled the non-DP path to the
privacy module.  Both client.py and dp.py now import from here.

These use module-type inspection (robust) rather than string heuristics on
state-dict keys.  The string-matching `identify_batchnorm_keys` in
aggregation.py is kept separately for the aggregation step, where only the
state-dict is available.
"""

from __future__ import annotations

from typing import Set

import torch.nn as nn

__all__ = [
    "identify_bn_param_names",
    "identify_bn_buffer_names",
    "identify_classifier_param_names",
]

# torch normalization layers whose running stats must stay local under FedBN.
_BN_TYPES = (
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.SyncBatchNorm,
)


def _is_bn(module: nn.Module) -> bool:
    if isinstance(module, _BN_TYPES):
        return True
    # Custom SPD batch-norm modules (e.g. BatchNormSPDMean) won't subclass the
    # torch types; match by class name as a fallback.
    return "batchnorm" in type(module).__name__.lower()


def identify_bn_param_names(model: nn.Module) -> Set[str]:
    """Return {`<module>.weight`, `<module>.bias`} for every BatchNorm module."""
    names: Set[str] = set()
    for mod_name, module in model.named_modules():
        if _is_bn(module):
            for p_name, _ in module.named_parameters(recurse=False):
                names.add(f"{mod_name}.{p_name}" if mod_name else p_name)
    return names


def identify_bn_buffer_names(model: nn.Module) -> Set[str]:
    """Return running_mean / running_var / num_batches_tracked buffer names."""
    names: Set[str] = set()
    for mod_name, module in model.named_modules():
        if _is_bn(module):
            for b_name, buf in module.named_buffers(recurse=False):
                if buf is not None:
                    names.add(f"{mod_name}.{b_name}" if mod_name else b_name)
    return names


def identify_classifier_param_names(model: nn.Module) -> Set[str]:
    """Return classifier-head parameter names ({weight, bias}).

    Architecture-agnostic: prefers a submodule literally named 'classifier'
    (both EEGNet and SPDNet use that); otherwise falls back to the last
    nn.Linear in the module tree.
    """
    names: Set[str] = set()

    # Preferred: a submodule named 'classifier'.
    for mod_name, module in model.named_modules():
        if mod_name.split(".")[-1] == "classifier" and isinstance(module, nn.Linear):
            for p_name, _ in module.named_parameters(recurse=False):
                names.add(f"{mod_name}.{p_name}")
            return names

    # Fallback: last Linear encountered.
    last_linear_name = None
    for mod_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_linear_name = mod_name
    if last_linear_name is not None:
        for p_name, _ in dict(model.named_modules())[last_linear_name].named_parameters(recurse=False):
            names.add(f"{last_linear_name}.{p_name}")
    return names


if __name__ == "__main__":
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 4, 3)
            self.bn = nn.BatchNorm2d(4)
            self.classifier = nn.Linear(4, 2)

    m = Toy()
    assert identify_bn_param_names(m) == {"bn.weight", "bn.bias"}
    assert identify_bn_buffer_names(m) == {"bn.running_mean", "bn.running_var", "bn.num_batches_tracked"}
    assert identify_classifier_param_names(m) == {"classifier.weight", "classifier.bias"}
    print("federated/param_groups.py: ok")
