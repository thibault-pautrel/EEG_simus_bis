# file: federated/privacy/dp_client.py
"""
DPFLClient: record-level DP local optimisation for DP-FedRie.

Subclasses FLClient and overrides ONLY train_local.  Everything else (data prep,
receive/evaluate, BN/FC locality, state-dict stripping) is inherited unchanged.

Backward compatibility (hard requirement).  The DP path is a master toggle:
  * config.dp_enabled is False  -> the server instantiates plain FLClient, so the
    non-private path runs verbatim (this module is never used).
  * dp_enabled True but sigma == 0 AND C == inf  -> train_local SHORT-CIRCUITS to
    super().train_local(), i.e. the exact non-private path, bit-for-bit.  (The
    microbatched eval-mode DP path is deliberately NOT claimed bit-identical to a
    batched train-mode backward; the short-circuit delivers the guarantee.)

DP path.  Each local step uses dp_local_step: ordinary batched backward for the
LOCAL (non-private) params (BN affine; FC in 'bimap_only'), per-sample tangent
clip + average + tangent Gaussian noise for the FEDERATED params, then the
optimiser step and Stiefel re-projection.  Every step consumes exactly B records
(undersized trailing batches are skipped -> floor(m_i/B) steps; the accountant
counts ceil(m_max/B), so the reported budget is conservative).

DP hyperparameters are read from the config, set by the run setup
(federated.privacy.orchestration.setup_dp):
    config.dp_enabled : bool
    config.dp_clip_C  : float   (global median-heuristic clip; inf disables clip)
    config.dp_sigma   : float   (per-step noise std on the averaged grad; 0 disables)
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from federated.client import FLClient
from federated.privacy.dp_grad import federated_param_groups, dp_local_step

__all__ = ["DPFLClient"]


class DPFLClient(FLClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Per-client reproducible noise stream, independent across clients.
        seed = int(getattr(self.config, "seed", 42))
        self._dp_gen = torch.Generator(device="cpu")
        self._dp_gen.manual_seed(seed * 100_003 + int(self.client_id) + 1)

    # ------------------------------------------------------------------ #
    def _dp_active(self) -> bool:
        if not bool(getattr(self.config, "dp_enabled", False)):
            return False
        C = float(getattr(self.config, "dp_clip_C", math.inf))
        sigma = float(getattr(self.config, "dp_sigma", 0.0))
        # sigma == 0 AND clipping disabled -> fall back to the exact non-private path
        return not (sigma == 0.0 and not math.isfinite(C))

    def train_local(self, n_epochs: int, criterion: nn.Module, learning_rate: float,
                    is_spdnet: bool = False, apply_constraints: bool = True,
                    verbose: bool = False) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        if not self._dp_active():
            # bit-for-bit non-private control flow
            return super().train_local(n_epochs, criterion, learning_rate,
                                       is_spdnet, apply_constraints, verbose)

        if self.local_model is None or self.train_loader is None:
            raise RuntimeError("Model/data not prepared.")

        C = float(getattr(self.config, "dp_clip_C", math.inf))
        sigma = float(getattr(self.config, "dp_sigma", 0.0))
        B = int(self.config.batch_size)
        # 'bimap_only' (use_local_fc=True) keeps the FC out of the DP scope.
        federate_classifier = not bool(self.use_local_fc)

        model = self.local_model
        model.train()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate,
            weight_decay=getattr(self.config, "weight_decay", 0.0))
        groups = federated_param_groups(model, federate_classifier=federate_classifier)

        total_loss, total_correct, total_samples, n_steps = 0.0, 0, 0, 0
        for _ in range(n_epochs):
            for inputs, labels in self.train_loader:
                if inputs.shape[0] != B:        # exact-B steps only (accounting fixes B)
                    continue
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                loss, logits = dp_local_step(
                    model, optimizer, inputs, labels, criterion,
                    groups, C=C, sigma=sigma, generator=self._dp_gen,
                    apply_constraints=apply_constraints)
                # Accuracy from the step's existing train-mode logits — no second
                # forward, so BN running stats update exactly once per step
                # (matches the non-DP FLClient.train_local cadence).
                with torch.no_grad():
                    preds = logits.argmax(1)
                    total_correct += int((preds == labels).sum())
                total_samples += B
                total_loss += loss * B
                n_steps += 1

        metrics = {
            "train_loss": total_loss / total_samples if total_samples else 0.0,
            "train_acc": total_correct / total_samples if total_samples else 0.0,
            "n_samples": self.n_samples,
            "dp_local_steps": n_steps,
        }

        state_dict = copy.deepcopy(model.state_dict())
        if self.use_local_fc and self._local_fc_param_names:
            state_dict = {k: v for k, v in state_dict.items()
                          if k not in self._local_fc_param_names}
        return state_dict, metrics