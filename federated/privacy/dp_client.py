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

DP path.  Each round first FREEZES BatchNorm running stats on a PUBLIC / held-out
split (calibrate_and_freeze_bn), so no private batch can move them and the
per-sample eval-mode forward has a well-defined 2C/B sensitivity (see dp_grad).
Each local step then uses dp_local_step: ordinary batched backward for the LOCAL
(non-private) params (BN affine; FC in 'bimap_only'), per-sample tangent clip +
average + tangent Gaussian noise for the FEDERATED params, then the optimiser step
and Stiefel re-projection.  Every step consumes exactly B records (undersized
trailing batches are skipped -> floor(m_i/B) steps; the accountant counts
ceil(m_max/B), so the reported budget is conservative).

DP hyperparameters are read from the config, set by the run setup
(federated.privacy.orchestration.setup_dp):
    config.dp_enabled : bool
    config.dp_clip_C  : float   (global median-heuristic clip; inf disables clip)
    config.dp_sigma   : float   (per-step noise std on the averaged grad; 0 disables)
    config.dp_warmup_source : 'train' | 'val' | 'test'  (public split for C and BN)
    config.dp_vectorized_grads : bool (default True; vmap per-sample grads for
                                       Euclidean models, e.g. EEGNet; SPDNet always
                                       uses the microbatch loop)
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from federated.client import FLClient
from federated.privacy.dp_grad import (
    federated_param_groups, dp_local_step, calibrate_and_freeze_bn,
    calibrate_and_freeze_local_fc,
)

__all__ = ["DPFLClient"]


class DPFLClient(FLClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Per-client reproducible noise stream, independent across clients.
        seed = int(getattr(self.config, "seed", 42))
        self._dp_gen = torch.Generator(device="cpu")
        self._dp_gen.manual_seed(seed * 100_003 + int(self.client_id) + 1)
        self._warned_bn_source = False

    # ------------------------------------------------------------------ #
    def _dp_active(self) -> bool:
        if not bool(getattr(self.config, "dp_enabled", False)):
            return False
        C = float(getattr(self.config, "dp_clip_C", math.inf))
        sigma = float(getattr(self.config, "dp_sigma", 0.0))
        # sigma == 0 AND clipping disabled -> fall back to the exact non-private path
        return not (sigma == 0.0 and not math.isfinite(C))

    def _public_loader(self):
        """The held-out split used for the clip C and the BN freeze (default val)."""
        src = str(getattr(self.config, "dp_warmup_source", "val"))
        loader = {"train": self.train_loader,
                  "val": self.val_loader,
                  "test": self.test_loader}.get(src, self.val_loader)
        if src == "train" and not self._warned_bn_source:
            print(f"[DP][client {self.client_id}] WARNING: dp_warmup_source='train' "
                  "-> BN running stats are frozen on PRIVATE training data. The "
                  "2C/B sensitivity then holds only if that split is treated as "
                  "public; use --dp-warmup-source val for a clean guarantee.")
            self._warned_bn_source = True
        return loader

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
        # vmap per-sample grads for Euclidean models (EEGNet); SPDNet stays on loop.
        vectorized = bool(getattr(self.config, "dp_vectorized_grads", True))

        model = self.local_model
        model.train()

        # --- FREEZE local params on public data (record-level DP correctness) ---
        # Recomputed each round on the current (public) global weights so the
        # frozen values track the weight drift while staying data-independent of
        # the private batches.
        #   * BN running stats + affine: closes the BatchNorm leak (a no-op for
        #     SPDNet, which has no standard BN).  freeze_affine defaults True.
        #   * local FC head (bimap_only only): trained on the private split it
        #     would leak into the released federated grads through backprop, so in
        #     the rigorous mode it is personalised on the PUBLIC split and frozen.
        #     Toggle with config.dp_public_local_fc (default True); set False to
        #     keep private-data personalisation, which is NOT rigorously accounted.
        freeze_affine = bool(getattr(self.config, "dp_freeze_bn_affine", True))
        n_bn = calibrate_and_freeze_bn(model, self._public_loader(), self.device,
                                       freeze_affine=freeze_affine)
        n_fc = 0
        if self.use_local_fc and self._local_fc_param_names \
                and bool(getattr(self.config, "dp_public_local_fc", True)):
            n_fc = calibrate_and_freeze_local_fc(
                model, self._local_fc_param_names, self._public_loader(),
                criterion, self.device,
                epochs=int(getattr(self.config, "dp_local_fc_epochs", 5)),
                lr=learning_rate)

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
                    apply_constraints=apply_constraints, vectorized=vectorized)
                # Accuracy from the step's existing train-mode logits -- no second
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
            "dp_bn_frozen": n_bn,
            "dp_local_fc_frozen": n_fc,
        }

        state_dict = copy.deepcopy(model.state_dict())
        if self.use_local_fc and self._local_fc_param_names:
            state_dict = {k: v for k, v in state_dict.items()
                          if k not in self._local_fc_param_names}
        return state_dict, metrics