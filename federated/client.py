# file: federated/client.py
"""
Federated learning client.

Two parameter groups are kept STRICTLY LOCAL and never travel to the server:

  BatchNorm (FedBN, always on).  Parameters (scale/shift) and buffers (running
    mean/var/count) are neither uploaded nor overwritten on receive.  Training uses
    batch statistics and updates the running ones; evaluation uses the client's own
    running statistics.  Aggregating heterogeneous BN state across subjects caused
    class collapse, so there is no knob for it.

  Classifier head (local-FC / 'bimap_only', optional).  When use_local_fc is set the
    head is stripped from the uploaded state dict and protected on receive, so the
    server's head stays at its random initialisation and each client keeps a
    personalised one.  Default is full-FC: the head IS federated, and under DP it is
    inside the privacy scope.

Both sets are identified by MODULE TYPE (federated/param_groups.py), not by string
matching on state-dict keys, and cached at set_model() time.

DP.  This class is the non-private path.  federated/privacy/dp_client.py subclasses
it and overrides train_local only; everything here -- data preparation, receive,
evaluate, the locality rules, the state-dict stripping -- is shared verbatim.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.datasets import build_dataset, make_loader
from data.registry import DATASET_CONFIGS as _DATASET_META
from data.registry import get_sampling_rate

# Single source of truth for the sampling rates; re-exported because server.py and
# the runner import it from here.
DATASET_SAMPLING_RATES = {name: cfg['sampling_rate']
                          for name, cfg in _DATASET_META.items()}


class FLClient:
    """One federated client: the data of a fixed group of subjects, plus a local model.

    Args:
        client_id: unique identifier.
        subjects: subject IDs owned by this client.
        dataset_name: MOABB dataset name ('synthetic' for the SPD pipeline).
        config: FLConfig.
        device: torch device.
        use_fedbn: consult federated/param_groups.py for the normalisation scope.  The
            server always enables this; whether a given layer is actually local is
            decided there, from the module name, so the shared-BatchNorm arm
            (`batchnorm_fed_*`) comes back with an empty local set.
        use_local_fc: keep the classifier head local and out of the aggregation (FedPer).
        use_local_trunk: keep EVERYTHING EXCEPT the classifier head local, and aggregate
            only the head.  The mirror image of use_local_fc, and the fourth cell of the
            trunk x head factorial: personal representation, shared decision rule.  Both
            at once would leave nothing to aggregate, which is the purely local arm
            (fl_local_only), so FLConfig refuses the combination.
    """

    def __init__(self, client_id: int, subjects: List[Any], dataset_name: str,
                 config: Any, device: torch.device,
                 use_fedbn: bool = True, use_local_fc: bool = False,
                 use_local_trunk: bool = False):
        self.client_id = client_id
        self.subjects = subjects
        self.dataset_name = dataset_name
        self.config = config
        self.device = device
        self.use_fedbn = use_fedbn
        self.use_local_fc = use_local_fc
        self.use_local_trunk = use_local_trunk

        # Key sets populated by set_model(); cached so receive/evaluate do not re-scan
        # the module tree every round.
        self._bn_param_names: Set[str] = set()      # BN weight / bias
        self._bn_buffer_names: Set[str] = set()     # running_mean / running_var / count
        self._local_fc_param_names: Set[str] = set()  # classifier weight / bias
        # Every state-dict key EXCEPT the classifier, in local-trunk mode.  Keys, not
        # parameter names: the trunk's buffers have to stay local too, or a normalisation
        # layer would be the one piece of the representation that is still shared.
        self._local_trunk_key_names: Set[str] = set()

        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.n_samples = 0
        self.info: Dict[str, Any] = {}

        self.local_model: nn.Module | None = None

    # ------------------------------------------------------------------ #
    #  Data
    # ------------------------------------------------------------------ #
    def prepare_data_from_splits(self, X_train, y_train, X_val, y_val,
                                 X_test, y_test, verbose: bool = True) -> Dict[str, Any]:
        """Build the three loaders from this client's slice of the GLOBAL split.

        The split itself is made once, server-side, with the centralized
        (val_size, test_size, data_split_seed); this only ingests the arrays.
        """
        from data.data_utils import resolve_resample

        # Match the rate the server actually loaded at, so the EEGNet temporal kernel
        # is sized against the true sampling rate (None for synthetic SPD).
        sfreq = resolve_resample(getattr(self.config, 'resample', None),
                                 get_sampling_rate(self.dataset_name))

        # 'raw' (EEGNet) | 'covariance' (SPDNet from EEG) | 'spd' (precomputed SPD)
        kind = self.config.data_type.lower()
        ds_kwargs = dict(
            normalization_type=getattr(self.config, 'normalization_type', 'per_trial'),
            estimator=getattr(self.config, 'cov_estimator', 'scm'),
            shrinkage=getattr(self.config, 'cov_shrinkage', 0.0),
            regularization=getattr(self.config, 'cov_regularization', None),
        )
        train_ds = build_dataset(X_train, y_train, kind, **ds_kwargs)
        val_ds = build_dataset(X_val, y_val, kind, **ds_kwargs)
        test_ds = build_dataset(X_test, y_test, kind, **ds_kwargs)

        bs = int(self.config.batch_size)
        self.train_loader = make_loader(train_ds, bs, shuffle=True)
        self.val_loader = make_loader(val_ds, bs, shuffle=False)
        self.test_loader = make_loader(test_ds, bs, shuffle=False)
        self.n_samples = len(train_ds)

        all_labels = (np.concatenate([y_train, y_val, y_test])
                      if len(y_train) else np.asarray(y_train))
        self.info = {
            'n_channels': X_train.shape[1] if len(X_train) else 0,
            'n_timepoints': X_train.shape[2] if len(X_train) else 0,
            'n_classes': len(np.unique(all_labels)) if len(all_labels) else 0,
            'classes': sorted(int(c) for c in np.unique(all_labels)) if len(all_labels) else [],
            'n_train': len(train_ds),
            'n_val': len(val_ds),
            'n_test': len(test_ds),
            'sampling_rate': sfreq,
        }
        if verbose:
            print(f"[Client {self.client_id}] train={self.info['n_train']} "
                  f"val={self.info['n_val']} test={self.info['n_test']}")
        return self.info

    # ------------------------------------------------------------------ #
    #  Model
    # ------------------------------------------------------------------ #
    def set_model(self, model: nn.Module):
        """Take a private copy of the global model and cache the local key sets."""
        from federated.param_groups import (
            identify_bn_buffer_names, identify_bn_param_names,
            identify_classifier_param_names,
        )

        self.local_model = copy.deepcopy(model).to(self.device)

        if self.use_fedbn:
            self._bn_param_names = identify_bn_param_names(self.local_model)
            self._bn_buffer_names = identify_bn_buffer_names(self.local_model)
        else:
            self._bn_param_names = set()
            self._bn_buffer_names = set()

        if self.use_local_fc:
            self._local_fc_param_names = identify_classifier_param_names(self.local_model)
            if self._local_fc_param_names:
                n = sum(p.numel() for k, p in self.local_model.named_parameters()
                        if k in self._local_fc_param_names)
                print(f"  [Client {self.client_id}] local-FC: "
                      f"{sorted(self._local_fc_param_names)} ({n} scalars) kept local")
        else:
            self._local_fc_param_names = set()

        if self.use_local_trunk:
            head = identify_classifier_param_names(self.local_model)
            if not head:
                raise RuntimeError(
                    "local-trunk mode found no classifier head to aggregate. Without one "
                    "the arm would keep every parameter local and silently become the "
                    "purely local arm.")
            self._local_trunk_key_names = {
                k for k in self.local_model.state_dict() if k not in head}
            n = sum(p.numel() for k, p in self.local_model.named_parameters()
                    if k not in head)
            print(f"  [Client {self.client_id}] local-TRUNK: {n} scalars kept local, "
                  f"only {sorted(head)} aggregated")
        else:
            self._local_trunk_key_names = set()

    def _skip_keys(self) -> Set[str]:
        """State-dict keys the server must never overwrite.

        Local normalisation parameters and buffers (FedBN), the classifier head in
        local-FC mode, and everything except that head in local-trunk mode.  Without the
        BN buffers in this set, every eval-mode inference would run against the server's
        stale statistics -- when BN is local the aggregated dict omits its keys entirely,
        so the server's own buffers are frozen at initialisation and are never valid.

        In local-trunk mode this set is what MAKES the arm: the server still broadcasts a
        full state dict, and it is the client refusing the trunk half of it that keeps
        the representation personal.
        """
        return (self._local_fc_param_names | self._local_trunk_key_names
                | self._bn_param_names | self._bn_buffer_names)

    def _selective_load(self, global_state_dict: Dict[str, torch.Tensor]):
        """Load the global state, preserving the local keys."""
        skip = self._skip_keys()
        if not skip:
            self.local_model.load_state_dict(copy.deepcopy(global_state_dict), strict=True)
            return

        state = self.local_model.state_dict()
        for key, val in global_state_dict.items():
            if key not in skip:
                state[key] = copy.deepcopy(val)
        # strict=False: in local-FC mode the aggregated dict has no classifier keys at
        # all (the clients strip them before upload).
        self.local_model.load_state_dict(state, strict=False)

    def receive_global_model(self, global_state_dict: Dict[str, torch.Tensor]):
        """Adopt the global weights, keeping the local BN (and local head) intact."""
        if self.local_model is None:
            raise RuntimeError("Local model not set. Call set_model() first.")
        self._selective_load(global_state_dict)

    # ------------------------------------------------------------------ #
    #  Local training (non-private path)
    # ------------------------------------------------------------------ #
    def train_local(self, n_epochs: int, criterion: nn.Module, learning_rate: float,
                    is_spdnet: bool = False, apply_constraints: bool = True,
                    verbose: bool = False) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """Train locally for `n_epochs` and return (state_dict, metrics).

        Adam is rebuilt on every call, so the round-wise learning-rate schedule is
        exact -- no stale moment estimates carry the previous step size forward.

        After each optimiser step:
          * apply_constraints() -- EEGNet's Keras max-norm on the depthwise conv and
            the classifier.  SPDNet does not define it and is unaffected.
          * project_stiefel() -- SPDNet re-projects the (unparametrized) BiMap weight
            onto the Stiefel manifold with the polar factor.  EEGNet does not define it.

        In local-FC mode the classifier parameters are stripped from the returned state
        dict, so the server never accumulates a head.  In local-trunk mode everything
        EXCEPT the classifier is stripped, so the server aggregates the head and nothing
        else -- and, in particular, never averages BiMap weights that no client will
        receive.
        """
        if self.local_model is None:
            raise RuntimeError("Local model not set. Call set_model() first.")
        if self.train_loader is None:
            raise RuntimeError("Data not prepared. Call prepare_data_from_splits() first.")

        model = self.local_model

        # Local head, NON-PRIVATE path.  'frozen_init' pins it at its data-independent
        # initialisation for the whole of training; each client re-fits it on its own
        # records after the last round (federated/personalization.py).  This is the exact
        # non-private twin of the private local-FC design, and it is what makes this run
        # a usable ceiling for the private ones: with the head trained during the rounds
        # instead, the measured cost of privacy would absorb the difference between a
        # head that learned for T rounds and a head that was pinned throughout.
        # 'trained' (the default) leaves the previous behaviour untouched.
        if (self.use_local_fc and self._local_fc_param_names
                and str(getattr(self.config, "local_fc_mode", "trained")) == "frozen_init"):
            for name, p in model.named_parameters():
                if name in self._local_fc_param_names:
                    p.requires_grad_(False)

        # Random-feature control: pin everything EXCEPT the classifier head, so the
        # feature extractor stays at its data-independent initialisation for the whole
        # run.  Aggregating an unchanged trunk is a no-op, so the trunk is identical on
        # every client and in every round.
        if bool(getattr(self.config, "fl_freeze_trunk", False)):
            from federated.param_groups import identify_classifier_param_names
            head = identify_classifier_param_names(model)
            for name, p in model.named_parameters():
                if name not in head:
                    p.requires_grad_(False)

        # With --freeze-trunk AND a pinned local head, NO leaf requires grad: backward()
        # would raise ("element 0 of tensors does not require grad"), and BatchNorm would
        # still move its running statistics under train(), so the representation would not
        # be the fixed random one this arm is meant to measure.  eval() plus a no-op round
        # keeps the whole model exactly at its initialisation until the probe.
        trainable = any(p.requires_grad for p in model.parameters())
        model.train() if trainable else model.eval()

        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate,
            weight_decay=float(getattr(self.config, 'weight_decay', 0.0)))

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for epoch in range(n_epochs):
            batches = self.train_loader
            if verbose:
                batches = tqdm(batches, leave=False,
                               desc=f"Client {self.client_id} epoch {epoch + 1}/{n_epochs}")

            for inputs, labels in batches:
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                if trainable:
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                else:
                    # Genuine no-op round: forward only, so the reported training metrics
                    # stay comparable with every other cell.
                    with torch.no_grad():
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)

                if apply_constraints and hasattr(model, 'apply_constraints'):
                    model.apply_constraints()
                if hasattr(model, 'project_stiefel'):
                    model.project_stiefel()

                bs = labels.size(0)
                total_correct += int(outputs.argmax(1).eq(labels).sum())
                total_samples += bs
                total_loss += float(loss.detach()) * bs

        metrics = {
            'train_loss': total_loss / total_samples if total_samples else 0.0,
            'train_acc': total_correct / total_samples if total_samples else 0.0,
            'n_samples': self.n_samples,
        }

        state_dict = copy.deepcopy(model.state_dict())
        if self.use_local_fc and self._local_fc_param_names:
            state_dict = {k: v for k, v in state_dict.items()
                          if k not in self._local_fc_param_names}
        if self.use_local_trunk and self._local_trunk_key_names:
            state_dict = {k: v for k, v in state_dict.items()
                          if k not in self._local_trunk_key_names}
        return state_dict, metrics

    # ------------------------------------------------------------------ #
    #  Evaluation of the aggregated model
    # ------------------------------------------------------------------ #
    def evaluate_global_model(self, global_state_dict: Dict[str, torch.Tensor],
                              criterion: nn.Module,
                              splits: Sequence[str] = ("val", "test"),
                              ) -> Dict[str, Dict[str, Any]]:
        """Evaluate the aggregated global model on this client's splits.

        The state dict is loaded ONCE, selectively: the global shared weights replace
        the client's, while everything in _skip_keys() is preserved -- the local
        normalisation, the local head in local-FC mode, the local trunk in local-trunk
        mode.  What is measured is therefore exactly the model the protocol delivers to
        this client, and the same loaded model serves every requested split.

        Returns {split: {loss, acc, f1_macro, n_samples, predictions, labels}}, with
        `loss` the MEAN loss over the split -- the server pools them by n_samples.
        """
        if self.local_model is None:
            raise RuntimeError("Local model not set. Call set_model() first.")

        self._selective_load(global_state_dict)
        self.local_model.eval()

        loaders = {'train': self.train_loader, 'val': self.val_loader,
                   'test': self.test_loader}
        out: Dict[str, Dict[str, Any]] = {}

        for split in splits:
            loader = loaders.get(split)
            if loader is None:
                raise ValueError(f"Unknown split {split!r} (expected train/val/test)")

            total_loss = 0.0
            correct = 0
            total = 0
            preds: List[int] = []
            labels_all: List[int] = []

            with torch.no_grad():
                for inputs, labels in loader:
                    inputs = inputs.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)

                    outputs = self.local_model(inputs)
                    loss = criterion(outputs, labels)
                    predicted = outputs.argmax(1)

                    bs = labels.size(0)
                    correct += int(predicted.eq(labels).sum())
                    total += bs
                    total_loss += float(loss.detach()) * bs
                    preds.extend(predicted.cpu().numpy().tolist())
                    labels_all.extend(labels.cpu().numpy().tolist())

            out[split] = {
                'loss': total_loss / total if total else 0.0,
                'acc': correct / total if total else 0.0,
                'f1_macro': float(f1_score(labels_all, preds, average='macro',
                                           zero_division=0)) if total else 0.0,
                'n_samples': total,
                'predictions': preds,
                'labels': labels_all,
            }
        return out