# file: federated/client.py (CORRECTED)
"""
Federated Learning Client for EEG motor imagery classification.

BatchNorm handling (FedBN — BN is kept strictly local, never aggregated):
- Training: use batch statistics, update running stats
- Validation/Test: use the client's own running statistics
- Aggregation/Broadcast: BN params/buffers are never sent or overwritten

Flags:
1. use_fedbn: keep BN params/buffers local (the server always enables this).
2. use_local_fc: classifier head kept strictly local (never sent to the server,
   never overwritten by the server's stale random-init FC).
   - receive_global_model / evaluate_global_model skip local-FC (and BN) keys.
   - train_local strips FC params from the returned state_dict.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from typing import Dict, List, Tuple, Any, Optional, Set
import copy
import numpy as np
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.data_utils import load_moabb_dataset, create_splits, filter_binary_task
from data.datasets import build_dataset, make_loader
from data.registry import get_sampling_rate
from training.evaluation import Evaluator


# Dataset-specific sampling rates, re-exported from the registry (single source
# of truth). Kept as a module-level name because server.py /
# run_federated_experiment.py import it from here.
from data.registry import DATASET_CONFIGS as _META
DATASET_SAMPLING_RATES = {n: c['sampling_rate'] for n, c in _META.items()}


class FLClient:
    """
    Federated Learning Client with configurable BatchNorm and FC handling.

    Args:
        client_id: Unique client identifier
        subjects: List of subject IDs assigned to this client
        dataset_name: MOABB dataset name
        config: FLConfig with experiment parameters
        device: Torch device for training
        use_fedbn: If True, keep BN local (FedBN strategy).
                   If False (default), use aggregated global BN.
        use_local_fc: If True, keep classifier head strictly local.
                      The FC is never sent to the server and never overwritten
                      by the server's random-init weights.  Matches the
                      local-FC strategy in the synthetic pipeline.
                      Default: False (full aggregation including FC).
    """

    def __init__(
        self,
        client_id: int,
        subjects: List[int],
        dataset_name: str,
        config: Any,
        device: torch.device,
        use_fedbn: bool = False,   # Default: use aggregated BN per specification
        use_local_fc: bool = False, # Default: full aggregation including FC
    ):
        self.client_id = client_id
        self.subjects = subjects
        self.dataset_name = dataset_name
        self.config = config
        self.device = device
        self.use_fedbn = use_fedbn
        self.use_local_fc = use_local_fc

        # BN key sets — populated by set_model when use_fedbn=True.
        # Using type-safe detection (identify_bn_param_names /
        # identify_bn_buffer_names from dp.py, which inspect module types)
        # rather than the heuristic string-matching in identify_batchnorm_keys
        # (aggregation.py, designed for aggregation, not protection).
        # Cached here so receive_global_model and evaluate_global_model
        # don't re-scan the model on every round.
        self._bn_param_names:  Set[str] = set()   # BN weight/bias (named_parameters)
        self._bn_buffer_names: Set[str] = set()   # running_mean/var/num_batches_tracked

        # FC key set — populated by set_model when use_local_fc=True.
        # Identifies {classifier.weight, classifier.bias} via type-safe
        # module inspection (identify_classifier_param_names from dp.py).
        self._local_fc_param_names: Set[str] = set()

        # Data attributes
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.n_samples = 0
        self.info = None

        # Training state
        self.local_model = None
        self.optimizer = None

    def prepare_data_from_splits(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val: np.ndarray, y_val: np.ndarray,
        X_test: np.ndarray, y_test: np.ndarray,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """Prepare local data from pre-split arrays."""
        from data.data_utils import resolve_resample
        native_sfreq = get_sampling_rate(self.dataset_name)  # None for synthetic
        # Match the rate the server actually loaded at (config.resample, default
        # 128 Hz; None for synthetic) so the EEGNet temporal kernel is sized right.
        native_sfreq = resolve_resample(getattr(self.config, 'resample', None), native_sfreq)

        # data_type: 'raw' (EEGNet) | 'covariance' (SPDNet from EEG) | 'spd' (SPDNet precomputed)
        kind = self.config.data_type.lower()
        ds_kwargs = dict(
            normalization_type=getattr(self.config, 'normalization_type', 'per_trial'),
            estimator=getattr(self.config, 'cov_estimator', 'scm'),
            shrinkage=getattr(self.config, 'cov_shrinkage', 0.0),
            regularization=getattr(self.config, 'cov_regularization', None),
        )
        train_dataset = build_dataset(X_train, y_train, kind, **ds_kwargs)
        val_dataset   = build_dataset(X_val,   y_val,   kind, **ds_kwargs)
        test_dataset  = build_dataset(X_test,  y_test,  kind, **ds_kwargs)

        bs = self.config.batch_size
        self.train_loader = make_loader(train_dataset, bs, shuffle=True)
        self.val_loader   = make_loader(val_dataset,   bs, shuffle=False)
        self.test_loader  = make_loader(test_dataset,  bs, shuffle=False)

        self.n_samples = len(train_dataset)

        n_channels = X_train.shape[1] if len(X_train) > 0 else 0
        n_timepoints = X_train.shape[2] if len(X_train) > 0 else 0
        all_labels = np.concatenate([y_train, y_val, y_test]) if len(y_train) > 0 else y_train

        self.info = {
            'n_channels': n_channels,
            'n_timepoints': n_timepoints,
            'n_classes': len(np.unique(all_labels)) if len(all_labels) > 0 else 0,
            'classes': sorted(int(c) for c in np.unique(all_labels)) if len(all_labels) > 0 else [],
            'n_train': len(train_dataset),
            'n_val': len(val_dataset),
            'n_test': len(test_dataset),
            'sampling_rate': native_sfreq
        }

        if verbose:
            print(f"[Client {self.client_id}] Ready: train={self.info['n_train']}, "
                  f"val={self.info['n_val']}, test={self.info['n_test']}")

        return self.info

    def set_model(self, model: nn.Module):
        """Set the local model and detect BN / FC parameter sets.

        - BN detection: when use_fedbn=True, identifies BN parameters
          (weight/bias) and buffers (running_mean, running_var,
          num_batches_tracked) using type-safe module inspection from dp.py.
          Both sets are cached for use in receive_global_model and
          evaluate_global_model so the server's stale 0/1/0 BN values never
          overwrite the client's locally-adapted running stats.

        - FC detection: when use_local_fc=True, identifies classifier head
          parameters ({classifier.weight, classifier.bias}) using
          identify_classifier_param_names() from dp.py, which is
          architecture-agnostic (works for both EEGNet and SPDNet).
        """
        self.local_model = copy.deepcopy(model)
        self.local_model.to(self.device)

        if self.use_fedbn:
            from federated.param_groups import identify_bn_param_names, identify_bn_buffer_names
            self._bn_param_names  = identify_bn_param_names(self.local_model)
            self._bn_buffer_names = identify_bn_buffer_names(self.local_model)
        else:
            self._bn_param_names  = set()
            self._bn_buffer_names = set()

        if self.use_local_fc:
            from federated.param_groups import identify_classifier_param_names
            self._local_fc_param_names = identify_classifier_param_names(self.local_model)
            if self._local_fc_param_names:
                n_fc = sum(p.numel() for n, p in self.local_model.named_parameters()
                           if n in self._local_fc_param_names)
                print(f"  [Client {self.client_id}] local-FC: "
                      f"{len(self._local_fc_param_names)} classifier tensors "
                      f"({n_fc} scalars) kept strictly local "
                      f"({sorted(self._local_fc_param_names)})")
        else:
            self._local_fc_param_names = set()

    def _build_skip_set(self) -> Set[str]:
        """Return the set of state-dict keys that must never be overwritten
        from the server's global state dict.

        Covers:
          - Local-FC params (classifier.weight / classifier.bias) when
            use_local_fc=True.  The server's global state dict contains the
            random-init FC from round 0 (never updated because clients strip
            these keys before upload); loading it would destroy locally-trained
            personalised heads.
          - BN params (γ/β) when use_fedbn=True: kept local per FedBN policy.
          - BN buffers (running_mean/var/num_batches_tracked) when
            use_fedbn=True: the server's buffers are permanently stale (0/1/0)
            because fedavg_aggregate with bn_mode='skip' never touches them.
            Without this exclusion every eval-mode inference is corrupted.
        """
        skip: Set[str] = set()
        skip |= self._local_fc_param_names
        skip |= self._bn_param_names
        skip |= self._bn_buffer_names
        return skip

    def _selective_load(self, global_state_dict: Dict[str, torch.Tensor],
                        skip: Set[str]):
        """Load global_state_dict into local_model, preserving keys in skip."""
        if not skip:
            # Fast path: nothing to preserve, strict load.
            self.local_model.load_state_dict(
                copy.deepcopy(global_state_dict), strict=True
            )
            return

        local_state = self.local_model.state_dict()
        for key, val in global_state_dict.items():
            if key not in skip:
                local_state[key] = copy.deepcopy(val)
        # strict=False: global_state_dict may not contain all keys (e.g. FC
        # keys are absent when clients stripped them before upload in
        # a local-FC run — the server's aggregated dict never has them).
        self.local_model.load_state_dict(local_state, strict=False)

    def receive_global_model(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        preserve_bn: Optional[bool] = None
    ):
        """
        Receive global model weights from server.

        Loads all shared parameters while preserving:
          - Classifier head (use_local_fc=True): never overwritten by the
            server's stale random-init FC.
          - BN params/buffers (use_fedbn=True): kept local per FedBN policy.

        Args:
            global_state_dict: State dictionary from global model
            preserve_bn: Override for BN handling.  If None, uses self.use_fedbn.
                         Kept for backward compatibility; prefer the constructor
                         flag use_fedbn instead.
        """
        if self.local_model is None:
            raise RuntimeError("Local model not set. Call set_model first.")

        # Honour explicit override (backward compat) but default to constructor flag.
        if preserve_bn is not None and preserve_bn != self.use_fedbn:
            # Caller is explicitly overriding — rebuild skip set accordingly.
            if preserve_bn:
                from federated.param_groups import identify_bn_param_names, identify_bn_buffer_names
                bn_params  = identify_bn_param_names(self.local_model)
                bn_buffers = identify_bn_buffer_names(self.local_model)
            else:
                bn_params  = set()
                bn_buffers = set()
            skip = self._local_fc_param_names | bn_params | bn_buffers
        else:
            skip = self._build_skip_set()

        self._selective_load(global_state_dict, skip)

    def train_local(
        self,
        n_epochs: int,
        criterion: nn.Module,
        learning_rate: float,
        is_spdnet: bool = False,
        apply_constraints: bool = True,
        verbose: bool = False
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """
        Perform local training.

        When use_local_fc=True, the classifier head parameters are stripped
        from the returned state_dict before it is handed back to the server.
        This mirrors the behaviour in DPFLClient.train_local (non-DP path)
        and ensures that the server's global model never accumulates FC weights
        from any client — the server-side FC stays at random initialisation and
        is never broadcast back to clients (who also skip it on receive).

        Returns:
            Tuple of (updated_state_dict, metrics_dict).
            state_dict does NOT contain classifier.* if use_local_fc=True.
        """
        if self.local_model is None:
            raise RuntimeError("Local model not set. Call set_model first.")
        if self.train_loader is None:
            raise RuntimeError("Data not prepared. Call prepare_data first.")

        # Training mode: BN uses batch statistics, updates running stats
        self.local_model.train()

        optimizer = torch.optim.Adam(
            self.local_model.parameters(),
            lr=learning_rate,
            weight_decay=getattr(self.config, 'weight_decay', 0.0)
        )

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for epoch in range(n_epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_samples = 0

            iterator = self.train_loader
            if verbose:
                iterator = tqdm(iterator,
                                desc=f"Client {self.client_id} Epoch {epoch+1}/{n_epochs}",
                                leave=False)

            for inputs, labels in iterator:
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                optimizer.zero_grad()
                outputs = self.local_model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                if apply_constraints and hasattr(self.local_model, 'apply_constraints'):
                    self.local_model.apply_constraints()
                # SPDNet (Option B): re-project BiMap weights onto Stiefel via uf.
                if hasattr(self.local_model, 'project_stiefel'):
                    self.local_model.project_stiefel()

                _, predicted = outputs.max(1)
                batch_size = labels.size(0)
                epoch_correct += predicted.eq(labels).sum().item()
                epoch_samples += batch_size
                epoch_loss += loss.item() * batch_size

            total_loss += epoch_loss
            total_correct += epoch_correct
            total_samples += epoch_samples

        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        avg_acc  = total_correct / total_samples if total_samples > 0 else 0

        metrics = {
            'train_loss': avg_loss,
            'train_acc':  avg_acc,
            'n_samples':  self.n_samples
        }

        state_dict = copy.deepcopy(self.local_model.state_dict())

        # Local-FC: strip classifier params before returning to the server.
        # The server never receives classifier.* keys, so update_global_model
        # leaves the server-side FC at its random initialisation.  Clients
        # protect their local FC via _local_fc_param_names in
        # receive_global_model and evaluate_global_model.
        if self.use_local_fc and self._local_fc_param_names:
            state_dict = {
                k: v for k, v in state_dict.items()
                if k not in self._local_fc_param_names
            }

        return state_dict, metrics

    def validate_local(
        self,
        criterion: nn.Module,
        verbose: bool = False
    ) -> Dict[str, float]:
        """
        Validate on client's validation set using local running stats.
        """
        if self.local_model is None or self.val_loader is None:
            raise RuntimeError("Model or data not prepared")

        self.local_model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                outputs = self.local_model(inputs)
                loss = criterion(outputs, labels)

                _, predicted = outputs.max(1)
                batch_size = labels.size(0)
                correct += predicted.eq(labels).sum().item()
                total += batch_size
                total_loss += loss.item() * batch_size
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        from sklearn.metrics import f1_score
        val_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) if total else 0.0
        return {
            'val_loss': total_loss / total if total > 0 else 0,
            'val_acc':  correct / total if total > 0 else 0,
            'val_f1_macro': val_f1,
        }

    def evaluate_global_model(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        criterion: nn.Module,
        use_global_bn: Optional[bool] = None
    ) -> Dict[str, Any]:
        """
        Evaluate global model on client's test set.

        Performs a selective state-dict load that preserves any parameters
        that must remain local:

          - Local-FC (use_local_fc=True): classifier head kept intact so that
            the server's randomly-initialised FC never overwrites the client's
            locally-trained personalised head.

          - FedBN (use_fedbn=True): BN running statistics kept intact so the
            client's locally-adapted normalisation is not replaced by the
            server's stale 0/1/0 values.

        The `use_global_bn` argument from the server is respected as a
        secondary gate: if False it adds all BN keys to the skip set even when
        _bn_param_names is empty (fallback for fl_bn_mode='skip' without
        use_fedbn flag set on the client).

        Args:
            global_state_dict: State dictionary of global model
            criterion: Loss function
            use_global_bn: Server-side signal.  If None, defaults to
                           not self.use_fedbn.
        """
        if self.local_model is None or self.test_loader is None:
            raise RuntimeError("Model or data not prepared")

        use_global_bn = use_global_bn if use_global_bn is not None else (not self.use_fedbn)

        # Build skip set from cached sets (primary, type-safe).
        skip = self._build_skip_set()

        # Fallback: server signalled FedBN (bn_mode='skip') but
        # _bn_param_names is empty because use_fedbn was not set on this
        # client.  Protect BN-related keys by name-matching.
        if not use_global_bn and not self._bn_param_names:
            bn_suffixes = ('running_mean', 'running_var', 'num_batches_tracked',
                           '.weight', '.bias')
            skip |= {
                k for k in global_state_dict
                if any(k.endswith(s) and 'batchnorm' in k.lower()
                       for s in bn_suffixes)
            }

        self._selective_load(global_state_dict, skip)
        self.local_model.eval()

        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                outputs = self.local_model(inputs)
                loss = criterion(outputs, labels)

                _, predicted = outputs.max(1)
                batch_size = labels.size(0)
                correct += predicted.eq(labels).sum().item()
                total += batch_size
                total_loss += loss.item() * batch_size

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        from sklearn.metrics import f1_score
        client_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

        return {
            'test_loss':       total_loss / total if total > 0 else 0,
            'test_acc':        correct / total if total > 0 else 0,
            'test_f1_macro':   client_f1,
            'n_test_samples':  total,
            'predictions':     all_preds,
            'labels':          all_labels
        }

    def validate_global_model(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        criterion: nn.Module,
        use_global_bn: Optional[bool] = None
    ) -> Dict[str, float]:
        """
        Validate the AGGREGATED global model on this client's validation set.

        Identical selective-load semantics to evaluate_global_model (local BN and
        local-FC are preserved), but run on the val set. The server uses this for
        round selection so that the model being SELECTED (global shared weights +
        local BN) is the same model whose TEST metrics are reported — unlike
        validate_local, which measures the pre-aggregation locally-trained model.
        """
        if self.local_model is None or self.val_loader is None:
            raise RuntimeError("Model or data not prepared")

        use_global_bn = use_global_bn if use_global_bn is not None else (not self.use_fedbn)

        skip = self._build_skip_set()
        if not use_global_bn and not self._bn_param_names:
            bn_suffixes = ('running_mean', 'running_var', 'num_batches_tracked',
                           '.weight', '.bias')
            skip |= {
                k for k in global_state_dict
                if any(k.endswith(s) and 'batchnorm' in k.lower()
                       for s in bn_suffixes)
            }

        self._selective_load(global_state_dict, skip)
        self.local_model.eval()

        total_loss = 0.0
        correct = 0
        total = 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                outputs = self.local_model(inputs)
                loss = criterion(outputs, labels)
                _, predicted = outputs.max(1)
                batch_size = labels.size(0)
                correct += predicted.eq(labels).sum().item()
                total += batch_size
                total_loss += loss.item() * batch_size
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        from sklearn.metrics import f1_score
        val_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) if total else 0.0
        return {
            'val_loss': total_loss / total if total > 0 else 0,
            'val_acc':  correct / total if total > 0 else 0,
            'val_f1_macro': val_f1,
        }