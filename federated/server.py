# file: federated/server.py
"""
Federated Learning Server for EEG motor imagery classification.

FIXED VERSION: Addresses memory corruption issues that caused 'none_dealloc' crashes.
Changes:
1. Added gc import and explicit garbage collection after aggregation
2. Explicit cleanup of client_state_dicts and client_models after use
3. torch.cuda.empty_cache() calls to prevent GPU memory fragmentation

METRIC FIX (test accuracy estimator):
- The PRIMARY reported test accuracy is now `global_test_acc`, a sample-pooled
  accuracy (correct/total over the union of all clients' test predictions).
  This matches the centralized estimator AND matches `global_test_f1`, which is
  already computed on the pooled predictions.
- The previous client-uniform mean (`avg_test_acc` = mean over clients of each
  client's accuracy) is retained as a SECONDARY pFL-style statistic. It weights
  every client equally regardless of test-set size, so it is NOT directly
  comparable to centralized accuracy when clients have unequal test sizes.

Coordinates federated training by:
1. Initializing and broadcasting global model
2. Collecting client updates each round
3. Aggregating updates using one of three strategies:
   - FedAvg: Average unconstrained parameters (state_dict based)
   - ProjAvg: Average orthogonal matrices + project (model based)
   - RLAvg: Tangent space averaging + retraction (model based)
4. Tracking global metrics across rounds

Clients are created by grouping subjects (create_fl_clients_by_subject); each
client holds the data of a fixed set of subjects, producing natural non-IID
heterogeneity.

BatchNorm parameters/buffers are never aggregated; they stay local to each
client (FedBN).

For SPDNet with yetanotherspdnet:
- fedavg averages state_dicts (BiMap weights left off-manifold — naive baseline)
- projavg/rlavg read the BiMap weights from the client models (Stiefel-aware)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Any, Optional
import copy
import numpy as np
from collections import OrderedDict
import math
import gc  # FIXED: Added for explicit garbage collection

# Handle imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from federated.aggregation import (
    fedavg_aggregate,
    projavg_aggregate,
    rlavg_aggregate,
    retavg_aggregate,
    identify_stiefel_keys,
    extract_stiefel_matrices_from_model,
    polar_projection,
)
from federated.client import FLClient, DATASET_SAMPLING_RATES
from data.data_utils import (
    load_moabb_dataset,
    filter_binary_task,
)




def _client_class(config):
    """DPFLClient when DP is on (privatised local steps), else plain FLClient."""
    if bool(getattr(config, "dp_enabled", False)):
        from federated.privacy.dp_client import DPFLClient
        return DPFLClient
    return FLClient


def compute_round_lr(
    base_lr: float,
    round_num: int,
    total_rounds: int,
    schedule: str = 'none',
    lr_min: float = 1e-4,
) -> float:
    """Compute the learning rate for a given federation round.

    Called once per round in run_round() and passed directly to
    client.train_local(learning_rate=...).  Because train_local()
    recreates the optimizer from scratch on every call, round-wise
    decay is exact — there is no stale Adam momentum to worry about.

    Args:
        base_lr:      Initial learning rate (config.learning_rate).
        round_num:    Current round, 1-indexed.
        total_rounds: Total rounds the server will execute
                      (fl_rounds + dp_warmup_rounds for DP runs).
        schedule:     Decay schedule:
                        'none'   — constant base_lr (default / backward-compat)
                        'cosine' — cosine annealing base_lr → lr_min over T rounds
                        'step'   — single step-down at 70 % of total_rounds
        lr_min:       Floor learning rate (used by 'cosine'; also the post-step
                      value for 'step' when step_factor < 1).

    Returns:
        Learning rate to use for this round (>= lr_min).

    Notes:
        • 'cosine': follows the standard formula
              lr = lr_min + (base_lr - lr_min) * 0.5 * (1 + cos(π * t))
          where t = (round_num - 1) / (total_rounds - 1) ∈ [0, 1].
          At round 1: lr = base_lr.  At round T: lr = lr_min.
          Recommended lr_min = 1e-4 (10 % of base_lr = 1e-3).

        • 'step': lr = base_lr for rounds < step_round, then
              lr = base_lr * 0.3   (a conservative × 0.3 decay).
          step_round defaults to int(0.7 * total_rounds), i.e. round 700
          for a 1000-round run — matching the observed best-round plateau
          in the PhysionetMI trajectory analysis.

        • For DP runs with warmup:
          Pass total_rounds = config.fl_rounds + config.dp_warmup_rounds
          so that the schedule covers both phases.  The warmup phase is
          < 10 % of total rounds for all datasets, so the lr is barely
          touched during warmup regardless of schedule.
    """
    if schedule == 'none' or total_rounds <= 1:
        return base_lr

    t = (round_num - 1) / max(total_rounds - 1, 1)   # ∈ [0.0, 1.0]

    if schedule == 'cosine':
        lr = lr_min + (base_lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * t))

    elif schedule == 'step':
        step_round = int(0.7 * total_rounds)          # round 700 for T=1000
        step_factor = 0.3                             # → 3e-4 from base 1e-3
        lr = base_lr if round_num < step_round else base_lr * step_factor

    else:
        raise ValueError(
            f"Unknown lr_schedule: {schedule!r}. "
            "Choose from: 'none', 'cosine', 'step'."
        )

    return max(lr, lr_min)


class FLServer:
    """
    Federated Learning Server.

    Manages the global model and coordinates with clients for federated training.

    Aggregation Strategies:
        - 'fedavg': Extrinsic Euclidean average of all (non-BN) parameters, with
                    NO Stiefel projection. For SPDNet the averaged BiMap weight
                    lies off the manifold (naive baseline). For EEGNet this is
                    plain FedAvg.
        - 'projavg': uf( average of client BiMap weights ) — RFedProj. SPDNet only.
        - 'rlavg':   retraction at W_t of the averaged tangent (lifting) — RFedRL.
                     First-order approximation to the Fréchet mean. SPDNet only.

    BatchNorm parameters/buffers are never aggregated; they stay local to each
    client (FedBN), so the server's global BN is never broadcast.

    Args:
        global_model: Initial global model
        config: FLConfig with experiment parameters
        device: Torch device

    Attributes:
        global_model: Current global model
        global_state_dict: Current global model state
        round_history: Dictionary tracking metrics per round
        aggregation_strategy: One of 'fedavg', 'projavg', 'rlavg'
    """

    def __init__(
        self,
        global_model: nn.Module,
        config: Any,  # FLConfig
        device: torch.device
    ):
        self.global_model = copy.deepcopy(global_model)
        self.global_model.to(device)
        self.global_state_dict = copy.deepcopy(self.global_model.state_dict())

        self.config = config
        self.device = device

        # Identify aggregation strategy
        self.aggregation_strategy = getattr(config, 'fl_aggregation', 'fedavg').lower()
        self.is_spdnet = config.model_type.lower() == 'spdnet'

        # projavg / rlavg / retavg need the actual client models to read the BiMap
        # weights; fedavg works on state dicts alone.  retavg (PriRFed RetAvg) also
        # needs the base point W_t, exactly like rlavg.
        self.needs_model_access = self.is_spdnet and self.aggregation_strategy in ['projavg', 'rlavg', 'retavg']

        # Log configuration
        print(f"[Server] Aggregation strategy: {self.aggregation_strategy}")
        print(f"[Server] Model type: {'SPDNet' if self.is_spdnet else 'EEGNet'}")
        print(f"[Server] BatchNorm: kept local to each client (FedBN, never aggregated)")

        if self.is_spdnet:
            stiefel_keys = identify_stiefel_keys(self.global_state_dict)
            print(f"[Server] Identified {len(stiefel_keys)} Stiefel parameters:")
            for key in sorted(stiefel_keys):
                print(f"         - {key}")

            if self.aggregation_strategy == 'fedavg':
                print(f"[Server] FedAvg: extrinsic Euclidean average, NO Stiefel projection")
                print(f"         (BiMap weights left off-manifold — naive baseline)")
            elif self.aggregation_strategy == 'projavg':
                print(f"[Server] ProjAvg: uf( average of BiMap weights )  [RFedProj]")
            elif self.aggregation_strategy == 'rlavg':
                print(f"[Server] RLAvg: retraction at W_t of averaged tangent  [RFedRL]")
            elif self.aggregation_strategy == 'retavg':
                print(f"[Server] RetAvg: retraction of averaged INVERSE-retractions  "
                      f"[PriRFed baseline, Huang et al. 2026 Eq. 8]")

        # Training history.
        # Test-accuracy keys:
        #   'global_test_acc' — PRIMARY. Sample-pooled accuracy over all clients'
        #                       test predictions; matches centralized + pooled F1.
        #   'avg_test_acc'    — SECONDARY. Client-uniform mean of per-client
        #                       accuracies (pFL-style; not comparable to
        #                       centralized when client test sizes differ).
        self.round_history = {
            'round': [],
            'current_lr': [],           # effective lr used this round (after decay)
            'avg_train_loss': [],
            'avg_train_acc': [],
            'std_train_loss': [],
            'std_train_acc': [],
            'avg_val_loss': [],
            'avg_val_acc': [],
            'avg_val_f1': [],
            'std_val_loss': [],
            'std_val_acc': [],
            'std_val_f1': [],
            'avg_test_loss': [],
            'avg_test_acc': [],          # client-uniform mean (secondary; pFL-style)
            'global_test_acc': [],       # sample-pooled accuracy (PRIMARY; matches centralized)
            'avg_test_f1': [],
            'std_test_loss': [],
            'std_test_acc': [],
            'std_test_f1': [],
            'per_client_test_acc': [],
            'per_client_test_f1': [],
            'agg_seconds': [],          # per-aggregation wall-clock (sub-task 3)
            # --- stability / geometry diagnostics (see _geometry_diagnostics) ------
            'proj_defect': [],          # ||mean(W_i) - Pi(mean(W_i))||_F : trunk dispersion
            'client_disp': [],          # mean pairwise chordal Grassmann distance
            'head_norm': [],            # ||W_classifier||_F of the aggregated model
        }

    def get_global_state(self) -> Dict[str, torch.Tensor]:
        """Get current global model state dictionary."""
        return copy.deepcopy(self.global_state_dict)

    def broadcast_global_model(self, clients: List[FLClient]):
        """Broadcast global model to all clients."""
        for client in clients:
            client.receive_global_model(self.global_state_dict)

    def aggregate_updates(
        self,
        client_state_dicts: List[Dict[str, torch.Tensor]],
        client_stiefel_matrices: Optional[List[Dict[str, torch.Tensor]]],
        client_weights: Optional[List[float]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client updates using the configured strategy.

        projavg/rlavg receive pre-extracted Stiefel matrices (full client models
        are not retained, to keep memory bounded with many clients). BatchNorm is
        excluded by every strategy (kept local — FedBN).

        Args:
            client_state_dicts: List of client state dictionaries
            client_stiefel_matrices: Pre-extracted BiMap weights (projavg/rlavg only)
            client_weights: Optional averaging weights

        Returns:
            Aggregated state dictionary (BN keys omitted)
        """
        if self.aggregation_strategy == 'fedavg':
            # Extrinsic Euclidean average, no Stiefel projection (SPDNet baseline);
            # plain FedAvg for EEGNet. BN excluded.
            return fedavg_aggregate(client_state_dicts, client_weights)

        elif self.aggregation_strategy == 'projavg':
            if not self.is_spdnet:
                print("[Warning] projavg is SPDNet-only (Stiefel manifold); "
                      "falling back to fedavg for EEGNet.")
                return fedavg_aggregate(client_state_dicts, client_weights)
            if client_stiefel_matrices is None:
                raise ValueError("projavg requires client_stiefel_matrices for SPDNet")
            return projavg_aggregate(
                client_stiefel_matrices, client_state_dicts, client_weights)

        elif self.aggregation_strategy == 'rlavg':
            if not self.is_spdnet:
                print("[Warning] rlavg is SPDNet-only (Stiefel manifold); "
                      "falling back to fedavg for EEGNet.")
                return fedavg_aggregate(client_state_dicts, client_weights)
            if client_stiefel_matrices is None:
                raise ValueError("rlavg requires client_stiefel_matrices for SPDNet")
            return rlavg_aggregate(
                client_stiefel_matrices, client_state_dicts,
                self.global_model, client_weights)

        elif self.aggregation_strategy == 'retavg':
            # PriRFed RetAvg (Huang et al. 2026, Eq. 8): retraction of the averaged
            # inverse-retractions.  COMPARISON BASELINE; Stiefel-only.
            if not self.is_spdnet:
                print("[Warning] retavg is SPDNet-only (Stiefel manifold); "
                      "falling back to fedavg for EEGNet "
                      "(on the flat manifold RetAvg == FedAvg anyway).")
                return fedavg_aggregate(client_state_dicts, client_weights)
            if client_stiefel_matrices is None:
                raise ValueError("retavg requires client_stiefel_matrices for SPDNet")
            return retavg_aggregate(
                client_stiefel_matrices, client_state_dicts,
                self.global_model, client_weights)

        else:
            raise ValueError(f"Unknown aggregation strategy: {self.aggregation_strategy}")

    def update_global_model(self, aggregated_state: Dict[str, torch.Tensor]):
        """Update global model with aggregated state (FedBN: preserve server BN)."""
        # Get current state to preserve BN parameters not in aggregated_state
        current_state = self.global_model.state_dict()

        # Update only keys present in aggregated state
        for key in aggregated_state:
            current_state[key] = copy.deepcopy(aggregated_state[key])

        self.global_state_dict = current_state
        self.global_model.load_state_dict(self.global_state_dict)

    # ---------------------------------------------------------------- #
    #  Stability / geometry diagnostics
    # ---------------------------------------------------------------- #
    @staticmethod
    def _geometry_diagnostics(client_stiefel_matrices) -> Dict[str, float]:
        """Two cheap per-round scalars that separate the failure modes of DP training.

        proj_defect   || mean_i(W_i) - Pi(mean_i(W_i)) ||_F.
            How far the EXTRINSIC mean of the client frames sits from the manifold.
            It is exactly 0 iff the clients agree, and grows with their dispersion, so
            it is a direct, gauge-free measure of inter-client TRUNK drift. This is the
            quantity to watch: the protocol deliberately drops the SCAFFOLD-style
            control variate (for modularity + partial participation), so NOTHING
            cancels client drift. Under a joint clip the trunk is noise-dominated and
            barely moves, so drift never bites; once per-block clipping gives the trunk
            real SNR, it can.

        client_disp   mean_{i<j} || W_i W_i^T - W_j W_j^T ||_F  (chordal Grassmann).
            Uses the PROJECTORS, not the frames. W and WQ (Q orthogonal) span the same
            subspace and give the same model, so a frame-space distance
            ||W_i - W_j|| would measure GAUGE, not disagreement.

        Reading them: head_norm (below) growing monotonically -> the head is diffusing
        (set spdnet_classifier_max_norm). proj_defect / client_disp growing while the
        joint-clip arm stays flat -> the trunk now moves enough for client drift to
        bite, which is a RESULT, not a bug.
        """
        diag: Dict[str, float] = {}
        if not client_stiefel_matrices:
            return diag
        defects, disps = [], []
        for name in client_stiefel_matrices[0]:
            Ws = [m[name].detach().float() for m in client_stiefel_matrices]
            Wbar = torch.stack(Ws).mean(0)
            defects.append(float(torch.linalg.norm(Wbar - polar_projection(Wbar))))
            k = len(Ws)
            if k > 1:
                Ps = [W @ W.T for W in Ws]            # subspace projectors (gauge-free)
                dd = [float(torch.linalg.norm(Ps[i] - Ps[j]))
                      for i in range(k) for j in range(i + 1, k)]
                disps.append(sum(dd) / len(dd))
        if defects:
            diag['proj_defect'] = float(np.mean(defects))
        if disps:
            diag['client_disp'] = float(np.mean(disps))
        return diag

    def _head_norm(self) -> Optional[float]:
        """||W_classifier||_F of the AGGREGATED global model.

        Monotone growth under DP == the head is performing a random walk: its gradient
        is noise-dominated, Adam is scale-free, and (for SPDNet) nothing bounded it
        until spdnet_classifier_max_norm was added. That is the mechanism behind an
        early peak followed by a slow collapse to chance.
        """
        with torch.no_grad():
            for name, p in self.global_model.named_parameters():
                if name.endswith('classifier.weight'):
                    return float(torch.linalg.norm(p.detach().float()))
        return None

    def run_round(
        self,
        round_num: int,
        clients: List[FLClient],
        criterion: nn.Module,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Execute one round of federated training.

        FIXED VERSION: Includes explicit memory cleanup to prevent corruption.

        Steps:
        1. Broadcast global model to participating clients
        2. Each client performs local training
        3. Collect client updates
        4. Aggregate updates
        5. Clean up intermediate data (FIXED)
        6. Update global model
        7. Evaluate on client test sets

        Args:
            round_num: Current round number
            clients: List of FL clients
            criterion: Loss function
            verbose: Whether to print progress

        Returns:
            Dictionary of round metrics
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"ROUND {round_num}/{self.config.fl_rounds}")
            print(f"{'='*70}")

        # Select participating clients (for partial participation).
        # CEIL (not int/floor): "round up" so a fraction lands on the intended
        # ceiling of clients. E.g. 3 clients x 0.5 -> ceil(1.5)=2 (not floor=1);
        # 7 x 0.5 -> 4; 5 x 0.8 -> 4. Under the HBC threat model participation is
        # visible to the server, so this brings NO subsampling amplification --
        # it is a utility/systems choice only, and the DP baseline and DP runs
        # MUST use the same rule so the participation count matches per round.
        # At fraction=1.0, ceil(n)=n, so full-participation runs are unchanged.
        client_fraction = getattr(self.config, 'fl_client_fraction', 1.0)
        n_participating = max(1, math.ceil(len(clients) * client_fraction))

        if n_participating < len(clients):
            participating_indices = np.random.choice(
                len(clients), n_participating, replace=False
            )
            participating_clients = [clients[i] for i in participating_indices]
            if verbose:
                print(f"[Round {round_num}] Participating clients: {participating_indices.tolist()}")
        else:
            participating_clients = clients

        # 1. Broadcast global model
        self.broadcast_global_model(participating_clients)

        # 2 & 3. Local training and collecting updates
        client_state_dicts = []
        # FIX FOR 106+ CLIENTS: Extract Stiefel matrices immediately instead of
        # storing full model copies. This prevents 'none_dealloc' memory corruption.
        client_stiefel_matrices = [] if self.needs_model_access else None
        client_weights = []

        train_losses = []
        train_accs = []
        val_losses = []
        val_accs = []
        val_f1s = []

        # Compute effective learning rate for this round.
        # train_local() recreates Adam from scratch each call, so passing a
        # different lr each round is exact — no stale momentum to worry about.
        _base_lr      = self.config.learning_rate
        _schedule     = getattr(self.config, 'lr_schedule', 'none')
        _lr_min       = getattr(self.config, 'lr_min', 1e-4)
        _total_rounds = (self.config.fl_rounds
                         + getattr(self.config, 'dp_warmup_rounds', 0))
        current_lr = compute_round_lr(
            base_lr=_base_lr,
            round_num=round_num,
            total_rounds=_total_rounds,
            schedule=_schedule,
            lr_min=_lr_min,
        )

        for client in participating_clients:
            # Local training
            state_dict, train_metrics = client.train_local(
                n_epochs=self.config.fl_local_epochs,
                criterion=criterion,
                learning_rate=current_lr,
                is_spdnet=self.is_spdnet,
                apply_constraints=True,
                verbose=False
            )

            # Collect state dict (already a copy from train_local)
            client_state_dicts.append(state_dict)
            client_weights.append(client.n_samples)

            # Extract BiMap weights immediately rather than retaining full client
            # models (keeps memory bounded with many clients).
            if self.needs_model_access:
                client_stiefel_matrices.append(
                    extract_stiefel_matrices_from_model(client.local_model)
                )
                gc.collect()

            train_losses.append(train_metrics['train_loss'])
            train_accs.append(train_metrics['train_acc'])

            if verbose:
                print(f"  [Client {client.client_id}] Train: loss={train_metrics['train_loss']:.4f}, "
                      f"acc={train_metrics['train_acc']:.4f}")

        # 4. Aggregate updates
        # Single global weighting switch, applied IDENTICALLY to all three
        # aggregation strategies so the comparison isolates the aggregation
        # geometry (extrinsic average / projavg / rlavg) rather than the
        # weighting scheme:
        #   fl_weight_by_samples=False -> uniform 1/k for ALL strategies
        #   fl_weight_by_samples=True  -> sample-size weights for ALL strategies
        if getattr(self.config, 'fl_weight_by_samples', False):
            agg_weights = client_weights
        else:
            agg_weights = [1.0] * len(client_state_dicts)
        # Per-aggregation wall-clock (sub-task 3): isolates the cost of the
        # aggregation rule itself (e.g. RetAvg's inverse polar retraction vs the
        # projection-only ProjAvg/RLAvg), separable from the rest of the round.
        import time as _time
        _agg_t0 = _time.perf_counter()
        aggregated_state = self.aggregate_updates(
            client_state_dicts,
            client_stiefel_matrices,
            agg_weights
        )
        agg_seconds = _time.perf_counter() - _agg_t0

        # Geometry diagnostics MUST be taken here: client_stiefel_matrices is deleted
        # in the cleanup immediately below.
        diag = self._geometry_diagnostics(client_stiefel_matrices)

        # FIXED: Explicit cleanup to prevent memory corruption
        # This is critical for long-running experiments with many clients
        del client_state_dicts
        del client_weights
        if client_stiefel_matrices is not None:
            del client_stiefel_matrices
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 5. Update global model
        self.update_global_model(aggregated_state)

        # Head norm is read off the AGGREGATED model, so it must come after the update.
        _hn = self._head_norm()
        if _hn is not None:
            diag['head_norm'] = _hn

        # FIXED: Clean up aggregated state after updating
        del aggregated_state
        gc.collect()

        # 6. Evaluate global model on all clients' test sets
        test_losses = []
        test_accs = []
        test_f1s = []
        all_preds = []
        all_labels = []
        per_client_test_acc = []
        per_client_test_f1 = []

        for client in clients:  # Evaluate on ALL clients, not just participating
            # Validation + test of the SAME aggregated global model (global shared
            # weights + each client's local BN). Selection uses avg_val_acc from
            # this pass, so the selected model is exactly the one we report on test.
            val_metrics = client.validate_global_model(
                self.global_state_dict, criterion, use_global_bn=False
            )
            test_metrics = client.evaluate_global_model(
                self.global_state_dict,
                criterion,
                use_global_bn=False  # BN is always local (FedBN)
            )

            val_losses.append(val_metrics['val_loss'])
            val_accs.append(val_metrics['val_acc'])
            val_f1s.append(val_metrics['val_f1_macro'])

            test_losses.append(test_metrics['test_loss'])
            test_accs.append(test_metrics['test_acc'])
            test_f1s.append(test_metrics['test_f1_macro'])
            per_client_test_acc.append(test_metrics['test_acc'])
            per_client_test_f1.append(test_metrics['test_f1_macro'])

            all_preds.extend(test_metrics['predictions'])
            all_labels.extend(test_metrics['labels'])

        # ------------------------------------------------------------------ #
        # Pooled (sample-weighted) test metrics over ALL clients' predictions.
        #
        # These are the estimators that match centralized training (correct /
        # total over the pooled test set) and match each other (accuracy and
        # macro-F1 computed on the SAME pooled population). They are the values
        # to report and to use for round selection / paper tables.
        #
        # `avg_test_acc` below is a client-UNIFORM mean (each client weighted
        # 1/k regardless of test size); it is kept only as a secondary pFL-style
        # statistic and is NOT comparable to centralized accuracy when client
        # test sizes differ.
        # ------------------------------------------------------------------ #
        from sklearn.metrics import f1_score, accuracy_score
        global_test_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        global_test_acc = accuracy_score(all_labels, all_preds)

        # Compute aggregated metrics
        avg_train_loss = np.mean(train_losses)
        avg_train_acc = np.mean(train_accs)
        std_train_loss = np.std(train_losses)
        std_train_acc = np.std(train_accs)

        avg_val_loss = np.mean(val_losses)
        avg_val_acc = np.mean(val_accs)
        avg_val_f1 = float(np.mean(val_f1s))
        std_val_loss = np.std(val_losses)
        std_val_acc = np.std(val_accs)
        std_val_f1 = float(np.std(val_f1s))

        avg_test_loss = np.mean(test_losses)
        avg_test_acc = np.mean(test_accs)        # client-uniform mean (secondary)
        std_test_loss = np.std(test_losses)
        std_test_acc = np.std(test_accs)
        std_test_f1 = np.std(test_f1s)

        # Update history
        self.round_history['round'].append(round_num)
        self.round_history['current_lr'].append(current_lr)
        self.round_history['avg_train_loss'].append(avg_train_loss)
        self.round_history['avg_train_acc'].append(avg_train_acc)
        self.round_history['std_train_loss'].append(std_train_loss)
        self.round_history['std_train_acc'].append(std_train_acc)
        self.round_history['avg_val_loss'].append(avg_val_loss)
        self.round_history['avg_val_acc'].append(avg_val_acc)
        self.round_history['avg_val_f1'].append(avg_val_f1)
        self.round_history['std_val_loss'].append(std_val_loss)
        self.round_history['std_val_acc'].append(std_val_acc)
        self.round_history['std_val_f1'].append(std_val_f1)
        self.round_history['avg_test_loss'].append(avg_test_loss)
        self.round_history['avg_test_acc'].append(avg_test_acc)          # client-mean (secondary)
        self.round_history['global_test_acc'].append(global_test_acc)    # pooled (primary)
        self.round_history['avg_test_f1'].append(global_test_f1)
        self.round_history['std_test_loss'].append(std_test_loss)
        self.round_history['std_test_acc'].append(std_test_acc)
        self.round_history['std_test_f1'].append(std_test_f1)
        self.round_history['per_client_test_acc'].append(per_client_test_acc)
        self.round_history['per_client_test_f1'].append(per_client_test_f1)
        self.round_history['agg_seconds'].append(agg_seconds)
        for _k, _v in diag.items():
            self.round_history.setdefault(_k, []).append(_v)

        round_metrics = {
            'round': round_num,
            'avg_train_loss': avg_train_loss,
            'avg_train_acc': avg_train_acc,
            'std_train_acc': std_train_acc,
            'avg_val_loss': avg_val_loss,
            'avg_val_acc': avg_val_acc,
            'avg_val_f1': avg_val_f1,
            'std_val_acc': std_val_acc,
            'avg_test_loss': avg_test_loss,
            'avg_test_acc': avg_test_acc,            # client-mean (secondary)
            'global_test_acc': global_test_acc,      # pooled, matches centralized (primary)
            'avg_test_f1': global_test_f1,           # macro-F1 over pooled preds
            'std_test_acc': std_test_acc,
            'std_test_f1': std_test_f1,
            'agg_seconds': agg_seconds,              # per-aggregation wall-clock
        }
        round_metrics.update(diag)                   # proj_defect / client_disp / head_norm

        if verbose:
            print(f"\n[Round {round_num}] Results:")
            print(f"         Avg Train Loss: {avg_train_loss:.4f}, Acc: {avg_train_acc:.4f} ± {std_train_acc:.4f}")
            print(f"         Avg Val Loss: {avg_val_loss:.4f}, Acc: {avg_val_acc:.4f} ± {std_val_acc:.4f}")
            print(f"         Test (pooled): Acc {global_test_acc:.4f}, F1 {global_test_f1:.4f}  |  "
                  f"per-client Acc {avg_test_acc:.4f} ± {std_test_acc:.4f}")
            if diag:
                print("         Diag: " + "  ".join(f"{k}={v:.4g}"
                                                    for k, v in sorted(diag.items())))

        return round_metrics

    def get_selected_round(self, select_metric: str = 'avg_val_acc',
                           report_metrics=('global_test_acc', 'avg_test_f1')):
        """Pick the round by a VALIDATION metric; report that round's test metrics.

        Avoids selecting on the test set. The default reported test accuracy is
        the sample-pooled 'global_test_acc' (comparable to centralized). Falls
        back to selecting on the first reported metric if `select_metric` was
        never logged.
        """
        from training.selection import select_best
        try:
            pos, _ = select_best(self.round_history, select_metric)
        except KeyError:
            pos, _ = select_best(self.round_history, report_metrics[0])
        rnd = self.round_history['round'][pos]
        return rnd, {m: self.round_history[m][pos] for m in report_metrics}

    def get_final_metrics(self) -> Dict[str, float]:
        """Get metrics from the final round.

        Skips EMPTY history keys: the geometry diagnostics ('proj_defect',
        'client_disp') are only populated for Stiefel aggregations, so they stay empty
        for EEGNet/fedavg and taking values[-1] on them would raise IndexError.
        """
        if len(self.round_history['round']) == 0:
            return {}

        return {
            key: values[-1]
            for key, values in self.round_history.items()
            if values
        }

    def save_global_model(self, path: str):
        """Save global model state."""
        torch.save({
            'model_state_dict': self.global_state_dict,
            'round_history': self.round_history,
            'config_hash': getattr(self.config, 'config_hash', None)
        }, path)
        print(f"[Server] Global model saved to: {path}")

    def load_global_model(self, path: str):
        """Load global model state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.global_state_dict = checkpoint['model_state_dict']
        self.global_model.load_state_dict(self.global_state_dict)

        if 'round_history' in checkpoint:
            self.round_history = checkpoint['round_history']

        print(f"[Server] Global model loaded from: {path}")


# ============================================================================
#                      CLIENT CREATION FUNCTIONS
# ============================================================================

def create_fl_clients(
    dataset_name: str,
    all_subjects: List[int],
    subjects_per_client: int,
    config: Any,  # FLConfig
    device: torch.device,
    verbose: bool = True
) -> List[FLClient]:
    """
    Create FL clients by grouping subjects (the only supported partitioning).

    Thin wrapper around create_fl_clients_by_subject, kept so callers don't
    change.

    Args:
        dataset_name: MOABB dataset name
        all_subjects: List of all subject IDs
        subjects_per_client: Number of subjects per client
        config: FLConfig with experiment parameters
        device: Torch device
        verbose: Whether to print progress

    Returns:
        List of FLClient instances
    """
    return create_fl_clients_by_subject(
        dataset_name=dataset_name,
        all_subjects=all_subjects,
        subjects_per_client=subjects_per_client,
        config=config,
        device=device,
        verbose=verbose
    )


def create_fl_clients_by_subject(
    dataset_name: str,
    all_subjects: List[int],
    subjects_per_client: int,
    config: Any,  # FLConfig
    device: torch.device,
    verbose: bool = True
) -> List[FLClient]:
    """
    Create FL clients by grouping subjects (non-IID partitioning).

    Each client gets data from specific subjects, creating natural
    heterogeneity due to inter-subject variability in EEG signals.

    Uses the SAME global train/val/test split as centralized training,
    then distributes samples to clients based on subject membership.

    Args:
        dataset_name: MOABB dataset name
        all_subjects: List of all subject IDs
        subjects_per_client: Number of subjects per client
        config: FLConfig with experiment parameters
        device: Torch device
        verbose: Whether to print progress

    Returns:
        List of FLClient instances
    """
    from federated.fl_config import create_client_subject_mapping
    from sklearn.model_selection import train_test_split

    # Create client-subject mapping
    client_subjects = create_client_subject_mapping(all_subjects, subjects_per_client)

    if verbose:
        print(f"\n{'='*70}")
        print(f"Creating {len(client_subjects)} FL clients (subject mode - non-IID)")
        print(f"{'='*70}")
        for i, subjects in enumerate(client_subjects):
            print(f"  Client {i}: subjects {subjects}")

    # Load ALL data once
    if verbose:
        print(f"\n[Data Loading] Loading all subjects at once...")

    native_sfreq = DATASET_SAMPLING_RATES[dataset_name]
    from data.data_utils import resolve_resample
    target_sfreq = resolve_resample(getattr(config, 'resample', None), native_sfreq)
    if target_sfreq != native_sfreq and verbose:
        print(f"[Data Loading] Resampling: {native_sfreq} Hz (native) -> {target_sfreq} Hz")

    X_all, y_all, meta_all = load_moabb_dataset(
        dataset_name=dataset_name,
        subjects=all_subjects,
        resample=target_sfreq,
        fmin=8.0,
        fmax=32.0,
        verbose=verbose
    )

    # Filter for task
    task = getattr(config, 'task', 'all_classes')
    X_all, y_all, meta_all = filter_binary_task(
        X=X_all, y=y_all, meta=meta_all,
        task=task,
        dataset_name=dataset_name,
        verbose=verbose
    )

    if verbose:
        print(f"[Data Loading] Total loaded: {X_all.shape[0]} samples")

    # Create ONE global split (same as centralized)
    # Use the SAME split-size fields as centralized (utils.config: val_size /
    # test_size) so the FL global split is identical to the centralized split
    # for a given data_split_seed — this is what makes the comparison fair.
    val_size = getattr(config, 'val_size', 0.1)
    test_size = getattr(config, 'test_size', 0.15)
    data_split_seed = getattr(config, 'data_split_seed', 42)

    if verbose:
        print(f"\n[Data Split] Creating GLOBAL split with seed={data_split_seed}")
        print(f"[Data Split] This matches centralized training split!")

    indices = np.arange(len(y_all))

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=data_split_seed,
        stratify=y_all
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size / (1 - test_size),
        random_state=data_split_seed,
        stratify=y_all[train_val_idx]
    )

    train_idx_set = set(train_idx)
    val_idx_set = set(val_idx)
    test_idx_set = set(test_idx)

    if verbose:
        print(f"[Global Split] train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
        print(f"[Global Split] Distributing to {len(client_subjects)} clients by subject...")

    meta_all_reset = meta_all.reset_index(drop=True)

    # Determine FedBN mode from config
    use_fedbn = True  # BN always kept local (FedBN); never aggregated
    # Personalized classifier head: when True, the FC head stays strictly local
    # (never aggregated); only BiMap/conv weights are communicated.
    use_local_fc = bool(getattr(config, 'fl_local_fc', False))

    # Distribute split data to clients by subject
    clients = []
    for client_id, subjects in enumerate(client_subjects):
        client_mask = meta_all_reset['subject'].isin(subjects)
        client_indices = meta_all_reset[client_mask].index.tolist()

        client_train_idx = [i for i in client_indices if i in train_idx_set]
        client_val_idx = [i for i in client_indices if i in val_idx_set]
        client_test_idx = [i for i in client_indices if i in test_idx_set]

        X_train = X_all[client_train_idx]
        y_train = y_all[client_train_idx]
        X_val = X_all[client_val_idx]
        y_val = y_all[client_val_idx]
        X_test = X_all[client_test_idx]
        y_test = y_all[client_test_idx]

        if verbose:
            print(f"[Client {client_id}] Subjects {subjects}: "
                  f"train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")

        client = _client_class(config)(
            client_id=client_id,
            subjects=subjects,
            dataset_name=dataset_name,
            config=config,
            device=device,
            use_fedbn=use_fedbn,
            use_local_fc=use_local_fc
        )

        client.prepare_data_from_splits(
            X_train, y_train,
            X_val, y_val,
            X_test, y_test,
            verbose=False
        )
        clients.append(client)

    if verbose:
        total_train = sum(c.n_samples for c in clients)
        total_test = sum(len(c.test_loader.dataset) for c in clients)
        print(f"\n{'='*70}")
        print(f"Created {len(clients)} clients (subject mode - non-IID)")
        print(f"Total training samples: {total_train} (matches centralized)")
        print(f"Total test samples: {total_test} (matches centralized)")
        print(f"FedBN mode: {use_fedbn}")
        print(f"{'='*70}")

    return clients


def create_fl_clients_synthetic(
    client_splits,                 # list of dicts: X_train,y_train,X_val,... (SPD, (N,d,d))
    config,                        # FLConfig with data_type='spd'
    device,
    dataset_name: str = 'synthetic',
    verbose: bool = True,
):
    """Build FL clients from pre-generated synthetic SPD splits (data.synthetic).

    Uses the SAME FLClient / aggregation stack as the real-EEG path; only data
    ingestion differs (precomputed SPD via build_dataset(kind='spd')).
    """
    use_fedbn = True  # BN always kept local (FedBN); never aggregated
    use_local_fc = bool(getattr(config, 'fl_local_fc', False))
    clients = []
    for cid, cd in enumerate(client_splits):
        client = _client_class(config)(
            client_id=cid, subjects=[f'synthetic_{cid}'],
            dataset_name=dataset_name, config=config, device=device,
            use_fedbn=use_fedbn,
            use_local_fc=use_local_fc,
        )
        client.prepare_data_from_splits(
            cd['X_train'], cd['y_train'],
            cd['X_val'],   cd['y_val'],
            cd['X_test'],  cd['y_test'],
            verbose=verbose,
        )
        clients.append(client)
    if verbose:
        print(f"Created {len(clients)} synthetic-SPD clients (data_type=spd, fedbn={use_fedbn})")
    return clients