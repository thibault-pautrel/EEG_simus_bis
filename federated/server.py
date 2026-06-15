# file: federated/server.py
"""
Federated Learning Server for EEG motor imagery classification.

FIXED VERSION: Addresses memory corruption issues that caused 'none_dealloc' crashes.
Changes:
1. Added gc import and explicit garbage collection after aggregation
2. Explicit cleanup of client_state_dicts and client_models after use
3. torch.cuda.empty_cache() calls to prevent GPU memory fragmentation

Coordinates federated training by:
1. Initializing and broadcasting global model
2. Collecting client updates each round
3. Aggregating updates using one of three strategies:
   - FedAvg: Average unconstrained parameters (state_dict based)
   - ProjAvg: Average orthogonal matrices + project (model based)
   - RLAvg: Tangent space averaging + retraction (model based)
4. Tracking global metrics across rounds

Client Creation Modes:
- 'subject': Non-IID partitioning by grouping subjects (default)
- 'iid': IID partitioning by pooling all data and distributing uniformly

BatchNorm Aggregation Modes (for FedAvg):
- 'skip': FedBN - keep BN local to each client
- 'simple': Simple arithmetic average of all BN params
- 'aggregate': Proper aggregation using law of total variance

For SPDNet with yetanotherspdnet:
- FedAvg operates on state_dicts (unconstrained parameters)
- ProjAvg/RLAvg require access to actual models to extract orthogonal matrices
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
    identify_stiefel_keys,
    projavg_aggregate_from_matrices,
    rlavg_aggregate_from_matrices
)
from federated.client import FLClient, DATASET_SAMPLING_RATES, DATASET_COV_SCALES
from data.data_utils import (
    load_moabb_dataset, 
    filter_binary_task,
    create_splits,
    RawEEGDataset,
    CovarianceDataset
)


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
        - 'fedavg': Average unconstrained parameters. Parametrization handles
                    projection during forward pass. Simple and efficient.
        - 'projavg': Extract orthogonal matrices, average, project to Stiefel.
                     Explicit manifold-aware aggregation.
        - 'rlavg': Lift to tangent space at global model, average, retract.
                   Riemannian first-order approximation to Fréchet mean.
    
    BatchNorm Modes (for FedAvg):
        - 'skip': FedBN - BN parameters stay local to each client
        - 'simple': Simple arithmetic average of all BN parameters
        - 'aggregate': Proper aggregation using law of total variance
    
    Args:
        global_model: Initial global model
        config: FLConfig with experiment parameters
        device: Torch device
        
    Attributes:
        global_model: Current global model
        global_state_dict: Current global model state
        round_history: Dictionary tracking metrics per round
        aggregation_strategy: One of 'fedavg', 'projavg', 'rlavg'
        bn_mode: One of 'skip', 'simple', 'aggregate'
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
        
        # BatchNorm aggregation mode (for FedAvg)
        self.bn_mode = getattr(config, 'fl_bn_mode', 'aggregate')
        
        # Determine if we need model-based aggregation
        # FedAvg: state_dict only (parametrization handles projection during forward pass)
        # ProjAvg/RLAvg: need actual models to extract orthogonal matrices (SPDNet only)
        self.needs_model_access = self.is_spdnet and self.aggregation_strategy in ['projavg', 'rlavg']
        
        # Log configuration
        print(f"[Server] Aggregation strategy: {self.aggregation_strategy}")
        print(f"[Server] BatchNorm mode: {self.bn_mode}")
        print(f"[Server] Model type: {'SPDNet' if self.is_spdnet else 'EEGNet'}")
        
        if self.is_spdnet:
            stiefel_keys = identify_stiefel_keys(self.global_state_dict)
            print(f"[Server] Identified {len(stiefel_keys)} Stiefel parameters:")
            for key in sorted(stiefel_keys):
                print(f"         - {key}")
            
            if self.aggregation_strategy == 'fedavg':
                print(f"[Server] FedAvg: weighted Euclidean averaging")
                print(f"         Stiefel (BiMap) weights re-projected with uf after averaging")
            elif self.aggregation_strategy == 'projavg':
                print(f"[Server] ProjAvg: Averaging orthogonal matrices + polar projection")
            elif self.aggregation_strategy == 'rlavg':
                print(f"[Server] RLAvg: Tangent space averaging + retraction")
        
        # Training history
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
            'avg_test_acc': [],
            'avg_test_f1': [],
            'std_test_loss': [],
            'std_test_acc': [],
            'std_test_f1': [],
            'per_client_test_acc': [],
            'per_client_test_f1': []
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
        
        FIXED: Now accepts pre-extracted Stiefel matrices instead of full models
        to prevent memory corruption with many clients.
        
        Args:
            client_state_dicts: List of state dictionaries from clients
            client_stiefel_matrices: Pre-extracted Stiefel matrices (for projavg/rlavg)
            client_weights: Optional weights for averaging
            
        Returns:
            Aggregated state dictionary
        """
        if self.aggregation_strategy == 'fedavg':
            # FedAvg: Simple state_dict averaging with configurable BN mode
            # For SPDNet, parametrization handles projection during forward pass
            return fedavg_aggregate(
                client_state_dicts, 
                client_weights, 
                bn_mode=self.bn_mode
            )
        
        elif self.aggregation_strategy == 'projavg':
            # ProjAvg: Extract orthogonal matrices, average, project
            if not self.is_spdnet:
                print("[Warning] ProjAvg is designed for SPDNet (Stiefel manifold). "
                      "Using FedAvg for EEGNet instead.")
                return fedavg_aggregate(
                    client_state_dicts, 
                    client_weights, 
                    bn_mode=self.bn_mode
                )
            if client_stiefel_matrices is None:
                raise ValueError("ProjAvg requires client_stiefel_matrices for SPDNet")
            # Use new aggregation function that accepts pre-extracted matrices
            skip_bn = (self.bn_mode == 'skip')
            return projavg_aggregate_from_matrices(
                client_stiefel_matrices, 
                client_state_dicts,
                self.global_model, 
                client_weights, 
                skip_bn=skip_bn
            )
        
        elif self.aggregation_strategy == 'rlavg':
            # RLAvg: Tangent space averaging with retraction
            if not self.is_spdnet:
                print("[Warning] RLAvg is designed for SPDNet (Stiefel manifold). "
                      "Using FedAvg for EEGNet instead.")
                return fedavg_aggregate(client_state_dicts, client_weights, bn_mode=self.bn_mode)
            if client_stiefel_matrices is None:
                raise ValueError("RLAvg requires client_stiefel_matrices for SPDNet")
            # Use new aggregation function that accepts pre-extracted matrices
            skip_bn = (self.bn_mode == 'skip')
            return rlavg_aggregate_from_matrices(
                client_stiefel_matrices,
                client_state_dicts, 
                self.global_model, 
                client_weights, 
                skip_bn=skip_bn
            )
        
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
        
        # Select participating clients (for partial participation)
        client_fraction = getattr(self.config, 'fl_client_fraction', 1.0)
        n_participating = max(1, int(len(clients) * client_fraction))
        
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
            
            # FIXED: Extract Stiefel matrices immediately instead of keeping full models
            # This is critical for preventing memory corruption with many clients (106+)
            if self.needs_model_access:
                from federated.aggregation import extract_stiefel_matrices_from_model
                client_stiefel_matrices.append(
                    extract_stiefel_matrices_from_model(client.local_model)
                )
                gc.collect()
            
            # Validation metrics
            val_metrics = client.validate_local(criterion, verbose=False)
            
            train_losses.append(train_metrics['train_loss'])
            train_accs.append(train_metrics['train_acc'])
            val_losses.append(val_metrics['val_loss'])
            val_accs.append(val_metrics['val_acc'])
            val_f1s.append(val_metrics.get('val_f1_macro', 0.0))
            
            if verbose:
                print(f"  [Client {client.client_id}] Train: loss={train_metrics['train_loss']:.4f}, "
                      f"acc={train_metrics['train_acc']:.4f} | "
                      f"Val: loss={val_metrics['val_loss']:.4f}, acc={val_metrics['val_acc']:.4f}")
        
        # 4. Aggregate updates
        # Paper-faithful RFedProj/RFedRL use uniform 1/k weights; FedAvg keeps
        # sample-size weights unless fl_weight_by_samples=True.
        if (self.aggregation_strategy in ('projavg', 'rlavg')
                and not getattr(self.config, 'fl_weight_by_samples', False)):
            agg_weights = [1.0] * len(client_state_dicts)
        else:
            agg_weights = client_weights
        aggregated_state = self.aggregate_updates(
            client_state_dicts,
            client_stiefel_matrices,
            agg_weights
        )
        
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
            test_metrics = client.evaluate_global_model(
                self.global_state_dict, 
                criterion,
                use_global_bn=(self.bn_mode != 'skip')  # Use local BN only for FedBN
            )
            
            test_losses.append(test_metrics['test_loss'])
            test_accs.append(test_metrics['test_acc'])
            test_f1s.append(test_metrics['test_f1_macro'])
            per_client_test_acc.append(test_metrics['test_acc'])
            per_client_test_f1.append(test_metrics['test_f1_macro'])
            
            all_preds.extend(test_metrics['predictions'])
            all_labels.extend(test_metrics['labels'])
        
        # Compute global F1 from all predictions
        from sklearn.metrics import f1_score
        global_test_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        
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
        avg_test_acc = np.mean(test_accs)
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
        self.round_history['avg_test_acc'].append(avg_test_acc)
        self.round_history['avg_test_f1'].append(global_test_f1)
        self.round_history['std_test_loss'].append(std_test_loss)
        self.round_history['std_test_acc'].append(std_test_acc)
        self.round_history['std_test_f1'].append(std_test_f1)
        self.round_history['per_client_test_acc'].append(per_client_test_acc)
        self.round_history['per_client_test_f1'].append(per_client_test_f1)
        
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
            'avg_test_acc': avg_test_acc,
            'avg_test_f1': global_test_f1,  # Global F1, not weighted avg
            'std_test_acc': std_test_acc,
            'std_test_f1': std_test_f1
        }
        
        if verbose:
            print(f"\n[Round {round_num}] Results:")
            print(f"         Avg Train Loss: {avg_train_loss:.4f}, Acc: {avg_train_acc:.4f} ± {std_train_acc:.4f}")
            print(f"         Avg Val Loss: {avg_val_loss:.4f}, Acc: {avg_val_acc:.4f} ± {std_val_acc:.4f}")
            print(f"         Avg Test Loss: {avg_test_loss:.4f}, Acc: {avg_test_acc:.4f} ± {std_test_acc:.4f}, "
                  f"F1 (global): {global_test_f1:.4f}")
        
        return round_metrics
    
    def get_best_round(self, metric: str = 'avg_test_acc') -> Tuple[int, float]:
        """Get the round with best performance."""
        if metric not in self.round_history or len(self.round_history[metric]) == 0:
            return 0, 0.0
        
        values = self.round_history[metric]
        
        if 'loss' in metric:
            best_idx = np.argmin(values)
        else:
            best_idx = np.argmax(values)
        
        return self.round_history['round'][best_idx], values[best_idx]

    def get_selected_round(self, select_metric: str = 'avg_val_f1',
                           report_metrics=('avg_test_acc', 'avg_test_f1')):
        """Pick the round by a VALIDATION metric; report that round's test metrics.

        Avoids selecting on the test set. Falls back to selecting on the first
        reported metric if `select_metric` was never logged.
        """
        from training.selection import select_best
        try:
            pos, _ = select_best(self.round_history, select_metric)
        except KeyError:
            pos, _ = select_best(self.round_history, report_metrics[0])
        rnd = self.round_history['round'][pos]
        return rnd, {m: self.round_history[m][pos] for m in report_metrics}
    
    def get_final_metrics(self) -> Dict[str, float]:
        """Get metrics from the final round."""
        if len(self.round_history['round']) == 0:
            return {}
        
        return {
            key: values[-1]
            for key, values in self.round_history.items()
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
    Create FL clients based on config's client mode.
    
    Dispatches to either:
    - create_fl_clients_by_subject (non-IID, default)
    - create_fl_clients_iid (IID baseline)
    
    Args:
        dataset_name: MOABB dataset name
        all_subjects: List of all subject IDs
        subjects_per_client: Number of subjects per client (for 'subject' mode)
        config: FLConfig with experiment parameters
        device: Torch device
        verbose: Whether to print progress
        
    Returns:
        List of FLClient instances
    """
    client_mode = getattr(config, 'fl_client_mode', 'subject')
    
    if client_mode == 'iid':
        # IID mode: pool all data and distribute uniformly
        n_clients = getattr(config, 'fl_n_clients', None)
        if n_clients is None:
            # Default to same number of clients as subject mode
            n_clients = math.ceil(len(all_subjects) / subjects_per_client)
            if verbose:
                print(f"[IID Mode] fl_n_clients not specified, defaulting to {n_clients} "
                      f"(same as subject mode with {subjects_per_client} subjects/client)")
        
        return create_fl_clients_iid(
            dataset_name=dataset_name,
            all_subjects=all_subjects,
            n_clients=n_clients,
            config=config,
            device=device,
            verbose=verbose
        )
    else:
        # Default: subject-based non-IID partitioning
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
    
    X_all, y_all, meta_all = load_moabb_dataset(
        dataset_name=dataset_name,
        subjects=all_subjects,
        resample=native_sfreq,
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
    val_size = getattr(config, 'fl_local_val_size', 0.1)
    test_size = getattr(config, 'fl_local_test_size', 0.15)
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
    use_fedbn = getattr(config, 'fl_bn_mode', 'aggregate') == 'skip'
    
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
        
        client = FLClient(
            client_id=client_id,
            subjects=subjects,
            dataset_name=dataset_name,
            config=config,
            device=device,
            use_fedbn=use_fedbn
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


def create_fl_clients_iid(
    dataset_name: str,
    all_subjects: List[int],
    n_clients: int,
    config: Any,  # FLConfig
    device: torch.device,
    verbose: bool = True
) -> List[FLClient]:
    """
    Create FL clients with IID data distribution (baseline).
    
    Pools all subjects' data, creates a global train/val/test split,
    then distributes samples uniformly across clients with stratification.
    
    This serves as a baseline to assess whether performance degradation
    in federated learning is due to client distribution shift (non-IID)
    or other factors like communication rounds, local epochs, etc.
    
    Args:
        dataset_name: MOABB dataset name
        all_subjects: List of all subject IDs
        n_clients: Number of clients to create
        config: FLConfig with experiment parameters
        device: Torch device
        verbose: Whether to print progress
        
    Returns:
        List of FLClient instances with IID data distribution
    """
    from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Creating {n_clients} FL clients (IID mode - baseline)")
        print(f"{'='*70}")
        print(f"  All subjects pooled: {all_subjects}")
    
    # Load ALL data once
    if verbose:
        print(f"\n[Data Loading] Loading all subjects at once...")
    
    native_sfreq = DATASET_SAMPLING_RATES[dataset_name]
    
    X_all, y_all, meta_all = load_moabb_dataset(
        dataset_name=dataset_name,
        subjects=all_subjects,
        resample=native_sfreq,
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
    val_size = getattr(config, 'fl_local_val_size', 0.1)
    test_size = getattr(config, 'fl_local_test_size', 0.15)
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
    
    if verbose:
        print(f"[Global Split] train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    
    # Get global split data
    X_train_global = X_all[train_idx]
    y_train_global = y_all[train_idx]
    X_val_global = X_all[val_idx]
    y_val_global = y_all[val_idx]
    X_test_global = X_all[test_idx]
    y_test_global = y_all[test_idx]
    
    # Distribute data IID across clients with stratification
    if verbose:
        print(f"\n[IID Distribution] Distributing samples uniformly to {n_clients} clients...")
    
    # Use different seed for IID distribution to be independent of data split
    iid_seed = data_split_seed + 1000
    rng = np.random.RandomState(iid_seed)
    
    # Assign each sample to a client (stratified by class)
    def distribute_iid_stratified(X, y, n_clients, rng):
        """Distribute samples IID across clients with stratification."""
        n_samples = len(y)
        
        # Create client assignments
        client_assignments = np.zeros(n_samples, dtype=int)
        
        # For each class, distribute samples uniformly
        unique_classes = np.unique(y)
        for cls in unique_classes:
            cls_indices = np.where(y == cls)[0]
            # Shuffle within class
            rng.shuffle(cls_indices)
            # Assign to clients in round-robin fashion
            for i, idx in enumerate(cls_indices):
                client_assignments[idx] = i % n_clients
        
        # Create lists of indices for each client
        client_indices = [[] for _ in range(n_clients)]
        for idx, client_id in enumerate(client_assignments):
            client_indices[client_id].append(idx)
        
        return client_indices
    
    train_client_indices = distribute_iid_stratified(X_train_global, y_train_global, n_clients, rng)
    val_client_indices = distribute_iid_stratified(X_val_global, y_val_global, n_clients, rng)
    test_client_indices = distribute_iid_stratified(X_test_global, y_test_global, n_clients, rng)
    
    # Determine FedBN mode from config
    use_fedbn = getattr(config, 'fl_bn_mode', 'aggregate') == 'skip'
    
    # Create clients
    clients = []
    for client_id in range(n_clients):
        # Get this client's data
        train_indices = train_client_indices[client_id]
        val_indices = val_client_indices[client_id]
        test_indices = test_client_indices[client_id]
        
        X_train = X_train_global[train_indices]
        y_train = y_train_global[train_indices]
        X_val = X_val_global[val_indices]
        y_val = y_val_global[val_indices]
        X_test = X_test_global[test_indices]
        y_test = y_test_global[test_indices]
        
        # Check class distribution
        train_class_dist = {c: np.sum(y_train == c) for c in np.unique(y_train_global)}
        
        if verbose:
            print(f"[Client {client_id}] IID partition: "
                  f"train={len(y_train)}, val={len(y_val)}, test={len(y_test)} | "
                  f"class dist: {train_class_dist}")
        
        # For IID mode, subjects list contains all subjects (data is pooled)
        # We mark it as 'iid' for clarity in logs
        client = FLClient(
            client_id=client_id,
            subjects=['iid_pooled'],  # Marker for IID mode
            dataset_name=dataset_name,
            config=config,
            device=device,
            use_fedbn=use_fedbn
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
        
        # Compute data balance statistics
        train_sizes = [c.n_samples for c in clients]
        test_sizes = [len(c.test_loader.dataset) for c in clients]
        
        print(f"\n{'='*70}")
        print(f"Created {len(clients)} clients (IID mode - baseline)")
        print(f"Total training samples: {total_train} (matches centralized)")
        print(f"Total test samples: {total_test} (matches centralized)")
        print(f"Training samples per client: {np.mean(train_sizes):.1f} ± {np.std(train_sizes):.1f}")
        print(f"Test samples per client: {np.mean(test_sizes):.1f} ± {np.std(test_sizes):.1f}")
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
    use_fedbn = getattr(config, 'fl_bn_mode', 'aggregate') == 'skip'
    clients = []
    for cid, cd in enumerate(client_splits):
        client = FLClient(
            client_id=cid, subjects=[f'synthetic_{cid}'],
            dataset_name=dataset_name, config=config, device=device,
            use_fedbn=use_fedbn,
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
