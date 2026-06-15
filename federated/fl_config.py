# file: federated/fl_config.py
"""
Federated Learning configuration for EEG motor imagery experiments.
Extends ExperimentConfig with FL-specific parameters.

NEW: Supports two client creation modes:
- 'subject': Non-IID partitioning by grouping subjects (default)
- 'iid': IID partitioning by pooling all data and distributing uniformly
"""

from dataclasses import dataclass, field
from typing import List, Optional, Literal
import os
import json
import hashlib

# Import base config
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import ExperimentConfig


@dataclass
class FLConfig(ExperimentConfig):
    """
    Configuration class for Federated Learning experiments.
    
    Extends ExperimentConfig with FL-specific parameters for:
    - Client creation mode (subject-based vs IID)
    - Client creation (subjects per client or number of clients)
    - Communication rounds
    - Local training epochs
    - Aggregation strategy
    - BatchNorm aggregation mode
    
    Client Modes:
        - 'subject': Each client gets data from specific subjects (non-IID).
                     Number of clients = ceil(n_subjects / fl_subjects_per_client)
        - 'iid': Pool all data and distribute uniformly across clients.
                 Number of clients = fl_n_clients (must be specified)
                 Useful as a baseline to assess impact of client heterogeneity.
    
    Example:
        >>> # Non-IID: clients grouped by subjects
        >>> config = FLConfig(
        ...     experiment_name='fl_eegnet_noniid',
        ...     model_type='EEGNet',
        ...     fl_client_mode='subject',
        ...     fl_subjects_per_client=5,
        ...     fl_rounds=50,
        ... )
        
        >>> # IID baseline: pooled data distributed uniformly
        >>> config = FLConfig(
        ...     experiment_name='fl_eegnet_iid',
        ...     model_type='EEGNet',
        ...     fl_client_mode='iid',
        ...     fl_n_clients=4,
        ...     fl_rounds=50,
        ... )
    """
    
    # ==================== FL Settings ====================
    fl_rounds: int = 50  # Number of communication rounds
    fl_local_epochs: int = 6  # Local training epochs per round

    # ── Round-wise learning-rate decay ──────────────────────────────────────
    # Because train_local() recreates Adam from scratch on every round,
    # decay is exact — there is no stale Adam momentum carrying the wrong
    # step-size estimate forward.  The effective lr for round t is computed
    # by compute_round_lr() in server.py and passed to train_local().
    #
    #   'none'   — constant learning_rate (default, backward-compatible)
    #   'cosine' — cosine annealing: lr(t) = lr_min + (lr - lr_min)
    #                                         × 0.5 × (1 + cos(π × t/T))
    #              Recommended for no-DP runs (T=1000): smoothly reduces
    #              oscillation in the late phase without a hard discontinuity.
    #   'step'   — single step-down at round 0.7×T: lr → lr × 0.3.
    #              Useful when you want a fixed reference point for ablations.
    lr_schedule: str = 'none'

    # Floor learning rate for the cosine schedule (ignored by 'step'/'none').
    # Default: 1e-4 = 10 % of the canonical base lr 1e-3.
    lr_min: float = 1e-4

    # Client creation mode
    # 'subject': Group subjects into clients (non-IID, default)
    # 'iid': Pool all data and distribute uniformly (IID baseline)
    fl_client_mode: Literal['subject', 'iid'] = 'subject'
    
    # For 'subject' mode: number of subjects per client
    fl_subjects_per_client: int = 5
    
    # For 'iid' mode: number of clients to create
    # If None in 'iid' mode, will default to same number as 'subject' mode would create
    fl_n_clients: Optional[int] = None
    
    # Aggregation strategy
    # 'fedavg': Standard FedAvg (Euclidean averaging)
    # 'projavg': Projection averaging for Stiefel matrices (SPDNet)
    # 'rlavg': Retraction-Lifting averaging for Stiefel matrices (SPDNet)
    fl_aggregation: Literal['fedavg', 'projavg', 'rlavg'] = 'fedavg'

    # RFedProj/RFedRL weighting: False = uniform 1/k (paper-faithful);
    # True = sample-size weights. FedAvg always uses sample-size weights.
    fl_weight_by_samples: bool = False
    
    # BatchNorm aggregation mode (for FedAvg)
    # 'skip': FedBN - BatchNorm parameters stay local to each client
    # 'simple': Simple arithmetic average of all BN parameters
    # 'aggregate': Proper BN aggregation using law of total variance:
    #   - running_mean: weighted arithmetic mean
    #   - running_var: within-client var + between-client var (law of total variance)
    #   - weight (γ): RMS aggregation = sqrt(Σ w_k γ_k²)
    #   - bias (β): weighted arithmetic mean
    #   - num_batches_tracked: sum across clients
    fl_bn_mode: Literal['skip', 'simple', 'aggregate'] = 'aggregate'
    
    # Client participation (for partial participation scenarios)
    fl_client_fraction: float = 1.0  # Fraction of clients participating each round
    
    # Local data split (within each client)
    fl_local_val_size: float = 0.10  # Validation size for each client
    fl_local_test_size: float = 0.15  # Test size for each client
    
    def __post_init__(self):
        """Validate FL-specific parameters after initialization."""
        super().__post_init__()
        self._validate_fl()
    
    def _validate_fl(self):
        """Validate FL configuration parameters."""
        if self.fl_rounds < 1:
            raise ValueError("fl_rounds must be at least 1")
        if self.fl_local_epochs < 1:
            raise ValueError("fl_local_epochs must be at least 1")
        if not 0 < self.fl_client_fraction <= 1.0:
            raise ValueError("fl_client_fraction must be in (0, 1]")

        # Validate LR schedule
        valid_schedules = ['none', 'cosine', 'step']
        if self.lr_schedule not in valid_schedules:
            raise ValueError(
                f"lr_schedule must be one of {valid_schedules}, "
                f"got '{self.lr_schedule}'"
            )
        if self.lr_min <= 0:
            raise ValueError(f"lr_min must be positive, got {self.lr_min}")
        if hasattr(self, 'learning_rate') and self.lr_min >= self.learning_rate:
            import warnings
            warnings.warn(
                f"lr_min ({self.lr_min}) >= learning_rate ({self.learning_rate}). "
                "Cosine decay will have no effect — lr will stay flat at learning_rate."
            )
        
        # Validate client mode
        valid_client_modes = ['subject', 'iid']
        if self.fl_client_mode not in valid_client_modes:
            raise ValueError(
                f"fl_client_mode must be one of {valid_client_modes}, got '{self.fl_client_mode}'"
            )
        
        # Validate mode-specific parameters
        if self.fl_client_mode == 'subject':
            if self.fl_subjects_per_client < 1:
                raise ValueError("fl_subjects_per_client must be at least 1")
        elif self.fl_client_mode == 'iid':
            if self.fl_n_clients is not None and self.fl_n_clients < 1:
                raise ValueError("fl_n_clients must be at least 1")
        
        # Validate aggregation strategy based on model type
        if self.model_type.lower() == 'eegnet' and self.fl_aggregation != 'fedavg':
            import warnings
            warnings.warn(
                f"EEGNet should use 'fedavg' aggregation, got '{self.fl_aggregation}'. "
                "Riemannian aggregations (projavg, rlavg) are for SPDNet only."
            )

        if self.model_type.lower() == 'spdnet' and self.fl_aggregation == 'fedavg':
            import warnings
            warnings.warn(
                "SPDNet with 'fedavg' uses Euclidean averaging which may not be optimal. "
                "Consider using 'projavg' or 'rlavg' for Riemannian aggregation."
            )

        valid_bn_modes = ['skip', 'simple', 'aggregate']

        # Validate BN mode — including EEGNet-specific guard.
        # fl_bn_mode='aggregate' (the default) aggregates BN running statistics
        # globally.  For non-IID EEGNet this is harmful: heterogeneous clients'
        # running stats produce a corrupted global mean/variance that does not
        # match any client's data distribution, causing class collapse by ~round
        # 100.  fl_bn_mode='skip' (FedBN) keeps running stats strictly local and
        # is mandatory for EEGNet with subject-partitioned data.
        # SyntheticConfig hard-codes fl_bn_mode='skip' for this reason; any
        # FLConfig-based EEGNet experiment must also set it explicitly.
        if self.model_type.lower() == 'eegnet' and self.fl_bn_mode != 'skip':
            import warnings
            warnings.warn(
                f"EEGNet with fl_bn_mode='{self.fl_bn_mode}' will aggregate BN running "
                "statistics globally.  For non-IID (subject-partitioned) data this causes "
                "class collapse by ~round 100.  Set fl_bn_mode='skip' to enable FedBN, "
                "which keeps running_mean / running_var / num_batches_tracked strictly "
                "local to each client.  This is the only supported EEGNet mode for "
                "non-IID federated experiments.",
                stacklevel=2,
            )
        if self.fl_bn_mode not in valid_bn_modes:
            raise ValueError(
                f"fl_bn_mode must be one of {valid_bn_modes}, got '{self.fl_bn_mode}'"
            )
        
        # Note: bn_mode only applies to fedavg for now
        if self.fl_aggregation != 'fedavg' and self.fl_bn_mode != 'skip':
            import warnings
            warnings.warn(
                f"fl_bn_mode='{self.fl_bn_mode}' only applies to 'fedavg' aggregation. "
                f"For '{self.fl_aggregation}', BN handling follows the skip_bn parameter."
            )
    
    def get_hash(self) -> str:
        """Generate unique hash including FL parameters."""
        config_dict = self.to_dict()
        # Remove computed/runtime fields
        for key in ['experiment_dir', 'run_name', 'config_hash']:
            config_dict.pop(key, None)
        config_str = json.dumps(config_dict, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def print_fl_summary(self):
        """Print FL-specific configuration summary."""
        print("\n" + "-"*70)
        print("Federated Learning Settings:")
        print(f"  Client mode: {self.fl_client_mode}")
        if self.fl_client_mode == 'subject':
            print(f"  Subjects per client: {self.fl_subjects_per_client}")
        else:
            print(f"  Number of clients: {self.fl_n_clients}")
        print(f"  Communication rounds: {self.fl_rounds}")
        print(f"  Local epochs per round: {self.fl_local_epochs}")
        print(f"  LR schedule: {self.lr_schedule}"
              + (f"  (lr_min={self.lr_min})" if self.lr_schedule == 'cosine' else ""))
        print(f"  Client fraction: {self.fl_client_fraction}")
        print(f"  Aggregation strategy: {self.fl_aggregation}")
        print(f"  BatchNorm mode: {self.fl_bn_mode}")
        print(f"  Local val/test split: {self.fl_local_val_size}/{self.fl_local_test_size}")
        print("-"*70)


def create_client_subject_mapping(
    subjects: List[int],
    subjects_per_client: int = 5
) -> List[List[int]]:
    """
    Create client-subject mapping for 'subject' mode.
    
    Each client gets `subjects_per_client` subjects. If the total number
    of subjects is not divisible by `subjects_per_client`, the last client
    gets the remaining subjects.
    
    Args:
        subjects: List of all subject IDs
        subjects_per_client: Number of subjects per client
        
    Returns:
        List of lists, where each inner list contains subject IDs for one client
        
    Example:
        >>> create_client_subject_mapping([1,2,3,4,5,6,7,8,9], 3)
        [[1,2,3], [4,5,6], [7,8,9]]
        
        >>> create_client_subject_mapping([1,2,3,4,5,6,7,8], 3)
        [[1,2,3], [4,5,6], [7,8]]  # Last client has remaining subjects
    """
    n_subjects = len(subjects)
    client_mapping = []
    
    idx = 0
    while idx < n_subjects:
        end_idx = min(idx + subjects_per_client, n_subjects)
        client_mapping.append(subjects[idx:end_idx])
        idx = end_idx
    
    return client_mapping


def compute_n_clients_for_subjects(
    n_subjects: int,
    subjects_per_client: int
) -> int:
    """
    Compute number of clients that would be created in 'subject' mode.
    
    Useful for setting fl_n_clients in 'iid' mode to match the number
    of clients that would be created in 'subject' mode.
    
    Args:
        n_subjects: Total number of subjects
        subjects_per_client: Number of subjects per client
        
    Returns:
        Number of clients
    """
    import math
    return math.ceil(n_subjects / subjects_per_client)