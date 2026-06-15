# file: utils/config.py
"""
Configuration management for EEG motor imagery experiments.
Defines ExperimentConfig dataclass for storing all experiment parameters.
"""

import os
import json
import hashlib
from datetime import datetime
from dataclasses import dataclass, asdict, field
from typing import Dict, Any, List, Optional, Tuple


@dataclass
class ExperimentConfig:
    """
    Configuration class for experiments.
    
    Stores all hyperparameters and settings for an experiment.
    Provides methods for saving/loading configurations and generating unique hashes.
    
    Example:
        >>> config = ExperimentConfig(
        ...     experiment_name='motor_imagery_comparison',
        ...     seed=42,
        ...     dataset='BNCI2014_001',
        ...     model_type='EEGNet',
        ...     learning_rate=1e-3,
        ...     use_augmentation=True
        ... )
        >>> config.save()
        >>> config.print_summary()
    """
    
    # ==================== Experiment Identification ====================
    experiment_name: str = 'default_experiment'
    run_name: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))
    description: str = ''
    
    # ==================== Reproducibility ====================
    seed: int = 42  # Controls model initialization and training randomness
    data_split_seed: int = 42  # Controls data split (train/val/test)
    deterministic: bool = True
    
    # ==================== Dataset Settings ====================
    dataset: str = 'BNCI2014_001'
    subjects: List[int] = field(default_factory=lambda: [1, 2, 3])
    split_type: str = 'random'  # 'session', 'subject', 'cross-subject', 'random', 'auto'
    data_type: str = 'raw'  # 'raw' (EEGNet) | 'covariance' (SPDNet from EEG) | 'spd' (SPDNet precomputed)
    task: str = 'all_classes'  # 'binary' (left vs right) or 'all_classes' (all classes)
    
    # Preprocessing
    resample: Optional[float] = None  # Resampling frequency (Hz), None = keep original
    fmin: float = 8.0  # High-pass filter cutoff (Hz)
    fmax: float = 32.0  # Low-pass filter cutoff (Hz)
    
    # ==================== Data Normalization ====================
    normalization_type: str = 'per_trial'  # 'per_trial' or 'global'
    
    
    # Covariance settings (only for SPDNet)
    cov_estimator: str = 'scm'  # 'scm' (sample covariance) or 'lwf' (Ledoit-Wolf)
    cov_shrinkage: float = 0.1  # Shrinkage parameter for Ledoit-Wolf
    cov_regularization: float = 0.0  # Regularization for numerical stability
    
    # ==================== Data Loading ====================
    batch_size: int = 64
    num_workers: int = 0
    val_size: float = 0.1
    test_size: float = 0.15
    
    # ==================== Model Settings ====================
    model_type: str = 'EEGNet'  # 'EEGNet' or 'SPDNet'
    
    # EEGNet parameters
    eegnet_F1: int = 8  # Number of temporal filters, typically 4-16 (paper uses 8)
    eegnet_D: int = 2  # Depth multiplier, typically 1-4 (paper uses 2)
    eegnet_F2: Optional[int] = None  # Number of pointwise filters (default: F1*D)
    eegnet_kern_length: Optional[int] = None  # Temporal kernel length (auto if None)
    eegnet_dropout: float = 0.5  # Paper uses 0.5, range 0.25-0.75
    eegnet_dropout_type: str = 'Dropout'  # 'Dropout' or 'SpatialDropout2d'
    
    # SPDNet parameters
    spdnet_n_blocks: int = 1  # Number of BiMap-ReEig blocks (1, 2, or 3)
    spdnet_hidden_dims: Optional[List[int]] = None  # Hidden dimensions (auto if None)
    spdnet_use_batch_norm: bool = False
    spdnet_epsilon: float = 1e-4
    spdnet_dropout: float = 0.0
    spdnet_seed: Optional[int] = None  # Seed for BiMap initialization (uses main seed if None)
    spdnet_trace_normalize: bool = False
    # ==================== Training Settings ====================
    epochs: int = 300
    learning_rate: float = 1e-3  # Typical range: 1e-4 to 1e-2
    weight_decay: float = 0  # L2 regularization, range: 0 to 1e-3
    early_stopping_patience: int = 75
    
    # ==================== Loss Function ====================
    loss_type: str = 'cross_entropy'  # 'cross_entropy' or 'focal'
    label_smoothing: float = 0.0  # For cross_entropy
    focal_gamma: float = 2.0  # For focal loss
    use_class_weights: bool = False
    
    # ==================== Device ====================
    device: str = 'cuda'  # 'cuda' or 'cpu'
    
    # ==================== Paths ====================
    data_root: str = './data'
    save_root: str = './experiments'
    
    def __post_init__(self):
        """Set up experiment directory and hash after initialization."""
        self.experiment_dir = os.path.join(
            self.save_root,
            self.experiment_name,
            self.run_name
        )
        self.config_hash = self.get_hash()
        self._validate()

    def _validate(self):
        """Validate configuration"""
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.model_type.lower() not in ['eegnet', 'spdnet']:
            raise ValueError(f"Unknown model_type: {self.model_type}. Must be 'eegnet' or 'spdnet' (case-insensitive)")
    
    def get_hash(self) -> str:
        """
        Generate a unique hash for this configuration.
        
        Useful for:
        - Detecting duplicate experiments
        - Creating unique identifiers
        - Verifying configuration integrity
        
        Returns:
            8-character hash string
        """
        # Create a copy without computed/runtime fields
        config_dict = self.to_dict()
        config_dict.pop('experiment_dir', None)
        config_dict.pop('run_name', None)
        config_dict.pop('config_hash', None)
        
        # Generate MD5 hash
        config_str = json.dumps(config_dict, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.
        
        Returns:
            Dictionary of all configuration parameters
        """
        return asdict(self)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get attribute value (dict-like interface for compatibility).
        
        Args:
            key: Attribute name
            default: Default value if attribute doesn't exist
        
        Returns:
            Attribute value or default
        """
        return getattr(self, key, default)
    
    def save(self, directory: Optional[str] = None) -> str:
        """
        Save configuration to JSON file.
        
        Args:
            directory: Directory to save config (default: self.experiment_dir)
        
        Returns:
            Path to saved configuration file
        """
        if directory is None:
            directory = self.experiment_dir
        
        os.makedirs(directory, exist_ok=True)
        
        config_path = os.path.join(directory, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        
        print(f"Configuration saved to: {config_path}")
        print(f"Config hash: {self.config_hash}")
        
        return config_path
    
    @classmethod
    def load(cls, directory: str) -> 'ExperimentConfig':
        """
        Load configuration from JSON file.
        
        Args:
            directory: Directory containing config.json
        
        Returns:
            ExperimentConfig instance
        """
        config_path = os.path.join(directory, 'config.json')
        
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # Remove computed fields that will be regenerated
        config_dict.pop('experiment_dir', None)
        config_dict.pop('config_hash', None)
        
        return cls(**config_dict)
    
    def update(self, **kwargs):
        """
        Update configuration parameters.
        
        Args:
            **kwargs: Parameters to update
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                import warnings
                warnings.warn(f"Unknown parameter: {key}")
        
        # Recompute hash and experiment_dir after update
        self.experiment_dir = os.path.join(
            self.save_root,
            self.experiment_name,
            self.run_name
        )
        self.config_hash = self.get_hash()
    
    def get_model_params(self) -> Dict[str, Any]:
        """
        Extract model-specific parameters, excluding None values.
        
        Returns:
            Dictionary of parameters for model creation
        """
        if self.model_type.lower() == 'eegnet':
            params = {
                'F1': self.eegnet_F1,
                'D': self.eegnet_D,
                'F2': self.eegnet_F2,
                'kern_length': self.eegnet_kern_length,
                'dropout_rate': self.eegnet_dropout,
                'dropout_type': self.eegnet_dropout_type,
            }
            # Remove None values to allow factory function defaults
            return {k: v for k, v in params.items() if v is not None}
        
        elif self.model_type.lower() == 'spdnet':
            params = {
                'n_blocks': self.spdnet_n_blocks,
                'hidden_dims': tuple(self.spdnet_hidden_dims) if self.spdnet_hidden_dims else None,
                'use_batch_norm': self.spdnet_use_batch_norm,
                'epsilon': self.spdnet_epsilon,
                'dropout': self.spdnet_dropout,
                'trace_normalize': self.spdnet_trace_normalize
            }
            # Remove None values
            return {k: v for k, v in params.items() if v is not None}
        
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")
    
    def print_summary(self):
        """Print a formatted summary of the configuration."""
        print("\n" + "="*70)
        print(f"Experiment Configuration: {self.experiment_name}")
        print("="*70)
        print(f"Run: {self.run_name}")
        print(f"Config hash: {self.config_hash}")
        if self.description:
            print(f"Description: {self.description}")
        
        print("\n" + "-"*70)
        print("Dataset:")
        print(f"  Name: {self.dataset}")
        print(f"  Subjects: {self.subjects}")
        print(f"  Task: {self.task}") 
        print(f"  Split type: {self.split_type}")
        print(f"  Data type: {self.data_type}")
        print(f"  Normalization: {self.normalization_type}")
        print(f"  Filters: {self.fmin}-{self.fmax} Hz")
        if self.resample:
            print(f"  Resampling: {self.resample} Hz")
        
        print("\n" + "-"*70)
        print("Model:")
        print(f"  Type: {self.model_type}")
        if self.model_type.lower() == 'eegnet':
            print(f"  F1: {self.eegnet_F1}, D: {self.eegnet_D}, F2: {self.eegnet_F2}")
            print(f"  Dropout: {self.eegnet_dropout} ({self.eegnet_dropout_type})")
        elif self.model_type.lower() == 'spdnet':
            print(f"  Blocks: {self.spdnet_n_blocks}")
            print(f"  Hidden dims: {self.spdnet_hidden_dims}")
            print(f"  Batch norm: {self.spdnet_use_batch_norm}")
            print(f"  Dropout: {self.spdnet_dropout}")
            print(f"  Seed: {self.spdnet_seed if self.spdnet_seed is not None else self.seed}") 
        
        print("\n" + "-"*70)
        print("Training:")
        print(f"  Epochs: {self.epochs}")
        print(f"  Learning rate: {self.learning_rate}")
        print(f"  Weight decay: {self.weight_decay}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Early stopping patience: {self.early_stopping_patience}")
        print(f"  Loss: {self.loss_type}")
        if self.loss_type == 'cross_entropy' and self.label_smoothing > 0:
            print(f"  Label smoothing: {self.label_smoothing}")
        if self.loss_type == 'focal':
            print(f"  Focal gamma: {self.focal_gamma}")
        
        print("\n" + "-"*70)
        print("Reproducibility:")
        print(f"  Seed: {self.seed}")
        print(f"  Deterministic: {self.deterministic}")
        print(f"  Device: {self.device}")
        
        print("="*70 + "\n")


def create_experiment_structure(base_dir: str) -> Dict[str, str]:
    """
    Create a standard experiment directory structure.
    
    Args:
        base_dir: Base directory for the experiment
    
    Returns:
        Dictionary with paths to different subdirectories
    """
    structure = {
        'root': base_dir,
        'checkpoints': os.path.join(base_dir, 'checkpoints'),
        'metrics': os.path.join(base_dir, 'metrics'),
        'logs': os.path.join(base_dir, 'logs'),
    }
    
    for path in structure.values():
        os.makedirs(path, exist_ok=True)
    
    return structure