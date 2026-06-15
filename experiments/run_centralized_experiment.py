# file: experiments/run_centralized_experiment.py
"""
Run centralized training experiment (all subjects combined).

This trains a single model on data from all subjects, providing a baseline
for comparison with federated learning approaches where each subject is a client.

Key differences from CV approach:
- Single model trained on ALL subjects' training data
- No cross-validation folds
- Reports single set of metrics (not mean ± std across folds)
- Directly comparable to federated learning results
"""

import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
import numpy as np
from typing import Dict, List, Tuple, Any
import json

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.data_utils import load_moabb_dataset, create_splits, filter_binary_task
from data.datasets import build_dataset, make_loader
from data.registry import get_sampling_rate, get_cov_scale, is_known_dataset
from models.eegnet import create_eegnet
from models.spdnet import create_spdnet
from training.train_loop import train_model
from training.evaluation import Evaluator
from training.checkpointing import CheckpointManager
from utils.config import ExperimentConfig
from utils.reproducibility import set_seed, log_environment


# Dataset sampling rates / cov scales come from data.registry (single source).

def compute_progressive_dims(
    input_dim: int,
    n_blocks: int,
    reduction_factor: float = 0.5
) -> Tuple[int, ...]:
    """
    Compute progressive dimension reduction for SPDNet.
    
    Args:
        input_dim: Initial dimension (number of channels)
        n_blocks: Number of BiMap blocks
        reduction_factor: Reduction factor per block (default: 0.5 = halving)
        
    Returns:
        Tuple of dimensions for each block
        
    Examples:
        >>> compute_progressive_dims(22, 3, 0.5)
        (11, 11, 11)  # First reduces to 11, then maintains
        
        >>> compute_progressive_dims(64, 3, 0.5)
        (32, 16, 16)  # Progressive halving with minimum
    """
    dims = []
    current_dim = input_dim
    
    for i in range(n_blocks):
        # Reduce dimension
        next_dim = max(8, int(current_dim * reduction_factor))  # Minimum dimension = 8
        
        # Round to nearest even number for better matrix operations
        if next_dim % 2 == 1 and next_dim > 8:
            next_dim += 1
        
        dims.append(next_dim)
        current_dim = next_dim
        
        # If we've hit minimum, maintain it for remaining blocks
        if current_dim == 8:
            dims.extend([8] * (n_blocks - i - 1))
            break
    
    return tuple(dims)


def prepare_centralized_data(
    dataset_name: str,
    subjects: List[int],
    data_type: str = 'raw',
    config: ExperimentConfig = None
) -> Tuple[Dict, Dict]:
    """
    Load and combine data from all subjects for centralized training.
    
    Args:
        dataset_name: MOABB dataset name (e.g., 'BNCI2014_001')
        subjects: List of subject IDs to include
        data_type: 'raw' or 'covariance'
        config: ExperimentConfig for preprocessing parameters
        
    Returns:
        Tuple of (split_data, info)
        split_data: Dict with 'train', 'val', 'test' keys containing (X, y) tuples
        info: Dataset metadata (n_channels, n_classes, etc.)
    """
    print(f"\n{'='*70}")
    print(f"Loading centralized data: {dataset_name}")
    print(f"Subjects: {subjects}")
    print(f"{'='*70}\n")
    
    # Get the native sampling rate for this dataset
    if not is_known_dataset(dataset_name):
        raise ValueError(f"Unknown dataset: {dataset_name}.")
    
    native_sfreq = get_sampling_rate(dataset_name)
    
    # Load data for all subjects at once
    X, y, meta = load_moabb_dataset(
        dataset_name=dataset_name,
        subjects=subjects,
        resample=native_sfreq,  # Use native sampling rate
        fmin=8.0,
        fmax=32.0,
        verbose=True
    )
    
    print(f"\nLoaded data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Number of subjects: {len(subjects)}")
    
    # Filter for binary task or keep all classes
    task = getattr(config, 'task', 'binary') if config else 'all_classes'
    X, y, meta = filter_binary_task(
        X=X,
        y=y,
        meta=meta,
        task=task,
        dataset_name=dataset_name,
        verbose=True
    )
    
    # Create train/val/test splits
    # Use 'random' for centralized training (all subjects combined) to get standard 70/15/15 split
    # Use 'session' only for single-subject experiments where temporal structure matters
    split_type = getattr(config, 'split_type', 'random') if config else 'random'
    val_size = getattr(config, 'val_size', 0.1) if config else 0.1
    test_size = getattr(config, 'test_size', 0.15) if config else 0.15
    data_split_seed = getattr(config, 'data_split_seed', 42) if config else 42
    
    print(f"\n{'='*70}")
    print(f"CENTRALIZED TRAINING SPLIT STRATEGY")
    print(f"{'='*70}")
    print(f"Split type: '{split_type}'")
    print(f"Data split seed: {data_split_seed}")
    print(f"Target proportions: Train ~{(1-test_size-val_size)*100:.0f}%, Val ~{val_size*100:.0f}%, Test ~{test_size*100:.0f}%")
    if split_type == 'random':
        print(f"Note: Using random stratified split for centralized training.")
        print(f"      This maximizes training data and provides standard ML split.")
    print(f"{'='*70}\n")
    
    split_data = create_splits(
        X=X,
        y=y,
        meta=meta,
        split_type=split_type,
        val_size=val_size,
        test_size=test_size,
        random_state=data_split_seed,
        verbose=True
    )
    
    # Extract metadata info
    n_channels = X.shape[1]
    n_timepoints = X.shape[2]
    n_classes = len(np.unique(y))
    
    # Get class names from meta if available
    if 'event' in meta.columns:
        class_names = sorted(meta['event'].unique())
    else:
        class_names = [f"Class_{i}" for i in range(n_classes)]
    
    sampling_rate = native_sfreq
    
    info = {
        'n_channels': n_channels,
        'n_timepoints': n_timepoints,
        'n_classes': n_classes,
        'class_names': class_names,
        'sampling_rate': sampling_rate,
        'dataset_name': dataset_name,
        'subjects': subjects
    }
    
    print(f"\n{'='*70}")
    print("Combined Dataset Statistics:")
    print(f"{'='*70}")
    print(f"Train: {split_data['train'][0].shape[0]} samples")
    print(f"Val:   {split_data['val'][0].shape[0]} samples")
    print(f"Test:  {split_data['test'][0].shape[0]} samples")
    print(f"Total: {sum([d[0].shape[0] for d in split_data.values()])} samples")
    print(f"Channels: {n_channels}, Timepoints: {n_timepoints}")
    print(f"Classes: {n_classes}")
    print(f"Sampling rate: {sampling_rate} Hz")
    print(f"{'='*70}\n")
    
    return split_data, info


def run_centralized_experiment(
    config: ExperimentConfig,
    dataset_name: str,
    subjects: List[int],
    save_dir: str,
    synthetic_dataset=None,
) -> Dict[str, Any]:
    """
    Run a complete centralized training experiment.
    
    Args:
        config: Experiment configuration
        dataset_name: MOABB dataset name
        subjects: List of subject IDs
        save_dir: Directory to save results
        
    Returns:
        Dictionary with experiment results
    """
    # Setup
    os.makedirs(save_dir, exist_ok=True)
    set_seed(config.seed)
    log_environment(save_dir)
    
    # Save config
    config.subjects = subjects
    config.dataset = dataset_name
    config.save(save_dir)
    
    # Load and prepare data (real EEG via MOABB, or synthetic SPD)
    if synthetic_dataset is not None:
        from data.synthetic import load_dataset as _load_syn, pool_clients
        _ds = _load_syn(synthetic_dataset) if isinstance(synthetic_dataset, str) else synthetic_dataset
        split_data = pool_clients(_ds)
        _m = _ds['metadata']
        info = {
            'n_channels': _m['n_channels'],
            'n_timepoints': _m['n_channels'],
            'n_classes': _m['n_classes'],
            'class_names': [f'class_{k}' for k in range(_m['n_classes'])],
            'sampling_rate': None,
            'dataset_name': 'synthetic',
            'subjects': [],
        }
    else:
        split_data, info = prepare_centralized_data(
            dataset_name=dataset_name,
            subjects=subjects,
            data_type=config.data_type,
            config=config
        )
    
    # Create datasets via the unified factory (raw | covariance | spd)
    is_spdnet = config.model_type.lower() == 'spdnet'
    kind = config.data_type.lower()
    cov_scale = get_cov_scale(dataset_name, 1.0) if synthetic_dataset is None else 1.0
    ds_kwargs = dict(
        normalization_type=config.normalization_type,
        estimator=config.cov_estimator,
        shrinkage=config.cov_shrinkage,
        regularization=getattr(config, 'cov_regularization', None),
        scale=cov_scale,
    )
    train_dataset = build_dataset(split_data['train'][0], split_data['train'][1], kind, **ds_kwargs)
    val_dataset   = build_dataset(split_data['val'][0],   split_data['val'][1],   kind, **ds_kwargs)
    test_dataset  = build_dataset(split_data['test'][0],  split_data['test'][1],  kind, **ds_kwargs)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size * 2, shuffle=False,
        num_workers=config.num_workers, pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size * 2, shuffle=False,
        num_workers=config.num_workers, pin_memory=torch.cuda.is_available()
    )
    
    # Create model
    if is_spdnet:
        # Get SPDNet params from config
        spdnet_params = config.get_model_params()
        
        # Handle hidden_dims configuration
        hidden_dims = spdnet_params.get('hidden_dims')
        
        if hidden_dims is not None and hidden_dims == (-1,):
            # Special marker for progressive reduction
            n_blocks = spdnet_params.get('n_blocks', 3)
            spdnet_params['hidden_dims'] = compute_progressive_dims(
                input_dim=info['n_channels'],
                n_blocks=n_blocks,
                reduction_factor=0.5
            )
            print(f"[SPDNet] Auto-configured progressive reduction:")
            print(f"         {info['n_channels']} -> {' -> '.join(map(str, spdnet_params['hidden_dims']))}")
        elif hidden_dims is not None:
            # User specified custom dimensions - use as-is
            print(f"[SPDNet] Using custom dimensions:")
            print(f"         {info['n_channels']} -> {' -> '.join(map(str, hidden_dims))}")
        else:
            # Default: Use progressive reduction (yetanotherspdnet requires dimension reduction)
            n_blocks = spdnet_params.get('n_blocks', 3)
            spdnet_params['hidden_dims'] = compute_progressive_dims(
                input_dim=info['n_channels'],
                n_blocks=n_blocks,
                reduction_factor=0.6  # More conservative reduction
            )
            print(f"[SPDNet] Using DEFAULT progressive reduction (yetanotherspdnet requires dimension reduction):")
            print(f"         {info['n_channels']} -> {' -> '.join(map(str, spdnet_params['hidden_dims']))}")
        model = create_spdnet(
            n_classes=info['n_classes'],
            n_channels=info['n_channels'],
            seed=spdnet_params.get('seed', 42),
            **spdnet_params
        )
    else:
        model = create_eegnet(
            n_classes=info['n_classes'],
            n_channels=info['n_channels'],
            n_timepoints=info['n_timepoints'],
            sampling_rate=info['sampling_rate'],
            **config.get_model_params()
        )
    
    print(f"\nModel: {model.__class__.__name__}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup device and loss
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    criterion = nn.CrossEntropyLoss()
    
    # Create managers
    checkpoint_dir = os.path.join(save_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=checkpoint_dir,
        run_name=config.run_name,
        config=config
    )
    
    evaluator = Evaluator(
        num_classes=info['n_classes'],
        class_names=info['class_names'],
        save_dir=save_dir
    )
    
    # Train
    print(f"\n{'='*70}")
    print("Starting Centralized Training")
    print(f"{'='*70}\n")
    
    training_results = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        config=config,
        device=device,
        checkpoint_manager=checkpoint_manager,
        evaluator=evaluator,
        is_spdnet=is_spdnet
    )
    
    # Final evaluation on test set
    print(f"\n{'='*70}")
    print("Final Test Evaluation")
    print(f"{'='*70}\n")
    
    checkpoint_manager.load_best(model, device=device)
    test_results = evaluator.evaluate_and_save(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        split_name='test',
        run_name=config.run_name
    )
    
    # Compile final results
    final_results = {
        'config': config.to_dict(),
        'dataset': {
            'train_samples': len(train_dataset),
            'val_samples': len(val_dataset),
            'test_samples': len(test_dataset),
        },
        'model': {
            'type': config.model_type,
            'n_parameters': sum(p.numel() for p in model.parameters()),
        },
        'training': {
            'best_val_acc': training_results['best_val_acc'],
            'best_val_loss': training_results['best_val_loss'],
            'final_epoch': training_results['final_epoch'],
        },
        'test_metrics': {
            'accuracy': test_results['accuracy'],
            'f1_macro': test_results['f1_macro'],
            'precision_macro': test_results['precision_macro'],
            'recall_macro': test_results['recall_macro'],
            'loss': test_results['loss'],
        },
        'per_class_metrics': {
            'f1': test_results['per_class_f1'],
            'precision': test_results['per_class_precision'],
            'recall': test_results['per_class_recall'],
            'support': test_results['per_class_support'],
        }
    }
    
    # Save final results
    results_path = os.path.join(save_dir, 'centralized_results.json')
    with open(results_path, 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Centralized Experiment Complete!")
    print(f"{'='*70}")
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"Test F1 (macro): {test_results['f1_macro']:.4f}")
    print(f"Results saved to: {save_dir}")
    print(f"{'='*70}\n")
    
    return final_results


if __name__ == "__main__":
    # Example usage
    from utils.config import ExperimentConfig
    
    # Configure experiment
    config = ExperimentConfig(
        run_name="eegnet_centralized_test",
        model_type="eegnet",
        data_type="raw",
        epochs=200,
        batch_size=64,
        learning_rate=0.001,
        seed=42
    )
    
    # Run experiment
    results = run_centralized_experiment(
        config=config,
        dataset_name="BNCI2014_001",
        subjects=[1, 2, 3],  # Test with 3 subjects
        save_dir="./experiments/centralized_test"
    )
    
    print("Test complete!")