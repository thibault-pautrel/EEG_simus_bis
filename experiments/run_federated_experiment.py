# file: experiments/run_federated_experiment.py
"""
Run federated learning experiment for EEG motor imagery classification.

This trains a global model using federated learning across multiple clients,
where each client represents a group of subjects (subject mode) or an IID
partition of pooled data (iid mode).

Key features:
- Supports both EEGNet (Euclidean) and SPDNet (Riemannian) models
- Multiple aggregation strategies: FedAvg, ProjAvg, RLAvg
- Two client partitioning modes: subject (non-IID) and iid (baseline)
- Per-round evaluation on each client's test set
- Tracks metrics across communication rounds
"""

import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Any, Optional
import json
from datetime import datetime

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.eegnet import create_eegnet
from models.spdnet import create_spdnet, fix_batch_norm_dtype, SPDNET_AVAILABLE
from federated.fl_config import FLConfig, create_client_subject_mapping
from federated.client import FLClient, DATASET_SAMPLING_RATES
from federated.server import FLServer, create_fl_clients
from utils.reproducibility import set_seed, log_environment
from data.data_utils import DATASET_CONFIGS


def compute_progressive_dims(
    input_dim: int,
    n_blocks: int,
    reduction_factor: float = 0.5
) -> tuple:
    """
    Compute progressive dimension reduction for SPDNet.
    
    Args:
        input_dim: Initial dimension (number of channels)
        n_blocks: Number of BiMap blocks
        reduction_factor: Reduction factor per block
        
    Returns:
        Tuple of dimensions for each block
    """
    dims = []
    current_dim = input_dim
    
    for i in range(n_blocks):
        next_dim = max(8, int(current_dim * reduction_factor))
        if next_dim % 2 == 1 and next_dim > 8:
            next_dim += 1
        dims.append(next_dim)
        current_dim = next_dim
        
        if current_dim == 8:
            dims.extend([8] * (n_blocks - i - 1))
            break
    
    return tuple(dims)


def run_federated_experiment(
    config: FLConfig,
    dataset_name: str,
    subjects: List[int],
    save_dir: str,
    verbose: bool = True,
    synthetic_clients=None,
) -> Dict[str, Any]:
    """
    Run a federated learning experiment.
    
    Args:
        config: FLConfig with experiment parameters
        dataset_name: MOABB dataset name
        subjects: List of all subject IDs
        save_dir: Directory to save results
        verbose: Whether to print progress
        
    Returns:
        Dictionary containing experiment results
    """
    # Setup
    os.makedirs(save_dir, exist_ok=True)
    set_seed(config.seed, deterministic=config.deterministic)
    
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    is_spdnet = config.model_type.lower() == 'spdnet'
    
    # Get client mode
    client_mode = getattr(config, 'fl_client_mode', 'subject')
    
    if verbose:
        print(f"\n{'='*70}")
        print("FEDERATED LEARNING EXPERIMENT")
        print(f"{'='*70}")
        print(f"Dataset: {dataset_name}")
        print(f"Subjects: {subjects}")
        print(f"Model: {config.model_type}")
        print(f"Client mode: {client_mode}")
        if client_mode == 'subject':
            print(f"Subjects per client: {config.fl_subjects_per_client}")
        else:
            n_clients = getattr(config, 'fl_n_clients', None)
            print(f"Number of clients: {n_clients if n_clients else 'auto'}")
        print(f"Aggregation: {config.fl_aggregation}")
        print(f"Rounds: {config.fl_rounds}")
        print(f"Local epochs: {config.fl_local_epochs}")
        print(f"Device: {device}")
        print(f"{'='*70}\n")
    
    # Save configuration
    config.save(save_dir)
    log_environment(save_dir)
    
    # Create clients: synthetic SPD splits, or real EEG via MOABB.
    if synthetic_clients is not None:
        from federated.server import create_fl_clients_synthetic
        from data.synthetic import load_clients
        splits = load_clients(synthetic_clients)
        clients = create_fl_clients_synthetic(splits, config, device, verbose=verbose)
    else:
        clients = create_fl_clients(
            dataset_name=dataset_name,
            all_subjects=subjects,
            subjects_per_client=config.fl_subjects_per_client,
            config=config,
            device=device,
            verbose=verbose
        )
    
    if len(clients) == 0:
        raise ValueError("No clients created. Check subject list.")
    
    # Get data info from first client
    data_info = clients[0].info
    
    # Create global model
    if is_spdnet:
        spdnet_params = config.get_model_params()
        hidden_dims = spdnet_params.get('hidden_dims')
        
        if hidden_dims is not None and hidden_dims == (-1,):
            n_blocks = spdnet_params.get('n_blocks', 3)
            spdnet_params['hidden_dims'] = compute_progressive_dims(
                input_dim=data_info['n_channels'],
                n_blocks=n_blocks,
                reduction_factor=0.5
            )
            print(f"[SPDNet] Progressive reduction: "
                  f"{data_info['n_channels']} -> {' -> '.join(map(str, spdnet_params['hidden_dims']))}")
        elif hidden_dims is not None:
            print(f"[SPDNet] Custom dimensions: "
                  f"{data_info['n_channels']} -> {' -> '.join(map(str, hidden_dims))}")
        else:
            n_blocks = spdnet_params.get('n_blocks', 1)
            spdnet_params['hidden_dims'] = compute_progressive_dims(
                input_dim=data_info['n_channels'],
                n_blocks=n_blocks,
                reduction_factor=0.6
            )
            print(f"[SPDNet] Default progressive: "
                  f"{data_info['n_channels']} -> {' -> '.join(map(str, spdnet_params['hidden_dims']))}")
        
        global_model = create_spdnet(
            n_classes=data_info['n_classes'],
            n_channels=data_info['n_channels'],
            seed=spdnet_params.get('seed', config.seed),
            **spdnet_params
        )
        
        # Fix BatchNorm dtype if needed
        global_model.to(device)
        fix_batch_norm_dtype(global_model, device)
    else:
        global_model = create_eegnet(
            n_classes=data_info['n_classes'],
            n_channels=data_info['n_channels'],
            n_timepoints=data_info['n_timepoints'],
            sampling_rate=data_info['sampling_rate'],
            **config.get_model_params()
        )
    
    global_model.to(device)
    
    n_params = sum(p.numel() for p in global_model.parameters())
    if verbose:
        print(f"\nGlobal Model: {global_model.__class__.__name__}")
        print(f"Parameters: {n_params:,}")
    
    # Set model for all clients
    for client in clients:
        client.set_model(global_model)
    
    # Create server
    server = FLServer(
        global_model=global_model,
        config=config,
        device=device
    )
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Run federated training
    if verbose:
        print(f"\n{'='*70}")
        print("Starting Federated Training")
        print(f"{'='*70}")
    
    for round_num in range(1, config.fl_rounds + 1):
        round_metrics = server.run_round(
            round_num=round_num,
            clients=clients,
            criterion=criterion,
            verbose=verbose
        )
    
    # Get final results
    final_metrics = server.get_final_metrics()
    best_round, _sel = server.get_selected_round(
        select_metric='avg_val_f1', report_metrics=('avg_test_acc', 'avg_test_f1')
    )
    best_acc, best_f1 = _sel['avg_test_acc'], _sel['avg_test_f1']
    
    # Save global model
    model_path = os.path.join(save_dir, 'global_model_final.pt')
    server.save_global_model(model_path)
    
    # Save training history
    history_path = os.path.join(save_dir, 'fl_history.json')
    with open(history_path, 'w') as f:
        json.dump(server.round_history, f, indent=2)
    
    # Compile FL info based on client mode
    if client_mode == 'subject':
        fl_info = {
            'client_mode': 'subject',
            'n_clients': len(clients),
            'subjects_per_client': config.fl_subjects_per_client,
            'total_rounds': config.fl_rounds,
            'local_epochs': config.fl_local_epochs,
            'aggregation': config.fl_aggregation,
            'client_subjects': [c.subjects for c in clients],
            'client_train_samples': [c.n_samples for c in clients]
        }
    else:  # iid mode
        fl_info = {
            'client_mode': 'iid',
            'n_clients': len(clients),
            'subjects_per_client': None,  # Not applicable for IID
            'total_rounds': config.fl_rounds,
            'local_epochs': config.fl_local_epochs,
            'aggregation': config.fl_aggregation,
            'client_subjects': ['iid_pooled'] * len(clients),  # All pooled
            'client_train_samples': [c.n_samples for c in clients],
            'iid_distribution': 'stratified_uniform'
        }
    
    # Compile results
    results = {
        'config': config.to_dict(),
        'model': {
            'type': config.model_type,
            'n_parameters': n_params,
            'architecture': str(global_model)[:200] + '...' if len(str(global_model)) > 200 else str(global_model)
        },
        'fl_info': fl_info,
        'training': {
            'best_round': best_round,
            'best_test_acc': best_acc,
            'best_test_f1': best_f1,
        },
        'final_metrics': final_metrics,
        'round_history': server.round_history
    }
    
    # Save final results
    results_path = os.path.join(save_dir, 'fl_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    
    # Print summary
    if verbose:
        print(f"\n{'='*70}")
        print("Federated Learning Experiment Complete!")
        print(f"{'='*70}")
        print(f"Client mode: {client_mode}")
        print(f"Best Round: {best_round}")
        print(f"Best Test Accuracy: {best_acc:.4f}")
        print(f"Best Test F1 (macro): {best_f1:.4f}")
        print(f"Final Test Accuracy: {final_metrics.get('avg_test_acc', 0):.4f}")
        print(f"Final Test F1: {final_metrics.get('avg_test_f1', 0):.4f}")
        print(f"Results saved to: {save_dir}")
        print(f"{'='*70}\n")
    
    return results