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

from data.data_utils import load_moabb_dataset, create_splits, filter_binary_task, resolve_resample
from data.datasets import build_dataset
from data.registry import get_sampling_rate, is_known_dataset
from models.eegnet import create_eegnet
from models.spdnet import create_spdnet
from training.train_loop import train_model
from training.evaluation import Evaluator
from training.checkpointing import CheckpointManager
from utils.config import ExperimentConfig
from utils.reproducibility import set_seed, log_environment


# Dataset sampling rates / cov scales come from data.registry (single source).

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
    target_sfreq = resolve_resample(getattr(config, 'resample', None), native_sfreq)
    if target_sfreq != native_sfreq:
        print(f"Resampling: {native_sfreq} Hz (native) -> {target_sfreq} Hz")

    # Load data for all subjects at once
    X, y, meta = load_moabb_dataset(
        dataset_name=dataset_name,
        subjects=subjects,
        resample=target_sfreq,  # effective rate (config.resample, default 128 Hz)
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
    # Use 'random' for centralized training (all subjects combined) to get standard 75/10/15 split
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

    # Subject of each trial of each split.  create_splits is deterministic, so splitting
    # the trial indices with the same arguments gives the same masks.
    subject_of = None
    if getattr(config, 'head_per_subject', False):
        idx = create_splits(X=np.arange(len(y)), y=y, meta=meta, split_type=split_type,
                            val_size=val_size, test_size=test_size,
                            random_state=data_split_seed, verbose=False)
        subj = np.asarray(meta['subject'])
        subject_of = {k: subj[v[0]] for k, v in idx.items()}
        for k in split_data:
            assert np.array_equal(y[idx[k][0]], split_data[k][1])

    # Extract metadata info
    n_channels = X.shape[1]
    n_timepoints = X.shape[2]
    n_classes = len(np.unique(y))
    
    # Get class names from meta if available
    if 'event' in meta.columns:
        class_names = sorted(meta['event'].unique())
    else:
        class_names = [f"Class_{i}" for i in range(n_classes)]
    
    sampling_rate = target_sfreq
    
    info = {
        'n_channels': n_channels,
        'n_timepoints': n_timepoints,
        'n_classes': n_classes,
        'class_names': class_names,
        'sampling_rate': sampling_rate,
        'dataset_name': dataset_name,
        'subjects': subjects,
        'subject_of': subject_of,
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
    set_seed(config.seed, deterministic=getattr(config, 'deterministic', True))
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
    ds_kwargs = dict(
        normalization_type=config.normalization_type,
        estimator=config.cov_estimator,
        shrinkage=config.cov_shrinkage,
        regularization=getattr(config, 'cov_regularization', None),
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
        spdnet_params = config.get_model_params()   # may contain hidden_dim (else create_spdnet defaults)
        model = create_spdnet(
            n_classes=info['n_classes'],
            n_channels=info['n_channels'],
            seed=config.seed,
            **spdnet_params
        )
        print(f"[SPDNet] single layer: {info['n_channels']} -> {model.hidden_dim}")
    else:
        model = create_eegnet(
            n_classes=info['n_classes'],
            n_channels=info['n_channels'],
            n_timepoints=info['n_timepoints'],
            sampling_rate=info['sampling_rate'],
            **config.get_model_params()
        )
    
    head_per_subject = bool(getattr(config, 'head_per_subject', False))
    if head_per_subject:
        from models.multihead import MultiHead, SubjectLoader, SubjectTagged
        subject_ids = sorted({int(s) for v in info['subject_of'].values() for s in v})
        position = {s: k for k, s in enumerate(subject_ids)}
        model.classifier = MultiHead.from_linear(model.classifier, len(subject_ids))
        if hasattr(model, 'apply_constraints'):          # EEGNet: max-norm per head
            from models.multihead import eegnet_constraints
            model.apply_constraints = eegnet_constraints(model)

        def tag(dataset, loader, split):
            index = np.array([position[int(s)] for s in info['subject_of'][split]])
            return SubjectLoader(DataLoader(
                SubjectTagged(dataset, index), batch_size=loader.batch_size,
                shuffle=split == 'train', num_workers=config.num_workers,
                pin_memory=torch.cuda.is_available()), model.classifier)
        train_loader = tag(train_dataset, train_loader, 'train')
        val_loader = tag(val_dataset, val_loader, 'val')
        test_loader = tag(test_dataset, test_loader, 'test')
        print(f"[head per subject] {len(subject_ids)} heads")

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
        is_spdnet=is_spdnet,
        test_loader=test_loader,
    )
    
    # Final evaluation on test set.
    #
    # load_best reloads the checkpoint of the SELECTED epoch -- the best value of
    # config.selection_metric, the validation loss by default.  This is the centralised
    # half of the protocol; federated/server.py keeps the analogous round.  The test
    # split is touched exactly once, here, after selection has finished.
    print(f"\n{'='*70}")
    print("Final Test Evaluation")
    print(f"{'='*70}\n")

    if str(getattr(config, 'report_rule', 'selected')) == 'last':
        # The model in memory IS the last epoch: no checkpoint is reloaded.
        print(f"Evaluating the LAST epoch ({training_results['final_epoch']})")
    else:
        print(f"Reloading the checkpoint selected on "
              f"{training_results.get('selection_metric', 'val_loss')} "
              f"(epoch {training_results.get('best_epoch')})")
        checkpoint_manager.load_best(model, device=device)
    test_results = evaluator.evaluate_and_save(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        split_name='test',
        run_name=config.run_name
    )
    
    per_subject = None
    if head_per_subject:
        from models.multihead import per_subject_accuracy
        per_subject = per_subject_accuracy(model, test_loader, device, subject_ids)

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
        # The three 'best_val_*' figures are the metrics AT THE SELECTED EPOCH, i.e.
        # they describe one model -- the one the test numbers below come from -- rather
        # than three separate maxima taken at three different epochs.
        'training': {
            'selection_metric': training_results.get('selection_metric', 'val_loss'),
            'best_val_acc': training_results['best_val_acc'],
            'best_val_loss': training_results['best_val_loss'],
            'best_val_f1': training_results.get('best_val_f1'),
            'best_epoch': training_results.get('best_epoch'),
            'final_epoch': training_results['final_epoch'],
            'final_val_loss': training_results.get('final_val_loss'),
            'final_val_acc': training_results.get('final_val_acc'),
            'lr_schedule': training_results.get('lr_schedule'),
            'report_rule': training_results.get('report_rule'),
            'train_loss_history': training_results['history']['train_loss'],
            'test_acc_history': training_results['history'].get('test_acc'),
            'test_loss_history': training_results['history'].get('test_loss'),
            'lr_history': training_results['history']['learning_rate'],
            'epochs_budget': config.epochs,
            'stopped_early': training_results.get('stopped_early'),
            # True means the budget ran out before the stopping rule fired: the run has
            # not plateaued and the horizon must be raised before it is reported.
            'hit_budget': bool(training_results['final_epoch'] >= config.epochs
                               and not training_results.get('stopped_early')),
            'val_acc_history': training_results['history']['val_acc'],
            'val_loss_history': training_results['history']['val_loss'],
        },
        'test_metrics': {
            'accuracy': test_results['accuracy'],
            'f1_macro': test_results['f1_macro'],
            'precision_macro': test_results['precision_macro'],
            'recall_macro': test_results['recall_macro'],
            'loss': test_results['loss'],
            'per_subject_accuracy': per_subject,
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


def _build_arg_parser():
    import argparse
    from data.registry import DATASET_CONFIGS
    p = argparse.ArgumentParser(
        description="Run a centralized SPDNet/EEGNet experiment (real EEG or synthetic SPD).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Data source: exactly one of --dataset / --synthetic
    p.add_argument("--dataset", type=str, default=None, choices=sorted(DATASET_CONFIGS),
                   help="MOABB dataset (real EEG).")
    p.add_argument("--synthetic", type=str, default=None,
                   help="Path to a synthetic SPD .npz (from data/synthetic.py). "
                        "Mutually exclusive with --dataset.")
    p.add_argument("--subjects", type=int, nargs="+", default=None,
                   help="Subject IDs (real EEG). Default: all subjects of the dataset.")
    p.add_argument("--task", type=str, default="all_classes",
                   choices=["binary", "all_classes", "no_rest"])
    p.add_argument("--resample", type=float, default=128.0,
                   help="Target sampling rate (Hz); 0 keeps each dataset's native rate. "
                        "Never upsamples. For SPDNet only affects cov estimation/T-C and "
                        "load speed; for EEGNet it sets input length and the temporal kernel.")
    p.add_argument("--split-type", type=str, default="random",
                   help="create_splits strategy for real EEG (centralized default 'random').")

    # Model
    p.add_argument("--model", type=str, default="spdnet", choices=["spdnet", "eegnet"])
    p.add_argument("--hidden-dim", type=int, default=None,
                   help="SPDNet BiMap output dim (<= n_channels). Default: n_channels//2.")
    p.add_argument("--epsilon", type=float, default=1e-4, help="SPDNet ReEig floor.")
    p.add_argument("--use-batch-norm", action="store_true", help="SPDNet SPD BatchNorm.")
    p.add_argument("--head-per-subject", action="store_true",
                   help="One linear head per subject on the pooled trunk "
                        "(models/multihead.py): the capacity-matched centralised "
                        "counterpart of FedPer.")
    tn = p.add_mutually_exclusive_group()
    tn.add_argument("--trace-normalize", dest="trace_normalize", action="store_true")
    tn.add_argument("--no-trace-normalize", dest="trace_normalize", action="store_false")
    p.set_defaults(trace_normalize=True)

    # Covariance estimation (real EEG, SPDNet)
    p.add_argument("--cov-estimator", type=str, default="scm", choices=["scm", "lwf"])
    p.add_argument("--cov-shrinkage", type=float, default=0.0)
    p.add_argument("--cov-regularization", type=float, default=0.0)

    # Training
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eegnet-norm-type", type=str, default="batch",
                   choices=["batch", "group", "none"],
                   help="EEGNet normalisation. 'batch': the published architecture -- "
                        "BatchNorm, and under DP its statistics are frozen on the "
                        "public split (batch statistics would make every per-sample "
                        "gradient depend on the whole batch and break Delta=2C/B). "
                        "'group': ABLATION -- GroupNorm normalises within each sample, "
                        "so the sensitivity holds with nothing frozen and NO public "
                        "split is needed. 'none': ABLATION -- no normalisation layer at "
                        "all. Centralised EEGNet without normalisation is markedly more "
                        "sensitive to the rate and the batch size, so BOTH have to be "
                        "re-tuned here before the federated runs inherit anything. "
                        "Ignored for spdnet.")
    p.add_argument("--eegnet-norm-scope", type=str, default="local",
                   choices=["local", "federated"],
                   help="Federation scope of the normalisation parameters; it has no "
                        "effect on a centralised run and is accepted only so that a "
                        "centralised reference and its federated counterpart can be "
                        "launched with the same arguments.")
    p.add_argument("--eegnet-norm-groups", type=int, default=4,
                   help="GroupNorm group count, clamped down to a divisor of each "
                        "channel width. 1 = LayerNorm over channels.")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--early-stopping-patience", type=int, default=150,
                   help="Epochs without a STRICT improvement of the selection metric "
                        "before training stops (0 disables and runs the full budget). "
                        "Same value as the federated --early-stop-patience.")
    p.add_argument("--selection-metric", type=str, default="val_loss",
                   choices=["val_loss", "val_acc"],
                   help="Drives the plateau schedule, the stopping rule AND which "
                        "checkpoint is reloaded for the test evaluation -- all three, "
                        "on purpose. 'val_loss' is continuous, so it keeps ranking "
                        "models after the accuracy has saturated and it does not sit "
                        "on the ties a small validation split produces. Identical to "
                        "the federated setting.")
    p.add_argument("--lr-plateau-patience", type=int, default=20,
                   help="Epochs without a strict improvement before the rate is "
                        "multiplied by --lr-plateau-factor.")
    p.add_argument("--lr-plateau-factor", type=float, default=0.5)
    p.add_argument("--lr-min", type=float, default=1e-4,
                   help="Floor for the plateau schedule. Matches the federated --lr-min "
                        "so the two protocols decay into the same regime.")
    p.add_argument("--lr-schedule", type=str, default="plateau",
                   choices=["plateau", "cosine", "none"],
                   help="'cosine' decays from --learning-rate to --lr-min over --epochs, "
                        "as a function of the epoch index alone.")
    p.add_argument("--report", type=str, default="selected",
                   choices=["selected", "last"],
                   help="Model evaluated on the test set: the epoch selected on "
                        "--selection-metric, or the last epoch. 'last' requires "
                        "--early-stopping-patience 0.")
    p.add_argument("--val-size", type=float, default=0.1)
    p.add_argument("--test-size", type=float, default=0.15)

    # Misc / output
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--experiment-name", type=str, default="centralized")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--save-root", type=str, default="./experiments")
    p.add_argument("--save-dir", type=str, default=None,
                   help="Explicit output dir; default <save-root>/<experiment>/<run-name>.")
    return p


def main():
    p = _build_arg_parser()
    args = p.parse_args()

    if (args.dataset is None) == (args.synthetic is None):
        p.error("provide exactly one of --dataset or --synthetic")
    is_syn = args.synthetic is not None

    if not is_syn and args.subjects is None:
        from data.registry import get_subjects
        args.subjects = get_subjects(args.dataset)

    src = "synthetic" if is_syn else args.dataset
    if args.run_name is None:
        args.run_name = f"{args.model}_{src}_seed{args.seed}"
    save_dir = args.save_dir or os.path.join(args.save_root, args.experiment_name, args.run_name)

    # raw for EEGNet; spd for synthetic SPDNet; covariance for real SPDNet
    data_type = "raw" if args.model == "eegnet" else ("spd" if is_syn else "covariance")

    config = ExperimentConfig(
        experiment_name=args.experiment_name, run_name=args.run_name,
        dataset=src, subjects=[] if is_syn else args.subjects,
        data_type=data_type, task=args.task, split_type=args.split_type,
        cov_estimator=args.cov_estimator, cov_shrinkage=args.cov_shrinkage,
        cov_regularization=args.cov_regularization,
        model_type=args.model, spdnet_hidden_dim=args.hidden_dim,
        eegnet_norm_type=args.eegnet_norm_type,
        eegnet_norm_scope=args.eegnet_norm_scope,
        eegnet_norm_groups=args.eegnet_norm_groups,
        spdnet_use_batch_norm=args.use_batch_norm, spdnet_epsilon=args.epsilon,
        spdnet_trace_normalize=args.trace_normalize,
        head_per_subject=args.head_per_subject,
        batch_size=args.batch_size, epochs=args.epochs, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, early_stopping_patience=args.early_stopping_patience,
        selection_metric=args.selection_metric,
        lr_plateau_patience=args.lr_plateau_patience,
        lr_plateau_factor=args.lr_plateau_factor, lr_min=args.lr_min,
        lr_schedule=args.lr_schedule, report_rule=args.report,
        val_size=args.val_size, test_size=args.test_size, resample=args.resample,
        seed=args.seed, data_split_seed=args.seed, device=args.device,
        save_root=args.save_root,
    )
    run_centralized_experiment(config, src, config.subjects, save_dir,
                               synthetic_dataset=args.synthetic)


if __name__ == "__main__":
    main()