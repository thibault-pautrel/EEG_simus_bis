# file: experiments/run_federated_experiment.py
"""
Run federated learning experiment for EEG motor imagery classification.

This trains a global model using federated learning across multiple clients,
where each client holds the data of a group of subjects (subject-based non-IID
partitioning).

Key features:
- Supports both EEGNet (Euclidean) and SPDNet (Riemannian) models
- Aggregation strategies: fedavg, projavg, rlavg, retavg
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
from federated.fl_config import FLConfig
from federated.client import FLClient, DATASET_SAMPLING_RATES
from federated.server import FLServer, create_fl_clients
from utils.reproducibility import set_seed, log_environment
from data.data_utils import DATASET_CONFIGS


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

    if verbose:
        print(f"\n{'='*70}")
        print("FEDERATED LEARNING EXPERIMENT")
        print(f"{'='*70}")
        print(f"Dataset: {dataset_name}")
        print(f"Subjects: {subjects}")
        print(f"Model: {config.model_type}")
        print(f"Subjects per client: {config.fl_subjects_per_client}")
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
    
    # Get data info from first client (n_channels/n_timepoints/sampling_rate are
    # shared across clients). n_classes, however, must be the GLOBAL label-space
    # size: under label skew a single client may be missing a class, so deriving
    # it from one client would build too small a head and crash training. Take
    # the union of classes seen across all clients.
    data_info = clients[0].info
    _seen = set()
    for c in clients:
        _seen.update(c.info.get('classes') or range(c.info['n_classes']))
    n_classes = (max(_seen) + 1) if _seen else data_info['n_classes']
    if n_classes != data_info['n_classes'] and verbose:
        print(f"[info] global n_classes={n_classes} (client 0 saw "
              f"{data_info['n_classes']}); using the union across clients.")
    
    # Create global model
    if is_spdnet:
        spdnet_params = config.get_model_params()   # may contain hidden_dim (else create_spdnet defaults)
        global_model = create_spdnet(
            n_classes=n_classes,
            n_channels=data_info['n_channels'],
            seed=config.seed,
            **spdnet_params
        )
        # Head max-norm. Set EXPLICITLY rather than relying on get_model_params()'s
        # field->kwarg mapping, so the knob works regardless of how that method
        # selects fields. None (the default) leaves apply_constraints() a NO-OP, so
        # every pre-existing SPDNet run -- centralized, FL non-DP, FL DP -- is
        # reproduced bit-for-bit: the attribute is a plain float, not a Parameter or
        # Buffer, so state_dict() is unchanged and old checkpoints still load.
        global_model.classifier_max_norm = getattr(
            config, "spdnet_classifier_max_norm", None)
        print(f"[SPDNet] single layer: {data_info['n_channels']} -> {global_model.hidden_dim}")
        if global_model.classifier_max_norm is not None:
            # FAIL FAST. Both training paths invoke the constraint through
            #     if hasattr(model, "apply_constraints"): model.apply_constraints()
            # (client.py:341 for non-DP, dp_grad.dp_local_step for DP). On a spdnet.py
            # that predates apply_constraints(), that hasattr is False -- so the line
            # above sets a plain attribute NOTHING EVER READS, the run completes, the
            # flag is faithfully recorded in fl_results.json's config, and the output is
            # BIT-IDENTICAL to the max-norm-off run. A silent no-op that looks like a
            # negative result is the worst possible failure mode, so refuse to start.
            if not hasattr(global_model, "apply_constraints"):
                raise RuntimeError(
                    "--spdnet-classifier-max-norm was given "
                    f"(={global_model.classifier_max_norm}), but this SPDNet has no "
                    "apply_constraints() method, so the constraint would be SILENTLY "
                    "IGNORED and the run would be bit-identical to max-norm-off. "
                    "Deploy the spdnet.py that defines apply_constraints()."
                )
            _rows = global_model.classifier.weight.shape[0]
            print(f"[SPDNet] classifier max-norm: {global_model.classifier_max_norm} "
                  f"(row-wise, applied after every optimiser step; free in the DP "
                  f"budget -- post-processing of an already-private iterate)")
            print(f"[SPDNet]   -> this bounds ||W_cls||_F by "
                  f"sqrt({_rows}) * {global_model.classifier_max_norm} = "
                  f"{_rows ** 0.5 * float(global_model.classifier_max_norm):.4f}; "
                  f"if head_norm in round_history ever EXCEEDS that, the constraint "
                  f"is not being applied.")

        # Fix BatchNorm dtype if needed
        global_model.to(device)
        fix_batch_norm_dtype(global_model, device)
    else:
        global_model = create_eegnet(
            n_classes=n_classes,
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

    # ---- DP setup (DP-FedRie): derive m_star/m_max, median-C, calibrate sigma ----
    dp_budget = None
    if getattr(config, "dp_enabled", False):
        from federated.privacy.orchestration import setup_dp
        dp_budget = setup_dp(config, clients, global_model,
                             nn.CrossEntropyLoss(), device, verbose=verbose)
    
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
        select_metric='avg_val_acc', report_metrics=('global_test_acc', 'avg_test_f1')
    )
    best_acc, best_f1 = _sel['global_test_acc'], _sel['avg_test_f1']
    
    # Save global model
    model_path = os.path.join(save_dir, 'global_model_final.pt')
    server.save_global_model(model_path)
    
    # Save training history
    history_path = os.path.join(save_dir, 'fl_history.json')
    with open(history_path, 'w') as f:
        json.dump(server.round_history, f, indent=2)
    
    # Compile FL info
    fl_info = {
        'n_clients': len(clients),
        'subjects_per_client': config.fl_subjects_per_client,
        'total_rounds': config.fl_rounds,
        'local_epochs': config.fl_local_epochs,
        'aggregation': config.fl_aggregation,
        'client_subjects': [c.subjects for c in clients],
        'client_train_samples': [c.n_samples for c in clients]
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
        'dp_budget': dp_budget,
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
        print(f"Best Round: {best_round}")
        print(f"Best Test Accuracy: {best_acc:.4f}")
        print(f"Best Test F1 (macro): {best_f1:.4f}")
        print(f"Final Test Accuracy: {final_metrics.get('global_test_acc', 0):.4f}")
        print(f"Final Test F1: {final_metrics.get('avg_test_f1', 0):.4f}")
        print(f"Results saved to: {save_dir}")
        print(f"{'='*70}\n")
    
    return results

def _build_arg_parser():
    import argparse
    from data.registry import DATASET_CONFIGS
    p = argparse.ArgumentParser(
        description="Run a federated SPDNet/EEGNet experiment (real EEG or synthetic SPD clients).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Data source: exactly one of --dataset / --synthetic-clients
    p.add_argument("--dataset", type=str, default=None, choices=sorted(DATASET_CONFIGS),
                   help="MOABB dataset (real EEG); clients = groups of subjects.")
    p.add_argument("--synthetic-clients", type=str, default=None,
                   help="Path to a synthetic SPD .npz; each stored client becomes an FL client. "
                        "Mutually exclusive with --dataset.")
    p.add_argument("--subjects", type=int, nargs="+", default=None,
                   help="Subject IDs (real EEG). Default: all subjects of the dataset.")
    p.add_argument("--task", type=str, default="all_classes",
                   choices=["binary", "all_classes", "no_rest"])

    # Federated
    p.add_argument("--aggregation", type=str, default="fedavg",
                   choices=["fedavg", "projavg", "rlavg", "retavg"])
    p.add_argument("--subjects-per-client", type=int, default=5,
                   help="Real EEG only; subjects grouped per client.")
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--local-epochs", type=int, default=6)
    p.add_argument("--client-fraction", type=float, default=1.0)
    p.add_argument("--local-fc", dest="local_fc", action="store_true",
                   help="Keep the classifier head strictly local (personalized pFL); "
                        "only BiMap/conv weights are aggregated. Default: aggregate the head.")
    p.add_argument("--weight-by-samples", action="store_true",
                   help="Weight aggregation by client sample count (default: uniform).")
    p.add_argument("--local-val-size", type=float, default=0.10,
                   help="Validation fraction of the global split (shared with centralized "
                        "val_size; keep equal across runs for a fair comparison).")
    p.add_argument("--local-test-size", type=float, default=0.15,
                   help="Test fraction of the global split (shared with centralized test_size).")

    # Model
    p.add_argument("--model", type=str, default="spdnet", choices=["spdnet", "eegnet"])
    p.add_argument("--hidden-dim", type=int, default=None,
                   help="SPDNet BiMap output dim (<= n_channels). Default: n_channels//2.")
    p.add_argument("--epsilon", type=float, default=1e-4)
    p.add_argument("--use-batch-norm", action="store_true")
    p.add_argument("--spdnet-classifier-max-norm", type=float, default=None,
                   help="Row-wise max-norm on the SPDNet classifier, applied after "
                        "every optimiser step (EEGNet has always had one at 0.25; "
                        "SPDNet had none). Default None = NO-OP, so existing results "
                        "are reproduced exactly. Under DP the head's gradient is "
                        "noise-dominated and Adam is scale-free, so an unconstrained "
                        "head random-walks and the logits decay to noise late in "
                        "training. Free in the budget (post-processing). Try 1.0.")
    p.add_argument("--dropout", type=float, default=0.0)
    tn = p.add_mutually_exclusive_group()
    tn.add_argument("--trace-normalize", dest="trace_normalize", action="store_true")
    tn.add_argument("--no-trace-normalize", dest="trace_normalize", action="store_false")
    p.set_defaults(trace_normalize=True)

    # Covariance (real EEG, SPDNet)
    p.add_argument("--cov-estimator", type=str, default="scm", choices=["scm", "lwf"])
    p.add_argument("--cov-shrinkage", type=float, default=0.0)
    p.add_argument("--cov-regularization", type=float, default=0.0)

    # Training
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lr-schedule", type=str, default="none")
    p.add_argument("--lr-min", type=float, default=1e-4)
    p.add_argument("--resample", type=float, default=128.0,
                   help="Target sampling rate (Hz); 0 keeps native. Never upsamples.")

    # Differential privacy (DP-FedRie)
    p.add_argument("--dp-enabled", action="store_true",
                   help="Enable record-level DP (per-sample clip + tangent noise).")
    p.add_argument("--dp-target-eps", type=float, default=3.0)
    p.add_argument("--dp-target-delta", type=float, default=1e-5)
    p.add_argument("--dp-clip-C", type=float, default=None,
                   help="Fixed clip C; default None -> global median heuristic at warmup.")
    p.add_argument("--dp-sigma-override", type=float, default=None,
                   help="Train at this EXACT noise sigma instead of calibrating to "
                        "(eps,delta). Use to run the PriRFed-native budget: pass the "
                        "Theorem-7 sigma_A from clip_report. setup_dp then skips "
                        "calibration and reports the DP-FedRie realized eps at this sigma.")
    p.add_argument("--dp-warmup-source", type=str, default="val",
                   choices=["train", "val", "test"])
    p.add_argument("--spdnet-federation-mode", type=str, default="full",
                   choices=["full", "bimap_only"])
    p.add_argument("--dp-per-block-clip", action="store_true",
                   help="Clip trunk and head SEPARATELY (C_trunk, C_head) and add "
                        "anisotropic noise sigma_g = C_g * s / sqrt(w_g). Same "
                        "(eps,delta) for EVERY allocation w: the accountant is called "
                        "at C_eff = 1, since mu0 = (2/B) sqrt(sum_g (C_g/sigma_g)^2) "
                        "= 2/(B s) whenever sum_g w_g = 1. Removes the trunk's "
                        "dependence on the head's gradient scale. See "
                        "--dp-block-alloc, which chooses w.")
    p.add_argument("--dp-block-alloc", type=str, default="equal_sensitivity",
                   choices=["equal_sensitivity", "equal_snr", "manual"],
                   help="NOISE ALLOCATION across blocks, at FIXED (eps,delta). The "
                        "budget constrains only sum_g r_g^2 (r_g = C_g/sigma_g), so "
                        "any w on the simplex is admissible: sigma_g = C_g*s/sqrt(w_g) "
                        "gives mu0 = 2/(B*s) for every w. It is a FREE design "
                        "parameter and it sets each block's per-coordinate SNR, "
                        "sqrt(w_g/d_g)/s.  'equal_sensitivity' = w_g = 1/G, the legacy "
                        "sigma_g = C_g*s rule (reproduced bit-for-bit); it starves "
                        "whichever block carries the signal when the clips are very "
                        "unequal.  'equal_snr' = w_g proportional to the block's "
                        "EFFECTIVE (tangent, for Stiefel) dimension -> equal "
                        "per-coordinate SNR; recommended.  'manual' = set "
                        "--dp-block-w-head.  Requires --dp-per-block-clip (with a "
                        "joint clip G=1 and the allocation is inert).")
    p.add_argument("--dp-block-w-head", type=float, default=None,
                   help="Weight w_head on the classifier block when "
                        "--dp-block-alloc=manual. w_head -> 1 recovers the joint "
                        "clip's noise shape; w_head = 0.5 is the legacy rule. The "
                        "remainder (1 - w_head) is split over the other blocks in "
                        "proportion to their dimension.")
    p.add_argument("--dp-accountant-h", type=float, default=0.01,
                   help="Privacy-loss lattice spacing. Refined internally to "
                        "min(h, mu0/40): the discretisation slack is O(h) PER STEP and "
                        "accumulates over the composition, so it must scale with mu0. "
                        "Leave at 0.01.")
    p.add_argument("--dp-accountant-bound", type=str, default="upper",
                   choices=["upper", "exact"],
                   help="DEPRECATED -- accepted and IGNORED. The per-step f-DP profile "
                        "is now closed form and the composed PLD provably dominates it "
                        "(certify().min_gap >= 0), so the reported eps is ALWAYS a "
                        "certified upper bound. There is no longer an 'exact' mode.")
    p.add_argument("--dp-no-dropout", dest="dp_dropout_active", action="store_false",
                   help="Run the per-sample DP pass with dropout DISABLED. This is the "
                        "PRE-FIX behaviour: privatized_fed_grads ran under model.eval(), "
                        "which turns nn.Dropout into the identity, so DP-EEGNet trained at "
                        "effective dropout=0 while its non-DP baseline trained at 0.5 -- "
                        "part of the reported DP gap was a REGULARISATION gap, not a "
                        "privacy gap. Keep this OFF for real runs; use it only for the "
                        "ablation that isolates the two. No-op for SPDNet "
                        "(spdnet_dropout=0.0). Dropout masks are data-independent "
                        "randomness, so conditioning on them leaves the 2C/B sensitivity "
                        "-- and the whole privacy analysis -- untouched.")
    p.set_defaults(dp_dropout_active=True)

    # Misc / output
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--experiment-name", type=str, default="federated")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--save-root", type=str, default="./experiments")
    p.add_argument("--save-dir", type=str, default=None,
                   help="Explicit output dir; default <save-root>/<experiment>/<run-name>.")
    return p


def main():
    p = _build_arg_parser()
    args = p.parse_args()

    if (args.dataset is None) == (args.synthetic_clients is None):
        p.error("provide exactly one of --dataset or --synthetic-clients")
    is_syn = args.synthetic_clients is not None

    if not is_syn and args.subjects is None:
        from data.registry import get_subjects
        args.subjects = get_subjects(args.dataset)
    subjects = [] if is_syn else args.subjects

    src = "synthetic" if is_syn else args.dataset
    if args.run_name is None:
        args.run_name = f"{args.model}_{args.aggregation}_{src}_seed{args.seed}"
    save_dir = args.save_dir or os.path.join(args.save_root, args.experiment_name, args.run_name)

    data_type = "raw" if args.model == "eegnet" else ("spd" if is_syn else "covariance")

    config = FLConfig(
        experiment_name=args.experiment_name, run_name=args.run_name,
        dataset=src, subjects=subjects, data_type=data_type, task=args.task,
        cov_estimator=args.cov_estimator, cov_shrinkage=args.cov_shrinkage,
        cov_regularization=args.cov_regularization,
        model_type=args.model, spdnet_hidden_dim=args.hidden_dim,
        spdnet_use_batch_norm=args.use_batch_norm, spdnet_epsilon=args.epsilon,
        spdnet_dropout=args.dropout, spdnet_trace_normalize=args.trace_normalize,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, seed=args.seed, data_split_seed=args.seed,
        device=args.device, save_root=args.save_root,
        fl_aggregation=args.aggregation, fl_subjects_per_client=args.subjects_per_client,
        fl_rounds=args.rounds, fl_local_epochs=args.local_epochs,
        fl_client_fraction=args.client_fraction, fl_weight_by_samples=args.weight_by_samples,
        fl_local_fc=args.local_fc,
        val_size=args.local_val_size, test_size=args.local_test_size,
        lr_schedule=args.lr_schedule, lr_min=args.lr_min, resample=args.resample,
        dp_enabled=args.dp_enabled, dp_target_eps=args.dp_target_eps,
        dp_target_delta=args.dp_target_delta,
        dp_clip_C=(float("nan") if args.dp_clip_C is None else args.dp_clip_C),
        dp_warmup_source=args.dp_warmup_source,
        spdnet_federation_mode=args.spdnet_federation_mode,
        dp_accountant_h=args.dp_accountant_h,
        dp_accountant_bound=args.dp_accountant_bound,
        dp_per_block_clip=args.dp_per_block_clip,
        dp_block_alloc=args.dp_block_alloc,
        dp_block_w_head=args.dp_block_w_head,
        dp_dropout_active=args.dp_dropout_active,
        spdnet_classifier_max_norm=args.spdnet_classifier_max_norm,
    )
    # PriRFed-native (b): train at an externally supplied sigma (e.g. Thm-7 sigma_A).
    config.dp_sigma_override = (None if args.dp_sigma_override is None
                                else float(args.dp_sigma_override))
    run_federated_experiment(config, src, subjects, save_dir,
                             synthetic_clients=args.synthetic_clients)


if __name__ == "__main__":
    main()