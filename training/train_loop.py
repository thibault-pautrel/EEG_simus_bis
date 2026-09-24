# file: training/train_loop.py
"""
Training loop and setup utilities for EEG motor imagery classification.
Supports both EEGNet (Euclidean) and SPDNet (Riemannian) models.

THE PROTOCOL, AND WHY IT IS WRITTEN IN ONE PLACE
------------------------------------------------
One metric, config.selection_metric (default 'val_loss'), drives all three decisions:

  * the plateau schedule   the rate is multiplied by config.lr_plateau_factor after
                           config.lr_plateau_patience epochs without a STRICT
                           improvement, with config.lr_min as a floor;
  * the stopping rule      training stops after config.early_stopping_patience epochs
                           without a strict improvement (0 runs the full budget);
  * the reported model     the checkpoint at the best value of that metric is what
                           run_centralized_experiment reloads for the test evaluation.

federated/server.py implements the same three rules on the pooled validation loss, with
the same patience values, so the centralised and federated protocols differ in the
federation and in nothing else.

Why the loss and not the accuracy.  A validation split of a few dozen trials makes the
accuracy a step function: it ties, and a rule that needs a STRICT improvement to reset
its counter treats a tie as a failure.  The schedule then halves the rate, and the
stopping rule then fires, on quantisation rather than on convergence.  The loss is
continuous and keeps ranking models after the accuracy has saturated.
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from typing import Dict, Tuple, Any
from tqdm import tqdm
import math
import warnings

# Handle imports for both package usage and standalone testing
try:
    from models.spdnet import fix_batch_norm_dtype
except ModuleNotFoundError:
    # Running as standalone script - add parent to path
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.spdnet import fix_batch_norm_dtype


# SPDNet is trained with ordinary (Euclidean) Adam; the Stiefel constraint on
# the BiMap weight is enforced by an explicit polar projection after every
# optimizer step (model.project_stiefel() in train_epoch). That is a projected-
# gradient / retraction scheme, NOT a Riemannian optimizer.


def setup_training(
    model: nn.Module,
    config: Any,  # ExperimentConfig
    device: torch.device,
    is_spdnet: bool = False
) -> Tuple[Optimizer, Any]:
    """
    Setup optimizer and learning rate scheduler.
    
    Args:
        model: Model to train
        config: ExperimentConfig with training hyperparameters
        device: Device for training
        is_spdnet: Whether model is SPDNet (Euclidean Adam + Stiefel projection)
    
    Returns:
        Tuple of (optimizer, scheduler)
    """
    lr = config.learning_rate
    weight_decay = getattr(config, 'weight_decay', 0.0)
    
    # Select optimizer based on model type
    if is_spdnet:
        # Ordinary Adam; the Stiefel constraint is enforced by an explicit
        # polar projection after each optimizer step (project_stiefel), not by
        # a Riemannian optimizer.
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            eps=1e-8  # Standard epsilon for numerical stability
        )
        print("Using Adam optimizer for SPDNet (Stiefel weights projected after each step)")

        # Fix BatchNormSPD dtype issues
        fix_batch_norm_dtype(model, device)
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        print("Using Adam optimizer")
    
    schedule = str(getattr(config, 'lr_schedule', 'plateau')).lower()
    if schedule in ('cosine', 'none'):
        # No scheduler object.  For 'cosine' the rate is set at the start of every epoch
        # by epoch_lr(), a function of the epoch index alone: nothing reads validation.
        if schedule == 'cosine':
            print(f"Cosine schedule: {lr:g} -> {config.lr_min:g} over {config.epochs} "
                  f"epochs")
        else:
            print(f"Constant rate {lr:g}")
        return optimizer, None
    if schedule != 'plateau':
        raise ValueError(f"lr_schedule={schedule!r} is not supported centrally "
                         "(use 'plateau', 'cosine' or 'none')")

    # ReduceLROnPlateau on the SAME metric that drives selection and early stopping,
    # with the patience, factor and floor taken from the config rather than hard-coded,
    # so the centralised schedule and compute_round_lr() in federated/server.py are the
    # same schedule with the same numbers.
    #
    # threshold=0.0 with threshold_mode='abs' means a STRICT improvement resets the
    # counter, which is the rule the federated plateau applies too.  The previous 1e-4
    # absolute threshold quietly declared a 0.00009 gain to be no progress.
    metric = str(getattr(config, 'selection_metric', 'val_loss')).lower()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min' if metric == 'val_loss' else 'max',
        factor=float(getattr(config, 'lr_plateau_factor', 0.5)),
        patience=int(getattr(config, 'lr_plateau_patience', 20)),
        threshold=0.0,
        threshold_mode='abs',
        min_lr=float(getattr(config, 'lr_min', 1e-4)),
    )
    print(f"Plateau schedule on {metric}: x{getattr(config, 'lr_plateau_factor', 0.5)} "
          f"after {getattr(config, 'lr_plateau_patience', 20)} epochs without a strict "
          f"improvement, floor {getattr(config, 'lr_min', 1e-4)}")

    return optimizer, scheduler

def epoch_lr(base_lr: float, epoch: int, total_epochs: int, lr_min: float) -> float:
    """Cosine rate of epoch `epoch` (1-indexed).

    Same formula as federated/server.py:compute_round_lr, with t = (epoch-1)/(E-1):
    the first epoch runs at base_lr, the last at lr_min.  Both tiers therefore decay
    identically, in epochs for one and in rounds for the other.
    """
    if total_epochs <= 1:
        return base_lr
    t = (epoch - 1) / (total_epochs - 1)
    lr = lr_min + (base_lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * t))
    return max(lr, lr_min)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    apply_constraints: bool = False,
    desc: str = "Training",
) -> Tuple[float, float]:
    """
    Train model for one epoch.
    
    Args:
        model: Model to train
        dataloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        apply_constraints: Whether to apply max-norm constraints (for EEGNet)
        desc: Description for progress bar
    
    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=desc, leave=False)
    for inputs, labels in pbar:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        optimizer.step()
        
        # Apply max-norm constraints (EEGNet only)
        if apply_constraints and hasattr(model, 'apply_constraints'):
            model.apply_constraints()
        # SPDNet (Option B): project BiMap weights back onto Stiefel via uf.
        if hasattr(model, 'project_stiefel'):
            model.project_stiefel()
        
        # Compute metrics
        _, predicted = outputs.max(1)
        batch_size = labels.size(0)
        correct += predicted.eq(labels).sum().item()
        total += batch_size
        running_loss += loss.item() * batch_size
        
        # Update progress bar (handle BlockingIOError in non-interactive environments)
        try:
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{correct/total:.4f}'
            })
        except BlockingIOError:
            pass  # Skip update when stdout buffer is full (e.g., SLURM batch jobs)
    
    avg_loss = running_loss / total
    accuracy = correct / total
    
    return avg_loss, accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    config: Any,  # ExperimentConfig
    device: torch.device,
    checkpoint_manager: Any,  # CheckpointManager
    evaluator: Any,  # Evaluator
    is_spdnet: bool = False,
    test_loader: Any = None,
) -> Dict[str, Any]:
    """
    Main training loop.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        config: ExperimentConfig with training parameters
        device: Device for training
        checkpoint_manager: CheckpointManager for saving/loading
        evaluator: Evaluator for validation
        is_spdnet: Whether model is SPDNet
    
    Returns:
        Dictionary containing training history
    """
    # Setup
    model = model.to(device)
    if is_spdnet:
        fix_batch_norm_dtype(model, device)
        print(f"SPDNet BatchNorm buffers fixed to {device}")

    optimizer, scheduler = setup_training(
        model, config, device, is_spdnet
    )
    
    # Training state
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1_macro': [],
        'test_loss': [],
        'test_acc': [],
        'learning_rate': [],
        'epoch': []
    }
    
    # Selection and early stopping run on ONE metric (see the module docstring).
    selection_metric = str(getattr(config, 'selection_metric', 'val_loss')).lower()
    if selection_metric not in ('val_loss', 'val_acc'):
        raise ValueError("selection_metric must be 'val_loss' or 'val_acc', got "
                         f"{selection_metric!r}")
    lower_is_better = selection_metric == 'val_loss'

    # best_val_loss / best_val_acc / best_val_f1 are the metrics AT THE SELECTED EPOCH,
    # not the best value each one reaches: they describe one model, which is the model
    # the test evaluation will run on.
    best_val_loss = float('inf')
    best_val_acc = -float('inf')
    best_val_f1 = -float('inf')
    best_score = float('inf') if lower_is_better else -float('inf')
    best_epoch = None
    patience_counter = 0
    early_stopping_patience = int(getattr(config, 'early_stopping_patience', 150))
    schedule = str(getattr(config, 'lr_schedule', 'plateau')).lower()
    report_rule = str(getattr(config, 'report_rule', 'selected')).lower()
    if report_rule == 'last' and early_stopping_patience > 0:
        raise ValueError("report_rule='last' needs early_stopping_patience=0: with "
                         "early stopping, the last epoch is chosen by the validation "
                         "data.")
    
    # Resume from checkpoint if exists
    start_epoch = checkpoint_manager.load_latest(model, optimizer, device)
    if start_epoch > 1:
        print(f"Resumed from epoch {start_epoch - 1}")
        # Load history if available
        saved_history = checkpoint_manager.load_history()
        if saved_history:
            history = saved_history
            series = history['val_loss'] if lower_is_better else history['val_acc']
            if series:
                pos = (min(range(len(series)), key=lambda i: series[i]) if lower_is_better
                       else max(range(len(series)), key=lambda i: series[i]))
                best_val_loss = history['val_loss'][pos]
                best_val_acc = history['val_acc'][pos]
                best_val_f1 = history['val_f1_macro'][pos]
                best_epoch = history['epoch'][pos]
                best_score = best_val_loss if lower_is_better else best_val_acc
                patience_counter = len(series) - 1 - pos
            print(f"Restored selected epoch {best_epoch} on {selection_metric} - "
                  f"Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.4f}")
            
    # Print training info
    print(f"\n{'='*70}")
    print(f"Starting training for {config.epochs} epochs")
    print(f"Model: {model.__class__.__name__}")
    print(f"Device: {device}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Batch size: {train_loader.batch_size}")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Selection metric: {selection_metric}")
    print(f"Early stopping patience: {early_stopping_patience}"
          + ("  (0 = disabled, the full budget is run)"
             if early_stopping_patience == 0 else ""))
    print(f"{'='*70}\n")
    
    # Training loop.  `epoch` is defined even when a resumed run has nothing left to do.
    epoch = start_epoch - 1
    for epoch in range(start_epoch, config.epochs + 1):
        print(f"\nEpoch {epoch}/{config.epochs}")
        print("-" * 50)
        if schedule == 'cosine':
            lr_now = epoch_lr(config.learning_rate, epoch, config.epochs, config.lr_min)
            for group in optimizer.param_groups:
                group['lr'] = lr_now
        
        # Training
        train_loss, train_acc = train_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            apply_constraints=(not is_spdnet),
            desc=f"Epoch {epoch} [Train]",
        )

        # Validation
        val_loss, val_acc, val_metrics = evaluator.evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            desc=f"Epoch {epoch} [Val]"
        )

        # Test curve, for the figures only.  Nothing reads it: no schedule, no stopping,
        # no selection.
        if test_loader is not None:
            test_loss, test_acc, _ = evaluator.evaluate(
                model=model, dataloader=test_loader, criterion=criterion,
                device=device, desc=f"Epoch {epoch} [Test]")
        else:
            test_loss, test_acc = float('nan'), float('nan')
        
        # Update history
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1_macro'].append(val_metrics['f1_macro'])
        history.setdefault('test_loss', []).append(test_loss)
        history.setdefault('test_acc', []).append(test_acc)
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        # Learning-rate scheduling on the SELECTION metric, so the schedule and the
        # stopping rule cannot disagree about what counts as progress.
        if scheduler is not None:
            scheduler.step(val_loss if lower_is_better else val_acc)
        
        # Print epoch summary
        print(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, "
              f"F1: {val_metrics['f1_macro']:.4f}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Selection + early stopping, both on config.selection_metric.  The other
        # metrics are still tracked and reported, and none of them drives anything.
        val_f1 = val_metrics['f1_macro']
        score = val_loss if lower_is_better else val_acc
        is_best = (score < best_score) if lower_is_better else (score > best_score)
        if is_best:
            best_score = score
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            print(f"New best on {selection_metric}: Val Loss {val_loss:.4f}, "
                  f"Val Acc {val_acc:.4f}, F1 {val_f1:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement on {selection_metric} for {patience_counter}"
                  f"/{early_stopping_patience} epochs")

        # Save BEFORE the stopping test.  The epoch that trips the rule still belongs in
        # the history, and `is_best` still has to reach the checkpoint manager: its
        # 'best' file is what run_centralized_experiment reloads for the test
        # evaluation, so an epoch that is best and also the last one must not be
        # silently dropped.
        checkpoint_manager.save(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics={'val_acc': val_acc, 'val_loss': val_loss},
            history=history,
            is_best=is_best
        )

        # Early stopping on the same metric.  0 disables it and runs the full budget.
        if early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
            print(f"\nEarly stopping after {epoch} epochs "
                  f"({patience_counter} without improvement on {selection_metric})")
            print(f"Selected epoch: {best_epoch}")
            print(f"Validation loss at that epoch: {best_val_loss:.4f}")
            print(f"Validation accuracy at that epoch: {best_val_acc:.4f}")
            break

    
    print(f"\n{'='*70}")
    print("Training completed!")
    print(f"Selected epoch ({selection_metric}): {best_epoch} of {epoch} run")
    print(f"Validation loss at that epoch:     {best_val_loss:.4f}")
    print(f"Validation accuracy at that epoch: {best_val_acc:.4f}")
    if early_stopping_patience > 0 and epoch >= config.epochs:
        print("NOTE: the epoch budget was exhausted without the stopping rule firing. "
              "This run has not plateaued; raise --epochs before reporting it.")
    print(f"{'='*70}\n")

    # Recompute the selected epoch from the history rather than trusting the loop
    # variable, so a resumed run reports exactly what an uninterrupted one would.  Ties
    # go to the EARLIEST epoch, which is the same rule the plateau and stopping
    # counters apply: a later epoch that only equals the best has not improved on it.
    #
    # No import from training.selection here.  That helper ranks on accuracy, and the
    # protocol now selects on the validation loss; calling it would put two different
    # definitions of "the selected model" in one pipeline.
    series = history['val_loss'] if lower_is_better else history['val_acc']
    if series:
        best_pos = (min(range(len(series)), key=lambda i: series[i]) if lower_is_better
                    else max(range(len(series)), key=lambda i: series[i]))
        best_epoch = history['epoch'][best_pos]
        best_val_loss = history['val_loss'][best_pos]
        best_val_acc = history['val_acc'][best_pos]
        best_val_f1 = history['val_f1_macro'][best_pos]

    return {
        'history': history,
        'selection_metric': selection_metric,
        # Metrics AT THE SELECTED EPOCH -- one model, not three separate maxima.
        'best_val_loss': best_val_loss,
        'best_val_acc': best_val_acc,
        'best_val_f1': best_val_f1,
        'best_epoch': best_epoch,
        # Metrics of the LAST epoch: the model report_rule='last' evaluates, and the
        # score the sweeps rank on.
        'final_val_loss': history['val_loss'][-1] if history['val_loss'] else float('nan'),
        'final_val_acc': history['val_acc'][-1] if history['val_acc'] else float('nan'),
        'lr_schedule': schedule,
        'report_rule': report_rule,
        'final_epoch': epoch,
        'stopped_early': bool(early_stopping_patience > 0
                              and patience_counter >= early_stopping_patience),
    }


# ==================== Tests ====================
if __name__ == "__main__":
    print("Testing train_loop components...\n")
    
    def test_scheduler_reduces_lr():
        """Verify LR reduction works with val_loss monitoring"""
        print("Testing learning rate scheduler...")
        model = torch.nn.Linear(10, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=75, factor=0.5, threshold=0.0001
        )
        
        initial_lr = optimizer.param_groups[0]['lr']
        print(f"  Initial LR: {initial_lr}")
        
        # Simulate training with no improvement (constant high val_loss)
        for epoch in range(80):
            scheduler.step(1.0)  # Constant high val_loss
            current_lr = optimizer.param_groups[0]['lr']
            if epoch % 20 == 0:
                print(f"  Epoch {epoch+1}: LR = {current_lr}")
        
        # LR should have reduced after patience+1 epochs
        current_lr = optimizer.param_groups[0]['lr']
        assert current_lr < initial_lr, f"LR not reduced: {current_lr} >= {initial_lr}"
        print(f"  ✓ LR correctly reduced to {current_lr}")
        print()
    
    # Run tests
    try:
        test_scheduler_reduces_lr()
        print("All tests passed!")
    except AssertionError as e:
        print(f"Test failed: {e}")
        import sys
        sys.exit(1)