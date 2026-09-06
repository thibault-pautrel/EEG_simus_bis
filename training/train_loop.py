# file: training/train_loop.py
"""
Training loop and setup utilities for EEG motor imagery classification.
Supports both EEGNet (Euclidean) and SPDNet (Riemannian) models.
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from typing import Dict, Tuple, Any
from tqdm import tqdm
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
    
    # ReduceLROnPlateau scheduler. Tracks the SAME metric used for selection /
    # early stopping (validation accuracy), maximizing it (patience 20, factor 0.5).
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',  # Maximize validation accuracy
        factor=0.5,
        patience=20,
        threshold=0.0001,
        threshold_mode='abs',
        min_lr=1e-6
    )
    
    return optimizer, scheduler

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
    is_spdnet: bool = False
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
        'learning_rate': [],
        'epoch': []
    }
    
    best_val_loss = float('inf')
    best_val_acc = -float('inf')  # selection + early stopping criterion
    best_val_f1 = -float('inf')   # tracked for logging/reporting only
    patience_counter = 0
    early_stopping_patience = getattr(config, 'early_stopping_patience', 75)
    
    # Resume from checkpoint if exists
    start_epoch = checkpoint_manager.load_latest(model, optimizer, device)
    if start_epoch > 1:
        print(f"Resumed from epoch {start_epoch - 1}")
        # Load history if available
        saved_history = checkpoint_manager.load_history()
        if saved_history:
            history = saved_history
            best_val_loss = min(history['val_loss']) if history['val_loss'] else float('inf')
            best_val_acc = max(history['val_acc']) if history['val_acc'] else -float('inf')
            best_val_f1 = max(history['val_f1_macro']) if history['val_f1_macro'] else -float('inf')
            print(f"Restored best metrics - Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.4f}")
            
    # Print training info
    print(f"\n{'='*70}")
    print(f"Starting training for {config.epochs} epochs")
    print(f"Model: {model.__class__.__name__}")
    print(f"Device: {device}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Batch size: {train_loader.batch_size}")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Early stopping patience: {early_stopping_patience}")
    print(f"{'='*70}\n")
    
    # Training loop
    for epoch in range(start_epoch, config.epochs + 1):
        print(f"\nEpoch {epoch}/{config.epochs}")
        print("-" * 50)
        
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
        
        # Update history
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1_macro'].append(val_metrics['f1_macro'])
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        # Learning rate scheduling (track validation accuracy, the selection metric)
        scheduler.step(val_acc)
        
        # Print epoch summary
        print(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, "
              f"F1: {val_metrics['f1_macro']:.4f}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Selection + early stopping on validation accuracy (unified policy;
        # see training/selection.py). val_loss and macro-F1 are still tracked
        # and reported, but never drive selection.
        val_f1 = val_metrics['f1_macro']
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_val_f1 = val_f1
            patience_counter = 0
            print(f"✓ New best model! Val Acc: {val_acc:.4f} (F1 {val_f1:.4f}, Loss {val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter}/{early_stopping_patience} epochs")

        # Early stopping (monitor validation accuracy with patience 75)
        if patience_counter >= early_stopping_patience:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            print(f"Best validation loss: {best_val_loss:.4f}")
            print(f"Best validation accuracy: {best_val_acc:.4f}")
            break

        # Save checkpoint
        checkpoint_manager.save(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics={'val_acc': val_acc, 'val_loss': val_loss},
            history=history,
            is_best=is_best
        )
        
    
    print(f"\n{'='*70}")
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"{'='*70}\n")
    
        # T is p75 over seeds of (final_epoch - early_stopping_patience), which equals the
    # peak epoch exactly on any early-stopped run.  Recording the peak directly costs
    # nothing and detects the one case where the two differ: a run that hit the epoch
    # cap without ever tripping early stopping.
    from training.selection import best_index
    best_pos = best_index(history['val_acc'], 'val_acc') if history['val_acc'] else None
    return {
        'history': history,
        'best_val_loss': best_val_loss,
        'best_val_acc': best_val_acc,
        'best_epoch': history['epoch'][best_pos] if best_pos is not None else None,
        'final_epoch': epoch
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