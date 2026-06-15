# file: training/checkpointing.py
"""
Checkpoint management for model training.
Handles saving, loading, and resuming from checkpoints.
"""

import os
import json
import torch
import torch.nn as nn
from torch.optim import Optimizer
from pathlib import Path
from typing import Dict, Any, Optional, List


class CheckpointManager:
    """
    Manages model checkpoints during training.
    
    Args:
        checkpoint_dir: Directory to save checkpoints
        run_name: Name of the run (used for checkpoint filenames)
        config: ExperimentConfig (saved with checkpoints)
        keep_last_n: Number of periodic checkpoints to keep (None = keep all)
    """
    
    def __init__(
        self,
        checkpoint_dir: str,
        run_name: str,
        config: Any,  # ExperimentConfig
        keep_last_n: Optional[int] = 3
    ):
        self.checkpoint_dir = checkpoint_dir
        self.run_name = run_name
        self.config = config
        self.keep_last_n = keep_last_n
        
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def save(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        history: Dict[str, List[float]],
        is_best: bool = False
    ) -> str:
        """
        Save a checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer to save
            epoch: Current epoch
            metrics: Current metrics (e.g., {'val_acc': 0.85})
            history: Training history
            is_best: Whether this is the best model so far
        
        Returns:
            Path to saved checkpoint
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'history': history,
            'config': self.config.to_dict() if hasattr(self.config, 'to_dict') else vars(self.config)
        }
        
        if is_best:
            # Save best model
            save_path = os.path.join(self.checkpoint_dir, f'{self.run_name}_best.pt')
            torch.save(checkpoint, save_path)
        else:
            # Save periodic checkpoint
            save_path = os.path.join(self.checkpoint_dir, f'{self.run_name}_epoch_{epoch}.pt')
            torch.save(checkpoint, save_path)
            
            # Clean up old checkpoints
            if self.keep_last_n is not None:
                self._cleanup_old_checkpoints()
        
        return save_path
    
    def load_best(
        self,
        model: nn.Module,
        optimizer: Optional[Optimizer] = None,
        device: Optional[torch.device] = None
    ) -> Dict[str, Any]:
        """
        Load the best checkpoint.
        
        Args:
            model: Model to load state into
            optimizer: Optimizer to load state into (optional)
            device: Device to map checkpoint to
        
        Returns:
            Checkpoint dictionary
        """
        checkpoint_path = os.path.join(self.checkpoint_dir, f'{self.run_name}_best.pt')
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Best checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"Loaded best checkpoint from epoch {checkpoint['epoch']}")
        
        return checkpoint
    
    def load_latest(
        self,
        model: nn.Module,
        optimizer: Optional[Optimizer] = None,
        device: Optional[torch.device] = None # Should match load_best
    ) -> int:
        """
        Load the latest checkpoint (for resuming training).
        
        Args:
            model: Model to load state into
            optimizer: Optimizer to load state into (optional)
            device: Device to map checkpoint to (recommended: always provide)
        
        Returns:
            Next epoch to start training from (loaded_epoch + 1)
        """
        # Find all checkpoints
        checkpoint_files = list(Path(self.checkpoint_dir).glob(f'{self.run_name}_epoch_*.pt'))
        
        if not checkpoint_files:
            print("No existing checkpoints found. Starting from scratch.")
            return 1
        
        # Get latest checkpoint
        latest_checkpoint = max(
            checkpoint_files,
            key=lambda p: int(p.stem.split('_')[-1])
        )
        
        checkpoint = torch.load(latest_checkpoint, map_location=device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        epoch = checkpoint['epoch']
        print(f"Loaded checkpoint from {latest_checkpoint.name} (epoch {epoch})")
        
        return epoch + 1
    
    def load_history(self) -> Optional[Dict[str, List[float]]]:
        """
        Load training history from the latest checkpoint.
        
        Returns:
            History dictionary or None if no checkpoints exist
        """
        checkpoint_files = list(Path(self.checkpoint_dir).glob(f'{self.run_name}_epoch_*.pt'))
        
        if not checkpoint_files:
            return None
        
        latest_checkpoint = max(
            checkpoint_files,
            key=lambda p: int(p.stem.split('_')[-1])
        )
        
        checkpoint = torch.load(latest_checkpoint, map_location='cpu')
        
        return checkpoint.get('history', None)
    
    def _cleanup_old_checkpoints(self):
        """Remove old periodic checkpoints, keeping only the last N."""
        checkpoint_files = sorted(
            Path(self.checkpoint_dir).glob(f'{self.run_name}_epoch_*.pt'),
            key=lambda p: int(p.stem.split('_')[-1])
        )
        
        # Remove oldest checkpoints
        if len(checkpoint_files) > self.keep_last_n:
            for checkpoint_file in checkpoint_files[:-self.keep_last_n]:
                checkpoint_file.unlink()
    
    def save_history(self, history: Dict[str, List[float]], filename: str = 'history.json'):
        """
        Save training history to JSON file.
        
        Args:
            history: Training history dictionary
            filename: Filename to save
        """
        history_path = os.path.join(self.checkpoint_dir, filename)
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        print(f"History saved to {history_path}")
    
    def list_checkpoints(self) -> List[str]:
        """
        List all available checkpoints.
        
        Returns:
            List of checkpoint filenames
        """
        checkpoints = list(Path(self.checkpoint_dir).glob(f'{self.run_name}_*.pt'))
        return sorted([cp.name for cp in checkpoints])