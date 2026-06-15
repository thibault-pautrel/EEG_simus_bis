# file: training/evaluation.py
"""
Evaluation utilities for EEG motor imagery classification.
Handles metrics computation, confusion matrices, and test evaluation.
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Tuple, List, Optional
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


class Evaluator:
    """
    Handles model evaluation and metrics computation.
    
    Args:
        num_classes: Number of classes
        class_names: List of class names
        save_dir: Directory to save  results
    """
    
    def __init__(
        self,
        num_classes: int,
        class_names: List[str],
        save_dir: Optional[str] = None
    ):
        self.num_classes = num_classes
        self.class_names = class_names
        self.save_dir = save_dir
        
        if save_dir:
            os.makedirs(os.path.join(save_dir, 'metrics'), exist_ok=True)
    
    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
        desc: str = "Evaluating",
        return_predictions: bool = False
    ) -> Tuple[float, float, Dict[str, float], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Evaluate model on a dataset.
        
        Args:
            model: Model to evaluate
            dataloader: Data loader
            criterion: Loss function
            device: Device to evaluate on
            desc: Description for progress bar
            return_predictions: Whether to return predictions and labels
        
        Returns:
            Tuple of (avg_loss, accuracy, metrics_dict, predictions, labels)
            predictions and labels are None if return_predictions=False
        """
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_predictions = []
        all_labels = []
        
        pbar = tqdm(dataloader, desc=desc, leave=False)
        for inputs, labels in pbar:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Compute metrics
            _, predicted = outputs.max(1)
            batch_size = labels.size(0)
            correct += predicted.eq(labels).sum().item()
            total += batch_size
            running_loss += loss.item() * batch_size
            
            # Store predictions and labels
            all_predictions.append(predicted.cpu())
            all_labels.append(labels.cpu())
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{correct/total:.4f}'
            })
        
        # Compute final metrics
        avg_loss = running_loss / total
        accuracy = correct / total
        
        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)
        
        metrics = self._compute_metrics(all_predictions, all_labels)
        
        if return_predictions:
            return avg_loss, accuracy, metrics, all_predictions, all_labels
        else:
            return avg_loss, accuracy, metrics
    
    def _compute_metrics(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor,
        average: str = 'macro'
    ) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            predictions: Predicted labels (N,)
            labels: Ground truth labels (N,)
            average: Averaging method ('macro', 'weighted', 'micro')
        
        Returns:
            Dictionary containing accuracy, precision, recall, F1
        """
        preds_np = predictions.cpu().numpy()
        labels_np = labels.cpu().numpy()
        
        # Accuracy
        accuracy = (preds_np == labels_np).mean()
        
        # Precision, recall, F1
        precision, recall, f1, support = precision_recall_fscore_support(
            labels_np, preds_np, average=average, zero_division=0
        )
        
        # Per-class metrics
        per_class_precision, per_class_recall, per_class_f1, per_class_support = \
            precision_recall_fscore_support(labels_np, preds_np, average=None, zero_division=0)
        
        metrics = {
            'accuracy': float(accuracy),
            f'precision_{average}': float(precision),
            f'recall_{average}': float(recall),
            f'f1_{average}': float(f1),
            'per_class_precision': per_class_precision.tolist(),
            'per_class_recall': per_class_recall.tolist(),
            'per_class_f1': per_class_f1.tolist(),
            'per_class_support': per_class_support.tolist(),
        }
        
        return metrics
    
    def compute_confusion_matrix(
        self,
        predictions: torch.Tensor,
        labels: torch.Tensor
    ) -> np.ndarray:
        """
        Compute confusion matrix.
        
        Args:
            predictions: Predicted labels
            labels: Ground truth labels
        
        Returns:
            Confusion matrix as numpy array
        """
        return confusion_matrix(
            labels.cpu().numpy(),
            predictions.cpu().numpy(),
            labels=list(range(self.num_classes))
        )
    
    def evaluate_and_save(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
        split_name: str,
        run_name: str
    ) -> Dict[str, float]:
        """
        Evaluate model and save all results (metrics, confusion matrix).
        
        Args:
            model: Model to evaluate
            dataloader: Data loader
            criterion: Loss function
            device: Device to evaluate on
            split_name: Name of split ('val', 'test')
            run_name: Name of the run
        
        Returns:
            Dictionary of metrics
        """
        print(f"\n{'='*70}")
        print(f"Evaluating on {split_name} set")
        print(f"{'='*70}")
        
        # Evaluate
        loss, acc, metrics, preds, labels = self.evaluate(
            model, dataloader, criterion, device,
            desc=f"Evaluating {split_name}",
            return_predictions=True
        )
        
        # Print results
        print(f"Loss: {loss:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print(f"F1 (macro): {metrics['f1_macro']:.4f}")
        print(f"Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"Recall (macro): {metrics['recall_macro']:.4f}")
        
        # Per-class results
        print("\nPer-class F1 scores:")
        for i, (name, f1) in enumerate(zip(self.class_names, metrics['per_class_f1'])):
            print(f"  {name}: {f1:.4f}")
        
        # Confusion matrix
        cm = self.compute_confusion_matrix(preds, labels)
        
        # Save metrics
        results = {
            'loss': loss,
            'accuracy': acc,
            **metrics,
            'confusion_matrix': cm.tolist()
        }
        
        if self.save_dir:
            results_path = os.path.join(
                self.save_dir, 'metrics', f'{run_name}_{split_name}_results.json'
            )
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to {results_path}")
        
        return results

    def print_per_class_metrics(self, metrics: Dict):
        """Print detailed per-class breakdown"""
        print("\nPer-class Performance:")
        for i, name in enumerate(self.class_names):
            print(f"  {name}:")
            print(f"    Precision: {metrics['per_class_precision'][i]:.4f}")
            print(f"    Recall: {metrics['per_class_recall'][i]:.4f}")
            print(f"    F1: {metrics['per_class_f1'][i]:.4f}")
            print(f"    Support: {int(metrics['per_class_support'][i])}")

