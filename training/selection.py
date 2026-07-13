# file: training/selection.py
"""
Unified model-selection policy.

Previously the three run paths disagreed: centralized-real selected the best
epoch by val_loss, centralized-synthetic by val_acc, and the federated runner
reported the best round by *test* accuracy (selection on the test set, which
biases the headline numbers upward).

This module defines one policy -- best = argmax of a validation metric -- used by
both the centralized loop and the federated server.  Default metric is validation
accuracy.  Macro-F1 is computed and reported, but never drives selection.

NOTE for the federated path: the FL runs REPORT the final round, not the selected
one.  The server still records the selected round (on 'global_val_acc', the pooled
validation accuracy -- the same estimator family as the reported 'global_test_acc')
so a selected-round table can be produced later without re-running anything.

`SELECTION_METRIC` is the validation key; `select_best` works on either:
  * an epoch history dict of lists (centralized), or
  * the server `round_history` dict of lists (federated).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

__all__ = [
    "SELECTION_METRIC",
    "is_loss_metric",
    "best_index",
    "select_best",
]

# Centralized loops log 'val_acc'; the FL server logs 'global_val_acc' (pooled) and
# passes it explicitly, so this default only governs the centralized path.
SELECTION_METRIC = "val_acc"


def is_loss_metric(metric: str) -> bool:
    """True if lower-is-better (selection minimizes); else higher-is-better."""
    return "loss" in metric.lower()


def best_index(values: Sequence[float], metric: str = SELECTION_METRIC) -> int:
    """Index of the best value (argmin for loss metrics, argmax otherwise)."""
    if not values:
        raise ValueError("Cannot select best from an empty sequence.")
    if is_loss_metric(metric):
        return min(range(len(values)), key=lambda i: values[i])
    return max(range(len(values)), key=lambda i: values[i])


def select_best(
    history: Dict[str, List[float]],
    metric: str = SELECTION_METRIC,
) -> Tuple[int, float]:
    """Return (position, value) of the best entry under `metric`.

    `position` is the index into the history lists. For the FL server, map it
    to the round number via `history['round'][position]` if present.

    Raises KeyError with a helpful message if the metric was never logged
    (e.g. selecting on 'avg_val_f1' before the server tracks validation F1).
    """
    if metric not in history:
        raise KeyError(
            f"Selection metric {metric!r} not found in history. "
            f"Available: {sorted(history)}. "
            "Ensure the training/eval loop logs this validation metric."
        )
    values = history[metric]
    idx = best_index(values, metric)
    return idx, values[idx]


if __name__ == "__main__":
    hist = {"val_f1": [0.1, 0.5, 0.4, 0.55, 0.3], "val_loss": [2.0, 1.0, 1.2, 0.9, 1.5]}
    assert select_best(hist, "val_f1") == (3, 0.55)
    assert select_best(hist, "val_loss") == (3, 0.9)
    assert is_loss_metric("avg_val_loss") and not is_loss_metric("avg_val_f1")
    print("training/selection.py: ok")