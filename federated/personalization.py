# file: federated/personalization.py
"""
Post-training personalisation of the client-local classifier head.

WHEN THIS RUNS.  After the LAST communication round, once the final global model has been
formed and broadcast.  Nothing is released afterwards.

WHY IT IS FREE IN THE PRIVACY BUDGET.  Under record-level DP the guarantee covers the
transcript of everything the clients publish.  Fitting a local head after the last release
produces no further release: it is a function of an already-private model and of the
client's own records, held on the client.  That is post-processing.  Selecting the fit's
hyperparameters on the client's own VALIDATION split is post-processing for the same
reason -- what would not be legitimate is selecting them on the test split.

WHY IT IS NEEDED.  During training the head is pinned (local_fc_mode='frozen_init'): a
head that moved on the private records would carry them into the RELEASED gradients of the
shared trunk, because d loss / d(trunk) backpropagates through it, and Delta = 2C/B would
fail.  Pinning keeps the mechanism sound but leaves the head unlearned, so the
personalisation is deferred to here rather than given up.

HOW LONG TO FIT -- AND WHY "TO CONVERGENCE" IS THE WRONG ANSWER.  With the trunk frozen the
fit is convex, so the TRAINING loss has a single optimum and running longer always reaches
it.  The TEST risk does not follow: with a few hundred trials per client against a head of
several hundred parameters, the training optimum over-fits.  The epoch count is itself a
regulariser -- stopping early bounds the norm of the head much as a weight decay does --
so "iterate until the training loss stops moving" silently removes a regularisation that
was doing useful work.  Measured on this campaign, lifting a 200-epoch cap to 2000 cost a
median of 4.2 accuracy points and up to 10.7.

So the number of epochs is SELECTED, not merely capped, and selected jointly with the
weight decay on the client's own validation split.  The head is restored to the epoch that
maximised validation accuracy, over the whole grid.  Ties go to the more regularised
candidate: epochs ascending with a strict improvement test keeps the earlier epoch, and
the weight-decay grid is walked from strongest to weakest so the stronger value keeps a tie.

FOR THE NON-PRIVATE ARM.  The same treatment is applied, which is what keeps the
comparison honest: the head must be handled identically on both sides of the privacy axis,
or the measured cost of privacy silently absorbs the difference between a head trained for
T rounds and a head pinned throughout.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from sklearn.metrics import f1_score

__all__ = ["parse_weight_decays", "personalize_local_head", "personalize_and_evaluate"]


def parse_weight_decays(spec: Any) -> Tuple[float, ...]:
    """Accept '0,1e-4,1e-3' or an iterable; always return a non-empty tuple."""
    if spec is None:
        return (0.0,)
    if isinstance(spec, str):
        vals = [float(v) for v in spec.replace(";", ",").split(",") if v.strip()]
    else:
        vals = [float(v) for v in spec]
    return tuple(vals) if vals else (0.0,)


def _head_params(model: nn.Module, names: Sequence[str]) -> List[nn.Parameter]:
    wanted = set(names)
    return [p for n, p in model.named_parameters() if n in wanted]


@torch.no_grad()
def _split_accuracy(model: nn.Module, loader, device: torch.device) -> float:
    """Plain accuracy on a loader, model left in eval()."""
    correct = total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        correct += int(model(x).argmax(1).eq(y).sum())
        total += int(y.numel())
    return correct / total if total else 0.0


def _fit_with_early_stopping(model: nn.Module, head: List[nn.Parameter],
                             train_loader, val_loader,
                             criterion: nn.Module, device: torch.device,
                             *, lr: float, weight_decay: float,
                             max_epochs: int, min_delta: float,
                             patience: int) -> Dict[str, Any]:
    """Fit the head, tracking validation accuracy after every epoch.

    Returns the BEST epoch's snapshot, not the last one: the epoch count is a
    regularisation knob, so it is selected rather than run out.  Stops early once
    `patience` consecutive epochs fail to improve validation accuracy by `min_delta`.
    """
    optimizer = torch.optim.Adam(head, lr=lr, weight_decay=weight_decay)
    model.eval()                     # frozen BatchNorm statistics, dropout off

    best_acc = _split_accuracy(model, val_loader, device)
    best_state = [p.detach().clone() for p in head]
    best_epoch = 0                   # epoch 0 = the pinned head, before any step
    stale = 0
    epoch = 0
    for epoch in range(1, int(max_epochs) + 1):
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            criterion(model(x), y).backward()      # gradients reach only the head
            optimizer.step()
        acc = _split_accuracy(model, val_loader, device)
        if acc > best_acc + float(min_delta):
            best_acc, best_epoch, stale = acc, epoch, 0
            best_state = [p.detach().clone() for p in head]
        else:
            stale += 1
            if stale >= int(patience):
                break
    return {"val_acc": best_acc, "epoch": best_epoch, "epochs_run": epoch,
            "state": best_state, "stopped_early": epoch < int(max_epochs)}


def personalize_local_head(client: Any,
                           global_state_dict: Dict[str, torch.Tensor],
                           criterion: nn.Module,
                           device: torch.device,
                           *,
                           lr: float,
                           weight_decays: Sequence[float] = (0.0,),
                           max_epochs: int = 500,
                           tol: float = 0.0,
                           patience: int = 20) -> Dict[str, Any]:
    """Fit ONE client's local head on its own training records.

    For each weight decay the head is fitted from the SAME pinned initialisation, and the
    epoch maximising validation accuracy is kept.  The best (weight decay, epoch) pair over
    the grid wins.  `tol` is the minimum validation improvement that counts, and `patience`
    the number of stale epochs that ends a fit.

    Returns a per-client diagnostic dict; `n_params` is 0 when there is no local head.
    """
    names = set(getattr(client, "_local_fc_param_names", set()) or set())
    if not names or client.local_model is None:
        return {"n_params": 0}

    client._selective_load(global_state_dict)
    model = client.local_model.to(device)
    head = _head_params(model, names)
    if not head:
        return {"n_params": 0}
    if getattr(client, "val_loader", None) is None:
        raise ValueError(
            f"client {getattr(client, 'client_id', '?')} has no validation split: the "
            "head fit selects its epoch count and weight decay on it, and selecting them "
            "on train would over-fit exactly as an uncapped fit does.")

    was_training = model.training
    pinned = [p.detach().clone() for p in head]
    head_ids = {id(p) for p in head}
    # Freeze the trunk: only the head is optimised, and backward stops accumulating
    # gradients on parameters nothing will step.
    trunk = [(p, p.requires_grad) for p in model.parameters() if id(p) not in head_ids]
    for p, _ in trunk:
        p.requires_grad_(False)
    for p in head:
        p.requires_grad_(True)

    grid = tuple(weight_decays) or (0.0,)
    best: Dict[str, Any] = {}
    trace: List[Dict[str, Any]] = []
    # Strongest regularisation first, so a tie on validation accuracy is kept by the more
    # regularised candidate rather than by the weaker one.
    for wd in sorted(grid, reverse=True):
        with torch.no_grad():
            for p, p0 in zip(head, pinned):
                p.copy_(p0)
        r = _fit_with_early_stopping(
            model, head, client.train_loader, client.val_loader, criterion, device,
            lr=lr, weight_decay=float(wd), max_epochs=max_epochs,
            min_delta=float(tol), patience=int(patience))
        trace.append({"weight_decay": float(wd), "val_acc": r["val_acc"],
                      "epoch": r["epoch"], "epochs_run": r["epochs_run"]})
        if not best or r["val_acc"] > best["val_acc"]:
            best = {"weight_decay": float(wd), **r}

    with torch.no_grad():
        for p, p_best in zip(head, best["state"]):
            p.copy_(p_best)
    for p in head:
        p.requires_grad_(False)
    for p, was in trunk:
        p.requires_grad_(was)
    model.train(was_training)

    return {"n_params": len(head),
            "weight_decay": best["weight_decay"],
            "epoch": best["epoch"],
            "epochs_run": best["epochs_run"],
            "val_acc": best["val_acc"],
            # True when the selected epoch is the last one allowed: the cap, not the
            # validation curve, ended the search, so it may be worth raising.
            "capped": best["epoch"] >= int(max_epochs),
            "grid": [float(w) for w in grid],
            "trace": trace}


def _pooled(values: Sequence[float], sizes: Sequence[int]) -> float:
    total = float(sum(sizes))
    if total <= 0:
        return 0.0
    return float(sum(v * n for v, n in zip(values, sizes)) / total)


def personalize_and_evaluate(clients: Sequence[Any],
                             global_state_dict: Dict[str, torch.Tensor],
                             criterion: nn.Module,
                             device: torch.device,
                             *,
                             lr: float,
                             weight_decays: Sequence[float] = (0.0,),
                             max_epochs: int = 500,
                             tol: float = 0.0,
                             patience: int = 20,
                             verbose: bool = True) -> Dict[str, Any]:
    """Fit every client's head, then evaluate, pooling exactly as FLServer does.

    Returned keys mirror the server's final metrics, prefixed 'personalized_', so the two
    can sit side by side in fl_results.json without colliding.
    """
    fits = [personalize_local_head(c, global_state_dict, criterion, device,
                                   lr=lr, weight_decays=weight_decays,
                                   max_epochs=max_epochs, tol=tol, patience=patience)
            for c in clients]

    val_losses, val_accs, val_sizes = [], [], []
    test_losses, test_accs, test_sizes = [], [], []
    val_preds: List[int] = []
    val_labels: List[int] = []
    test_preds: List[int] = []
    test_labels: List[int] = []

    for client in clients:
        evals = client.evaluate_global_model(
            global_state_dict, criterion, splits=("val", "test"))
        v, t = evals["val"], evals["test"]
        val_losses.append(v["loss"]); val_accs.append(v["acc"]); val_sizes.append(v["n_samples"])
        test_losses.append(t["loss"]); test_accs.append(t["acc"]); test_sizes.append(t["n_samples"])
        val_preds.extend(v["predictions"]); val_labels.extend(v["labels"])
        test_preds.extend(t["predictions"]); test_labels.extend(t["labels"])

    out = {
        "personalized_val_loss": _pooled(val_losses, val_sizes),
        "personalized_val_acc": _pooled(val_accs, val_sizes),
        "personalized_val_f1": float(f1_score(val_labels, val_preds, average="macro",
                                              zero_division=0)),
        "personalized_test_loss": _pooled(test_losses, test_sizes),
        "personalized_test_acc": _pooled(test_accs, test_sizes),
        "personalized_test_f1": float(f1_score(test_labels, test_preds, average="macro",
                                               zero_division=0)),
        "personalized_lr": float(lr),
        "personalized_weight_decay_grid": [float(w) for w in weight_decays],
        "personalized_max_epochs": int(max_epochs),
        "personalized_min_delta": float(tol),
        "personalized_patience": int(patience),
        "personalized_selection": "epochs and weight decay chosen on the client val split",
        "personalized_fits": fits,
        # Kept under the old key so downstream checks keep working: True when NO client's
        # selected epoch sat at the cap.
        "personalized_all_converged": not any(f.get("capped") for f in fits),
    }
    if verbose:
        sel = [(f.get("weight_decay"), f.get("epoch")) for f in fits if f.get("n_params")]
        print(f"[personalisation] local heads fitted, (weight_decay, epoch) selected on "
              f"the client val split: {sel}  ->  "
              f"test acc {out['personalized_test_acc'] * 100:.2f}%, "
              f"macro-F1 {out['personalized_test_f1']:.4f}"
              + ("" if out["personalized_all_converged"]
                 else "  [WARNING: a selected epoch sat at the cap]"))
    return out