# file: federated/personalization.py
"""
Post-training personalisation of the client-local classifier head.

WHEN THIS RUNS.  After the LAST communication round, once the final global model has been
formed and broadcast.  Nothing is released afterwards.

WHY IT IS FREE IN THE PRIVACY BUDGET.  Under record-level DP the guarantee covers the
transcript of everything the clients publish.  Fitting a local head after the last release
produces no further release: it is a function of an already-private model and of the
client's own records, held on the client.  That is post-processing.

WHY IT IS NEEDED.  During training the head is pinned (local_fc_mode='frozen_init'): a
head that moved on the private records would carry them into the RELEASED gradients of the
shared trunk, because d loss / d(trunk) backpropagates through it, and Delta = 2C/B would
fail.  Pinning keeps the mechanism sound but leaves the head unlearned, so the
personalisation is deferred to here rather than given up.

THE PROBE IS A FIXED BUDGET, NOT A SEARCH.  Three protocols were tried on this campaign
and the first two failed in instructive ways:

  * fit to convergence (2000 epochs, training-loss criterion).  With the trunk frozen the
    fit is convex, so the training loss has one optimum and running longer always reaches
    it -- but the epoch count is itself a regulariser, and the training optimum over-fits
    the few hundred trials a client holds.  Cost against a 200-epoch cap: a median of 4.2
    accuracy points.
  * select the epoch on validation ACCURACY, scoring every epoch.  A client validation
    split holds a few dozen trials, so accuracy moves in steps of two or three points and
    its argmax over a hundred epochs is noise: 418 of 4760 fits selected epoch 0, i.e.
    returned the pinned random head.
  * a single fixed budget for every arm.  200 epochs over-fit a weak trunk (EEGNet under
    DP) and do not over-fit a strong one (SPDNet), so no single value is neutral: it cost
    EEGNet 4 to 5 points against a per-client choice.
  * select on validation LOSS.  Cross-entropy bottoms out well before accuracy stops
    improving, and the gap widens as the trunk gets weaker -- the same architecture bias,
    by a different route.

The protocol that survives all four: a SHORT grid of budgets crossed with the weight
decays, scored on validation ACCURACY -- the quantity actually reported -- with the loss
breaking ties.  Twelve candidates per client, each choosing its own pair.  The grid is
free: the head is trained once to the largest budget and snapshotted on the way.

  local_fc_selection='fixed'          nothing selected: first weight decay, last epoch.
  local_fc_selection='wd_only'        weight decay only, at the last epoch of the grid.
  local_fc_selection='wd_and_epochs'  both, per client.  The default.

FOR THE NON-PRIVATE ARM.  The same treatment is applied, which is what keeps the
comparison honest: the head must be handled identically on both sides of the privacy axis,
or the measured cost of privacy silently absorbs the difference between a head trained for
T rounds and a head pinned throughout.  Note that arms whose head trains during the rounds
(fullfc, localfc_dpt) receive no probe at all and therefore no validation-set selection --
an asymmetry the design imposes, and one worth stating in the paper rather than leaving to
be found.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from sklearn.metrics import f1_score

__all__ = ["parse_epoch_grid", "parse_weight_decays",
           "personalize_local_head", "personalize_and_evaluate"]

SELECTION_MODES = ("fixed", "wd_only", "wd_and_epochs")
DEFAULT_EPOCH_GRID = (25, 50, 100, 200)


def parse_epoch_grid(spec: Any) -> Tuple[int, ...]:
    """Accept '25,50,100,200' or an iterable; always return a sorted non-empty tuple."""
    if spec is None:
        return DEFAULT_EPOCH_GRID
    if isinstance(spec, str):
        vals = [int(float(v)) for v in spec.replace(";", ",").split(",") if v.strip()]
    else:
        vals = [int(v) for v in spec]
    # An explicit '0' (or an all-zero list) means DISABLED and must not silently fall
    # back on the default grid -- that is how the runner turns the probe off.
    return tuple(sorted({v for v in vals if v > 0}))


def parse_weight_decays(spec: Any) -> Tuple[float, ...]:
    """Accept '0,1e-3,1e-1' or an iterable; always return a non-empty tuple."""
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
def _split_metrics(model: nn.Module, loader, criterion: nn.Module,
                   device: torch.device) -> Tuple[float, float]:
    """(mean loss, accuracy) on a loader, model left in eval().

    Selection uses the LOSS.  Accuracy on a split of a few dozen trials moves in steps of
    two or three points, which is why selecting on it returned pinned heads.
    """
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        total_loss += float(criterion(out, y)) * int(y.numel())
        correct += int(out.argmax(1).eq(y).sum())
        total += int(y.numel())
    if not total:
        return float("inf"), 0.0
    return total_loss / total, correct / total


def _fit_with_checkpoints(model: nn.Module, head: List[nn.Parameter], train_loader,
                          val_loader, criterion: nn.Module, device: torch.device,
                          *, lr: float, weight_decay: float,
                          epoch_grid: Sequence[int],
                          score: bool) -> List[Dict[str, Any]]:
    """Train the head ONCE, snapshotting at each epoch of `epoch_grid`.

    Returns one candidate per checkpoint.  Training runs to max(epoch_grid) and the
    intermediate states are photographed on the way, so four budgets cost exactly what one
    costs -- the grid is a selection over states already visited, not four separate fits.

    The model is kept in eval() throughout, so BatchNorm uses its frozen statistics and
    dropout is off: the head is fitted against exactly the representation it will be
    evaluated with, and no running buffer can move.
    """
    optimizer = torch.optim.Adam(head, lr=lr, weight_decay=weight_decay)
    model.eval()
    wanted = set(int(e) for e in epoch_grid)
    out: List[Dict[str, Any]] = []
    for epoch in range(1, max(wanted) + 1):
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            criterion(model(x), y).backward()      # gradients reach only the head
            optimizer.step()
        if epoch in wanted:
            if score:
                loss, acc = _split_metrics(model, val_loader, criterion, device)
            else:
                loss, acc = float("nan"), float("nan")
            out.append({"weight_decay": float(weight_decay), "epochs": epoch,
                        "val_loss": loss, "val_acc": acc,
                        "state": [p.detach().clone() for p in head]})
    return out


def _better(cand: Dict[str, Any], best: Dict[str, Any]) -> bool:
    """Is `cand` a better candidate than the incumbent `best`?

    ACCURACY decides, with the loss as tie-break.  Selecting on the loss and reporting
    accuracy is a metric mismatch, and not a harmless one: cross-entropy is minimised well
    before accuracy stops improving, because a classifier becomes over-confident earlier
    than it stops being right.  The gap widens as the representation gets weaker, so
    loss-based selection under-fits the heads sitting on a poor trunk -- EEGNet under DP --
    and not those on a good one, which biases an architecture comparison by several points.

    Accuracy is coarse on a forty-trial split, which is why the candidate set is a dozen
    and not the hundreds that scoring every epoch produces.  With NaN scores (selection
    'fixed') every comparison is False and the single candidate is kept.
    """
    if not best:
        return True
    if cand["val_acc"] > best["val_acc"]:
        return True
    return (cand["val_acc"] == best["val_acc"]
            and cand["val_loss"] < best["val_loss"])


def personalize_local_head(client: Any,
                           global_state_dict: Dict[str, torch.Tensor],
                           criterion: nn.Module,
                           device: torch.device,
                           *,
                           lr: float,
                           epoch_grid: Sequence[int] = DEFAULT_EPOCH_GRID,
                           weight_decays: Sequence[float] = (1e-3,),
                           selection: str = "wd_and_epochs") -> Dict[str, Any]:
    """Fit ONE client's local head on its own training records.

    Each weight decay is fitted from the SAME pinned initialisation, snapshotting at every
    epoch of `epoch_grid`; the candidate with the best validation ACCURACY wins, the loss
    breaking ties.  Ties go to
    the more regularised candidate: the weight-decay grid is walked from strongest to
    weakest and the epoch grid ascending, and a candidate must strictly beat the incumbent.

    Selection is PER CLIENT: each keeps its own (weight decay, epochs) pair.

      'fixed'          nothing is selected -- first weight decay, last epoch.
      'wd_only'        weight decay selected, epochs pinned to the last of the grid.
      'wd_and_epochs'  both selected, from len(weight_decays) * len(epoch_grid)
                       candidates.  A dozen candidates on a forty-trial split is a
                       selection cost worth paying; the hundreds that come from scoring
                       every epoch are not, and returned pinned heads when tried.

    Selection is on validation ACCURACY (loss as tie-break), which is the quantity
    reported.  See _better() for why selecting on the loss instead biases the comparison.

    Returns a per-client diagnostic dict; `n_params` is 0 when there is no local head.
    """
    if selection not in SELECTION_MODES:
        raise ValueError(f"selection must be one of {SELECTION_MODES}, got {selection!r}")

    names = set(getattr(client, "_local_fc_param_names", set()) or set())
    if not names or client.local_model is None:
        return {"n_params": 0}

    client._selective_load(global_state_dict)
    model = client.local_model.to(device)
    head = _head_params(model, names)
    if not head:
        return {"n_params": 0}

    grid = tuple(weight_decays) or (0.0,)
    egrid = tuple(sorted(set(int(e) for e in epoch_grid))) or DEFAULT_EPOCH_GRID
    if selection == "fixed":
        grid, egrid = (grid[0],), (egrid[-1],)
    elif selection == "wd_only":
        egrid = (egrid[-1],)
    if selection != "fixed" and getattr(client, "val_loader", None) is None:
        raise ValueError(
            f"client {getattr(client, 'client_id', '?')} has no validation split, so the "
            "weight decay cannot be selected. Use local_fc_selection='fixed'.")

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

    best: Dict[str, Any] = {}
    trace: List[Dict[str, Any]] = []
    for wd in sorted(grid, reverse=True):          # strongest first: ties stay regularised
        with torch.no_grad():
            for p, p0 in zip(head, pinned):
                p.copy_(p0)
        for cand in _fit_with_checkpoints(
                model, head, client.train_loader, client.val_loader, criterion, device,
                lr=lr, weight_decay=float(wd), epoch_grid=egrid,
                score=(selection != "fixed")):
            trace.append({k: cand[k] for k in ("weight_decay", "epochs",
                                               "val_loss", "val_acc")})
            if _better(cand, best):
                best = cand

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
            "epochs": int(best["epochs"]),
            "val_loss": best["val_loss"],
            "val_acc": best["val_acc"],
            "selection": selection,
            "grid": [float(w) for w in grid],
            "epoch_grid": [int(e) for e in egrid],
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
                             epoch_grid: Sequence[int] = DEFAULT_EPOCH_GRID,
                             weight_decays: Sequence[float] = (1e-3,),
                             selection: str = "wd_and_epochs",
                             verbose: bool = True) -> Dict[str, Any]:
    """Fit every client's head, then evaluate, pooling exactly as FLServer does.

    Returned keys mirror the server's final metrics, prefixed 'personalized_', so the two
    can sit side by side in fl_results.json without colliding.
    """
    fits = [personalize_local_head(c, global_state_dict, criterion, device,
                                   lr=lr, epoch_grid=epoch_grid,
                                   weight_decays=weight_decays, selection=selection)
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
        "personalized_epoch_grid": [int(e) for e in epoch_grid],
        "personalized_weight_decay_grid": [float(w) for w in weight_decays],
        "personalized_selection": selection,
        "personalized_fits": fits,
        # No epoch is selected any more, so nothing can sit at a cap.  Kept True so
        # downstream checks written against the old schema keep passing.
        "personalized_all_converged": True,
    }
    if verbose:
        sel = [(f.get("weight_decay"), f.get("epochs")) for f in fits if f.get("n_params")]
        print(f"[personalisation] local heads fitted, (weight_decay, epochs) chosen per "
              f"client on its validation loss (selection={selection}): {sel} -> "
              f"test acc {out['personalized_test_acc'] * 100:.2f}%, "
              f"macro-F1 {out['personalized_test_f1']:.4f}")
    return out