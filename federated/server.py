# file: federated/server.py
"""
Federated learning server: broadcast, collect, aggregate, evaluate.

One round is
    1. broadcast the global model to the participating clients (BatchNorm and, in
       local-FC mode, the classifier head are preserved locally on receive);
    2. each client trains locally -- ordinary SGD/Adam, or the DP local step
       (per-sample tangent clip + noise) when config.dp_enabled;
    3. aggregate the returned state dicts with the configured rule;
    4. update the global model;
    5. evaluate the aggregated model on EVERY client's val and test split.

Aggregation rules (federated/aggregation.py):
    fedavg   extrinsic Euclidean average, NO Stiefel projection.  For SPDNet this
             leaves the averaged BiMap weight OFF the manifold -- the intended naive
             baseline.  For EEGNet it is plain FedAvg.
    projavg  uf( sum_i w_i W_i )                             [RFedProj]
    rlavg    uf( W_t + sum_i w_i P_{W_t}(W_i - W_t) )        [RFedRL]
    retavg   R_{W_t}( sum_i w_i R_{W_t}^{-1}(W_i) )          [PriRFed, comparison]
The last three are Stiefel-only; EEGNet falls back to fedavg (on a flat manifold
they all coincide with it).

BatchNorm is local to each client by default (FedBN), so the server's own BN state is
never broadcast.  The one exception is a normalisation layer whose name carries the
federated token (`batchnorm_fed_*`, models/eegnet.py at norm_type='batch',
norm_scope='federated'): that is the shared-BatchNorm arm, where affine and running
statistics are aggregated like any other tensor.  federated/aggregation.py and
federated/param_groups.py decide this from the name; there is nothing to set here.

METRICS.  The reported test accuracy is `global_test_acc`, POOLED over the union of
all clients' test predictions (correct / total).  It matches the centralized
estimator and matches `global_test_f1`, which is computed on the same pooled
predictions.  The client-uniform means (`avg_test_acc`, ...) are kept as secondary
pFL-style statistics: they weight every client equally regardless of test-set size and
are NOT comparable to centralized accuracy when the client test sets differ in size.

THE PROTOCOL.  One metric, config.selection_metric, drives the plateau schedule, the
stopping rule and which round is reported.  It defaults to 'val_loss', evaluated as the
pooled `global_val_loss`, the exact analogue of the centralised rule in
training/train_loop.py: same metric, same patience, same strict-improvement test.  The
round with the best pooled validation loss is the round whose parameters are kept, and
its test metrics are the reported ones.  Selection and reporting therefore use the same
pooled estimator on two disjoint splits.
"""

from __future__ import annotations

import copy
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.data_utils import filter_binary_task, load_moabb_dataset
from federated.aggregation import (
    extract_stiefel_matrices_from_model,
    fedavg_aggregate,
    identify_stiefel_keys,
    polar_projection,
    projavg_aggregate,
    retavg_aggregate,
    rlavg_aggregate,
)
from federated.client import DATASET_SAMPLING_RATES, FLClient


def _client_class(config):
    """DPFLClient when DP is on (privatised local steps), plain FLClient otherwise."""
    if bool(getattr(config, "dp_enabled", False)):
        from federated.privacy.dp_client import DPFLClient
        return DPFLClient
    return FLClient


def compute_round_lr(base_lr: float, round_num: int, total_rounds: int,
                     schedule: str = 'none', lr_min: float = 1e-4,
                     val_history: Optional[List[float]] = None,
                     plateau_patience: int = 20,
                     plateau_factor: float = 0.5,
                     mode: str = 'max') -> float:
    """Learning rate for round `round_num` (1-indexed).

    train_local() rebuilds the optimiser on every call, so round-wise decay is exact:
    there is no stale Adam moment estimate carrying the previous step size forward.

        'none'     constant base_lr
        'cosine'   lr = lr_min + (base_lr - lr_min) * 0.5 * (1 + cos(pi * t)),
                   t = (round_num - 1) / (total_rounds - 1) in [0, 1]
        'step'     base_lr until round 0.7*T, then 0.3 * base_lr
        'plateau'  multiply by `plateau_factor` after `plateau_patience` rounds without
                   a STRICT improvement of the selection metric -- the federated
                   counterpart of the centralised ReduceLROnPlateau, which is what makes
                   the two protocols differ in the federation and nothing else.  Unlike
                   the others this one is NOT a function of the round index alone, so
                   `val_history` must be passed; without it the rate would silently stay
                   constant and the run would not be the protocol it claims to be.

    `mode` says which direction counts as an improvement: 'min' for the validation loss
    (the default protocol metric), 'max' for the validation accuracy.  Getting it wrong
    does not raise -- it produces a schedule that decays on every round, which is why the
    caller reads it off config.selection_metric rather than passing a literal.
    """
    if schedule == 'plateau':
        if val_history is None:
            raise ValueError("lr_schedule='plateau' needs val_history; passing None "
                             "would silently degrade it to a constant rate.")
        minimize = str(mode).lower() == 'min'
        lr = base_lr
        best = float('inf') if minimize else -float('inf')
        stale = 0
        for v in val_history:
            if (v < best) if minimize else (v > best):
                best, stale = v, 0
            else:
                stale += 1
                if stale >= plateau_patience:
                    lr, stale = max(lr * plateau_factor, lr_min), 0
        return max(lr, lr_min)

    if schedule == 'none' or total_rounds <= 1:
        return base_lr

    t = (round_num - 1) / max(total_rounds - 1, 1)

    if schedule == 'cosine':
        lr = lr_min + (base_lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * t))
    elif schedule == 'step':
        lr = base_lr if round_num < int(0.7 * total_rounds) else base_lr * 0.3
    else:
        raise ValueError(f"Unknown lr_schedule: {schedule!r} "
                         "(choose 'none', 'cosine', 'step' or 'plateau')")
    return max(lr, lr_min)


class FLServer:
    """Coordinates the global model and the per-round federated protocol.

    Args:
        global_model: initial global model (deep-copied).
        config: FLConfig.
        device: torch device.
    """

    def __init__(self, global_model: nn.Module, config: Any, device: torch.device):
        self.config = config
        self.device = device

        self.global_model = copy.deepcopy(global_model).to(device)
        self.global_state_dict = copy.deepcopy(self.global_model.state_dict())

        self.aggregation_strategy = str(getattr(config, 'fl_aggregation', 'fedavg')).lower()
        self.is_spdnet = config.model_type.lower() == 'spdnet'

        # BiMap weights are read off the client models for the Riemannian rules
        # (which need them as manifold points, not as raw tensors) and for the
        # geometry diagnostics.  We extract them for EVERY SPDNet run -- including the
        # fedavg baseline, which does not need them to aggregate -- so proj_defect and
        # client_disp are comparable across all four aggregation arms.
        self.needs_stiefel = self.is_spdnet

        # Client participation stream: dedicated and seeded, so a partial-participation
        # run is reproducible and does not depend on the global numpy RNG state (which
        # local training also consumes).
        self._participation_rng = np.random.default_rng(int(getattr(config, 'seed', 42)) + 9_973)

        # ---- the round the protocol reports ----------------------------------
        # The parameters that reach the best value of the selection metric.  Kept here
        # rather than recovered afterwards from a checkpoint file, so that the state
        # actually broadcast at that round is the state saved, byte for byte.
        self.best_round: Optional[int] = None
        self.best_score: Optional[float] = None
        self.best_state_dict: Optional[Dict[str, torch.Tensor]] = None

        sel_key, sel_min = self.selection_rule()

        print(f"[Server] Model: {'SPDNet' if self.is_spdnet else 'EEGNet'}")
        print(f"[Server] Aggregation: {self.aggregation_strategy}")
        _fed_norm = sorted(k for k in self.global_state_dict if "norm_fed" in k.lower())
        if _fed_norm:
            print(f"[Server] Normalisation: FEDERATED -- {len(_fed_norm)} keys "
                  "aggregated like any other tensor (affine AND running statistics). "
                  "This is NOT FedBN.")
        else:
            print("[Server] Normalisation: local to each client (FedBN, never "
                  "aggregated)")
        print(f"[Server] Selection: {sel_key} ({'minimised' if sel_min else 'maximised'})"
              f" -- drives the plateau schedule, the stopping rule and the reported "
              f"round")
        if bool(getattr(config, 'fl_local_trunk', False)):
            print("[Server] Scope: PERSONAL TRUNK, SHARED HEAD -- only the classifier is "
                  "uploaded and aggregated; every client keeps its own representation")
        elif bool(getattr(config, 'fl_local_fc', False)):
            print("[Server] Scope: SHARED TRUNK, PERSONAL HEAD (FedPer)")
        elif bool(getattr(config, 'fl_local_only', False)):
            print("[Server] Scope: PURELY LOCAL -- no broadcast, no aggregation")
        if self.is_spdnet:
            keys = sorted(identify_stiefel_keys(self.global_state_dict))
            print(f"[Server] Stiefel parameters ({len(keys)}): {', '.join(keys)}")
            if self.aggregation_strategy == 'fedavg':
                print("[Server]   fedavg -> the averaged BiMap weight is left OFF the "
                      "manifold (naive baseline)")

        self.round_history: Dict[str, List] = {
            'round': [],
            'current_lr': [],
            # local training (participating clients)
            'avg_train_loss': [], 'std_train_loss': [],
            'avg_train_acc': [], 'std_train_acc': [],
            # POOLED estimators of the aggregated model (primary)
            'global_val_acc': [], 'global_val_f1': [], 'global_val_loss': [],
            'global_test_acc': [], 'global_test_f1': [], 'global_test_loss': [],
            # client-uniform means (secondary, pFL-style)
            'avg_val_acc': [], 'std_val_acc': [],
            'avg_test_acc': [], 'std_test_acc': [],
            'avg_test_f1': [], 'std_test_f1': [],
            'per_client_test_acc': [], 'per_client_test_f1': [],
            # Purely local mode only: each client runs its own schedule and its own
            # stopping rule, so these track who is still training and at what rate.
            'n_active_clients': [], 'per_client_lr': [],
            # cost + geometry
            'agg_seconds': [],
            'proj_defect': [], 'client_disp': [], 'head_norm': [],
        }

    # ------------------------------------------------------------------ #
    #  Global state
    # ------------------------------------------------------------------ #
    def get_global_state(self) -> Dict[str, torch.Tensor]:
        return copy.deepcopy(self.global_state_dict)

    # ---- purely local bookkeeping ------------------------------------------
    # In local-only mode the schedule and the stopping rule must be PER CLIENT.  Driving
    # them from the pooled validation accuracy would mean each subject's stopping time is
    # decided using the other subjects' validation data -- a cross-client leak.  It only
    # touches when training stops, never the weights, but this arm is the upper bound the
    # federated arms are measured against, so "purely local" has to be literally true.
    def _local_state(self, client) -> Dict[str, Any]:
        if not hasattr(self, '_client_hist'):
            self._client_hist: Dict[Any, List[float]] = {}
            self._client_stopped: Dict[Any, bool] = {}
        cid = client.client_id
        self._client_hist.setdefault(cid, [])
        self._client_stopped.setdefault(cid, False)
        return {'hist': self._client_hist[cid], 'stopped': self._client_stopped[cid]}

    @property
    def all_clients_stopped(self) -> bool:
        return bool(getattr(self, '_client_stopped', {})) and \
            all(self._client_stopped.values())

    def broadcast_global_model(self, clients: List[FLClient]):
        for client in clients:
            client.receive_global_model(self.global_state_dict)

    def update_global_model(self, aggregated_state: Dict[str, torch.Tensor]):
        """Overwrite the aggregated keys; leave everything else (BN) untouched."""
        state = self.global_model.state_dict()
        for key, val in aggregated_state.items():
            state[key] = copy.deepcopy(val)
        self.global_state_dict = state
        self.global_model.load_state_dict(state)

    # ------------------------------------------------------------------ #
    #  Aggregation
    # ------------------------------------------------------------------ #
    def aggregate_updates(
        self,
        client_state_dicts: List[Dict[str, torch.Tensor]],
        client_stiefel_matrices: Optional[List[Dict[str, torch.Tensor]]],
        client_weights: Optional[List[float]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Dispatch to the configured rule.  BatchNorm keys are excluded by all of them.

        The Riemannian rules receive PRE-EXTRACTED BiMap weights rather than the full
        client models, so memory stays bounded with many clients.  rlavg and retavg
        additionally need the base point W_t, which they read off the global model.
        """
        strategy = self.aggregation_strategy

        if bool(getattr(self.config, 'fl_local_trunk', False)):
            # Only the classifier is uploaded, so the client dicts hold no Stiefel key at
            # all and the Riemannian rules have nothing to act on.  Falling through to
            # them would average BiMap weights read off the client MODELS -- weights no
            # client will ever receive, since the trunk is in every client's skip set --
            # and write them into a global model that is then broadcast and ignored.
            # The head is Euclidean, so fedavg is not an approximation here, it is the
            # rule.
            return fedavg_aggregate(client_state_dicts, client_weights)

        if strategy != 'fedavg' and not self.is_spdnet:
            print(f"[Warning] {strategy} is Stiefel-only (SPDNet); falling back to "
                  "fedavg for EEGNet. On a flat manifold the rules coincide, so the "
                  "fallback is loss-free.")
            strategy = 'fedavg'

        if strategy == 'fedavg':
            return fedavg_aggregate(client_state_dicts, client_weights)

        if client_stiefel_matrices is None:
            raise ValueError(f"{strategy} requires the client BiMap weights")

        if strategy == 'projavg':
            return projavg_aggregate(client_stiefel_matrices, client_state_dicts,
                                     client_weights)
        if strategy == 'rlavg':
            return rlavg_aggregate(client_stiefel_matrices, client_state_dicts,
                                   self.global_model, client_weights)
        if strategy == 'retavg':
            return retavg_aggregate(client_stiefel_matrices, client_state_dicts,
                                    self.global_model, client_weights)

        raise ValueError(f"Unknown aggregation strategy: {self.aggregation_strategy!r}")

    # ------------------------------------------------------------------ #
    #  Diagnostics
    # ------------------------------------------------------------------ #
    @staticmethod
    def _geometry_diagnostics(client_stiefel_matrices) -> Dict[str, float]:
        """Two per-round scalars that separate the failure modes of federated SPDNet.

        proj_defect  || mean_i(W_i) - uf(mean_i(W_i)) ||_F.
            How far the EXTRINSIC mean of the client frames sits from the manifold.
            Exactly 0 iff the clients agree; grows with their dispersion.  A gauge-free
            measure of inter-client trunk drift -- the protocol carries no SCAFFOLD-style
            control variate, so nothing cancels that drift.

        client_disp  mean_{i<j} || W_i W_i^T - W_j W_j^T ||_F   (chordal Grassmann).
            Uses the subspace PROJECTORS, not the frames: W and WQ (Q orthogonal) span
            the same subspace and give the same model, so a frame-space distance would
            measure GAUGE rather than disagreement.

        Under a joint clip the DP trunk is noise-dominated and barely moves, so drift
        does not bite; if these grow while the non-private arm stays flat, the trunk is
        moving enough for client drift to matter -- which is a result, not a bug.
        """
        diag: Dict[str, float] = {}
        if not client_stiefel_matrices:
            return diag

        defects, disps = [], []
        for name in client_stiefel_matrices[0]:
            Ws = [m[name].detach().float() for m in client_stiefel_matrices]
            W_bar = torch.stack(Ws).mean(0)
            defects.append(float(torch.linalg.norm(W_bar - polar_projection(W_bar))))

            if len(Ws) > 1:
                projectors = [W @ W.T for W in Ws]
                pair = [float(torch.linalg.norm(projectors[i] - projectors[j]))
                        for i in range(len(Ws)) for j in range(i + 1, len(Ws))]
                disps.append(float(np.mean(pair)))

        diag['proj_defect'] = float(np.mean(defects))
        if disps:
            diag['client_disp'] = float(np.mean(disps))
        return diag

    def _head_norm(self) -> Optional[float]:
        """|| W_classifier ||_F of the AGGREGATED global model.

        Under DP the head's gradient is noise-dominated and Adam is scale-free, so an
        unconstrained head performs a random walk: monotone growth here, with accuracy
        peaking early and then decaying, is that mechanism.  Meaningless in local-FC
        mode, where the server's head stays at its random initialisation.
        """
        if bool(getattr(self.config, 'fl_local_fc', False)):
            return None
        with torch.no_grad():
            for name, p in self.global_model.named_parameters():
                if name.endswith('classifier.weight'):
                    return float(torch.linalg.norm(p.detach().float()))
        return None

    # ------------------------------------------------------------------ #
    #  One round
    # ------------------------------------------------------------------ #
    def selection_rule(self):
        """(round_history key, minimize) for the protocol's selection metric.

        One place, so the schedule, the stopping rule and the reported round cannot end
        up disagreeing about what progress means.  Mirrors config.selection_metric, the
        same field training/train_loop.py reads.
        """
        m = str(getattr(self.config, 'selection_metric', 'val_loss')).lower()
        if m in ('val_loss', 'global_val_loss', 'loss'):
            return 'global_val_loss', True
        return 'global_val_acc', False

    def _select_participants(self, clients: List[FLClient],
                             round_num: int, verbose: bool) -> List[FLClient]:
        """Sample the participating clients.

        CEIL, not floor: 3 clients x 0.5 -> 2, not 1.  Participation is observable to
        the server under the honest-but-curious model, so it brings NO privacy
        amplification -- this is a utility/systems knob, and the DP and non-DP arms
        must use the same rule for their per-round client counts to match.  At
        fraction = 1.0 every client participates and the RNG is not touched.
        """
        fraction = float(getattr(self.config, 'fl_client_fraction', 1.0))
        n = max(1, math.ceil(len(clients) * fraction))
        if n >= len(clients):
            return clients
        idx = self._participation_rng.choice(len(clients), size=n, replace=False)
        if verbose:
            print(f"[Round {round_num}] Participating clients: {sorted(idx.tolist())}")
        return [clients[i] for i in idx]

    def run_round(self, round_num: int, clients: List[FLClient],
                  criterion: nn.Module, verbose: bool = True) -> Dict[str, float]:
        if verbose:
            print(f"\n{'=' * 70}")
            print(f"ROUND {round_num}/{self.config.fl_rounds}")
            print(f"{'=' * 70}")

        # PURELY LOCAL MODE.  No broadcast, no aggregation, and each client is evaluated
        # on its OWN weights.  This is not a federated arm; it is the upper bound the
        # personalised federated arms are trying to reach, and the counterpart of the
        # per-client tangent baseline with a learned BiMap instead of none.  Clients keep
        # their own local_model across rounds, so skipping the broadcast is all it takes.
        local_only = bool(getattr(self.config, 'fl_local_only', False))

        participants = self._select_participants(clients, round_num, verbose)
        if not local_only:
            self.broadcast_global_model(participants)

        sel_key, sel_min = self.selection_rule()
        current_lr = compute_round_lr(
            base_lr=self.config.learning_rate,
            round_num=round_num,
            total_rounds=self.config.fl_rounds,
            schedule=getattr(self.config, 'lr_schedule', 'none'),
            lr_min=getattr(self.config, 'lr_min', 1e-4),
            val_history=list(self.round_history.get(sel_key, [])),
            plateau_patience=int(getattr(self.config, 'lr_plateau_patience', 20)),
            plateau_factor=float(getattr(self.config, 'lr_plateau_factor', 0.5)),
            mode='min' if sel_min else 'max',
        )

        # ---- 1. local training -------------------------------------------------
        client_state_dicts: List[Dict[str, torch.Tensor]] = []
        client_stiefel: Optional[List[Dict[str, torch.Tensor]]] = [] if self.needs_stiefel else None
        client_sizes: List[float] = []
        train_losses, train_accs = [], []

        per_client_lr: List[float] = []
        for client in participants:
            client_lr = current_lr
            if local_only:
                st = self._local_state(client)
                if st['stopped']:
                    per_client_lr.append(0.0)
                    continue                      # frozen: it met its own stopping rule
                client_lr = compute_round_lr(
                    base_lr=self.config.learning_rate,
                    round_num=round_num,
                    total_rounds=self.config.fl_rounds,
                    schedule=getattr(self.config, 'lr_schedule', 'none'),
                    lr_min=getattr(self.config, 'lr_min', 1e-4),
                    val_history=st['hist'],
                    plateau_patience=int(getattr(self.config, 'lr_plateau_patience', 20)),
                    plateau_factor=float(getattr(self.config, 'lr_plateau_factor', 0.5)),
                    mode='min' if sel_min else 'max',
                )
            per_client_lr.append(client_lr)
            state_dict, metrics = client.train_local(
                n_epochs=self.config.fl_local_epochs,
                criterion=criterion,
                learning_rate=client_lr,
                is_spdnet=self.is_spdnet,
                apply_constraints=True,
                verbose=False,
            )
            client_state_dicts.append(state_dict)
            client_sizes.append(float(client.n_samples))
            if self.needs_stiefel:
                # Extract the BiMap weights now; the full client models are not retained.
                client_stiefel.append(extract_stiefel_matrices_from_model(client.local_model))

            train_losses.append(metrics['train_loss'])
            train_accs.append(metrics['train_acc'])
            if verbose:
                print(f"  [Client {client.client_id}] train loss={metrics['train_loss']:.4f} "
                      f"acc={metrics['train_acc']:.4f}")

        # ---- 2. aggregate ------------------------------------------------------
        # One weighting switch, applied identically to every rule, so the comparison
        # isolates the aggregation geometry rather than the weighting scheme.
        weights = (client_sizes if getattr(self.config, 'fl_weight_by_samples', False)
                   else [1.0] * len(client_state_dicts))

        t0 = time.perf_counter()
        aggregated = None if local_only else self.aggregate_updates(
            client_state_dicts, client_stiefel, weights)
        agg_seconds = time.perf_counter() - t0

        diag = self._geometry_diagnostics(client_stiefel)

        del client_state_dicts, client_stiefel, client_sizes
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if aggregated is not None:
            self.update_global_model(aggregated)
        del aggregated
        gc.collect()

        head_norm = self._head_norm()          # read off the AGGREGATED model
        if head_norm is not None:
            diag['head_norm'] = head_norm

        # ---- 3. evaluate the aggregated model on ALL clients -------------------
        # One selective load per client, then both splits: the model evaluated is the
        # global shared weights + that client's local BatchNorm (and local head, in
        # local-FC mode), which is exactly the model the protocol delivers.
        val_accs, val_f1s, val_losses, val_sizes = [], [], [], []
        test_accs, test_f1s, test_losses, test_sizes = [], [], [], []
        val_preds, val_labels, test_preds, test_labels = [], [], [], []

        for client in clients:                 # every client, not just the participants
            # In local-only mode the client is evaluated on the model it trained itself;
            # `global_state_dict` was never updated and would be the initialisation.
            eval_state = (client.local_model.state_dict() if local_only
                          else self.global_state_dict)
            evals = client.evaluate_global_model(
                eval_state, criterion, splits=("val", "test"))

            v, t = evals['val'], evals['test']
            val_losses.append(v['loss']); val_accs.append(v['acc']); val_f1s.append(v['f1_macro'])
            test_losses.append(t['loss']); test_accs.append(t['acc']); test_f1s.append(t['f1_macro'])
            val_sizes.append(v['n_samples']); test_sizes.append(t['n_samples'])

            val_preds.extend(v['predictions']);  val_labels.extend(v['labels'])
            test_preds.extend(t['predictions']); test_labels.extend(t['labels'])

        # Pooled (sample-weighted) estimators: comparable to centralized, and mutually
        # consistent -- accuracy, macro-F1 and loss are all computed on the SAME pooled
        # population.  Each client reports the MEAN loss over its own split, so the
        # pooled loss is the size-weighted mean of those, i.e. sum_i n_i * L_i / sum_i n_i.
        def _pooled_loss(losses, sizes) -> float:
            total = float(sum(sizes))
            if total <= 0:
                return 0.0
            return float(sum(l * n for l, n in zip(losses, sizes)) / total)

        global_val_acc = float(accuracy_score(val_labels, val_preds)) if val_labels else 0.0
        global_val_f1 = float(f1_score(val_labels, val_preds, average='macro',
                                       zero_division=0)) if val_labels else 0.0
        global_val_loss = _pooled_loss(val_losses, val_sizes)

        global_test_acc = float(accuracy_score(test_labels, test_preds)) if test_labels else 0.0
        global_test_f1 = float(f1_score(test_labels, test_preds, average='macro',
                                        zero_division=0)) if test_labels else 0.0
        global_test_loss = _pooled_loss(test_losses, test_sizes)

        metrics = {
            'round': round_num,
            'current_lr': current_lr,
            # Every client may be frozen in local-only mode; np.mean of an empty list is
            # nan with a warning, so report zeros rather than poison the history.
            'avg_train_loss': float(np.mean(train_losses)) if train_losses else 0.0,
            'std_train_loss': float(np.std(train_losses)) if train_losses else 0.0,
            'avg_train_acc': float(np.mean(train_accs)) if train_accs else 0.0,
            'std_train_acc': float(np.std(train_accs)) if train_accs else 0.0,
            'global_val_acc': global_val_acc,
            'global_val_f1': global_val_f1,
            'global_val_loss': global_val_loss,
            'global_test_acc': global_test_acc,
            'global_test_f1': global_test_f1,
            'global_test_loss': global_test_loss,
            'avg_val_acc': float(np.mean(val_accs)),
            'std_val_acc': float(np.std(val_accs)),
            'avg_test_acc': float(np.mean(test_accs)),
            'std_test_acc': float(np.std(test_accs)),
            'avg_test_f1': float(np.mean(test_f1s)),
            'std_test_f1': float(np.std(test_f1s)),
            'agg_seconds': agg_seconds,
            **diag,
        }

        for key, value in metrics.items():
            self.round_history.setdefault(key, []).append(value)
        self.round_history['per_client_test_acc'].append([float(a) for a in test_accs])
        self.round_history['per_client_test_f1'].append([float(f) for f in test_f1s])

        if local_only:
            stop_patience = int(getattr(self.config, 'early_stop_patience', 0) or 0)
            # Each client owns its own schedule and its own stopping rule, on the SAME
            # metric as the pooled one: its own validation loss, not the pooled loss,
            # because in this arm there is no shared model for a pooled quantity to
            # describe.
            per_client_sel = val_losses if sel_min else val_accs
            for client, v in zip(clients, per_client_sel):
                st = self._local_state(client)
                st['hist'].append(float(v))
                self._client_hist[client.client_id] = st['hist']
                if stop_patience > 0 and not self._client_stopped[client.client_id]:
                    # Rounds since the last STRICT improvement, matching the plateau
                    # schedule.  Counting from the last round that merely EQUALLED the
                    # best would never fire on a flat plateau, which is exactly the case
                    # the rule exists for.
                    best, stale = (float('inf') if sel_min else -float('inf')), 0
                    for x in st['hist']:
                        if (x < best) if sel_min else (x > best):
                            best, stale = x, 0
                        else:
                            stale += 1
                    if stale >= stop_patience:
                        self._client_stopped[client.client_id] = True
                        if verbose:
                            print(f"  [early stop] client {client.client_id} frozen at "
                                  f"round {round_num} ({stale} rounds without a new best)")
            self.round_history['n_active_clients'].append(
                int(sum(1 for s in self._client_stopped.values() if not s)))
            self.round_history['per_client_lr'].append(
                [float(x) for x in per_client_lr])

        # ---- 4. keep the round the protocol reports ---------------------------
        # Ties go to the EARLIEST round (strict improvement only), the same rule the
        # plateau schedule and the stopping counter apply.
        score = metrics.get(sel_key)
        if score is not None and score == score:          # score == score rejects NaN
            score = float(score)
            better = (self.best_score is None
                      or ((score < self.best_score) if sel_min
                          else (score > self.best_score)))
            if better:
                self.best_score = score
                self.best_round = round_num
                # In local-only mode there is no global model: each client keeps its
                # own weights across rounds and nothing is broadcast, so there is
                # nothing meaningful to snapshot.  The reported metrics still come from
                # the best round, read off the history.
                self.best_state_dict = (None if local_only
                                        else copy.deepcopy(self.global_state_dict))

        if verbose:
            print(f"\n[Round {round_num}] lr={current_lr:.2e}")
            print(f"  train  loss={metrics['avg_train_loss']:.4f}  "
                  f"acc={metrics['avg_train_acc']:.4f} +/- {metrics['std_train_acc']:.4f}")
            print(f"  val    acc={global_val_acc:.4f}  f1={global_val_f1:.4f}   (pooled)")
            print(f"  test   acc={global_test_acc:.4f}  f1={global_test_f1:.4f}   (pooled)"
                  f"  |  per-client acc {metrics['avg_test_acc']:.4f} "
                  f"+/- {metrics['std_test_acc']:.4f}")
            if diag:
                print("  diag   " + "  ".join(f"{k}={v:.4g}" for k, v in sorted(diag.items())))

        return metrics

    # ------------------------------------------------------------------ #
    #  Reporting
    # ------------------------------------------------------------------ #
    def get_final_metrics(self) -> Dict[str, float]:
        """Metrics of the LAST round.

        Kept for reference and for convergence checking.  It is NOT what the protocol
        reports: see get_selected_round.

        Skips empty history keys: the geometry diagnostics are only populated for
        SPDNet, so they stay empty for EEGNet and values[-1] would raise.
        """
        if not self.round_history['round']:
            return {}
        return {k: v[-1] for k, v in self.round_history.items() if v}

    def get_metrics_at_round(self, round_num) -> Dict[str, Any]:
        """Every history entry at one round, by round NUMBER rather than position.

        Position and round number coincide today, but a resumed or filtered history
        would break that, and a silently misaligned row is indistinguishable from a
        correct one in the results file.
        """
        rounds = list(self.round_history.get('round') or [])
        if round_num not in rounds:
            return {}
        pos = rounds.index(round_num)
        return {k: v[pos] for k, v in self.round_history.items()
                if v and len(v) > pos}

    def get_selected_round(self, select_metric: Optional[str] = None,
                           report_metrics=('global_test_acc', 'global_test_f1')):
        """THE REPORTED ROUND: the one that reaches the best selection metric.

        The protocol keeps the parameters that reach the best pooled validation loss,
        so the numbers that go in the paper are the ones this round produced, not the
        last round's.  Selection and reporting use the same pooled estimator, on two
        disjoint splits.

        Ties go to the EARLIEST round: a later round that only equals the best has not
        improved on it, which is the rule the plateau schedule and the stopping
        criterion apply too.

        `select_metric` overrides config.selection_metric, for producing an alternative
        table from a finished run without re-running it.  A key containing 'loss' is
        minimised, anything else maximised.
        """
        key, minimize = self.selection_rule()
        if select_metric is not None:
            key, minimize = select_metric, ('loss' in select_metric.lower())
        series = list(self.round_history.get(key) or [])
        if not series:
            key, minimize = 'global_val_acc', False
            series = list(self.round_history.get(key) or [])
        if not series:
            return None, {}
        pos = (min(range(len(series)), key=lambda i: series[i]) if minimize
               else max(range(len(series)), key=lambda i: series[i]))
        return (self.round_history['round'][pos],
                {m: self.round_history[m][pos] for m in report_metrics
                 if self.round_history.get(m)})

    def save_global_model(self, path: str):
        """Save the LAST state and, separately, the SELECTED one.

        Both, because they answer different questions: the selected state is the model
        the protocol delivers, and the last state is what a convergence check needs.
        Saving only one of them makes the other unrecoverable.
        """
        torch.save({
            'model_state_dict': self.global_state_dict,       # last round
            'best_state_dict': self.best_state_dict,          # selected round
            'best_round': self.best_round,
            'best_score': self.best_score,
            'selection_metric': self.selection_rule()[0],
            'round_history': self.round_history,
            'config_hash': getattr(self.config, 'config_hash', None),
        }, path)
        print(f"[Server] Global model saved to: {path} "
              f"(selected round {self.best_round})")

    def load_global_model(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.global_state_dict = ckpt['model_state_dict']
        self.global_model.load_state_dict(self.global_state_dict)
        if 'round_history' in ckpt:
            self.round_history = ckpt['round_history']
        print(f"[Server] Global model loaded from: {path}")


# =========================================================================== #
#                              Client creation
# =========================================================================== #
def create_fl_clients(dataset_name: str, all_subjects: List[int],
                      subjects_per_client: int, config: Any,
                      device: torch.device, verbose: bool = True) -> List[FLClient]:
    """Create FL clients by grouping subjects (the only supported partitioning)."""
    return create_fl_clients_by_subject(
        dataset_name=dataset_name, all_subjects=all_subjects,
        subjects_per_client=subjects_per_client, config=config,
        device=device, verbose=verbose)


def create_fl_clients_by_subject(dataset_name: str, all_subjects: List[int],
                                 subjects_per_client: int, config: Any,
                                 device: torch.device,
                                 verbose: bool = True) -> List[FLClient]:
    """Group subjects into clients (non-IID by inter-subject variability).

    The data is loaded once and split ONCE, globally, with the same
    (val_size, test_size, data_split_seed) as the centralized runs; the resulting
    train/val/test indices are then distributed to clients by subject membership.
    So the federated union of the client splits IS the centralized split, which is
    what makes the two comparable.
    """
    from sklearn.model_selection import train_test_split

    from data.data_utils import resolve_resample
    from federated.fl_config import create_client_subject_mapping

    client_subjects = create_client_subject_mapping(all_subjects, subjects_per_client)
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"Creating {len(client_subjects)} FL clients (subject-based, non-IID)")
        print(f"{'=' * 70}")
        for i, subs in enumerate(client_subjects):
            print(f"  Client {i}: subjects {subs}")

    native_sfreq = DATASET_SAMPLING_RATES[dataset_name]
    target_sfreq = resolve_resample(getattr(config, 'resample', None), native_sfreq)
    if verbose and target_sfreq != native_sfreq:
        print(f"[Data] Resampling {native_sfreq} Hz -> {target_sfreq} Hz")

    X_all, y_all, meta_all = load_moabb_dataset(
        dataset_name=dataset_name, subjects=all_subjects,
        resample=target_sfreq, fmin=config.fmin, fmax=config.fmax, verbose=verbose)

    X_all, y_all, meta_all = filter_binary_task(
        X=X_all, y=y_all, meta=meta_all,
        task=getattr(config, 'task', 'all_classes'),
        dataset_name=dataset_name, verbose=verbose)

    # ---- ONE global split, identical to the centralized one -------------------
    val_size = float(getattr(config, 'val_size', 0.10))
    test_size = float(getattr(config, 'test_size', 0.15))
    split_seed = int(getattr(config, 'data_split_seed', 42))

    indices = np.arange(len(y_all))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=split_seed, stratify=y_all)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_size / (1.0 - test_size),
        random_state=split_seed, stratify=y_all[train_val_idx])

    train_set, val_set, test_set = set(train_idx), set(val_idx), set(test_idx)
    if verbose:
        print(f"\n[Split] seed={split_seed}  train={len(train_idx)} "
              f"val={len(val_idx)} test={len(test_idx)} (matches centralized)")

    meta = meta_all.reset_index(drop=True)
    use_local_fc = bool(getattr(config, 'fl_local_fc', False))
    use_local_trunk = bool(getattr(config, 'fl_local_trunk', False))

    clients: List[FLClient] = []
    for client_id, subs in enumerate(client_subjects):
        owned = meta[meta['subject'].isin(subs)].index.tolist()
        tr = [i for i in owned if i in train_set]
        va = [i for i in owned if i in val_set]
        te = [i for i in owned if i in test_set]

        if verbose:
            print(f"[Client {client_id}] subjects {subs}: "
                  f"train={len(tr)} val={len(va)} test={len(te)}")

        client = _client_class(config)(
            client_id=client_id, subjects=subs, dataset_name=dataset_name,
            config=config, device=device,
            # use_fedbn asks param_groups for the normalisation scope; whether a layer is
            # actually local is decided there, from its module name.
            use_fedbn=True,
            use_local_fc=use_local_fc,
            use_local_trunk=use_local_trunk,
        )
        client.prepare_data_from_splits(
            X_all[tr], y_all[tr], X_all[va], y_all[va], X_all[te], y_all[te],
            verbose=False)
        clients.append(client)

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"{len(clients)} clients | "
              f"train={sum(c.n_samples for c in clients)} "
              f"test={sum(len(c.test_loader.dataset) for c in clients)} "
              f"(both match centralized)")
        print(f"{'=' * 70}")
    return clients


def create_fl_clients_synthetic(client_splits, config, device,
                                dataset_name: str = 'synthetic',
                                verbose: bool = True) -> List[FLClient]:
    """Build FL clients from pre-generated synthetic SPD splits (data.synthetic).

    Same FLClient / aggregation stack as the real-EEG path; only the data ingestion
    differs (precomputed SPD via build_dataset(kind='spd')).
    """
    use_local_fc = bool(getattr(config, 'fl_local_fc', False))
    use_local_trunk = bool(getattr(config, 'fl_local_trunk', False))
    clients: List[FLClient] = []
    for cid, split in enumerate(client_splits):
        client = _client_class(config)(
            client_id=cid, subjects=[f'synthetic_{cid}'], dataset_name=dataset_name,
            config=config, device=device, use_fedbn=True,
            use_local_fc=use_local_fc, use_local_trunk=use_local_trunk)
        client.prepare_data_from_splits(
            split['X_train'], split['y_train'],
            split['X_val'], split['y_val'],
            split['X_test'], split['y_test'],
            verbose=verbose)
        clients.append(client)
    if verbose:
        print(f"Created {len(clients)} synthetic-SPD clients (data_type=spd, FedBN)")
    return clients