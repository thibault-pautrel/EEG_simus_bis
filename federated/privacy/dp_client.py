# file: federated/privacy/dp_client.py
"""
DPFLClient: record-level differentially private local training.

Subclasses FLClient and overrides ONLY train_local.  Data preparation, receive,
evaluation, the BatchNorm / local-head locality rules and the state-dict stripping
are all inherited unchanged.

WHAT ONE ROUND DOES
-------------------
1. Freeze the local state so the private phase is data-independent.
   * BatchNorm: statistics RECOMPUTED on the client's public split and frozen, affine
     frozen at its initial (1, 0), eval, momentum 0 (calibrate_and_freeze_bn).  The
     held-out split is therefore treated as PUBLIC -- that is the one assumption the
     BatchNorm arm needs and the SPDNet arm does not.  Statistics updated on the private
     batch would
     make every per-sample gradient in that batch depend on every record of it, destroying
     the one-summand decomposition behind Delta = 2C/B; and the affine, though local
     (never released), shapes the RELEASED gradients through the shared forward, so a
     trainable local affine updated on private data would carry private information into
     g~ along a path the accounting does not model -- hence it is frozen, not trained.
     Consequence: BN still standardises -- with public statistics, and with a dead
     affine that never learns for the whole run.  (Only freeze_bn_at_init, which is
     defined but never called, would degenerate to ~the identity.)
     A no-op for SPDNet, which runs without standard BatchNorm (SPD batch norm is rejected
     outright: see assert_dp_safe_norm_layers).
   * Local head (local-FC / 'bimap_only' only): personalised on the client's PUBLIC split
     and frozen, for the same reason -- the head sits above the federated trunk, so
     d loss / d(federated params) backpropagates through it.  This is the only remaining
     use of the public split, and only in local-FC mode; full-FC touches no held-out data.

2. Run  local_epochs * floor(m_i / B)  local steps.  Each step draws its OWN size-B
   minibatch uniformly WITHOUT replacement from the client's training set
   (_sample_wor_batch), independently of every other step.  This is the sampler the
   accountant assumes: it certifies C_q(G_mu0)^{otimes n} with q = B/m_star, whose
   hypothesis is an independent per-step WOR draw.  A plain DataLoader shuffles once
   and PARTITIONS into disjoint batches -- each record lands in exactly one step per
   epoch -- which is not that hypothesis, and would leave the reported budget
   unjustified.  Drawing exactly B records every step also keeps the sensitivity at
   2C/B: an undersized trailing batch would silently raise it to 2C/B'.

3. Each step (federated/privacy/dp_grad.py: dp_local_step):

       g~ = (1/B) sum_l clip_C( P_x grad f(x; z_l) ) + P_x xi,   xi ~ N(0, sigma^2 I)

   -- per-sample gradients projected onto the tangent space at the CURRENT iterate,
   then clipped (clipping the projected vector, not the ambient one: P_x discards the
   normal component anyway, so clipping first would spend budget on a component that
   is thrown away), averaged, and perturbed with ambient Gaussian noise projected back
   onto the tangent space.  The optimiser step, the Stiefel re-projection and EEGNet's
   max-norm are all post-processing of an already-private gradient and are free in the
   budget.

Dropout stays ACTIVE during the per-sample pass even though the model is in eval()
(which is what freezes BatchNorm).  Without that, a DP EEGNet run at dropout_rate=0.5
would actually train at 0 while its non-private baseline trains at 0.5, and part of
the measured DP gap would be a REGULARISATION gap.  It is free: the masks are
data-independent randomness, so a one-record substitution still moves exactly one
summand of the average and Delta = 2C/B is unchanged.  A no-op for SPDNet, which has
no dropout.

CONFIG READ (all written by federated/privacy/orchestration.setup_dp)
    config.dp_clip_C  : float   the clip C ACTUALLY APPLIED (inf disables clipping)
    config.dp_sigma   : float   the noise std ACTUALLY ADDED to the averaged gradient
                                (0 disables noise);  mu0 = 2C/(B*sigma)
    config.dp_warmup_source    : 'train' | 'val' | 'test'  (the public split)
    config.dp_vectorized_grads : vmap per-sample grads for Euclidean models (EEGNet);
                                 SPDNet always uses the microbatch loop
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn

from federated.client import FLClient
from federated.privacy.dp_grad import (
    assert_bn_frozen,
    assert_dp_safe_norm_layers,
    bn_buffer_fingerprint,
    calibrate_and_freeze_bn,
    calibrate_and_freeze_local_fc,
    dp_local_step,
    federated_param_groups,
    freeze_bn_at_init,
    freeze_local_fc_at_init,
    freeze_local_norm_at_init,
)

__all__ = ["DPFLClient"]


class DPFLClient(FLClient):
    """FLClient with a differentially private local step."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        seed = int(getattr(self.config, "seed", 42))
        # Two independent, per-client, data-independent streams.  Separate primes so
        # the noise and the minibatch draws are decorrelated: both live in the
        # scaffold R of the privacy analysis, and both must be reproducible.
        self._dp_noise_gen = torch.Generator(device="cpu")
        self._dp_noise_gen.manual_seed(seed * 100_003 + int(self.client_id) + 1)
        self._dp_sample_gen = torch.Generator(device="cpu")
        self._dp_sample_gen.manual_seed(seed * 100_019 + int(self.client_id) + 1)

        self._warned_private_warmup = False
        self._logged_norm_freeze = False

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #
    def _dp_active(self) -> bool:
        """False when the mechanism degenerates to the plain non-private step.

        sigma == 0 AND no clipping means g~ is the ordinary minibatch gradient, so we
        short-circuit to the inherited (batched, train-mode) path rather than emulate
        it with a microbatched eval-mode pass -- the two are not bit-identical, and the
        short-circuit is what guarantees the non-private control arm is reproduced
        exactly.
        """
        if not bool(getattr(self.config, "dp_enabled", False)):
            return False
        C = getattr(self.config, "dp_clip_C", None)
        sigma = getattr(self.config, "dp_sigma", None)
        if C is None or sigma is None:
            return False                       # setup_dp has not run yet
        return not (float(sigma) == 0.0 and not math.isfinite(float(C)))

    def _public_loader(self):
        """The held-out split treated as PUBLIC: clip constant + frozen BatchNorm."""
        source = str(getattr(self.config, "dp_warmup_source", "val"))
        loader = {"train": self.train_loader,
                  "val": self.val_loader,
                  "test": self.test_loader}.get(source, self.val_loader)
        if source == "train" and not self._warned_private_warmup:
            print(f"[DP][client {self.client_id}] WARNING: dp_warmup_source='train' -- "
                  "the BatchNorm statistics are frozen on PRIVATE training records. "
                  "The 2C/B sensitivity then holds only if that split is treated as "
                  "public. Use --dp-warmup-source val for a clean guarantee.")
            self._warned_private_warmup = True
        return loader

    def _sample_wor_batch(self, B: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """One independent size-B minibatch, drawn uniformly WITHOUT replacement.

        Collated exactly as the DataLoader would collate it.  This is the per-step
        sampler the accountant's C_q(G_mu0)^{otimes n} hypothesis requires -- see the
        module docstring.  Randomness comes from the dedicated per-client stream, so
        the amplification is sound and the run stays reproducible.
        """
        dataset = self.train_loader.dataset
        m = len(dataset)
        idx = torch.randperm(m, generator=self._dp_sample_gen)[:B].tolist()
        return self.train_loader.collate_fn([dataset[i] for i in idx])

    # ------------------------------------------------------------------ #
    #  DP local training
    # ------------------------------------------------------------------ #
    def train_local(self, n_epochs: int, criterion: nn.Module, learning_rate: float,
                    is_spdnet: bool = False, apply_constraints: bool = True,
                    verbose: bool = False) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        if not self._dp_active():
            return super().train_local(n_epochs, criterion, learning_rate,
                                       is_spdnet, apply_constraints, verbose)

        if self.local_model is None or self.train_loader is None:
            raise RuntimeError("Model/data not prepared.")

        # The clip and the noise ACTUALLY APPLIED.  setup_dp calibrates sigma at the
        # real C, so mu0 = 2C/(B*sigma) reads straight off this pair -- there is no
        # separate 'whitened' pair for the accountant to be confused with.
        C = float(self.config.dp_clip_C)
        sigma = float(self.config.dp_sigma)
        B = int(self.config.batch_size)

        m_i = len(self.train_loader.dataset)
        if B > m_i:
            raise ValueError(
                f"[client {self.client_id}] batch_size B={B} > m_i={m_i}: a DP step "
                "consumes exactly B records, and the sensitivity 2C/B assumes it. "
                "setup_dp already requires B <= min_i m_i.")

        model = self.local_model
        # Refuse to train if the model carries normalisation state we cannot freeze
        # (e.g. SPD batch norm, whose running Frechet mean would be updated on the
        # private batch and break the per-sample sensitivity).
        assert_dp_safe_norm_layers(model)

        # -- freeze the local state --------------------------------------------
        # dp_bn_mode selects HOW BatchNorm is handled. The running statistics are frozen
        # in every mode -- that is the part the 2C/B sensitivity requires. The modes
        # differ in where those statistics come from and whether the affine may learn:
        #
        #   public_frozen     stats from the public split, affine pinned at init.
        #                     The published-EEGNet arm and the default.
        #   public_trainable  stats from the public split, affine TRAINABLE and inside
        #                     the DP scope (clipped + noised). Measures what pinning the
        #                     affine costs -- one variable away from the default.
        #   init_frozen       stats at (0, 1) and affine at (1, 0): NO public data is
        #                     touched at all. Measures what the public split buys.
        bn_mode = str(getattr(self.config, "dp_bn_mode", "public_frozen"))
        bn_affine_local = bn_mode != "public_trainable"
        if bn_mode == "init_frozen":
            n_bn = freeze_bn_at_init(model)
        else:
            n_bn = calibrate_and_freeze_bn(model, self._public_loader(), self.device,
                                           freeze_affine=bn_affine_local)

        # Client-local NON-BatchNorm normalisation (the FedGN arm): frozen at init, no
        # data of any kind touched.  A no-op for BatchNorm models, for federated-scope
        # GroupNorm (nothing is local there) and for SPDNet.
        n_ln = freeze_local_norm_at_init(model)

        # One line per client, once per run.  The freeze counts are the only externally
        # visible evidence that the normalisation was actually neutralised before the
        # first private gradient, and they do not reach fl_results.json (client metrics
        # are not propagated into the round history).  Without this line a run in which
        # the affine was never frozen -- i.e. trained on the private batch OUTSIDE the
        # accounting -- completes normally and reports a valid-looking (eps, delta).
        # Expected: BatchNorm arm bn=3 local_norm=0; GroupNorm local scope bn=0
        # local_norm=3; GroupNorm federated scope bn=0 local_norm=0 (affine in the DP
        # scope instead); SPDNet bn=0 local_norm=0 (no normalisation layers at all).
        if not self._logged_norm_freeze:
            print(f"[DP][client {self.client_id}] norm freeze: bn_mode={bn_mode} "
                  f"bn_frozen={n_bn} local_norm_frozen={n_ln}")
            self._logged_norm_freeze = True
        # ---- local head ------------------------------------------------------
        #   'public'       personalised on the public split, then frozen.
        #   'frozen_init'  pinned at its data-independent initialisation; no public data
        #                  is touched, and each client re-fits it on its own records
        #                  AFTER the last release (federated/personalization.py).
        # Either way the head must be NON-TRAINABLE before the first private gradient.
        # 'dp_trained' is the one mode that leaves the head TRAINABLE in the private
        # phase, and it is sound for the same reason dp_bn_mode='public_trainable' is:
        # the head is put INSIDE the DP scope below, so it is clipped and noised with
        # everything else and is a function of the privatised stream alone.  It is still
        # never uploaded -- the two scopes are decoupled here and nowhere else.
        n_fc = 0
        fc_mode = str(getattr(self.config, "local_fc_mode", "public"))
        if self.use_local_fc and self._local_fc_param_names and fc_mode != "dp_trained":
            if fc_mode == "frozen_init":
                n_fc = freeze_local_fc_at_init(model, self._local_fc_param_names)
            elif bool(getattr(self.config, "dp_public_local_fc", True)):
                n_fc = calibrate_and_freeze_local_fc(
                    model, self._local_fc_param_names, self._public_loader(),
                    criterion, self.device,
                    epochs=int(getattr(self.config, "dp_local_fc_epochs", 5)),
                    lr=learning_rate)

        # PRECONDITION, checked rather than assumed.  A local head left trainable is
        # updated from the RAW private batch by branch (a) of dp_local_step: every later
        # release then depends on that batch outside the accounting and Delta = 2C/B
        # fails.  assert_bn_frozen catches this only on models that HAVE BatchNorm --
        # on SPDNet and on the GroupNorm arms it would pass silently and the run would
        # report a valid-looking (eps, delta) it does not satisfy.
        if self.use_local_fc and self._local_fc_param_names and fc_mode != "dp_trained":
            leaked = sorted(n for n, p in model.named_parameters()
                            if n in self._local_fc_param_names and p.requires_grad)
            if leaked:
                raise RuntimeError(
                    f"[DP][client {self.client_id}] the local head is still trainable in "
                    f"the private phase: {leaked}. Use local_fc_mode='public' or "
                    "'frozen_init' ('trained' is rejected at config validation). "
                    "The reported (eps, delta) would not hold.")

        # FAIL-SAFE: leave the model in eval().  Every gradient-producing forward in the
        # DP path runs inside dp_grad._forward_mode, which sets eval() (so BatchNorm uses
        # the frozen running statistics) and re-enables dropout, then restores the flags.
        # So train mode is never needed here -- and if it were left on, any forward added
        # later OUTSIDE _forward_mode would silently normalise with BATCH statistics,
        # making every per-sample gradient depend on the whole batch and breaking
        # Delta = 2C/B with no error raised.  eval() makes that failure mode impossible:
        # the worst a stray forward can do is use the public statistics.
        model.eval()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate,
            weight_decay=float(getattr(self.config, "weight_decay", 0.0)))

        # In local-FC ('bimap_only') the head is out of the DP scope; in full-FC it is in.
        # 'dp_trained' decouples the two scopes: the head stays OUT of the aggregation
        # (train_local strips it from the uploaded state dict, receive_global_model
        # protects it) but goes INSIDE the DP scope, so its per-sample gradient is part
        # of the jointly clipped vector and it is updated from g~ like any federated
        # parameter.  dp_local_step's local-gradient branch is then not taken, because
        # the head is in `groups` and has_local_grads stays False.
        federate_classifier = (not bool(self.use_local_fc)) or fc_mode == "dp_trained"
        groups = federated_param_groups(model, federate_classifier=federate_classifier,
                                        bn_affine_local=bn_affine_local)
        vectorized = bool(getattr(self.config, "dp_vectorized_grads", True))

        # Step budget: local_epochs * floor(m_i / B) independent WOR draws.  Same
        # optimiser-step count as the old epoch loop with the trailing batch dropped,
        # so convergence and the learning-rate schedule are unchanged; and since
        # floor(m_i/B) <= ceil(m_max/B) for every client, it never exceeds what the
        # accountant charges, so the reported (eps, delta) stays a valid upper bound.
        n_planned = n_epochs * (m_i // B)

        # A client with m_i < B gets floor(m_i / B) = 0 steps: it would train on NOTHING,
        # return the model it was handed, and still be averaged into the global update --
        # silently dragging the aggregate toward the previous round.  At B = 192 that is
        # a live risk for the smaller federations (a client holding a few hundred trials),
        # so refuse rather than produce a meaningless run.  Raising here also protects the
        # accounting story: tau is charged as ceil(m_max / B) for EVERY client, so a
        # client taking zero steps is paying a privacy cost it never spends.
        if n_planned == 0:
            raise ValueError(
                f"[DP][client {self.client_id}] batch_size={B} exceeds this client's "
                f"training set (m_i={m_i}), so floor(m_i/B)=0 and it would take ZERO "
                f"optimiser steps while still being aggregated. Lower --batch-size below "
                f"{m_i}, raise --local-epochs, or use fewer subjects per client.")

        # The mechanism's precondition, checked rather than assumed: BN frozen before
        # the first private gradient is taken, and provably unmoved after the last one.
        assert_bn_frozen(model,
                         where=f"client {self.client_id}, before the private phase",
                         check_affine=bn_affine_local)
        bn_before = bn_buffer_fingerprint(model)

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for _ in range(n_planned):
            inputs, labels = self._sample_wor_batch(B)
            inputs = inputs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            loss, logits = dp_local_step(
                model, optimizer, inputs, labels, criterion, groups,
                C=C, sigma=sigma, generator=self._dp_noise_gen,
                apply_constraints=apply_constraints, vectorized=vectorized)

            # Accuracy from the step's own logits -- no second forward.  The BatchNorm
            # statistics are frozen for the whole round, so they do not move regardless
            # of which forward produced them.
            with torch.no_grad():
                total_correct += int(logits.argmax(1).eq(labels).sum())
            total_samples += B
            total_loss += loss * B

        # If any running buffer moved, a forward somewhere updated it on private data.
        assert_bn_frozen(model,
                         where=f"client {self.client_id}, after the private phase",
                         check_affine=bn_affine_local)
        for _k, _v in bn_before.items():
            if not torch.equal(_v, model.state_dict()[_k]):
                raise RuntimeError(
                    f"[DP][client {self.client_id}] BatchNorm buffer {_k!r} moved "
                    "during the private phase: a forward updated it on private "
                    "records, so Delta = 2C/B does not hold and the reported budget "
                    "is invalid.")

        metrics = {
            "train_loss": total_loss / total_samples if total_samples else 0.0,
            "train_acc": total_correct / total_samples if total_samples else 0.0,
            "n_samples": self.n_samples,
            "dp_local_steps": n_planned,
            "dp_bn_frozen": n_bn,
            "dp_bn_mode": bn_mode,
            "dp_local_norm_frozen": n_ln,
            "local_fc_mode": fc_mode if self.use_local_fc else "n/a",
            # BN layers whose buffers were fingerprinted and verified unmoved.
            # Counted by distinct module prefix rather than by dividing the buffer
            # count: the fingerprint deliberately holds only running_mean/running_var
            # (see bn_buffer_fingerprint), so any fixed divisor would drift.
            "dp_bn_verified": len({_k.rsplit(".", 1)[0] for _k in bn_before}),
            "dp_local_fc_frozen": n_fc,
        }

        state_dict = copy.deepcopy(model.state_dict())
        if self.use_local_fc and self._local_fc_param_names:
            state_dict = {k: v for k, v in state_dict.items()
                          if k not in self._local_fc_param_names}
        return state_dict, metrics