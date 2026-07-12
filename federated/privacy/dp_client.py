# file: federated/privacy/dp_client.py
"""
DPFLClient: record-level DP local optimisation for DP-FedRie.

Subclasses FLClient and overrides ONLY train_local.  Everything else (data prep,
receive/evaluate, BN/FC locality, state-dict stripping) is inherited unchanged.

Backward compatibility (hard requirement).  The DP path is a master toggle:
  * config.dp_enabled is False  -> the server instantiates plain FLClient, so the
    non-private path runs verbatim (this module is never used).
  * dp_enabled True but sigma == 0 AND C == inf  -> train_local SHORT-CIRCUITS to
    super().train_local(), i.e. the exact non-private path, bit-for-bit.  (The
    microbatched eval-mode DP path is deliberately NOT claimed bit-identical to a
    batched train-mode backward; the short-circuit delivers the guarantee.)

DP path.  Each round first FREEZES BatchNorm running stats on a PUBLIC / held-out
split (calibrate_and_freeze_bn), so no private batch can move them and the
per-sample eval-mode forward has a well-defined 2C/B sensitivity (see dp_grad).
Each local step then uses dp_local_step: ordinary batched backward for the LOCAL
(non-private) params (BN affine; FC in 'bimap_only'), per-sample tangent clip +
average + tangent Gaussian noise for the FEDERATED params, then the optimiser step
and Stiefel re-projection.  Every step consumes exactly B records (undersized
trailing batches are skipped -> floor(m_i/B) steps; the accountant counts
ceil(m_max/B), so the reported budget is conservative).

DP hyperparameters are read from the config, set by the run setup
(federated.privacy.orchestration.setup_dp):
    config.dp_enabled : bool
    config.dp_clip_C_blocks  : {block: C_g}      THE CLIPS ACTUALLY APPLIED
    config.dp_sigma_blocks   : {block: sigma_g}  THE NOISE ACTUALLY ADDED
                                (= C_g * s / sqrt(w_g); see orchestration)
    config.dp_clip_C  : float   ACCOUNTANT ONLY -- the whitened clip C_eff = 1.
    config.dp_sigma   : float   ACCOUNTANT ONLY -- the whitened scale s.
                                NEVER read these two as the clip/noise: they are the
                                pair fed to mu0_from_clip, not the mechanism.
    config.dp_per_block_clip : bool  (per-block {trunk, head} clipping)
    config.dp_block_alloc    : 'equal_sensitivity' | 'equal_snr' | 'manual'
    config.dp_warmup_source : 'train' | 'val' | 'test'  (public split for C and BN)
    config.dp_vectorized_grads : bool (default True; vmap per-sample grads for
                                       Euclidean models, e.g. EEGNet; SPDNet always
                                       uses the microbatch loop)
    config.dp_dropout_active : bool (default True; keep nn.Dropout SAMPLING during
                                     the per-sample DP pass.  eval() would silently
                                     turn it into the identity, so a DP EEGNet run at
                                     dropout_rate=0.5 would actually train at 0 while
                                     its non-private baseline trains at 0.5 -- part of
                                     the measured DP gap would be REGULARISATION, not
                                     privacy.  The masks are data-independent
                                     randomness: they sit in the scaffold R, so
                                     Delta = 2C/B and the budget are unchanged.
                                     A no-op when the dropout probability is 0.)
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from federated.client import FLClient
from federated.privacy.dp_grad import (
    federated_param_groups, federated_blocks, dp_local_step,
    calibrate_and_freeze_bn, calibrate_and_freeze_local_fc,
    assert_dp_safe_norm_layers,
)

__all__ = ["DPFLClient"]


class DPFLClient(FLClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Per-client reproducible noise stream, independent across clients.
        seed = int(getattr(self.config, "seed", 42))
        self._dp_gen = torch.Generator(device="cpu")
        self._dp_gen.manual_seed(seed * 100_003 + int(self.client_id) + 1)
        # Independent per-step subsampling stream (data-independent randomness,
        # decorrelated from the noise stream by a different prime). Each DP step
        # draws a fresh size-B minibatch uniformly WITHOUT replacement so the
        # training transcript matches the accountant's C_q(G_mu0)^{otimes n}
        # hypothesis exactly (see _sample_wor_batch / the DP loop in train_local).
        self._dp_sample_gen = torch.Generator(device="cpu")
        self._dp_sample_gen.manual_seed(seed * 100_019 + int(self.client_id) + 1)
        self._warned_bn_source = False

    # ------------------------------------------------------------------ #
    def _dp_active(self) -> bool:
        if not bool(getattr(self.config, "dp_enabled", False)):
            return False
        # Read the REAL clips/noise (the block dicts), NOT config.dp_clip_C /
        # config.dp_sigma -- those are the whitened pair (C_eff = 1, s) that exists
        # for the ACCOUNTANT only.
        Cb = dict(getattr(self.config, "dp_clip_C_blocks", None) or {})
        Sb = dict(getattr(self.config, "dp_sigma_blocks", None) or {})
        if not Cb or not Sb:
            return False                       # setup_dp has not run
        no_noise = all(float(v) == 0.0 for v in Sb.values())
        no_clip = all(not math.isfinite(float(v)) for v in Cb.values())
        # sigma == 0 AND clipping disabled -> fall back to the exact non-private path
        return not (no_noise and no_clip)

    def _public_loader(self):
        """The held-out split used for the clip C and the BN freeze (default val)."""
        src = str(getattr(self.config, "dp_warmup_source", "val"))
        loader = {"train": self.train_loader,
                  "val": self.val_loader,
                  "test": self.test_loader}.get(src, self.val_loader)
        if src == "train" and not self._warned_bn_source:
            print(f"[DP][client {self.client_id}] WARNING: dp_warmup_source='train' "
                  "-> BN running stats are frozen on PRIVATE training data. The "
                  "2C/B sensitivity then holds only if that split is treated as "
                  "public; use --dp-warmup-source val for a clean guarantee.")
            self._warned_bn_source = True
        return loader

    def _sample_wor_batch(self, B: int):
        """One independent size-B minibatch drawn uniformly WITHOUT replacement
        from this client's training set, collated exactly as the DataLoader would.

        This is the per-step sampler the DP accountant assumes: each step is an
        independent WOR draw at rate q = B/m_i, so composing the per-step
        subsampled-Gaussian mechanisms over the charged n_steps is an exact upper
        bound (Theorem gdp-subsampled). It replaces the DataLoader's
        shuffle-and-partition, under which a record appears in exactly one step per
        epoch -- NOT an independent per-step subsample, hence not matched by the
        C_q(G_mu0)^{otimes n} accounting.

        Randomness comes from self._dp_sample_gen (data-independent, per-client,
        decorrelated from the noise stream), so amplification is sound and the run
        stays reproducible.
        """
        ds = self.train_loader.dataset
        m = len(ds)
        idx = torch.randperm(m, generator=self._dp_sample_gen)[:B].tolist()
        collate = self.train_loader.collate_fn          # same collate the loader uses
        inputs, labels = collate([ds[i] for i in idx])
        return inputs, labels

    def train_local(self, n_epochs: int, criterion: nn.Module, learning_rate: float,
                    is_spdnet: bool = False, apply_constraints: bool = True,
                    verbose: bool = False) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        if not self._dp_active():
            # bit-for-bit non-private control flow
            return super().train_local(n_epochs, criterion, learning_rate,
                                       is_spdnet, apply_constraints, verbose)

        if self.local_model is None or self.train_loader is None:
            raise RuntimeError("Model/data not prepared.")

        # Per-block ({trunk, head}) or joint clipping.  In BOTH modes the clips and
        # noise scales actually applied come from the per-block dicts written by
        # orchestration.setup_dp.
        #
        # BUG FIX.  The joint branch previously read config.dp_clip_C / config.dp_sigma
        # -- but setup_dp writes the WHITENED pair (C_eff, s) there, for the ACCOUNTANT.
        # A joint-clip run therefore clipped every per-sample gradient to C_eff instead
        # of the median clip (e.g. 1.0 instead of 31.68 on BNCI2014_001/SPDNet),
        # normalising nearly every sample to unit norm and destroying the magnitude
        # weighting across samples.  mu0 was unaffected (the ratio sigma/C is
        # preserved), so the reported (eps, delta) was correct -- but the MECHANISM was
        # not the one the docstrings claimed, and the joint baseline was not
        # reproducible against pre-refactor runs.
        per_block = bool(getattr(self.config, "dp_per_block_clip", False))
        C_blocks = dict(getattr(self.config, "dp_clip_C_blocks"))     # {block: C_g}
        S_blocks = dict(getattr(self.config, "dp_sigma_blocks"))      # {block: sigma_g}
        if per_block:
            C, sigma = C_blocks, S_blocks
        else:
            if set(C_blocks) != {"all"}:
                raise AssertionError(f"joint clip expects a single block 'all'; "
                                     f"got {sorted(C_blocks)}")
            C = float(C_blocks["all"])          # the REAL clip
            sigma = float(S_blocks["all"])      # the REAL noise std
        B = int(self.config.batch_size)
        # 'bimap_only' (use_local_fc=True) keeps the FC out of the DP scope.
        federate_classifier = not bool(self.use_local_fc)
        # vmap per-sample grads for Euclidean models (EEGNet); SPDNet stays on loop.
        vectorized = bool(getattr(self.config, "dp_vectorized_grads", True))
        dropout_active = bool(getattr(self.config, "dp_dropout_active", True))

        model = self.local_model
        # Fail fast if the model carries normalisation state that
        # calibrate_and_freeze_bn cannot freeze (e.g. SPDNet's BatchNormSPDMean,
        # whose running Frechet mean would be updated on the PRIVATE batch and
        # would break the Delta = 2C/B per-sample sensitivity).
        assert_dp_safe_norm_layers(model)
        model.train()

        # --- FREEZE local params on public data (record-level DP correctness) ---
        # Recomputed each round on the current (public) global weights so the
        # frozen values track the weight drift while staying data-independent of
        # the private batches.
        #   * BN running stats + affine: closes the BatchNorm leak (a no-op for
        #     SPDNet, which has no standard BN).  freeze_affine defaults True.
        #   * local FC head (bimap_only only): trained on the private split it
        #     would leak into the released federated grads through backprop, so in
        #     the rigorous mode it is personalised on the PUBLIC split and frozen.
        #     Toggle with config.dp_public_local_fc (default True); set False to
        #     keep private-data personalisation, which is NOT rigorously accounted.
        freeze_affine = bool(getattr(self.config, "dp_freeze_bn_affine", True))
        n_bn = calibrate_and_freeze_bn(model, self._public_loader(), self.device,
                                       freeze_affine=freeze_affine)
        n_fc = 0
        if self.use_local_fc and self._local_fc_param_names \
                and bool(getattr(self.config, "dp_public_local_fc", True)):
            n_fc = calibrate_and_freeze_local_fc(
                model, self._local_fc_param_names, self._public_loader(),
                criterion, self.device,
                epochs=int(getattr(self.config, "dp_local_fc_epochs", 5)),
                lr=learning_rate)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate,
            weight_decay=getattr(self.config, "weight_decay", 0.0))
        groups = federated_param_groups(model, federate_classifier=federate_classifier)
        blocks = federated_blocks(model, groups, per_block=per_block)

        # --- INDEPENDENT per-step subsampling (accountant-faithful) -------------
        # The accountant certifies C_q(G_mu0)^{otimes n_steps} with q = B/m_star and
        # n_steps = T * local_epochs * ceil(m_max/B); its hypothesis is that EACH
        # step is an independent size-B draw WITHOUT replacement. The plain
        # DataLoader shuffles once and PARTITIONS into disjoint batches (each record
        # in exactly one step per epoch), which does not satisfy that hypothesis, so
        # we draw every step's batch with _sample_wor_batch instead.
        #
        # Steps per round = local_epochs * floor(m_i/B): identical to the old
        # skip-partial cadence (same optimiser-step count -> unchanged convergence /
        # LR behaviour), and since floor(m_i/B) <= ceil(m_max/B) for every client it
        # stays at or below what the accountant charges, so the reported (eps,delta)
        # remains a valid upper bound with NO change to setup_dp or accountant.py.
        m_i = len(self.train_loader.dataset)
        steps_per_epoch = m_i // B                 # floor; >= 1 since B <= m_star <= m_i
        n_planned = n_epochs * steps_per_epoch

        total_loss, total_correct, total_samples, n_steps = 0.0, 0, 0, 0
        for _ in range(n_planned):
            inputs, labels = self._sample_wor_batch(B)   # independent WOR size-B draw
            inputs = inputs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            loss, logits = dp_local_step(
                model, optimizer, inputs, labels, criterion,
                groups, C=C, sigma=sigma, generator=self._dp_gen,
                apply_constraints=apply_constraints, vectorized=vectorized,
                blocks=blocks,
                dropout_active=dropout_active)
            # Accuracy from the step's existing logits -- no second forward.  BN
            # running stats are frozen (momentum 0) for the whole round, so they do
            # not move regardless of which forward produced these logits.
            with torch.no_grad():
                preds = logits.argmax(1)
                total_correct += int((preds == labels).sum())
            total_samples += B
            total_loss += loss * B
            n_steps += 1

        metrics = {
            "train_loss": total_loss / total_samples if total_samples else 0.0,
            "train_acc": total_correct / total_samples if total_samples else 0.0,
            "n_samples": self.n_samples,
            "dp_local_steps": n_steps,
            "dp_bn_frozen": n_bn,
            "dp_local_fc_frozen": n_fc,
        }

        state_dict = copy.deepcopy(model.state_dict())
        if self.use_local_fc and self._local_fc_param_names:
            state_dict = {k: v for k, v in state_dict.items()
                          if k not in self._local_fc_param_names}
        return state_dict, metrics