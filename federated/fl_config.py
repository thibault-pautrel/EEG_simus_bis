# file: federated/fl_config.py
"""
Configuration for federated (and differentially private federated) experiments.

Extends utils.config.ExperimentConfig with the federated and DP knobs.  Clients are
formed by grouping subjects (subject-based, non-IID); the number of clients is
ceil(n_subjects / fl_subjects_per_client).

The train/val/test split sizes are NOT federated knobs: they are the base config's
`val_size` / `test_size`, so the federated global split is identical to the
centralized split at the same `data_split_seed`.  That is what makes the
centralized-vs-federated comparison fair -- and, under DP, it is also what makes the
val split usable as PUBLIC calibration data (see dp_warmup_source).
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import ExperimentConfig


@dataclass
class FLConfig(ExperimentConfig):
    """Federated + DP experiment configuration.

    Example:
        >>> config = FLConfig(
        ...     experiment_name='fl_spdnet',
        ...     model_type='spdnet',
        ...     fl_aggregation='projavg',
        ...     fl_rounds=50,
        ...     dp_enabled=True,
        ...     dp_target_eps=3.0,
        ... )
    """

    # ==================== Federated learning ====================
    fl_rounds: int = 50                  # communication rounds T
    fl_local_epochs: int = 6             # local epochs per round (tau = epochs * steps)
    fl_subjects_per_client: int = 5      # subjects grouped into one client (non-IID)

    # Aggregation rule (federated/aggregation.py):
    #   'fedavg'  extrinsic Euclidean average, NO Stiefel projection.  For SPDNet the
    #             averaged BiMap weight is left OFF the manifold: the intended naive
    #             baseline.  For EEGNet this is plain FedAvg.
    #   'projavg' uf( sum_i w_i W_i )                              [RFedProj]
    #   'rlavg'   uf( W_t + sum_i w_i P_{W_t}(W_i - W_t) )         [RFedRL]
    #   'retavg'  R_{W_t}( sum_i w_i R_{W_t}^{-1}(W_i) )           [PriRFed baseline]
    # The last three are Stiefel-only (SPDNet); EEGNet falls back to fedavg, which on
    # a flat manifold they all coincide with anyway.
    fl_aggregation: Literal['fedavg', 'projavg', 'rlavg', 'retavg'] = 'fedavg'

    # Averaging weights, applied IDENTICALLY to every rule so the comparison isolates
    # the aggregation geometry rather than the weighting:
    #   False -> uniform 1/k   True -> proportional to client sample count
    fl_weight_by_samples: bool = False

    # Fraction of clients sampled per round.  Participation is OBSERVABLE to the
    # server under the honest-but-curious threat model, so it carries NO privacy
    # amplification: this is a utility/systems knob only, and the DP and non-DP arms
    # must use the same value for the per-round client count to match.
    fl_client_fraction: float = 1.0

    # Personalized head (pFL, FedPer): keep the classifier strictly local, aggregate only
    # the BiMap / conv weights.  Default False = full-FC, the regime the DP analysis and
    # the reported results are built on.
    fl_local_fc: bool = False

    # Personalized TRUNK: the mirror image.  Everything except the classifier stays on the
    # client, and only the head is aggregated.  This is the fourth cell of the trunk x
    # head factorial the paper is built on:
    #
    #                     shared head          personal head
    #   shared trunk      fl defaults          fl_local_fc      (FedPer)
    #   personal trunk    fl_local_trunk       fl_local_only    (purely local)
    #
    # Without it the paper can say what a personal HEAD buys on a shared representation,
    # and what nothing shared at all gives, but not what a shared DECISION RULE buys on a
    # personal representation -- which is the direction that isolates the trunk's
    # contribution, and the question the title asks.
    fl_local_trunk: bool = False

    # NORMALISATION SCOPE IS NOT A KNOB HERE.  It is decided by the MODULE NAMES the
    # model builds, from eegnet_norm_type and eegnet_norm_scope (utils/config.py):
    #   batchnorm_*       local to each client, never aggregated    (FedBN, the default)
    #   batchnorm_fed_*   affine AND running statistics aggregated  (plain FedAvg)
    #   groupnorm_local_* / groupnorm_fed_*   the same two scopes for GroupNorm
    #   identity_*        no normalisation at all, nothing to federate
    # federated/aggregation.py reads the scope off the state-dict keys and
    # federated/param_groups.py off the module tree, and they must agree.  Adding a
    # separate boolean here would give the two a way to disagree with the model.

    # ---- round-wise learning-rate decay --------------------------------------
    # train_local() rebuilds Adam every round, so round-wise decay is exact (no stale
    # moment estimates carry the wrong step size forward).  compute_round_lr() in
    # server.py evaluates the schedule and passes the result to train_local().
    #   'none'   constant learning_rate
    #   'cosine' lr(t) = lr_min + (lr - lr_min) * 0.5 * (1 + cos(pi * t)),
    #            t = (round - 1) / (T - 1);  lr(1) = learning_rate, lr(T) = lr_min
    #   'step'   lr -> 0.3 * lr at round 0.7*T
    #   'plateau' lr *= lr_plateau_factor after lr_plateau_patience rounds without a
    #            strict improvement of selection_metric, floored at lr_min -- the
    #            federated counterpart of the centralised ReduceLROnPlateau
    lr_schedule: str = 'none'

    # ==================== Differential privacy ====================
    # Record-level DP over the FEDERATED parameters, substitution adjacency.  Each
    # local step draws an independent size-B minibatch WITHOUT replacement, projects
    # the per-sample gradients onto the tangent space at the current iterate, clips
    # the joint norm to C, averages, and adds tangent Gaussian noise of std sigma:
    #
    #     g~ = (1/B) sum_l clip_C( P_x grad f(x; z_l) ) + P_x xi,  xi ~ N(0, sigma^2 I)
    #     Delta = 2C/B     mu0 = 2C/(B*sigma)     q = B/m_star
    #
    # The transcript is C_q(G_mu0)^{otimes n_steps}-DP with
    # n_steps = T * local_epochs * ceil(m_max/B); the accountant converts that to
    # (eps, delta).  See federated/privacy/{accountant,orchestration}.py.
    dp_enabled: bool = False
    dp_target_eps: float = 3.0
    dp_target_delta: float = 1e-5

    # Clip constant C -- a FIXED hyperparameter, as the convergence theorem assumes.
    #   None (default) -> C = median of the per-sample federated gradient norms,
    #                     pooled across clients, measured ONCE on the public split
    #                     (dp_warmup_source) of the INITIAL global model.  It is never
    #                     recalibrated during training.  Measuring it at random init
    #                     rather than at steady state is a deliberate simplification;
    #                     state it as a limitation.
    #   float          -> pins C, skipping the heuristic.
    #   inf            -> disables clipping.
    dp_clip_C: Optional[float] = None

    # Noise std actually added to the AVERAGED clipped gradient.  Written by
    # orchestration.setup_dp (calibrated at the real C, so mu0 = 2C/(B*sigma) reads
    # straight off (dp_clip_C, dp_sigma)); 0 disables noise.  Not a user knob.
    dp_sigma: float = 0.0

    # Train at this exact sigma instead of calibrating to (eps, delta) -- e.g.
    # PriRFed's Theorem-7 sigma_A.  A REAL sigma, on the same scale as C.
    dp_sigma_override: Optional[float] = None

    # Public (held-out) split used for BOTH the clip constant C and the frozen
    # BatchNorm statistics.  'val' keeps both off the private training records, which
    # is what makes C data-independent and the 2C/B sensitivity rigorous.  'train'
    # voids that part of the guarantee (a warning is issued).
    dp_warmup_source: str = "val"                    # 'train' | 'val' | 'test'
    dp_warmup_max_per_client: int = 512              # cap on norms collected per client

    # How BatchNorm is handled in the private phase.  The running STATISTICS are frozen
    # in every mode -- they are the part that would otherwise make each per-sample
    # gradient depend on the whole batch.  The modes differ in where those statistics
    # come from and whether the affine (gamma, beta) may learn:
    #
    #   'public_frozen'     DEFAULT and the published-EEGNet arm.  Statistics recomputed
    #                       each round on dp_warmup_source and frozen; affine pinned at
    #                       its initial (1, 0) and never trained.
    #   'public_trainable'  Statistics as above; affine TRAINABLE and inside the DP scope,
    #                       so it is clipped and noised like any other federated parameter.
    #                       Sound -- only the statistics need to be data-independent -- and
    #                       it measures what pinning the affine costs.  FedBN is preserved:
    #                       the buffers stay local and the affine is still not aggregated.
    #   'init_frozen'       Statistics at (0, 1), affine at (1, 0): NO public data touched.
    #                       BN then acts as ~the identity, so this measures what the public
    #                       split buys.  Uses dp_grad.freeze_bn_at_init.
    #
    # A no-op for models without torch BatchNorm (SPDNet), whatever the setting.
    dp_bn_mode: str = "public_frozen"

    # Privacy-loss lattice spacing for the FFT composition.  The accountant refines it
    # internally to min(h, mu0/40): the discretisation slack is O(h) PER STEP and
    # accumulates over the composition, so it must scale with mu0.  Leave at 0.01.
    dp_accountant_h: float = 0.01

    # Accounting that sets sigma.  'ours': the exact T*tau-fold composition.  'prirfed':
    # PriRFed's Theorem 7 (rho = 1, best-cased with our per-round accountant), for the
    # comparison baseline.  The mechanism is the same in both; only sigma differs.
    dp_accounting: str = "ours"

    # vmap per-sample gradients for purely Euclidean models (EEGNet), self-validated
    # against the microbatch loop on first use.  SPDNet always uses the loop (custom
    # autograd in ReEig/LogEig/BiMap does not compose with vmap).
    dp_vectorized_grads: bool = True

    # SPDNet federation scope:
    #   'full'       BiMap + classifier federated, both inside the DP scope.  The
    #                regime the reported results are built on.
    #   'bimap_only' classifier kept local and excluded from DP; implies fl_local_fc.
    spdnet_federation_mode: str = "full"

    # ---- local-FC ('bimap_only') only; inert in the full-FC regime -----------
    # A local head trained on the private split leaks into the RELEASED federated
    # gradients through backprop, so in the rigorous mode it is personalised on the
    # public split and then frozen for the private phase.
    dp_public_local_fc: bool = True
    dp_local_fc_epochs: int = 5

    # How the local head is handled DURING the rounds.  ONE field for both the private
    # and the non-private path, so the two are always comparable:
    #
    #   'trained'     the head trains on the client's own records at every round, like
    #                 any other local parameter (FedPer / FedRep style).  Sound WITHOUT
    #                 DP only: the head sits above the federated trunk, so a head that
    #                 moved on the private records would carry them into the RELEASED
    #                 gradients and Delta = 2C/B would fail.  REJECTED when dp_enabled.
    #   'frozen_init' the head is pinned at its data-independent initialisation for the
    #                 whole of training, and each client re-fits it on its OWN records
    #                 AFTER the last release (federated/personalization.py).  Valid with
    #                 and without DP, and it is the SAME algorithm on both sides of the
    #                 privacy axis -- which is what makes the non-private run a usable
    #                 ceiling for the private ones.  Uses no public data.
    #   'dp_trained'  DP only: the head trains during the rounds like 'trained', but from
    #                 the CLIPPED AND NOISED gradient, so it is a function of the
    #                 privatised stream and the guarantee holds by post-processing.  It
    #                 stays out of the aggregation (never uploaded) while sitting INSIDE
    #                 the DP scope -- the two scopes are decoupled here and nowhere else.
    #                 This is FedPer under DP.  The price is that the head is back in the
    #                 clipped vector, so the sensitivity benefit of holding it out is
    #                 given up; what remains is the personalisation itself.  Running it
    #                 against 'frozen_init' is what separates the two effects.
    #   'public'      DP only: personalised on the client's public split at the start of
    #                 every round, then frozen.  Keeps a per-round personalisation at the
    #                 cost of a public-split assumption.
    local_fc_mode: str = "trained"

    # Post-training personalisation of the local head (local_fc_mode='frozen_init').
    # The epoch count is a REGULARISER, so it is selected like one -- but from a short
    # grid, not from every epoch.  Scoring every epoch on a forty-trial validation split
    # returned pinned heads (418 of 4760 fits picked epoch 0); a single fixed budget
    # cannot be neutral either, since 200 epochs over-fit a weak trunk (EEGNet under DP)
    # and do not over-fit a strong one (SPDNet), which biases the comparison by up to 5
    # points.  A four-value grid crossed with three weight decays gives twelve candidates
    # per client -- the same order as the three of a weight-decay-only search.
    # The grid costs nothing extra: the head is trained ONCE to max(grid) and snapshotted
    # on the way, so the candidates are states already visited.
    #   'fixed'          nothing selected: first weight decay, last epoch.
    #   'wd_only'        weight decay selected, epochs pinned to the last of the grid.
    #   'wd_and_epochs'  both selected per client, on validation LOSS.
    # Set the grid to 0 to disable the fit entirely.
    # Freeze the feature extractor at its (data-independent) initialisation and train
    # ONLY the classifier head.  Turns any arm into its random-feature counterpart, which
    # is the control that says how much the learned subspace is worth: for an SPD network
    # the BiMap is a dimension reduction, and a random one may already be enough.
    # Everything except the head parameters is pinned, on both the private and the
    # non-private path.
    fl_freeze_trunk: bool = False

    # Keep at most this many TRAINING trials per client (0 = keep everything).  The
    # validation and test splits are untouched.  This reproduces the scarce-calibration
    # regime federation is actually meant for: with a thousand trials per subject a
    # per-subject classifier trained alone is already competitive, which says nothing
    # about the deployment case where a new user provides a few dozen trials.
    fl_max_train_per_client: int = 0

    # Keep this FRACTION of each client's training trials (1.0 = all).  Stratified and
    # nested across fractions.  Exclusive with fl_max_train_per_client.
    fl_train_fraction_per_client: float = 1.0

    # Plateau schedule and early stopping mirror the centralised protocol so that the
    # federated and centralised runs differ in the federation and nothing else.
    # lr_plateau_patience, lr_plateau_factor, lr_min and selection_metric are defined
    # ONCE, in utils/config.py, and inherited here: they mean the same thing on both
    # sides, and one definition cannot drift from the other.
    #
    # Rounds without a STRICT improvement of selection_metric (the pooled
    # `global_val_loss` by default) before the run stops.  0 runs the full budget.  Set
    # to the same value as the centralised early_stopping_patience.
    early_stop_patience: int = 150

    # Purely local training: no broadcast, no aggregation, each client keeps and is
    # evaluated on its own model.  Not a federated arm -- the upper bound the personalised
    # federated arms aim at, and the learned-representation counterpart of the per-client
    # tangent baseline.
    fl_local_only: bool = False

    # SPDNet depth.  Empty strings keep the historical single-block model, whose state
    # dict is unchanged, so old checkpoints still load.  Given as comma-separated lists,
    # e.g. "16,8" and "1e-4,1e-2".  The ReEig thresholds MUST strictly increase: with
    # semi-orthogonal BiMap weights the spectrum after a block is contained in the
    # spectrum before it (Poincare separation), so a threshold that does not exceed the
    # previous one leaves that ReEig acting as the identity and the stack collapses to a
    # single block -- depth then buys nothing (Oswald & Massart, arXiv:2606.02490).
    spdnet_hidden_dims: str = ""
    spdnet_epsilons: str = ""
    spdnet_track_clipping: bool = False
    # Accept a NON-increasing ReEig schedule.  Only for the collapse control: two blocks
    # at equal thresholds are provably equivalent to one, and running that arm shows the
    # collapse empirically instead of only citing it.  Never for a headline result.
    spdnet_allow_flat_epsilons: bool = False

    local_fc_epoch_grid: str = "25,50,100,200"
    local_fc_selection: str = "wd_and_epochs"
    # Three values, not five: every (weight decay, epoch) pair is a candidate scored on a
    # validation split of a few dozen trials, so the number of candidates is itself a
    # source of selection over-fitting.  The epoch count already regularises; the grid
    # only has to span the range.
    local_fc_weight_decays: str = "0,1e-3,1e-1"

    # ==================== Validation ====================
    def __post_init__(self):
        super().__post_init__()
        self._validate_fl()

    def _validate_fl(self):
        if self.fl_rounds < 1:
            raise ValueError("fl_rounds must be at least 1")
        if self.fl_local_epochs < 1:
            raise ValueError("fl_local_epochs must be at least 1")
        if self.fl_subjects_per_client < 1:
            raise ValueError("fl_subjects_per_client must be at least 1")
        if not 0.0 < self.fl_client_fraction <= 1.0:
            raise ValueError("fl_client_fraction must be in (0, 1]")

        # -- learning-rate schedule --------------------------------------------
        if self.lr_schedule not in ('none', 'cosine', 'step', 'plateau'):
            raise ValueError("lr_schedule must be one of 'none', 'cosine', 'step', "
                             f"'plateau'; got {self.lr_schedule!r}")
        if self.lr_min <= 0:
            raise ValueError(f"lr_min must be positive, got {self.lr_min}")
        if self.lr_schedule == 'plateau':
            if self.lr_plateau_patience < 1:
                raise ValueError("lr_plateau_patience must be at least 1, got "
                                 f"{self.lr_plateau_patience}")
            if not 0 < self.lr_plateau_factor < 1:
                raise ValueError("lr_plateau_factor must lie in (0, 1), got "
                                 f"{self.lr_plateau_factor}")
        if self.early_stop_patience < 0:
            raise ValueError("early_stop_patience must be non-negative, got "
                             f"{self.early_stop_patience}")
        if self.lr_schedule == 'cosine' and self.lr_min >= self.learning_rate:
            warnings.warn(
                f"lr_min ({self.lr_min}) >= learning_rate ({self.learning_rate}): "
                "the cosine schedule will stay flat.", stacklevel=2)

        # -- trunk / head scope ------------------------------------------------
        # Each of these would silently degrade the arm into a different one, and the run
        # would look perfectly normal, so they are errors rather than warnings.
        if self.fl_local_trunk and self.fl_local_fc:
            raise ValueError(
                "fl_local_trunk with fl_local_fc keeps EVERY parameter local and leaves "
                "nothing to aggregate. That arm is fl_local_only; use it instead.")
        if self.fl_local_trunk and self.fl_local_only:
            raise ValueError(
                "fl_local_only already broadcasts and aggregates nothing, so "
                "fl_local_trunk has no effect. Pick one.")
        if self.fl_local_trunk and self.fl_freeze_trunk:
            raise ValueError(
                "fl_freeze_trunk with fl_local_trunk pins a representation that is never "
                "shared: every client would keep its own random trunk for the whole run. "
                "That is not an arm the paper reports.")

        # -- aggregation vs model ----------------------------------------------
        if self.model_type.lower() == 'eegnet' and self.fl_aggregation != 'fedavg':
            warnings.warn(
                f"EEGNet with fl_aggregation={self.fl_aggregation!r}: the Riemannian "
                "rules (projavg/rlavg/retavg) are Stiefel-only and fall back to fedavg "
                "at runtime. On a flat manifold they all coincide with fedavg, so the "
                "fallback is loss-free.", stacklevel=2)
        # SPDNet + fedavg is the intended off-manifold baseline -- no warning.

        # -- federation scope ---------------------------------------------------
        if self.spdnet_federation_mode not in ('full', 'bimap_only'):
            raise ValueError("spdnet_federation_mode must be 'full' or 'bimap_only'")
        if self.spdnet_federation_mode == 'bimap_only':
            # Couple them so the DP scope, the aggregation, and the state-dict
            # stripping all agree on where the head lives.
            self.fl_local_fc = True

        # -- differential privacy ------------------------------------------------
        if self.dp_warmup_source not in ('train', 'val', 'test'):
            raise ValueError("dp_warmup_source must be 'train', 'val' or 'test'")

        if self.dp_bn_mode not in ('public_frozen', 'public_trainable', 'init_frozen'):
            raise ValueError(
                "dp_bn_mode must be 'public_frozen', 'public_trainable' or 'init_frozen'")

        if self.local_fc_mode not in ('trained', 'frozen_init', 'dp_trained', 'public'):
            raise ValueError("local_fc_mode must be 'trained', 'frozen_init', "
                             "'dp_trained' or 'public'")
        if self.local_fc_mode in ('frozen_init', 'dp_trained'):
            # The head must not be trainable during the private phase: branch (a) of
            # dp_local_step would update it from the RAW batch, which makes every later
            # release depend on that batch outside the accounting.  'frozen_init' pins it
            # without touching data of any kind.
            self.dp_public_local_fc = False
        if self.dp_enabled and self.fl_local_fc and self.local_fc_mode == 'trained':
            raise ValueError(
                "local_fc_mode='trained' is not compatible with differential privacy: "
                "the head sits above the federated trunk, so training it on the raw "
                "private batch carries that batch into the RELEASED gradients and the "
                "sensitivity Delta = 2C/B no longer holds. Use 'frozen_init' (no public "
                "data; the head is re-fitted after the last release) or 'public'.")
        if not self.dp_enabled and self.local_fc_mode in ('public', 'dp_trained'):
            raise ValueError(
                f"local_fc_mode={self.local_fc_mode!r} only makes sense under DP. "
                "Without a privacy mechanism, 'dp_trained' is just 'trained' and "
                "'public' has no reason to hold the head off the training split.")
        if self.local_fc_mode == 'dp_trained' and not self.fl_local_fc:
            raise ValueError(
                "local_fc_mode='dp_trained' requires fl_local_fc: it is what makes the "
                "head local (kept out of the aggregation) while leaving it inside the DP "
                "scope. Without fl_local_fc the head is federated anyway.")
        try:
            _eg = [int(float(v)) for v in
                   str(self.local_fc_epoch_grid).replace(";", ",").split(",") if v.strip()]
        except ValueError:
            raise ValueError("local_fc_epoch_grid must be a comma-separated list of "
                             f"integers, got {self.local_fc_epoch_grid!r}")
        if any(e < 0 for e in _eg):
            raise ValueError("local_fc_epoch_grid must be non-negative")
        if self.model_type.lower() == 'spdnet' and str(self.spdnet_hidden_dims).strip():
            from models.spdnet import (parse_float_list, parse_int_list,
                                       validate_epsilons)
            _dims = parse_int_list(self.spdnet_hidden_dims, [])
            _eps = parse_float_list(self.spdnet_epsilons, [])
            if len(_eps) != len(_dims):
                raise ValueError(
                    f"spdnet_epsilons has {len(_eps)} entries for {len(_dims)} blocks: "
                    "give one strictly increasing ReEig threshold per block.")
            validate_epsilons(_eps, strict=not self.spdnet_allow_flat_epsilons)

        if self.local_fc_selection not in ('fixed', 'wd_only', 'wd_and_epochs'):
            raise ValueError("local_fc_selection must be 'fixed', 'wd_only' or "
                             "'wd_and_epochs'")
        try:
            _wds = [float(v) for v in
                    str(self.local_fc_weight_decays).replace(";", ",").split(",")
                    if v.strip()]
        except ValueError:
            raise ValueError("local_fc_weight_decays must be a comma-separated list of "
                             f"floats, got {self.local_fc_weight_decays!r}")
        if not _wds or any(w < 0 for w in _wds):
            raise ValueError("local_fc_weight_decays must be non-empty and non-negative")
        if _wds != sorted(_wds):
            raise ValueError("local_fc_weight_decays must be given in ascending order: "
                             "ties on validation accuracy go to the first value tried, "
                             "so the order decides which regularisation wins a tie")

        if not self.dp_enabled:
            return

        if not 0.0 < self.dp_target_delta < 1.0:
            raise ValueError("dp_target_delta must be in (0, 1)")
        if self.dp_target_eps <= 0:
            raise ValueError("dp_target_eps must be positive")
        if self.dp_clip_C is not None and float(self.dp_clip_C) <= 0:
            raise ValueError("dp_clip_C must be positive (or None for the median "
                             "heuristic, or inf to disable clipping)")
        if self.dp_sigma_override is not None and float(self.dp_sigma_override) < 0:
            raise ValueError("dp_sigma_override must be positive or zero")
        if self.dp_accountant_h <= 0:
            raise ValueError("dp_accountant_h must be positive")
        if self.dp_accounting not in ("ours", "prirfed"):
            raise ValueError("dp_accounting must be 'ours' or 'prirfed'")

        # SPD batch norm is unsound under DP: BatchNormSPDMean's running Frechet mean
        # is updated on the private batch, so substituting one record perturbs EVERY
        # subsequent per-sample gradient and the single-summand decomposition behind
        # Delta = 2C/B collapses.  (dp_grad.assert_dp_safe_norm_layers enforces this
        # again at runtime, for any normalisation layer we cannot freeze.)
        if self.model_type.lower() == 'spdnet' and self.spdnet_use_batch_norm:
            raise ValueError(
                "DP + SPD batch norm is unsound: BatchNormSPDMean's running Frechet "
                "mean is updated on the private batch, which breaks the 2C/B "
                "per-sample sensitivity. Disable --use-batch-norm.")

        # Standard BatchNorm (EEGNet) IS supported: its running statistics are
        # calibrated on the public split and frozen (momentum 0), and its affine
        # parameters are frozen for the private phase, so the released gradients do
        # not depend on private normalisation state.

        # Preprocessing must be a per-RECORD map.  'global' normalisation pools the
        # mean/std ACROSS the trials of a split, so a one-record substitution would move
        # the statistics and hence EVERY per-sample gradient in the batch -- the same
        # single-summand collapse as unfrozen BatchNorm, one stage earlier, and this one
        # happens before the model ever sees the data.  Per-trial normalisation and the
        # per-trial covariance estimator are both per-record and compose with DP for free.
        if self.normalization_type != 'per_trial':
            raise ValueError(
                f"normalization_type={self.normalization_type!r} is unsound under DP: it "
                "pools statistics across the training records, so the per-sample "
                "sensitivity 2C/B does not hold. Use 'per_trial'.")

        if self.dp_warmup_source == 'train':
            warnings.warn(
                "dp_warmup_source='train': the clip constant C and the frozen BN "
                "statistics would be measured on the PRIVATE training records. The "
                "(eps, delta) claim then holds only if that split is treated as "
                "public. Use 'val' for a clean guarantee.", stacklevel=2)

    # ==================== Serialization ====================
    def get_hash(self) -> str:
        """8-char hash over the configuration, excluding computed/runtime fields.

        `dp_sigma` is excluded: it is written by setup_dp AFTER construction, so
        including it would make the hash depend on the calibration it is supposed to
        identify.  Everything the calibration depends on (C, B, eps, delta, T, tau, h)
        is hashed.
        """
        config_dict = self.to_dict()
        for key in ('experiment_dir', 'run_name', 'config_hash', 'dp_sigma'):
            config_dict.pop(key, None)
        return hashlib.md5(
            json.dumps(config_dict, sort_keys=True).encode()).hexdigest()[:8]

    def print_fl_summary(self):
        print("\n" + "-" * 70)
        print("Federated learning:")
        print(f"  Subjects per client:  {self.fl_subjects_per_client}")
        print(f"  Rounds:               {self.fl_rounds}")
        print(f"  Local epochs:         {self.fl_local_epochs}")
        print(f"  Client fraction:      {self.fl_client_fraction} "
              f"(no privacy amplification: participation is observable)")
        print(f"  Aggregation:          {self.fl_aggregation}"
              f"{' (uniform)' if not self.fl_weight_by_samples else ' (sample-weighted)'}")
        print(f"  Classifier head:      {'local (pFL)' if self.fl_local_fc else 'federated'}")
        print(f"  BatchNorm:            local to each client (FedBN, never aggregated)")
        print(f"  LR schedule:          {self.lr_schedule}"
              + (f" (lr_min={self.lr_min})" if self.lr_schedule == 'cosine' else ""))
        print(f"  Split:                {1 - self.val_size - self.test_size:.2f}/"
              f"{self.val_size}/{self.test_size} (shared with centralized)")
        if self.dp_enabled:
            print("\nDifferential privacy (record-level, substitution adjacency):")
            print(f"  Target:               (eps={self.dp_target_eps}, "
                  f"delta={self.dp_target_delta:.0e})")
            print(f"  Clip C:               "
                  f"{'median heuristic' if self.dp_clip_C is None else self.dp_clip_C}")
            print(f"  Public split:         {self.dp_warmup_source} "
                  f"(clip constant + frozen BatchNorm)")
            print(f"  BatchNorm mode:       {self.dp_bn_mode}"
                  + {"public_frozen": "  (stats public, affine pinned at init)",
                     "public_trainable": "  (stats public, affine trains INSIDE the DP scope)",
                     "init_frozen": "  (no public data; BN ~ identity)"}[self.dp_bn_mode])
            print(f"  Scope:                "
                  f"{'BiMap only' if self.fl_local_fc else 'all federated params'}")
            if self.fl_local_fc:
                print(f"  Local head:           {self.local_fc_mode}"
                      + {"trained": "  (trained during the rounds)",
                         "dp_trained": ("  (trained during the rounds from the clipped "
                                        "and noised gradient; in the DP scope, out of "
                                        "the aggregation)"),
                         "public": "  (personalised on the public split, then frozen)",
                         "frozen_init": ("  (pinned at init; re-fitted locally after the "
                                         "last release, no public data)")}
                      [self.local_fc_mode])
        print("-" * 70)


def create_client_subject_mapping(
    subjects: List[int],
    subjects_per_client: int = 5,
) -> List[List[int]]:
    """Group subjects into clients (subject-based, non-IID partitioning).

    The last client absorbs the remainder when the subject count is not divisible.

    Example:
        >>> create_client_subject_mapping([1, 2, 3, 4, 5, 6, 7, 8], 3)
        [[1, 2, 3], [4, 5, 6], [7, 8]]
    """
    if subjects_per_client < 1:
        raise ValueError("subjects_per_client must be at least 1")
    return [subjects[i:i + subjects_per_client]
            for i in range(0, len(subjects), subjects_per_client)]