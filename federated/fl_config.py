# file: federated/fl_config.py
"""
Federated Learning configuration for EEG motor imagery experiments.
Extends ExperimentConfig with FL-specific parameters.

Clients are formed by grouping subjects (subject-based, non-IID); the number of
clients is ceil(n_subjects / fl_subjects_per_client).
"""

from dataclasses import dataclass, field
from typing import List, Optional, Literal
import os
import json
import hashlib

# Import base config
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import ExperimentConfig


@dataclass
class FLConfig(ExperimentConfig):
    """
    Configuration class for Federated Learning experiments.

    Extends ExperimentConfig with FL-specific parameters for:
    - Subject-based client partitioning (subjects per client)
    - Communication rounds
    - Local training epochs
    - Aggregation strategy

    Example:
        >>> config = FLConfig(
        ...     experiment_name='fl_spdnet',
        ...     model_type='SPDNet',
        ...     fl_subjects_per_client=5,
        ...     fl_aggregation='projavg',
        ...     fl_rounds=50,
        ... )
    """
    
    # ==================== FL Settings ====================
    fl_rounds: int = 50  # Number of communication rounds
    fl_local_epochs: int = 6  # Local training epochs per round

    # ── Round-wise learning-rate decay ──────────────────────────────────────
    # Because train_local() recreates Adam from scratch on every round,
    # decay is exact — there is no stale Adam momentum carrying the wrong
    # step-size estimate forward.  The effective lr for round t is computed
    # by compute_round_lr() in server.py and passed to train_local().
    #
    #   'none'   — constant learning_rate (default, backward-compatible)
    #   'cosine' — cosine annealing: lr(t) = lr_min + (lr - lr_min)
    #                                         × 0.5 × (1 + cos(π × t/T))
    #              Recommended for no-DP runs (T=1000): smoothly reduces
    #              oscillation in the late phase without a hard discontinuity.
    #   'step'   — single step-down at round 0.7×T: lr → lr × 0.3.
    #              Useful when you want a fixed reference point for ablations.
    lr_schedule: str = 'none'

    # Floor learning rate for the cosine schedule (ignored by 'step'/'none').
    # Default: 1e-4 = 10 % of the canonical base lr 1e-3.
    lr_min: float = 1e-4

    # Number of subjects grouped into each client (subject-based non-IID
    # partitioning is the only supported scheme).
    fl_subjects_per_client: int = 5

    # Aggregation strategy
    # Aggregation strategy (see federated/aggregation.py):
    # 'fedavg' : extrinsic Euclidean average, NO Stiefel projection. For SPDNet
    #            the averaged BiMap weight is left off-manifold (naive baseline);
    #            for EEGNet this is plain FedAvg. BatchNorm is never aggregated.
    # 'projavg': uf( average of client BiMap weights ) — RFedProj (SPDNet only).
    # 'rlavg'  : retraction at W_t of the averaged tangent — RFedRL (SPDNet only).
    # 'retavg' : retraction of the averaged INVERSE-retractions — PriRFed
    #            (Huang et al. 2026, Eq. 8) COMPARISON BASELINE (SPDNet only).
    fl_aggregation: Literal['fedavg', 'projavg', 'rlavg', 'retavg'] = 'fedavg'

    # Aggregation weighting, applied IDENTICALLY to fedavg / projavg / rlavg so
    # the comparison isolates the aggregation geometry, not the weighting:
    #   False -> uniform 1/k for ALL strategies (default; clean ablation)
    #   True  -> sample-size weights for ALL strategies (standard FedAvg-style)
    fl_weight_by_samples: bool = False

    # NOTE: BatchNorm parameters/buffers are never aggregated under any strategy;
    # they are kept strictly local to each client (FedBN). There is no BN-mode
    # knob — global aggregation of heterogeneous BN running stats caused class
    # collapse, so it was removed.

    # Client participation (for partial participation scenarios)
    fl_client_fraction: float = 1.0  # Fraction of clients participating each round

    # Personalized classifier head (pFL variant): when True the FC head is kept
    # strictly local to each client and never aggregated; only the BiMap (and,
    # for EEGNet, conv) weights are communicated. Default False = full
    # aggregation of the head.
    fl_local_fc: bool = False

    # ==================== Differential Privacy (DP-FedRie) ====================
    # Master toggle. False -> plain FLClient, non-private path runs verbatim.
    dp_enabled: bool = False
    # Privacy target: (eps, delta) at fixed delta (no mu-GDP target).
    dp_target_eps: float = 3.0
    dp_target_delta: float = 1e-5
    # Clip constant. NaN -> set by the global median heuristic at warmup;
    # a finite value pins C (and skips the heuristic). inf disables clipping.
    dp_clip_C: float = float("nan")
    dp_warmup_source: str = "val"            # 'train' | 'val' | 'test'
    dp_warmup_max_per_client: int = 512
    # Per-step noise std on the AVERAGED clipped gradient (mu0 = 2C/(B*sigma)).
    # Set by sigma-calibration at run setup; 0 disables noise.
    dp_sigma: float = 0.0
    # SPDNet federation mode: 'full' (BiMap + FC federated) or 'bimap_only'
    # (FC kept local, excluded from DP). 'bimap_only' implies fl_local_fc=True.
    spdnet_federation_mode: str = "full"
    # Accountant privacy-loss lattice spacing (smaller -> tighter; slower).  The
    # accountant refines this internally to min(h, mu0/40): the discretisation slack
    # is O(h) PER STEP and accumulates over the composition, so h must be small
    # relative to the scale of the privacy loss, which is mu0.
    dp_accountant_h: float = 0.01
    # DEPRECATED, accepted and IGNORED.  The per-step profile is now closed form and
    # the composed PLD provably dominates it, so the reported eps is ALWAYS a
    # certified upper bound; there is no longer an 'exact' vs 'upper' mode.  Kept as
    # a field only so existing configs / run hashes still load.
    dp_accountant_bound: str = "upper"
    # Optional non-private warmup rounds before C-estimation / DP rounds.
    dp_warmup_rounds: int = 0
    # Per-block (trunk / head) clipping.
    #   False (default) -> a single joint clip C over all federated params, with
    #     isotropic noise: the historical behaviour, bit-for-bit.
    #   True  -> clip each per-sample gradient BLOCKWISE to C_g and add noise
    #     sigma_g = C_g * s, with s calibrated by the SAME accountant at
    #     C_eff = sqrt(G).  The release is an anisotropic Gaussian with
    #     mu0 = (2/B) sqrt(sum_g (C_g/sigma_g)^2) = 2 sqrt(G)/(B s), so the composed
    #     (eps, delta) is unchanged.  Removes the trunk's dependence on the head's
    #     gradient scale (the head carries the sqrt(G) surcharge).
    dp_per_block_clip: bool = False

    # ---- NOISE ALLOCATION across the federated blocks (per-block mode only) ----
    # At FIXED (eps, delta) the budget constrains only the RADIUS of r_g := C_g/sigma_g:
    #     sum_g r_g^2 = R^2,  R = B*mu0/2,
    # so EVERY point on that sphere is admissible. Writing r_g = R*sqrt(w_g) with
    # sum_g w_g = 1 gives sigma_g = C_g * s / sqrt(w_g), s = 1/R, and
    #     mu0 = 2/(B*s)   for EVERY w.
    # The allocation therefore moves noise BETWEEN blocks without moving the budget:
    # it is a free design parameter, not something the privacy analysis fixes. It
    # controls the per-coordinate SNR of each block, SNR_g = sqrt(w_g/d_g)/s, with d_g
    # the block's EFFECTIVE dimension (TANGENT dim for Stiefel; see dp_grad.block_dims).
    #   'equal_sensitivity' (default) w_g = 1/G -- the LEGACY sigma_g = C_g*s rule,
    #       reproduced bit-for-bit. Splits the sensitivity budget evenly between blocks,
    #       which starves whichever block carries the learning signal when the clips are
    #       very unequal (SPDNet: C_head/C_trunk ~ 7).
    #   'equal_snr'  w_g proportional to d_g -> equal per-coordinate SNR across blocks:
    #       a block's noise is charged to its DIMENSION, not its gradient scale.
    #   'manual'     w_head = dp_block_w_head; the rest is split by dimension.
    #       w_head -> 1 recovers the joint clip's noise shape; 0.5 is the legacy rule.
    # Inert when a single block exists (joint clip, or local-FC: the head is not
    # federated, so G = 1 and sigma = C*s exactly as before).
    dp_block_alloc: str = "equal_sensitivity"
    dp_block_w_head: Optional[float] = None

    # ---- previously read via getattr() but never declared -------------------
    # Undeclared fields are excluded from to_dict() and hence from get_hash(), so a
    # sound and an unsound variant of the mechanism collided on the same 8-char run
    # hash.  Declared here so the hash separates them.  NOTE the defaults below
    # reproduce the OLD getattr() defaults exactly -- changing one changes the
    # mechanism, not just the bookkeeping.
    #
    # Personalise the LOCAL head on the PUBLIC split, then freeze it, in
    # 'bimap_only' mode.  Trained on the private split the head would leak into the
    # released federated gradients through backprop.  (Inert in 'full' mode: there
    # is no local head.)
    dp_public_local_fc:   bool = True
    # Freeze BN scale/shift on the public split too: the affine params are local but
    # they shape the RELEASED gradients through the shared forward.
    dp_freeze_bn_affine:  bool = True
    dp_local_fc_epochs:   int  = 5
    # vmap per-sample grads for Euclidean models (EEGNet); SPDNet always loops.
    dp_vectorized_grads:  bool = True
    # Keep nn.Dropout SAMPLING during the per-sample DP pass.  eval() -- which the
    # pass needs, to freeze BN -- otherwise turns dropout into the identity, so a DP
    # EEGNet run at dropout_rate=0.5 actually trains at 0 while its non-private
    # baseline trains at 0.5, and part of the measured DP gap is REGULARISATION, not
    # privacy.  Free in the budget: the masks are data-independent randomness (they
    # live in the scaffold R), so Delta = 2C/B is unchanged.  No-op wherever the
    # dropout probability is 0 (e.g. spdnet_dropout=0.0).
    dp_dropout_active:    bool = True
    # Train at this exact sigma instead of calibrating (e.g. PriRFed's Thm-7 sigma_A).
    dp_sigma_override:    Optional[float] = None

    # Row-wise max-norm on the SPDNet classifier, applied after every optimiser step
    # (mirrors EEGNet's max_norm(0.25); EEGNet has always had one, SPDNet never did).
    # None (default) -> NO-OP, so every existing SPDNet result is reproduced exactly.
    # Under DP the head's gradient is noise-dominated and Adam is scale-free, so an
    # unconstrained head performs a random walk whose displacement grows like
    # lr*sqrt(n_steps); over T*tau ~ 8e3 steps that is comparable to the init scale and
    # the logits degrade to noise. The constraint is data-independent post-processing of
    # an already-private iterate, so it is FREE in the budget (Prop. geometry-free).
    # Start at 1.0: SPDNet's features are LogEig-Vech coordinates, whose scale differs
    # from EEGNet's, so 0.25 is likely too tight.
    spdnet_classifier_max_norm: Optional[float] = None

    # NOTE: train/val/test split sizes are taken from the base ExperimentConfig
    # fields `val_size` / `test_size` (NOT FL-specific knobs) so the federated
    # global split is identical to the centralized split for the same
    # data_split_seed. This guarantees a fair centralized-vs-federated comparison.

    def __post_init__(self):
        """Validate FL-specific parameters after initialization."""
        super().__post_init__()
        self._validate_fl()
    
    def _validate_fl(self):
        """Validate FL configuration parameters."""
        if self.fl_rounds < 1:
            raise ValueError("fl_rounds must be at least 1")
        if self.fl_local_epochs < 1:
            raise ValueError("fl_local_epochs must be at least 1")
        if not 0 < self.fl_client_fraction <= 1.0:
            raise ValueError("fl_client_fraction must be in (0, 1]")

        # Validate LR schedule
        valid_schedules = ['none', 'cosine', 'step']
        if self.lr_schedule not in valid_schedules:
            raise ValueError(
                f"lr_schedule must be one of {valid_schedules}, "
                f"got '{self.lr_schedule}'"
            )
        if self.lr_min <= 0:
            raise ValueError(f"lr_min must be positive, got {self.lr_min}")
        if hasattr(self, 'learning_rate') and self.lr_min >= self.learning_rate:
            import warnings
            warnings.warn(
                f"lr_min ({self.lr_min}) >= learning_rate ({self.learning_rate}). "
                "Cosine decay will have no effect — lr will stay flat at learning_rate."
            )
        
        # Validate subject partitioning
        if self.fl_subjects_per_client < 1:
            raise ValueError("fl_subjects_per_client must be at least 1")
        if self.dp_enabled and self.model_type.lower() == "spdnet" \
                and getattr(self, "spdnet_use_batch_norm", False):
            raise ValueError(
                "DP + SPD BatchNorm is unsound: BatchNormSPDMean's running Frechet mean "
                "is updated on the private batch, which breaks the 2C/B per-sample "
                "sensitivity. Use --use-batch-norm off.")
        # Aggregation strategy vs model type.
        # EEGNet must use fedavg (projavg/rlavg are Stiefel-only).
        if self.model_type.lower() == 'eegnet' and self.fl_aggregation != 'fedavg':
            import warnings
            warnings.warn(
                f"EEGNet should use 'fedavg' aggregation, got '{self.fl_aggregation}'. "
                "Riemannian aggregations (projavg, rlavg, retavg) are for SPDNet only; "
                "they will fall back to fedavg at runtime. On the flat (Euclidean) "
                "manifold RetAvg == RLAvg == ProjAvg == FedAvg exactly, so the "
                "fallback is loss-free.",
                stacklevel=2,
            )
        # SPDNet 'fedavg' is the intended naive (off-manifold) baseline — no warning.

        # DP federation mode: 'bimap_only' keeps the FC local (and out of DP),
        # which is exactly the existing local-FC mechanism. Couple them so the
        # clip/noise scope, aggregation, and submission stripping all agree.
        if getattr(self, 'spdnet_federation_mode', 'full') not in ('full', 'bimap_only'):
            raise ValueError("spdnet_federation_mode must be 'full' or 'bimap_only'")
        if getattr(self, 'spdnet_federation_mode', 'full') == 'bimap_only':
            self.fl_local_fc = True
        if getattr(self, 'dp_enabled', False):
            if self.dp_target_delta <= 0 or self.dp_target_delta >= 1:
                raise ValueError("dp_target_delta must be in (0, 1)")
            if self.dp_target_eps <= 0:
                raise ValueError("dp_target_eps must be positive")
            # Noise allocation across blocks (free at fixed budget; see the field docs).
            _modes = ("equal_sensitivity", "equal_snr", "manual")
            if self.dp_block_alloc not in _modes:
                raise ValueError(f"dp_block_alloc must be one of {_modes}; "
                                 f"got {self.dp_block_alloc!r}")
            if self.dp_block_alloc == "manual":
                if self.dp_block_w_head is None:
                    raise ValueError("dp_block_alloc='manual' requires dp_block_w_head "
                                     "in (0, 1) (the weight on the classifier block).")
                if not 0.0 < float(self.dp_block_w_head) < 1.0:
                    raise ValueError("dp_block_w_head must lie in (0, 1); got "
                                     f"{self.dp_block_w_head!r}")
            if self.dp_block_alloc != "equal_sensitivity" and not self.dp_per_block_clip:
                import warnings
                warnings.warn(
                    f"dp_block_alloc={self.dp_block_alloc!r} has no effect without "
                    "--dp-per-block-clip: with a joint clip there is a single block "
                    "(G=1), so w = {'all': 1} and sigma = C*s regardless.",
                    stacklevel=2)
        if self.spdnet_classifier_max_norm is not None \
                and float(self.spdnet_classifier_max_norm) <= 0:
            raise ValueError("spdnet_classifier_max_norm must be positive or None")
    
    def get_hash(self) -> str:
        """Generate unique hash including FL parameters."""
        config_dict = self.to_dict()
        # Remove computed/runtime fields
        for key in ['experiment_dir', 'run_name', 'config_hash']:
            config_dict.pop(key, None)
        config_str = json.dumps(config_dict, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def print_fl_summary(self):
        """Print FL-specific configuration summary."""
        print("\n" + "-"*70)
        print("Federated Learning Settings:")
        print(f"  Subjects per client: {self.fl_subjects_per_client}")
        print(f"  Communication rounds: {self.fl_rounds}")
        print(f"  Local epochs per round: {self.fl_local_epochs}")
        print(f"  LR schedule: {self.lr_schedule}"
              + (f"  (lr_min={self.lr_min})" if self.lr_schedule == 'cosine' else ""))
        print(f"  Client fraction: {self.fl_client_fraction}")
        print(f"  Aggregation strategy: {self.fl_aggregation}")
        print(f"  BatchNorm: local to each client (FedBN, never aggregated)")
        print(f"  Train/val/test split: {1 - self.val_size - self.test_size:.2f}/"
              f"{self.val_size}/{self.test_size} (shared with centralized)")
        print("-"*70)


def create_client_subject_mapping(
    subjects: List[int],
    subjects_per_client: int = 5
) -> List[List[int]]:
    """
    Create client-subject mapping for 'subject' mode.
    
    Each client gets `subjects_per_client` subjects. If the total number
    of subjects is not divisible by `subjects_per_client`, the last client
    gets the remaining subjects.
    
    Args:
        subjects: List of all subject IDs
        subjects_per_client: Number of subjects per client
        
    Returns:
        List of lists, where each inner list contains subject IDs for one client
        
    Example:
        >>> create_client_subject_mapping([1,2,3,4,5,6,7,8,9], 3)
        [[1,2,3], [4,5,6], [7,8,9]]
        
        >>> create_client_subject_mapping([1,2,3,4,5,6,7,8], 3)
        [[1,2,3], [4,5,6], [7,8]]  # Last client has remaining subjects
    """
    n_subjects = len(subjects)
    client_mapping = []
    
    idx = 0
    while idx < n_subjects:
        end_idx = min(idx + subjects_per_client, n_subjects)
        client_mapping.append(subjects[idx:end_idx])
        idx = end_idx
    
    return client_mapping