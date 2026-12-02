# file: utils/config.py
"""
Base experiment configuration, shared by the centralized and federated pipelines.

federated/fl_config.py extends this with the FL and DP knobs.  Everything here is
common to both, so the two pipelines see the same data, the same splits and the same
model hyperparameters -- which is what makes the centralized-vs-federated comparison
a comparison of the protocol rather than of the setup.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class ExperimentConfig:
    """Hyperparameters and settings for one experiment.

    Example:
        >>> config = ExperimentConfig(
        ...     experiment_name='motor_imagery',
        ...     dataset='BNCI2014_001',
        ...     model_type='eegnet',
        ...     learning_rate=1e-3,
        ... )
        >>> config.save()
    """

    # ==================== Identification ====================
    experiment_name: str = 'default_experiment'
    run_name: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))
    description: str = ''

    # ==================== Reproducibility ====================
    seed: int = 42                      # model init + training randomness
    data_split_seed: int = 42           # train/val/test split
    deterministic: bool = True

    # ==================== Dataset ====================
    dataset: str = 'BNCI2014_001'
    subjects: List[int] = field(default_factory=lambda: [1, 2, 3])
    split_type: str = 'random'          # 'session' | 'subject' | 'random' | 'auto'
    data_type: str = 'raw'              # 'raw' (EEGNet) | 'covariance' (SPDNet) | 'spd'
    task: str = 'all_classes'           # 'binary' | 'all_classes' | 'no_rest'

    # Preprocessing
    resample: Optional[float] = 128.0   # target rate (Hz); <= 0 or None keeps native
    fmin: float = 8.0                   # band-pass low cutoff (Hz)
    fmax: float = 32.0                  # band-pass high cutoff (Hz)

    # Normalization of the raw trials (EEGNet).
    #   'per_trial'  each trial and channel standardised independently -- a per-RECORD
    #                map, so it composes with record-level DP for free.
    #   'global'     statistics pooled ACROSS trials of the split.  Under DP this is a
    #                data-dependent preprocessing of the private training records: every
    #                per-sample gradient would then depend on every record of the split,
    #                which breaks the 2C/B sensitivity.  FLConfig rejects it when DP is
    #                enabled.
    normalization_type: str = 'per_trial'

    # Covariance estimation (SPDNet, from raw EEG). Per-trial, hence DP-safe.
    cov_estimator: str = 'scm'          # 'scm' | 'lwf' (Ledoit-Wolf)
    cov_shrinkage: float = 0.1          # shrinkage intensity for 'lwf'
    cov_regularization: float = 0.0     # diagonal floor for strict positive definiteness

    # ==================== Data loading ====================
    batch_size: int = 64
    num_workers: int = 0
    val_size: float = 0.1
    test_size: float = 0.15

    # ==================== Model ====================
    model_type: str = 'eegnet'          # 'eegnet' | 'spdnet'

    # EEGNet.  Dropout and the max-norm constraints are part of the published
    # architecture and are active in every arm, including DP.
    eegnet_F1: int = 8                  # temporal filters (paper: 8)
    eegnet_D: int = 2                   # depth multiplier (paper: 2)
    eegnet_F2: Optional[int] = None     # pointwise filters (default F1 * D)
    eegnet_kern_length: Optional[int] = None   # auto from the sampling rate if None
    eegnet_dropout: float = 0.5         # paper: 0.5
    eegnet_dropout_type: str = 'Dropout'       # 'Dropout' | 'SpatialDropout2D'

    # Normalisation: WHAT the layer computes (eegnet_norm_type) and WHETHER its
    # parameters are federated (eegnet_norm_scope).  See models/eegnet.py.
    # 'batch' is the published EEGNet.  Under DP its running statistics must be frozen on
    #     a split treated as PUBLIC -- batch statistics would make every per-sample
    #     gradient depend on the whole batch and break Delta = 2C/B.
    # 'group' is an ABLATION: GroupNorm normalises WITHIN each sample, so the forward is
    #     a per-record map, the sensitivity holds with nothing frozen, and no public
    #     split is needed at all.  This is the standard DP substitution for BatchNorm
    #     (Opacus' ModuleValidator does the same).
    # 'none' is an ABLATION with NO normalisation layer at all (nn.Identity).  It removes
    #     the federation question for normalisation entirely, which is what makes it the
    #     control for the two scopes below.  The learning rate and the batch size must be
    #     re-tuned for it rather than inherited.
    # eegnet_norm_scope selects the federation scope of the normalisation parameters:
    #     'local'     never aggregated, frozen at init under DP.  With 'batch' this is
    #                 FedBN.
    #     'federated' aggregated like any other parameter, and inside the DP scope.  With
    #                 'batch' this is the SHARED-BATCHNORM arm: affine and running
    #                 statistics both averaged, i.e. plain FedAvg, which is what FedBN is
    #                 defined against.  Refused under DP by the DP layer, not here.
    # Ignored for spdnet.  Forced to 'local' when eegnet_norm_type='none'.
    eegnet_norm_type: str = 'batch'            # 'batch' | 'group' | 'none'
    eegnet_norm_scope: str = 'local'           # 'local' | 'federated'
    eegnet_norm_groups: int = 4                # clamped to a divisor of each width

    # SPDNet: one BiMap(d -> hidden_dim) block.  hidden_dim <= n_channels; None lets
    # create_spdnet default to n_channels // 2.  The model has NO dropout and no
    # head constraint -- see models/spdnet.py.
    spdnet_hidden_dim: Optional[int] = None
    spdnet_use_batch_norm: bool = False        # rejected under DP (unfreezable running mean)
    spdnet_epsilon: float = 1e-4               # ReEig threshold
    spdnet_trace_normalize: bool = True

    # Centralised only: one linear head per subject on a trunk trained on the pooled data
    # (models/multihead.py), the capacity-matched counterpart of FedPer.
    head_per_subject: bool = False

    # ==================== Training ====================
    epochs: int = 300                   # centralized only; the FL runs use fl_rounds
    learning_rate: float = 1e-3
    weight_decay: float = 0.0

    # ---- ONE PROTOCOL, CENTRALISED AND FEDERATED -----------------------------
    # The metric below drives THREE things at once, on both sides: the plateau schedule,
    # the stopping rule, and which parameters are kept for the final test evaluation.
    # Tying them together is the point -- when the schedule reacts to one quantity and
    # the selection to another, "the model we report" stops having a single definition.
    #
    #   'val_loss'  (DEFAULT)  the validation cross-entropy.  Continuous, so it keeps
    #               moving after the accuracy has saturated, and it does not sit on the
    #               ties that a few dozen validation predictions produce.  Those ties are
    #               what make an accuracy-driven plateau rule fire on noise.
    #   'val_acc'   the previous behaviour, kept so old runs can be reproduced.
    #
    # Centralised: training/train_loop.py.  Federated: the pooled analogue
    # (global_val_loss) in federated/server.py.  Both pool over the same population as
    # the reported test metric, so the estimator that selects and the estimator that
    # reports are the same one on two disjoint splits.
    selection_metric: str = 'val_loss'  # 'val_loss' | 'val_acc'

    # Patience is counted in epochs (centralised) or rounds (federated), and the two are
    # set to the same value on purpose.  0 disables stopping and runs the full budget.
    early_stopping_patience: int = 150  # centralized only; FL uses early_stop_patience

    # Plateau schedule, shared by both pipelines: the rate is multiplied by
    # lr_plateau_factor after lr_plateau_patience epochs/rounds without a STRICT
    # improvement of selection_metric, and never goes below lr_min.
    lr_plateau_patience: int = 20
    lr_plateau_factor: float = 0.5
    lr_min: float = 1e-4

    # Schedule of the centralised run.  'plateau' is the historical ReduceLROnPlateau.
    # 'cosine' decays from learning_rate to lr_min over config.epochs, as a function of
    # the epoch index alone, with the formula of federated/server.py:compute_round_lr.
    # FLConfig redeclares this field with its own default.
    lr_schedule: str = 'plateau'

    # Which model is evaluated on the test set.  'selected': the epoch/round with the
    # best selection_metric (historical).  'last': the last epoch/round.  'last' requires
    # early stopping to be off, or "last" would depend on the validation data.
    report_rule: str = 'selected'

    # ==================== Loss ====================
    loss_type: str = 'cross_entropy'    # 'cross_entropy' | 'focal'
    label_smoothing: float = 0.0
    focal_gamma: float = 2.0
    use_class_weights: bool = False

    # ==================== Device / paths ====================
    device: str = 'cuda'
    data_root: str = './data'
    save_root: str = './experiments'

    # ==================== Lifecycle ====================
    def __post_init__(self):
        # Normalise before hashing, so two configs that describe the same model cannot
        # end up with two different hashes: 'none' has no parameters, hence no scope.
        if str(self.eegnet_norm_type).lower() == 'none':
            self.eegnet_norm_scope = 'local'
        self.experiment_dir = os.path.join(self.save_root, self.experiment_name,
                                           self.run_name)
        self.config_hash = self.get_hash()
        self._validate()

    def _validate(self):
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.model_type.lower() not in ('eegnet', 'spdnet'):
            raise ValueError(f"Unknown model_type: {self.model_type!r} "
                             "(must be 'eegnet' or 'spdnet')")
        if self.normalization_type not in ('per_trial', 'global'):
            raise ValueError(f"Unknown normalization_type: {self.normalization_type!r}")
        if self.eegnet_norm_type not in ('batch', 'group', 'none'):
            raise ValueError(f"Unknown eegnet_norm_type: {self.eegnet_norm_type!r} "
                             "(must be 'batch', 'group' or 'none')")
        if self.eegnet_norm_scope not in ('local', 'federated'):
            raise ValueError(f"Unknown eegnet_norm_scope: {self.eegnet_norm_scope!r}")
        if self.selection_metric not in ('val_loss', 'val_acc'):
            raise ValueError(f"Unknown selection_metric: {self.selection_metric!r} "
                             "(must be 'val_loss' or 'val_acc')")
        if self.lr_schedule not in ('none', 'cosine', 'step', 'plateau'):
            raise ValueError(f"Unknown lr_schedule: {self.lr_schedule!r}")
        if self.report_rule not in ('selected', 'last'):
            raise ValueError(f"Unknown report_rule: {self.report_rule!r} "
                             "(must be 'selected' or 'last')")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be non-negative, got "
                             f"{self.early_stopping_patience}")
        if self.lr_plateau_patience < 1:
            raise ValueError("lr_plateau_patience must be at least 1, got "
                             f"{self.lr_plateau_patience}")
        if not 0 < self.lr_plateau_factor < 1:
            raise ValueError("lr_plateau_factor must lie in (0, 1), got "
                             f"{self.lr_plateau_factor}")
        if self.lr_min <= 0:
            raise ValueError(f"lr_min must be positive, got {self.lr_min}")
        if not 0.0 < self.val_size < 1.0 or not 0.0 < self.test_size < 1.0:
            raise ValueError("val_size and test_size must be in (0, 1)")
        if self.val_size + self.test_size >= 1.0:
            raise ValueError("val_size + test_size must leave a non-empty training split")

    # ==================== Model parameters ====================
    def get_model_params(self) -> Dict[str, Any]:
        """Keyword arguments for the model factory, with None values dropped.

        The keys must match create_eegnet / create_spdnet exactly.  Note what is NOT
        here: `seed` (the runner passes config.seed explicitly), `n_classes`,
        `n_channels`, `n_timepoints` and `sampling_rate` (all read off the data).
        """
        if self.model_type.lower() == 'eegnet':
            params = {
                'F1': self.eegnet_F1,
                'D': self.eegnet_D,
                'F2': self.eegnet_F2,
                'kern_length': self.eegnet_kern_length,
                'dropout_rate': self.eegnet_dropout,
                'dropout_type': self.eegnet_dropout_type,
                'norm_type': self.eegnet_norm_type,
                'norm_scope': self.eegnet_norm_scope,
                'norm_groups': self.eegnet_norm_groups,
            }
        elif self.model_type.lower() == 'spdnet':
            params = {
                'hidden_dim': self.spdnet_hidden_dim,
                'use_batch_norm': self.spdnet_use_batch_norm,
                'epsilon': self.spdnet_epsilon,
                'trace_normalize': self.spdnet_trace_normalize,
            }
        else:
            raise ValueError(f"Unknown model_type: {self.model_type!r}")

        # Drop None so the factory defaults apply (e.g. hidden_dim -> n_channels // 2,
        # kern_length -> ~500 ms at the sampling rate).
        return {k: v for k, v in params.items() if v is not None}

    # ==================== Serialization ====================
    def get_hash(self) -> str:
        """8-character hash of the configuration, excluding computed/runtime fields."""
        config_dict = self.to_dict()
        for key in ('experiment_dir', 'run_name', 'config_hash'):
            config_dict.pop(key, None)
        # Added after the first campaign: omit at their defaults so every previously
        # completed run keeps the hash it was saved with.  Remove once regenerated.
        if config_dict.get('eegnet_norm_type') == 'batch':
            for key in ('eegnet_norm_type', 'eegnet_norm_scope', 'eegnet_norm_groups'):
                config_dict.pop(key, None)
        # Same treatment for the protocol knobs added with the val-loss selection: a run
        # that does not set them is, hash-wise, the run it was before they existed.
        for key, default in (('selection_metric', 'val_loss'),
                             ('lr_plateau_patience', 20),
                             ('lr_plateau_factor', 0.5),
                             ('lr_min', 1e-4),
                             ('lr_schedule', 'plateau'),
                             ('report_rule', 'selected')):
            if config_dict.get(key) == default:
                config_dict.pop(key, None)
        return hashlib.md5(
            json.dumps(config_dict, sort_keys=True).encode()).hexdigest()[:8]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def get(self, key: str, default: Any = None) -> Any:
        """Dict-like access, for callers that treat the config as a mapping."""
        return getattr(self, key, default)

    def save(self, directory: Optional[str] = None) -> str:
        directory = directory or self.experiment_dir
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, 'config.json')
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Configuration saved to: {path}  (hash {self.config_hash})")
        return path

    @classmethod
    def load(cls, directory: str) -> 'ExperimentConfig':
        """Load a config, dropping fields this version no longer defines.

        Older runs were saved with knobs that have since been removed (spdnet_dropout,
        spdnet_classifier_max_norm, dp_per_block_clip, ...).  Silently discarding unknown
        keys means those runs' configs still load for analysis; it does NOT mean they can
        be re-run identically, since the mechanism itself changed.
        """
        import dataclasses

        path = os.path.join(directory, 'config.json')
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path) as f:
            config_dict = json.load(f)

        for key in ('experiment_dir', 'config_hash'):
            config_dict.pop(key, None)
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in config_dict.items() if k in known})

    def update(self, **kwargs):
        import warnings
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                warnings.warn(f"Unknown configuration parameter: {key}")
        self.experiment_dir = os.path.join(self.save_root, self.experiment_name,
                                           self.run_name)
        self.config_hash = self.get_hash()

    # ==================== Reporting ====================
    def print_summary(self):
        print("\n" + "=" * 70)
        print(f"Experiment: {self.experiment_name}  (run {self.run_name})")
        print(f"Config hash: {self.config_hash}")
        if self.description:
            print(f"Description: {self.description}")

        print("\n" + "-" * 70)
        print("Data:")
        print(f"  Dataset:        {self.dataset}  subjects={self.subjects}")
        print(f"  Task:           {self.task}   type={self.data_type}")
        print(f"  Band-pass:      {self.fmin}-{self.fmax} Hz"
              + (f"   resampled to {self.resample} Hz" if self.resample else "   native rate"))
        print(f"  Normalization:  {self.normalization_type}")
        if self.model_type.lower() == 'spdnet':
            print(f"  Covariance:     {self.cov_estimator} "
                  f"(shrinkage={self.cov_shrinkage}, reg={self.cov_regularization})")
        print(f"  Split:          {1 - self.val_size - self.test_size:.2f}/"
              f"{self.val_size}/{self.test_size}  (seed {self.data_split_seed})")

        print("\n" + "-" * 70)
        print(f"Model: {self.model_type}")
        if self.model_type.lower() == 'eegnet':
            print(f"  F1={self.eegnet_F1}  D={self.eegnet_D}  F2={self.eegnet_F2}")
            print(f"  Dropout: {self.eegnet_dropout} ({self.eegnet_dropout_type})")
            if self.eegnet_norm_type == 'group':
                print(f"  Norm: group (groups<={self.eegnet_norm_groups}, "
                      f"scope={self.eegnet_norm_scope})")
            elif self.eegnet_norm_type == 'none':
                print("  Norm: none (no normalisation layer)")
            elif self.eegnet_norm_scope == 'local':
                print("  Norm: batch (BatchNorm, FedBN local)")
            else:
                print("  Norm: batch, FEDERATED scope "
                      "(affine and running statistics shared, NOT FedBN)")
        else:
            print(f"  hidden_dim: "
                  f"{self.spdnet_hidden_dim if self.spdnet_hidden_dim is not None else 'auto (n_channels // 2)'}")
            print(f"  SPD batch norm: {self.spdnet_use_batch_norm}   "
                  f"trace-normalize: {self.spdnet_trace_normalize}")
            print(f"  No dropout, no head constraint")

        print("\n" + "-" * 70)
        print("Training:")
        print(f"  lr={self.learning_rate}  weight_decay={self.weight_decay}  "
              f"batch_size={self.batch_size}")
        print(f"  Loss: {self.loss_type}"
              + (f"  (label smoothing {self.label_smoothing})"
                 if self.loss_type == 'cross_entropy' and self.label_smoothing > 0 else "")
              + (f"  (gamma {self.focal_gamma})" if self.loss_type == 'focal' else ""))
        print(f"  Selection: {self.selection_metric}   "
              f"patience={self.early_stopping_patience}   "
              f"plateau: x{self.lr_plateau_factor} after {self.lr_plateau_patience} "
              f"(floor {self.lr_min})")
        print(f"  Seed: {self.seed}   deterministic: {self.deterministic}   "
              f"device: {self.device}")
        print("=" * 70 + "\n")