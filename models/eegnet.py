# file: models/eegnet.py
"""
EEGNet for EEG motor-imagery classification.

Faithful to the original Keras implementation, including the two max-norm constraints
(depthwise spatial conv at 1.0, dense layer at norm_rate) and the dropout in both
blocks.  Those are part of the published architecture and apply in EVERY arm --
centralized, federated, and DP.

Architecture:
    Block 1  temporal conv -> BN -> depthwise spatial conv -> BN -> ELU -> avgpool -> dropout
    Block 2  separable conv (depthwise + pointwise) -> BN -> ELU -> avgpool -> dropout
    Head     flatten -> Linear(n_classes)

TWO INTERACTIONS WITH THE REST OF THE PIPELINE

  BatchNorm.  Under FedBN the BN parameters and buffers are kept strictly local and are
  never aggregated.  Under DP they are additionally calibrated on the public split and
  FROZEN (statistics and affine), because both shape the released gradients through the
  shared forward -- see federated/privacy/dp_grad.calibrate_and_freeze_bn.  In full-FC DP
  mode that leaves EEGNet with no trainable local parameters at all: every weight that
  moves does so from a privatised gradient.

  Dropout.  The DP per-sample pass runs the model in eval() (to freeze BN), which would
  silently turn dropout into the identity -- so a DP run at dropout_rate=0.5 would train
  at 0 while its non-private baseline trains at 0.5, and part of the measured DP gap
  would be a REGULARISATION gap.  dp_grad._forward_mode therefore switches the dropout
  layers back on.  The masks are data-independent randomness, so this is free in the
  privacy budget.

Reference: Lawhern et al. (2018), "EEGNet: a compact convolutional neural network for
EEG-based brain-computer interfaces".  https://github.com/vlawhern/arl-eegmodels
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """EEGNet.

    Args:
        n_classes: number of output classes.
        n_channels: number of EEG channels.
        n_timepoints: number of temporal samples.
        dropout_rate: dropout probability (paper: 0.5).
        kern_length: temporal convolution kernel length (~500 ms at the sampling rate).
        F1: number of temporal filters.
        D: depth multiplier for the spatial filters.
        F2: number of pointwise filters (default F1 * D).
        norm_rate: max-norm bound on the dense layer (paper: 0.25).
        pool1: first temporal average-pooling size.
        pool2: second temporal average-pooling size.
        separable_kernel: depthwise temporal kernel in the separable conv.
        dropout_type: 'Dropout' or 'SpatialDropout2D'.

    Input:  (batch, 1, n_channels, n_timepoints) or (batch, n_channels, n_timepoints)
    Output: (batch, n_classes)
    """

    def __init__(
        self,
        n_classes: int,
        n_channels: int,
        n_timepoints: int,
        dropout_rate: float = 0.5,
        kern_length: int = 64,
        F1: int = 8,
        D: int = 2,
        F2: Optional[int] = None,
        norm_rate: float = 0.25,
        pool1: int = 4,
        pool2: int = 8,
        separable_kernel: int = 16,
        dropout_type: str = 'Dropout',
    ):
        super().__init__()

        F2 = F1 * D if F2 is None else F2

        self.n_classes = n_classes
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.F1, self.D, self.F2 = F1, D, F2
        self.norm_rate = norm_rate
        self.pool1, self.pool2 = pool1, pool2
        self.separable_kernel = separable_kernel

        dt = dropout_type.lower()
        if "spatial" in dt:
            dropout_class = nn.Dropout2d
        elif dt == "dropout":
            dropout_class = nn.Dropout
        else:
            raise ValueError("dropout_type must be 'Dropout' or 'SpatialDropout2D'")

        # ---- Block 1: temporal conv -> depthwise spatial conv ----
        self.conv_temporal = nn.Conv2d(1, F1, kernel_size=(1, kern_length),
                                       padding='same', bias=False)
        self.batchnorm_temporal = nn.BatchNorm2d(F1)

        self.conv_spatial = nn.Conv2d(F1, F1 * D, kernel_size=(n_channels, 1),
                                      groups=F1, bias=False)
        self.batchnorm_spatial = nn.BatchNorm2d(F1 * D)
        self.activation_1 = nn.ELU()
        self.pool_1 = nn.AvgPool2d(kernel_size=(1, pool1))
        self.dropout_1 = dropout_class(dropout_rate)

        # ---- Block 2: separable conv (depthwise + pointwise) ----
        self.conv_separable_depth = nn.Conv2d(
            F1 * D, F1 * D, kernel_size=(1, separable_kernel),
            padding='same', groups=F1 * D, bias=False)
        self.conv_separable_point = nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False)
        self.batchnorm_separable = nn.BatchNorm2d(F2)
        self.activation_2 = nn.ELU()
        self.pool_2 = nn.AvgPool2d(kernel_size=(1, pool2))
        self.dropout_2 = dropout_class(dropout_rate)

        # ---- Head ----
        self._calculate_feature_dim()
        self.classifier = nn.Linear(self.feature_dim, n_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _calculate_feature_dim(self):
        """Flattened width after the two blocks, measured rather than derived."""
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            self.feature_dim = self._forward_features(dummy).numel()

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Feature extractor; expects 4-D input (B, 1, C, T)."""
        x = self.conv_temporal(x)
        x = self.batchnorm_temporal(x)
        x = self.conv_spatial(x)
        x = self.batchnorm_spatial(x)
        x = self.activation_1(x)
        x = self.pool_1(x)
        x = self.dropout_1(x)

        x = self.conv_separable_depth(x)
        x = self.conv_separable_point(x)
        x = self.batchnorm_separable(x)
        x = self.activation_2(x)
        x = self.pool_2(x)
        x = self.dropout_2(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)                      # (B, C, T) -> (B, 1, C, T)
        elif x.dim() != 4:
            raise ValueError("EEGNet expects (B, C, T) or (B, 1, C, T)")
        x = self._forward_features(x)
        return self.classifier(x.view(x.size(0), -1))

    def apply_constraints(self):
        """Max-norm constraints, as in the original Keras model.

        Called after every optimiser step by both training loops.  Row-wise (per output
        channel / per class): the depthwise spatial conv at 1.0, the dense layer at
        norm_rate.

        Under DP this is a deterministic, data-independent map applied to an
        ALREADY-PRIVATE iterate, i.e. post-processing: it is free in the budget.
        """
        with torch.no_grad():
            self.conv_spatial.weight.data = torch.renorm(
                self.conv_spatial.weight.data, p=2, dim=0, maxnorm=1.0)
            self.classifier.weight.data = torch.renorm(
                self.classifier.weight.data, p=2, dim=0, maxnorm=self.norm_rate)


def create_eegnet(
    n_classes: int,
    n_channels: int,
    n_timepoints: int,
    sampling_rate: Optional[int] = None,
    F1: int = 8,
    D: int = 2,
    F2: Optional[int] = None,
    dropout_rate: float = 0.5,
    dropout_type: str = 'Dropout',
    kern_length: Optional[int] = None,
    separable_kernel: Optional[int] = None,
    pool1: int = 4,
    pool2: int = 8,
    **kwargs,
) -> EEGNet:
    """Build an EEGNet, sizing the temporal kernels from the sampling rate.

    kern_length defaults to a ~500 ms window at `sampling_rate` (the paper's rule), and
    separable_kernel to a ~500 ms window at the POST-POOLING rate, fs / pool1.  Both fall
    back to the paper's raw sample counts (64, 16) when no sampling rate is given.

    This is why the sampling rate has to be the one the data was actually loaded at:
    the runs resample to 128 Hz by default, so kern_length = 64 samples = 500 ms.
    """
    if kern_length is None:
        if sampling_rate is not None:
            kern_length = max(int(round(0.5 * sampling_rate)), 32)
            print(f"[EEGNet] fs={sampling_rate} Hz -> temporal kernel {kern_length} "
                  f"samples (~{kern_length / sampling_rate * 1000:.0f} ms)")
        else:
            kern_length = 64
            print(f"[EEGNet] no sampling rate given; temporal kernel {kern_length} samples")

    if separable_kernel is None:
        if sampling_rate is not None:
            separable_kernel = max(int(round(sampling_rate / (2 * pool1))), 8)
            post_pool_fs = sampling_rate / pool1
            print(f"[EEGNet] separable kernel {separable_kernel} samples "
                  f"(~{separable_kernel / post_pool_fs * 1000:.0f} ms post-pool)")
        else:
            separable_kernel = 16

    return EEGNet(
        n_classes=n_classes,
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        dropout_rate=dropout_rate,
        kern_length=kern_length,
        F1=F1,
        D=D,
        F2=F1 * D if F2 is None else F2,
        pool1=pool1,
        pool2=pool2,
        separable_kernel=separable_kernel,
        dropout_type=dropout_type,
        **kwargs,
    )


if __name__ == "__main__":
    # Forward pass at each dataset's geometry, after the pipeline's default resampling.
    configs = [
        ('BNCI2014_001', 128, 22, 512),
        ('Weibo2014', 128, 14, 512),
        ('Cho2017', 128, 64, 512),
        ('Schirrmeister2017', 128, 128, 512),
    ]
    for name, fs, n_ch, n_t in configs:
        model = create_eegnet(n_classes=2, n_channels=n_ch, n_timepoints=n_t,
                              sampling_rate=fs)
        out = model(torch.randn(2, 1, n_ch, n_t))
        assert out.shape == (2, 2), out.shape
        assert torch.isfinite(out).all(), "non-finite logits"
        print(f"  {name}: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Max-norm constraints bound every ROW (output channel / class).
    model = create_eegnet(n_classes=4, n_channels=22, n_timepoints=512, sampling_rate=128)
    with torch.no_grad():
        model.conv_spatial.weight.mul_(10.0)
        model.classifier.weight.mul_(10.0)
    model.apply_constraints()

    spatial = model.conv_spatial.weight.data
    for i in range(spatial.shape[0]):
        assert float(torch.norm(spatial[i])) <= 1.0 + 1e-5, f"spatial row {i} exceeds 1.0"
    rows = model.classifier.weight.data.norm(dim=1)
    assert (rows <= model.norm_rate + 1e-5).all(), rows

    # Dropout must be PRESENT (the DP pass keeps it live; SPDNet, by contrast, has none).
    assert any(isinstance(m, (nn.Dropout, nn.Dropout2d)) for m in model.modules())

    print(f"models/eegnet.py: ok (max-norm rows <= {float(rows.max()):.3f})")