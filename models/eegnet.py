# file: models/eegnet.py
"""
EEGNet implementation for EEG-based motor imagery classification.

Reference:
    Lawhern et al. (2018) "EEGNet: a compact convolutional neural 
    network for EEG-based brain-computer interfaces"
    https://github.com/vlawhern/arl-eegmodels
"""

import torch
import torch.nn as nn
from typing import Optional


class EEGNet(nn.Module):
    """
    PyTorch implementation of EEGNet (faithful to original Keras version).
    
    The model consists of two blocks:
    1. Block 1: Temporal convolution -> Depthwise spatial convolution
    2. Block 2: Separable convolution (depthwise + pointwise)
    
    Args:
        n_classes: Number of output classes
        n_channels: Number of EEG channels
        n_timepoints: Number of temporal samples
        dropout_rate: Dropout probability (default: 0.5)
        kern_length: Length of temporal convolution kernel (default: 64)
        F1: Number of temporal filters (default: 8)
        D: Depth multiplier for spatial filters (default: 2)
        F2: Number of pointwise filters (default: F1*D)
        norm_rate: Max-norm constraint for dense layer (default: 0.25)
        dropout_type: 'Dropout' or 'SpatialDropout2d' (default: 'Dropout')
        pool1: First temporal average pooling size (default: 4)
        pool2: Second temporal average pooling size (default: 8)
        separable_kernel: Depthwise temporal kernel in separable conv (default: 16)

    Input shape: (batch, 1, n_channels, n_timepoints) or (batch, n_channels, n_timepoints)
    Output shape: (batch, n_classes)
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
        dropout_type: str = 'Dropout'
    ):
        super().__init__()
        
        if F2 is None:
            F2 = F1 * D
        
        self.n_classes = n_classes
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.F1 = F1
        self.D = D
        self.F2 = F2
        self.norm_rate = norm_rate

        self.pool1 = pool1
        self.pool2 = pool2
        self.separable_kernel = separable_kernel
        
        # Select dropout type (selfeeg-compatible)
        dt = dropout_type.lower()
        if "spatial" in dt:
            dropout_class = nn.Dropout2d
        elif dt == "dropout":
            dropout_class = nn.Dropout
        else:
            raise ValueError("dropout_type must be 'Dropout' or 'SpatialDropout2D'")
        
        # ==================== Block 1 ====================
        # Temporal convolution
        self.conv_temporal = nn.Conv2d(
            in_channels=1,
            out_channels=F1,
            kernel_size=(1, kern_length),
            padding='same',
            bias=False
        )
        self.batchnorm_temporal = nn.BatchNorm2d(F1)
        
        # Depthwise spatial convolution
        self.conv_spatial = nn.Conv2d(
            in_channels=F1,
            out_channels=F1 * D,
            kernel_size=(n_channels, 1),
            groups=F1,
            bias=False
        )
        self.batchnorm_spatial = nn.BatchNorm2d(F1 * D)
        self.activation_1 = nn.ELU()
        self.pool_1 = nn.AvgPool2d(kernel_size=(1, pool1))
        self.dropout_1 = dropout_class(dropout_rate)
        
        # ==================== Block 2 ====================
        # Separable convolution = Depthwise + Pointwise
        self.conv_separable_depth = nn.Conv2d(
            in_channels=F1 * D,
            out_channels=F1 * D,
            kernel_size=(1, separable_kernel),
            padding='same',
            groups=F1 * D,
            bias=False
        )
        self.conv_separable_point = nn.Conv2d(
            in_channels=F1 * D,
            out_channels=F2,
            kernel_size=(1, 1),
            bias=False
        )
        self.batchnorm_separable = nn.BatchNorm2d(F2)
        self.activation_2 = nn.ELU()
        self.pool_2 = nn.AvgPool2d(kernel_size=(1, pool2))
        self.dropout_2 = dropout_class(dropout_rate)
        
        # Calculate the flattened feature dimension
        self._calculate_feature_dim()
        
        # Classification layer
        self.classifier = nn.Linear(self.feature_dim, n_classes)

        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize weights for reproducibility"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
                
    def _calculate_feature_dim(self):
        """Calculate the dimension after convolution and pooling layers."""
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            dummy = self._forward_features(dummy)
            self.feature_dim = dummy.numel()
    
    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through feature extraction layers."""
        #Expect 4D inside feature extractor (B,1,C,T)
        # Block 1
        x = self.conv_temporal(x)
        x = self.batchnorm_temporal(x)
        x = self.conv_spatial(x)
        x = self.batchnorm_spatial(x)
        x = self.activation_1(x)
        x = self.pool_1(x)
        x = self.dropout_1(x)
        
        # Block 2
        x = self.conv_separable_depth(x)
        x = self.conv_separable_point(x)
        x = self.batchnorm_separable(x)
        x = self.activation_2(x)
        x = self.pool_2(x)
        x = self.dropout_2(x)
        
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, 1, n_channels, n_timepoints) or (batch, n_channels, n_timepoints)
        
        Returns:
            Logits of shape (batch, n_classes)
        """
        if x.dim()==3:
            x = x.unsqueeze(1)  # Add channel dimension
        elif x.dim()!=4:
            raise ValueError("EEGNet expects input of shape (B,C,T) or (B,1,C,T)")
        x = self._forward_features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def apply_constraints(self):
        """
        Apply max-norm constraints to weights as in original Keras implementation.
        Should be called after optimizer.step() in training loop.
        
        Constraints:
            - Depthwise spatial conv: max_norm(1.0)
            - Dense layer: max_norm(norm_rate, default 0.25)
        """
        with torch.no_grad():
            # Constrain depthwise spatial convolution weights
            self.conv_spatial.weight.data = torch.renorm(
                self.conv_spatial.weight.data,
                p=2,
                dim=0,
                maxnorm=1.0
            )
            
            # Constrain classifier weights
            self.classifier.weight.data = torch.renorm(
                self.classifier.weight.data,
                p=2,
                dim=0,
                maxnorm=self.norm_rate
            )

def create_eegnet(
    n_classes: int,
    n_channels: int,
    n_timepoints: int,
    sampling_rate: Optional[int] = None,
    F1: int = 8,
    D: int = 2,
    dropout_rate: float = 0.5,
    dropout_type: str = 'Dropout',
    pool1: int = 4,
    pool2: int = 8,
    separable_kernel: Optional[int] = None,
    **kwargs
) -> EEGNet:
    """
    Factory function to create EEGNet model with sensible defaults.
    
    Args:
        n_classes: Number of output classes
        n_channels: Number of EEG channels
        n_timepoints: Number of temporal samples
        sampling_rate: Sampling rate in Hz (used to set kern_length if provided)
        F1: Number of temporal filters
        D: Depth multiplier
        dropout_rate: Dropout probability
        dropout_type: 'Dropout' or 'SpatialDropout2d'
        **kwargs: Additional arguments passed to EEGNet
    
    Returns:
        EEGNet model instance
    """
    # Handle kern_length
    kern_length = kwargs.pop('kern_length', None)
    
    # Set kernel length based on sampling rate if provided
    if sampling_rate is not None and kern_length is None:
        # Paper-faithful default: ~500 ms temporal kernel
        kern_length = int(round(0.5 * sampling_rate))
        kern_length = max(kern_length, 32)
        temporal_window_ms = (kern_length / sampling_rate) * 1000
        print(f"[EEGNet] Sampling rate: {sampling_rate} Hz")
        print(f"[EEGNet] Temporal kernel: {kern_length} samples (~{temporal_window_ms:.0f} ms)")
    elif kern_length is None:
        # Default if neither sampling_rate nor kern_length provided
        kern_length = 64
        print(f"[EEGNet] Using default temporal kernel: {kern_length} samples")
    else:
        print(f"[EEGNet] Using specified temporal kernel: {kern_length} samples")
    # Handle separable kernel
    if separable_kernel is None:
        separable_kernel = kwargs.pop("separable_kernel", None)

    if sampling_rate is not None and separable_kernel is None:
        # Preserve ~500 ms window AFTER first pooling
        # post-pool fs' ~ fs / pool1
        # 0.5 sec at fs' => 0.5 * fs/pool1 = fs/(2*pool1)
        separable_kernel = int(round(sampling_rate / (2 * pool1)))
        separable_kernel = max(separable_kernel, 8)
        sep_window_ms = (separable_kernel / (sampling_rate / pool1)) * 1000
        print(f"[EEGNet] Separable depthwise temporal kernel: "
              f"{separable_kernel} samples (~{sep_window_ms:.0f} ms post-pool)")
    elif separable_kernel is None:
        separable_kernel = 16
        print(f"[EEGNet] Using default separable kernel: {separable_kernel} samples")
     
    # Handle F2
    F2 = kwargs.pop('F2', None)
    if F2 is None:
        F2 = F1 * D
    
    model = EEGNet(
        n_classes=n_classes,
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        dropout_rate=dropout_rate,
        kern_length=kern_length,
        F1=F1,
        D=D,
        F2=F2,
        pool1=pool1,
        pool2=pool2,
        separable_kernel=separable_kernel,
        dropout_type=dropout_type,
        **kwargs
    )
    
    return model

def test_eegnet_constraints():
    """Test max-norm constraints"""
    model = create_eegnet(n_classes=4, n_channels=22, n_timepoints=1000)
    
    # Set weights to large values
    model.conv_spatial.weight.data *= 10
    
    # Apply constraints
    model.apply_constraints()
    
    # Check that each OUTPUT CHANNEL has norm <= 1.0
    # conv_spatial has shape (out_channels, in_channels, height, width)
    weight = model.conv_spatial.weight.data
    
    for i in range(weight.shape[0]):  # Iterate over output channels
        channel_weight = weight[i]  # Shape: (in_channels, height, width)
        channel_norm = torch.norm(channel_weight).item()
        assert channel_norm <= 1.0 + 1e-5, \
            f"Channel {i} norm {channel_norm:.4f} > 1.0"
    
    # Also check classifier weights (dim=0 again)
    classifier_weight = model.classifier.weight.data
    for i in range(classifier_weight.shape[0]):
        row_norm = torch.norm(classifier_weight[i]).item()
        assert row_norm <= model.norm_rate + 1e-5, \
            f"Classifier row {i} norm {row_norm:.4f} > {model.norm_rate}"
    
    print("✅ Constraint test passed!")


def test_eegnet_forward():
    """Test EEGNet forward pass with different sampling rates"""
    # Test configurations for each dataset
    test_configs = [
        {'name': 'BNCI2014_001', 'sampling_rate': 250, 'n_channels': 22, 'n_timepoints': 1000},
        {'name': 'Weibo2014', 'sampling_rate': 200, 'n_channels': 14, 'n_timepoints': 800},
        {'name': 'Cho2017', 'sampling_rate': 512, 'n_channels': 64, 'n_timepoints': 2048},
        {'name': 'Schirrmeister2017', 'sampling_rate': 500, 'n_channels': 128, 'n_timepoints': 2000},
    ]
    
    for cfg in test_configs:
        print(f"\n--- Testing {cfg['name']} ---")
        model = create_eegnet(
            n_classes=2,
            n_channels=cfg['n_channels'],
            n_timepoints=cfg['n_timepoints'],
            sampling_rate=cfg['sampling_rate']
        )
        x = torch.randn(2, 1, cfg['n_channels'], cfg['n_timepoints'])
        out = model(x)
        assert out.shape == (2, 2), f"Expected (2, 2), got {out.shape}"
        assert not torch.isnan(out).any(), "NaN detected in output"
        assert not torch.isinf(out).any(), "Inf detected in output"
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Output shape: {out.shape}, Parameters: {n_params:,}")
    
    print("\nForward pass test passed for all datasets!")


if __name__ == "__main__":
    print("Testing EEGNet...\n")
    test_eegnet_forward()
    test_eegnet_constraints()
    print("\n✅ All EEGNet tests passed!")