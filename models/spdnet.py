# file: models/spdnet.py
"""
Single-layer SPDNet for EEG motor-imagery / synthetic-SPD classification.

Architecture (one block, by design — no configurable depth):

    SPD input (d x d)
      -> [trace-normalize]
      -> BiMap(d -> hidden_dim)        Sigma -> W^T Sigma W,  W in St(d, hidden_dim)
      -> ReEig(epsilon)
      -> [optional BatchNormSPD]
      -> LogEig -> Vech
      -> Dropout -> Linear(hidden_dim*(hidden_dim+1)/2, n_classes)

Stiefel-constraint strategy (Option B): the BiMap weight is an *unparametrized*
Stiefel-valued parameter (``BiMap(parametrized=False)``).  Orthonormality is
enforced explicitly by projecting the weight back onto the Stiefel manifold with
the polar factor ``uf`` after every optimizer step (``SPDNet.project_stiefel()``),
and federated aggregation reads/writes the raw weight under the state-dict key
``bimap.weight``.  This keeps the geometry visible and makes the projavg / rlavg
aggregation rules provably correct (the library parametrizations are not
idempotent on orthonormal input, which would corrupt ProjAvg/RLAvg write-back).

Convention (verified against yetanotherspdnet): the BiMap weight is TALL,
shape ``(d, hidden_dim)`` with ``hidden_dim <= d`` and ``W^T W = I``.

Reference: https://github.com/Yet-Another-Research-Organisation/yetanotherspdnet
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

try:
    from yetanotherspdnet.nn import BiMap, ReEig, LogEig, Vech
    try:
        from yetanotherspdnet.nn import BatchNormSPDMean as BatchNormSPD
        BATCHNORM_AVAILABLE = True
    except ImportError:
        BatchNormSPD = None
        BATCHNORM_AVAILABLE = False
        warnings.warn("BatchNormSPDMean not found; SPD batch norm unavailable.")
    SPDNET_AVAILABLE = True
except ImportError:
    BiMap = ReEig = LogEig = Vech = None
    BatchNormSPD = None
    SPDNET_AVAILABLE = False
    BATCHNORM_AVAILABLE = False
    warnings.warn("yetanotherspdnet not found; SPDNet models unavailable.")


# --------------------------------------------------------------------------- #
#  Stiefel projection helper (uf = orthogonal polar factor)
# --------------------------------------------------------------------------- #
def _uf(W: torch.Tensor) -> torch.Tensor:
    """Project a (n, p) matrix onto the Stiefel manifold via the polar factor."""
    n, p = W.shape
    if n >= p:
        U, _S, Vh = torch.linalg.svd(W, full_matrices=False)
        return U @ Vh
    U, _S, Vh = torch.linalg.svd(W.T, full_matrices=False)
    return (U @ Vh).T


if SPDNET_AVAILABLE:

    class SPDNet(nn.Module):
        """Single-block SPDNet: BiMap -> ReEig -> [BN] -> LogEig -> Vech -> FC.

        Args:
            input_dim: Dimension d of the input SPD matrices.
            n_classes: Number of output classes.
            hidden_dim: BiMap output dimension (must be <= input_dim).
            use_batch_norm: Use SPD batch norm if available.
            epsilon: ReEig eigenvalue threshold.
            dropout: Dropout before the classifier.
            seed: Seed for reproducible BiMap initialization.
            trace_normalize: Normalize inputs to unit trace (scale invariance).
        """

        def __init__(
            self,
            input_dim: int,
            n_classes: int,
            hidden_dim: int = 16,
            use_batch_norm: bool = False,
            epsilon: float = 1e-4,
            dropout: float = 0.5,
            seed: Optional[int] = 42,
            trace_normalize: bool = True,
        ):
            super().__init__()
            if hidden_dim > input_dim:
                raise ValueError(
                    f"hidden_dim ({hidden_dim}) must be <= input_dim ({input_dim}) "
                    "(BiMap requires n_out <= n_in).")
            self.input_dim = input_dim
            self.n_classes = n_classes
            self.hidden_dim = hidden_dim
            self.epsilon = epsilon
            self.seed = seed
            self.trace_normalize = trace_normalize

            if use_batch_norm and not BATCHNORM_AVAILABLE:
                warnings.warn("BatchNormSPDMean requested but unavailable; disabling.")
                use_batch_norm = False

            generator = None
            if seed is not None:
                generator = torch.Generator()
                generator.manual_seed(seed)

            self.bimap = BiMap(
                n_in=input_dim, n_out=hidden_dim,
                parametrized=False,                 # Option B: raw Stiefel weight
                dtype=torch.float32,
                generator=generator,
            )
            # The torch.Generator is only needed to initialize the BiMap weight.
            # Drop the reference afterwards so the model stays deepcopy-able
            # (torch._C.Generator is not picklable on some torch versions, which
            # would break FLClient.set_model -> copy.deepcopy(model)).
            if getattr(self.bimap, "generator", None) is not None:
                self.bimap.generator = None

            self.reig = ReEig(eps=epsilon, dim=hidden_dim)
            self.batch_norm = (BatchNormSPD(n_features=hidden_dim)
                               if (use_batch_norm and BATCHNORM_AVAILABLE) else None)
            self.logeig = LogEig()
            self.vech = Vech()
            self.dropout = nn.Dropout(p=dropout)
            # Size the classifier from the ACTUAL flattened width rather than a
            # hardcoded formula. After LogEig the matrix is symmetric, so Vech
            # (half-vectorization) yields hidden_dim*(hidden_dim+1)/2 features, not
            # hidden_dim**2. Probing the layers keeps the classifier correct for
            # either vectorization (Vec or Vech). LogEig/ReEig/BN are all
            # dimension-preserving (SPD -> SPD), so only logeig+vech matter here;
            # BN is skipped to avoid touching its running statistics at init.
            with torch.no_grad():
                _probe = torch.eye(hidden_dim, dtype=torch.float32).unsqueeze(0)
                self.feature_dim = int(self.vech(self.logeig(_probe)).shape[-1])
            self.classifier = nn.Linear(self.feature_dim, n_classes, dtype=torch.float32)

        @staticmethod
        def _f32(x: torch.Tensor) -> torch.Tensor:
            return x if x.dtype == torch.float32 else x.float()

        @torch.no_grad()
        def project_stiefel(self) -> None:
            """Project the BiMap weight back onto the Stiefel manifold (uf).

            Call after each optimizer step (local training) to enforce the
            orthonormality constraint, since the BiMap weight is unparametrized.
            """
            W = self.bimap.weight
            W.data.copy_(_uf(W.data))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self._f32(x)
            if self.trace_normalize:
                trace = x.diagonal(dim1=-2, dim2=-1).sum(-1).clamp(min=1e-8)
                x = x / trace.unsqueeze(-1).unsqueeze(-1)
            x = self._f32(self.bimap(x))
            x = self._f32(self.reig(x))
            if self.batch_norm is not None:
                x = self._f32(self.batch_norm(x))
            x = self._f32(self.logeig(x))
            x = self._f32(self.vech(x))
            x = self.dropout(x)
            return self.classifier(x)

    def create_spdnet(
        n_classes: int,
        n_channels: int,
        hidden_dim: Optional[int] = None,
        use_batch_norm: bool = False,
        epsilon: float = 1e-4,
        dropout: float = 0.5,
        seed: Optional[int] = 42,
        trace_normalize: bool = True,
    ) -> "SPDNet":
        """Factory for the single-layer SPDNet.

        If ``hidden_dim`` is None it defaults to ``max(2, n_channels // 2)`` (a
        single dimension reduction; always <= n_channels as BiMap requires).
        """
        if hidden_dim is None:
            hidden_dim = max(2, n_channels // 2)
            print(f"[SPDNet] hidden_dim not given; using {n_channels} -> {hidden_dim}")
        return SPDNet(
            input_dim=n_channels, n_classes=n_classes, hidden_dim=hidden_dim,
            use_batch_norm=use_batch_norm, epsilon=epsilon, dropout=dropout,
            seed=seed, trace_normalize=trace_normalize,
        )

    def fix_batch_norm_dtype(model: nn.Module, device: torch.device) -> None:
        """Force SPD batch-norm params/buffers to float32 on `device`."""
        if not BATCHNORM_AVAILABLE:
            return
        for module in model.modules():
            if BatchNormSPD is not None and isinstance(module, BatchNormSPD):
                for name, buf in list(module.named_buffers(recurse=False)):
                    if buf is not None:
                        setattr(module, name, buf.to(device).float())
                for p in module.parameters(recurse=False):
                    p.data = p.data.to(device).float()

else:
    def create_spdnet(*args, **kwargs):
        raise ImportError("yetanotherspdnet not installed.")

    def fix_batch_norm_dtype(*args, **kwargs):
        pass


if __name__ == "__main__":
    if not SPDNET_AVAILABLE:
        print("yetanotherspdnet unavailable"); raise SystemExit
    m = create_spdnet(n_classes=4, n_channels=22, hidden_dim=11, seed=0)
    x = torch.randn(4, 22, 22); x = x @ x.transpose(-2, -1) + 0.1 * torch.eye(22)
    out = m(x)
    assert out.shape == (4, 4)
    # state-dict key stays aggregation-compatible
    assert any(k.endswith("bimap.weight") for k in m.state_dict()), "missing bimap.weight key"
    # constraint check after a perturbation + projection
    with torch.no_grad():
        m.bimap.weight.add_(0.1 * torch.randn_like(m.bimap.weight))
    m.project_stiefel()
    W = m.bimap.weight.detach()
    err = torch.norm(W.T @ W - torch.eye(W.shape[1])).item()
    assert err < 1e-4, err
    print(f"models/spdnet.py: ok (forward {tuple(out.shape)}, post-projection ortho_err={err:.2e})")