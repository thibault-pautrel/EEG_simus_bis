# file: models/spdnet.py
"""
SPDNet for EEG motor-imagery / synthetic-SPD classification.

Stiefel-constraint strategy (Option B): BiMap weights are *unparametrized*
Stiefel-valued parameters (``BiMap(parametrized=False)``).  The orthonormality
constraint is enforced explicitly by projecting each BiMap weight back onto the
Stiefel manifold with the polar factor ``uf`` after every optimizer step
(``SPDNet.project_stiefel()``), and federated aggregation reads/writes these
raw weights directly under the state-dict key ``...bimap.weight``.

This avoids depending on library parametrization internals (which changed:
``StiefelProjectionPolarParametrization`` no longer exists, and neither current
BiMap parametrization is idempotent on orthonormal input, which would corrupt
ProjAvg/RLAvg write-back).  Explicit projection keeps the geometry visible and
makes Riemannian aggregation provably correct.

Reference: https://github.com/Yet-Another-Research-Organisation/yetanotherspdnet
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

try:
    from yetanotherspdnet.nn import BiMap, ReEig, LogEig, Vec
    try:
        from yetanotherspdnet.nn import BatchNormSPDMean as BatchNormSPD
        BATCHNORM_AVAILABLE = True
    except ImportError:
        BatchNormSPD = None
        BATCHNORM_AVAILABLE = False
        warnings.warn("BatchNormSPDMean not found; SPD batch norm unavailable.")
    SPDNET_AVAILABLE = True
except ImportError:
    BiMap = ReEig = LogEig = Vec = None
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
        """N-block SPDNet: (BiMap -> ReEig -> [BatchNorm]) x N -> LogEig -> Vec -> FC.

        Args:
            input_dim: Dimension of input SPD matrices (n_channels / d).
            n_classes: Number of output classes.
            hidden_dims: BiMap output dimensions per block.
            use_batch_norm: Use SPD batch norm if available.
            epsilon: ReEig threshold(s); float or per-block list/tuple.
            dropout: Dropout before the classifier.
            seed: Seed for reproducible BiMap initialization.
            trace_normalize: Normalize inputs to unit trace (scale invariance).
        """

        def __init__(
            self,
            input_dim: int,
            n_classes: int,
            hidden_dims: Tuple[int, ...] = (16,),
            use_batch_norm: bool = False,
            epsilon: Union[float, List[float], Tuple[float, ...]] = 1e-4,
            dropout: float = 0.3,
            seed: Optional[int] = 42,
            trace_normalize: bool = True,
        ):
            super().__init__()
            self.input_dim = input_dim
            self.n_classes = n_classes
            self.hidden_dims = tuple(hidden_dims)
            self.n_blocks = len(self.hidden_dims)
            self.seed = seed
            self.trace_normalize = trace_normalize

            if isinstance(epsilon, (list, tuple)):
                if len(epsilon) != self.n_blocks:
                    raise ValueError(
                        f"epsilon length ({len(epsilon)}) must match n_blocks ({self.n_blocks})")
                self.epsilon = list(epsilon)
            else:
                self.epsilon = [epsilon] * self.n_blocks

            if use_batch_norm and not BATCHNORM_AVAILABLE:
                warnings.warn("BatchNormSPDMean requested but unavailable; disabling.")
                use_batch_norm = False

            generator = None
            if seed is not None:
                generator = torch.Generator()
                generator.manual_seed(seed)

            self.blocks = nn.ModuleList()
            dims = [input_dim] + list(self.hidden_dims)
            for i in range(self.n_blocks):
                self.blocks.append(nn.ModuleDict({
                    "bimap": BiMap(
                        n_in=dims[i], n_out=dims[i + 1],
                        parametrized=False,            # Option B: raw Stiefel weight
                        dtype=torch.float32,
                        generator=generator,
                    ),
                    "reig": ReEig(eps=self.epsilon[i], dim=dims[i + 1]),
                    "batch_norm": (BatchNormSPD(n_features=dims[i + 1])
                                   if (use_batch_norm and BATCHNORM_AVAILABLE) else None),
                }))

            # The torch.Generator is only needed to initialize BiMap weights.
            # Drop the reference afterwards so the model stays deepcopy-able:
            # torch._C.Generator is not picklable on some torch versions (e.g.
            # 2.2.x), which would break FLClient.set_model -> copy.deepcopy(model).
            for _block in self.blocks:
                if getattr(_block["bimap"], "generator", None) is not None:
                    _block["bimap"].generator = None

            self.logeig = LogEig()
            self.vec = Vec()
            final_dim = self.hidden_dims[-1]
            self.dropout = nn.Dropout(p=dropout)
            self.classifier = nn.Linear(final_dim * final_dim, n_classes, dtype=torch.float32)

        @staticmethod
        def _f32(x: torch.Tensor) -> torch.Tensor:
            return x if x.dtype == torch.float32 else x.float()

        @torch.no_grad()
        def project_stiefel(self) -> None:
            """Project every BiMap weight back onto the Stiefel manifold (uf).

            Call after each optimizer step (local training) to enforce the
            orthonormality constraint, since the BiMap weights are unparametrized.
            """
            for block in self.blocks:
                W = block["bimap"].weight
                W.data.copy_(_uf(W.data))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self._f32(x)
            if self.trace_normalize:
                trace = x.diagonal(dim1=-2, dim2=-1).sum(-1).clamp(min=1e-8)
                x = x / trace.unsqueeze(-1).unsqueeze(-1)
            for block in self.blocks:
                x = self._f32(block["bimap"](x))
                x = self._f32(block["reig"](x))
                if block["batch_norm"] is not None:
                    x = self._f32(block["batch_norm"](x))
            x = self._f32(self.logeig(x))
            x = self._f32(self.vec(x))
            x = self.dropout(x)
            return self.classifier(x)

    def _compute_progressive_dims(n_channels: int, n_blocks: int) -> List[int]:
        """Geometric dimension reduction toward a floor of max(8, n_channels//4).

        Returns a non-increasing list of length n_blocks. Once the floor is
        reached the tail repeats it (strict decrease is impossible past the
        floor).
        """
        min_dim = max(8, n_channels // 4)
        if n_blocks <= 0:
            return []
        reduction = (n_channels / min_dim) ** (1.0 / n_blocks) if n_channels > min_dim else 1.0

        dims: List[int] = []
        current = float(n_channels)
        for _ in range(n_blocks):
            current = current / reduction
            dims.append(max(min_dim, int(round(current))))

        # Enforce non-increasing with a hard floor (no equal-then-larger artifacts).
        for i in range(len(dims) - 1):
            if dims[i + 1] > dims[i]:
                dims[i + 1] = dims[i]
            dims[i + 1] = max(min_dim, dims[i + 1])
        return dims

    def create_spdnet(
        n_classes: int,
        n_channels: int,
        n_blocks: int = 3,
        hidden_dims: Optional[Tuple[int, ...]] = None,
        use_batch_norm: bool = False,
        epsilon: Union[float, List[float], Tuple[float, ...]] = 1e-4,
        dropout: float = 0.5,
        seed: Optional[int] = 42,
        trace_normalize: bool = True,
    ) -> "SPDNet":
        """Factory for SPDNet; auto-computes progressive dims if not given."""
        if hidden_dims is None:
            hidden_dims = tuple(_compute_progressive_dims(n_channels, n_blocks))
            print(f"[SPDNet] progressive dims: {n_channels} -> "
                  + " -> ".join(map(str, hidden_dims)))
        else:
            hidden_dims = tuple(hidden_dims)
        if len(hidden_dims) != n_blocks:
            raise ValueError(
                f"hidden_dims length ({len(hidden_dims)}) must match n_blocks ({n_blocks})")
        return SPDNet(
            input_dim=n_channels, n_classes=n_classes, hidden_dims=hidden_dims,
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
    m = create_spdnet(n_classes=4, n_channels=22, hidden_dims=(16,), n_blocks=1, seed=0)
    x = torch.randn(4, 22, 22); x = x @ x.transpose(-2, -1) + 0.1 * torch.eye(22)
    out = m(x)
    assert out.shape == (4, 4)
    # constraint check after a perturbation + projection
    with torch.no_grad():
        for b in m.blocks:
            b["bimap"].weight.add_(0.1 * torch.randn_like(b["bimap"].weight))
    m.project_stiefel()
    W = m.blocks[0]["bimap"].weight.detach()
    err = torch.norm(W.T @ W - torch.eye(W.shape[1])).item()
    assert err < 1e-4, err
    print(f"models/spdnet.py: ok (forward {tuple(out.shape)}, post-projection ortho_err={err:.2e})")