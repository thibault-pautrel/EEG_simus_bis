# file: models/spdnet.py
"""
Single-layer SPDNet for EEG motor-imagery and synthetic-SPD classification.

Architecture (one block, by design -- depth is not configurable):

    SPD input (d x d)
      -> [trace-normalise]
      -> BiMap(d -> hidden_dim)      Sigma -> W^T Sigma W,  W in St(d, hidden_dim)
      -> ReEig(epsilon)
      -> [optional BatchNormSPD]
      -> LogEig -> Vech
      -> Linear(hidden_dim*(hidden_dim+1)/2, n_classes)

There is NO dropout and NO max-norm constraint on the head.  The model is a linear
classifier on LogEig-Vech coordinates of a single learned subspace; its capacity is
already small, and the DP analysis is cleaner without extra stochastic or projective
maps in the forward.  (EEGNet, being a CNN, keeps both -- they are part of the
published architecture there.)

STIEFEL CONSTRAINT.  The BiMap weight is an UNPARAMETRIZED Stiefel-valued parameter
(BiMap(parametrized=False)).  Orthonormality is enforced explicitly by projecting the
weight back onto the manifold with the polar factor uf after every optimiser step
(project_stiefel(), called by both the non-private and the DP training loops), and the
federated aggregation reads and writes the raw weight under the state-dict key
'bimap.weight'.  This keeps the geometry visible and makes the projavg / rlavg / retavg
write-back correct: the library's own parametrizations are not idempotent on orthonormal
input, so aggregating through them would corrupt the aggregated point.

CONVENTION (matching geometry/stiefel.py and yetanotherspdnet): the BiMap weight is
TALL, shape (d, hidden_dim), with hidden_dim <= d and W^T W = I.

Reference: https://github.com/Yet-Another-Research-Organisation/yetanotherspdnet
"""

from __future__ import annotations

import warnings
from typing import Optional

import torch
import torch.nn as nn

from geometry.stiefel import polar_projection

try:
    from yetanotherspdnet.nn import BiMap, LogEig, ReEig, Vech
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


if SPDNET_AVAILABLE:

    class SPDNet(nn.Module):
        """Single-block SPDNet: BiMap -> ReEig -> [BN] -> LogEig -> Vech -> Linear.

        Args:
            input_dim: dimension d of the input SPD matrices.
            n_classes: number of output classes.
            hidden_dim: BiMap output dimension (must be <= input_dim).
            use_batch_norm: use SPD batch norm, if available.  REJECTED under DP: its
                running Frechet mean would be updated on the private batch, which breaks
                the per-sample sensitivity (see privacy/dp_grad.assert_dp_safe_norm_layers).
            epsilon: ReEig eigenvalue threshold.
            seed: seed for a reproducible BiMap initialisation.
            trace_normalize: normalise the inputs to unit trace (scale invariance).
        """

        def __init__(
            self,
            input_dim: int,
            n_classes: int,
            hidden_dim: int = 16,
            use_batch_norm: bool = False,
            epsilon: float = 1e-4,
            seed: Optional[int] = 42,
            trace_normalize: bool = True,
        ):
            super().__init__()
            if hidden_dim > input_dim:
                raise ValueError(
                    f"hidden_dim ({hidden_dim}) must be <= input_dim ({input_dim}): "
                    "BiMap requires n_out <= n_in.")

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
                parametrized=False,                # raw Stiefel weight; see the module docstring
                dtype=torch.float32,
                generator=generator,
            )
            # The generator is only needed to initialise the weight.  Drop the reference
            # so the model stays deepcopy-able: torch._C.Generator is not picklable on
            # some torch versions, which would break FLClient.set_model's deepcopy.
            if getattr(self.bimap, "generator", None) is not None:
                self.bimap.generator = None

            self.reig = ReEig(eps=epsilon, dim=hidden_dim)
            self.batch_norm = (BatchNormSPD(n_features=hidden_dim)
                               if (use_batch_norm and BATCHNORM_AVAILABLE) else None)
            self.logeig = LogEig()
            self.vech = Vech()

            # Size the classifier from the ACTUAL flattened width rather than a hardcoded
            # formula.  After LogEig the matrix is symmetric, so Vech (half-vectorisation)
            # yields hidden_dim*(hidden_dim+1)/2 features, not hidden_dim**2.  Probing the
            # layers keeps the head correct for either vectorisation.  LogEig / ReEig / BN
            # are all dimension-preserving (SPD -> SPD), so only logeig + vech matter, and
            # BN is skipped so its running statistics are untouched at init.
            with torch.no_grad():
                probe = torch.eye(hidden_dim, dtype=torch.float32).unsqueeze(0)
                self.feature_dim = int(self.vech(self.logeig(probe)).shape[-1])
            self.classifier = nn.Linear(self.feature_dim, n_classes, dtype=torch.float32)

        @staticmethod
        def _f32(x: torch.Tensor) -> torch.Tensor:
            return x if x.dtype == torch.float32 else x.float()

        @torch.no_grad()
        def project_stiefel(self) -> None:
            """Re-project the BiMap weight onto the Stiefel manifold (polar factor).

            Called after every optimiser step by both training loops, since the weight is
            unparametrized.  Data-independent, so under DP it is post-processing of an
            already-private iterate and free in the budget.
            """
            W = self.bimap.weight
            W.data.copy_(polar_projection(W.data))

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
            return self.classifier(x)

    def create_spdnet(
        n_classes: int,
        n_channels: int,
        hidden_dim: Optional[int] = None,
        use_batch_norm: bool = False,
        epsilon: float = 1e-4,
        seed: Optional[int] = 42,
        trace_normalize: bool = True,
    ) -> "SPDNet":
        """Factory for the single-layer SPDNet.

        `hidden_dim` defaults to max(2, n_channels // 2) -- a single dimension reduction,
        always <= n_channels as BiMap requires.
        """
        if hidden_dim is None:
            hidden_dim = max(2, n_channels // 2)
            print(f"[SPDNet] hidden_dim not given; using {n_channels} -> {hidden_dim}")
        return SPDNet(
            input_dim=n_channels, n_classes=n_classes, hidden_dim=hidden_dim,
            use_batch_norm=use_batch_norm, epsilon=epsilon, seed=seed,
            trace_normalize=trace_normalize,
        )

    def fix_batch_norm_dtype(model: nn.Module, device: torch.device) -> None:
        """Force SPD batch-norm parameters and buffers to float32 on `device`."""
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
        raise ImportError("yetanotherspdnet is not installed.")

    def fix_batch_norm_dtype(*args, **kwargs):
        pass


if __name__ == "__main__":
    if not SPDNET_AVAILABLE:
        print("yetanotherspdnet unavailable")
        raise SystemExit

    model = create_spdnet(n_classes=4, n_channels=22, hidden_dim=11, seed=0)

    x = torch.randn(4, 22, 22)
    x = x @ x.transpose(-2, -1) + 0.1 * torch.eye(22)
    out = model(x)
    assert out.shape == (4, 4), out.shape

    # The aggregation reads and writes this key; it must exist and be tall.
    assert any(k.endswith("bimap.weight") for k in model.state_dict()), "missing bimap.weight"
    assert model.bimap.weight.shape == (22, 11), model.bimap.weight.shape

    # No dropout anywhere: the DP per-sample pass and the non-private pass must see the
    # same deterministic forward, and the DP-vs-nonDP gap must not contain a
    # regularisation component.
    assert not any(isinstance(m, nn.Dropout) for m in model.modules()), "SPDNet has dropout"

    # project_stiefel restores orthonormality after an off-manifold perturbation
    # (which is exactly what a fedavg round hands back to the clients).
    with torch.no_grad():
        model.bimap.weight.add_(0.1 * torch.randn_like(model.bimap.weight))
    model.project_stiefel()
    W = model.bimap.weight.detach()
    err = float(torch.norm(W.T @ W - torch.eye(W.shape[1])))
    assert err < 1e-4, err

    print(f"models/spdnet.py: ok (forward {tuple(out.shape)}, "
          f"post-projection orthogonality error {err:.2e})")