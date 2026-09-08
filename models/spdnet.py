# file: models/spdnet.py
"""
SPDNet for EEG motor-imagery and synthetic-SPD classification, with configurable depth.

Architecture (L blocks):

    SPD input (d x d)
      -> [trace-normalise]
      -> BiMap(d -> h_1)   Sigma -> W^T Sigma W,  W in St(d, h_1)
      -> ReEig(eps_1)
      -> BiMap(h_1 -> h_2) -> ReEig(eps_2) -> ...          (L >= 2 only)
      -> [optional BatchNormSPD]
      -> LogEig -> Vech
      -> Linear(h_L*(h_L+1)/2, n_classes)

WHY THE THRESHOLDS MUST INCREASE WITH DEPTH.  ReEig is sigma(x) = max(eps, x), i.e. the
identity on [eps, inf), and its image lies in that same interval.  After block 1 every
eigenvalue is >= eps_1, and Poincare's separation theorem says a congruence by a
SEMI-ORTHOGONAL matrix cannot leave the spectral interval: the eigenvalues of
W_2^T X^1 W_2 stay within [lambda_min(X^1), lambda_max(X^1)], hence still >= eps_1.  So
if eps_2 <= eps_1 the second ReEig is the identity, the composition collapses to
W~^T g_{eps_1}(W_1^T X W_1) W~ with W~ = W_1 W_2, and depth buys nothing whatever the
number of blocks (Oswald & Massart, arXiv:2606.02490, Prop. 2 and Cor. 2).

    eps_2 > eps_1 is NECESSARY for depth to add expressivity -- and not sufficient:
    eigenvalues must actually FALL in [eps_1, eps_2) for the nonlinearity to bite.

With unit-trace inputs the eigenvalues sum to 1, so at h = 16 a typical eigenvalue is
around 0.06 while the default eps is 1e-4: the ReEig almost certainly clips nothing at
all.  `track_clipping` measures exactly that -- see reeig_activity() -- so the question
can be settled by measurement rather than argument.  A validate_epsilons() check refuses
a non-increasing schedule outright.

NAMING AND BACKWARD COMPATIBILITY.  Block 1 keeps the flat names `bimap` and `reig`, so a
depth-1 model has EXACTLY the state dict of the previous single-block version and old
checkpoints still load.  Later blocks are `bimap_2`, `reig_2`, ...  Every BiMap key
contains 'bimap', which is what federated/aggregation.py matches on, so all blocks are
aggregated on the Stiefel manifold.

There is NO dropout and NO max-norm constraint on the head.

STIEFEL CONSTRAINT.  BiMap weights are UNPARAMETRIZED Stiefel-valued parameters
(BiMap(parametrized=False)).  Orthonormality is enforced explicitly by projecting each
weight back with the polar factor after every optimiser step (project_stiefel(), called
by both training loops).  The library's own parametrizations are not idempotent on
orthonormal input, so aggregating through them would corrupt the aggregated point.

CONVENTION (matching geometry/stiefel.py and yetanotherspdnet): a BiMap weight is TALL,
shape (n_in, n_out) with n_out <= n_in and W^T W = I.

Reference: https://github.com/Yet-Another-Research-Organisation/yetanotherspdnet
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence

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


def parse_int_list(spec, default=None) -> Optional[List[int]]:
    """'16,8' or [16, 8] -> [16, 8]; empty or None -> `default`."""
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return default
    if isinstance(spec, str):
        return [int(float(v)) for v in spec.replace(";", ",").split(",") if v.strip()]
    return [int(v) for v in spec]


def parse_float_list(spec, default=None) -> Optional[List[float]]:
    """'1e-4,1e-2' or [1e-4, 1e-2] -> [1e-4, 1e-2]; empty or None -> `default`."""
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return default
    if isinstance(spec, str):
        return [float(v) for v in spec.replace(";", ",").split(",") if v.strip()]
    return [float(v) for v in spec]


def validate_epsilons(epsilons: Sequence[float], strict: bool = True) -> None:
    """Refuse a ReEig schedule that cannot add expressivity.

    With semi-orthogonal weights the spectrum after block l is contained in the spectrum
    before it, so a threshold that does not strictly exceed the previous one leaves the
    nonlinearity acting as the identity and the whole stack collapses to one block.
    """
    for i in range(1, len(epsilons)):
        if epsilons[i] <= epsilons[i - 1]:
            msg = (f"ReEig thresholds must strictly increase: eps_{i+1}="
                   f"{epsilons[i]:g} <= eps_{i}={epsilons[i-1]:g}. With semi-orthogonal "
                   "BiMap weights every eigenvalue after block %d is already >= %g "
                   "(Poincare separation), so this ReEig is the identity and the stack "
                   "collapses to a single block." % (i, epsilons[i - 1]))
            if strict:
                raise ValueError(msg)
            warnings.warn(msg)


if SPDNET_AVAILABLE:

    class SPDNet(nn.Module):
        """SPDNet with L blocks: (BiMap -> ReEig) x L -> [BN] -> LogEig -> Vech -> Linear.

        Args:
            input_dim: dimension d of the input SPD matrices.
            n_classes: number of output classes.
            hidden_dims: BiMap output dimension per block, non-increasing and all
                <= input_dim.  A single int is accepted for the depth-1 case.
            epsilons: ReEig threshold per block.  MUST strictly increase (see the module
                docstring); a scalar is broadcast, which is only valid at depth 1.
            use_batch_norm: SPD batch norm, if available.  REJECTED under DP: its running
                Frechet mean would be updated on the private batch, breaking the
                per-sample sensitivity (privacy/dp_grad.assert_dp_safe_norm_layers).
            seed: seed for a reproducible BiMap initialisation.
            trace_normalize: normalise the inputs to unit trace (scale invariance).
            track_clipping: record how much each ReEig actually changes its input, to
                check whether the nonlinearity does anything at all.  Off by default: it
                costs a Frobenius norm per block per forward.
            strict_epsilons: raise rather than warn on a non-increasing schedule.
        """

        def __init__(
            self,
            input_dim: int,
            n_classes: int,
            hidden_dims=16,
            use_batch_norm: bool = False,
            epsilons=1e-4,
            seed: Optional[int] = 42,
            trace_normalize: bool = True,
            track_clipping: bool = False,
            strict_epsilons: bool = True,
        ):
            super().__init__()

            dims = [hidden_dims] if isinstance(hidden_dims, int) else list(hidden_dims)
            if not dims:
                raise ValueError("hidden_dims must contain at least one block")
            eps = ([float(epsilons)] * len(dims) if isinstance(epsilons, (int, float))
                   else [float(e) for e in epsilons])
            if len(eps) != len(dims):
                raise ValueError(
                    f"epsilons has {len(eps)} entries for {len(dims)} blocks")

            prev = input_dim
            for i, h in enumerate(dims):
                if h > prev:
                    raise ValueError(
                        f"hidden_dims must be non-increasing and <= input_dim: block "
                        f"{i+1} maps {prev} -> {h}, but BiMap requires n_out <= n_in.")
                prev = h
            validate_epsilons(eps, strict=strict_epsilons)

            self.input_dim = input_dim
            self.n_classes = n_classes
            self.hidden_dims = dims
            self.hidden_dim = dims[-1]          # kept for callers that read it
            self.epsilons = eps
            self.epsilon = eps[0]               # kept for callers that read it
            self.depth = len(dims)
            self.seed = seed
            self.trace_normalize = trace_normalize
            self.track_clipping = track_clipping
            self._clip_activity: List[float] = [0.0] * self.depth
            self._clip_calls = 0

            if use_batch_norm and not BATCHNORM_AVAILABLE:
                warnings.warn("BatchNormSPDMean requested but unavailable; disabling.")
                use_batch_norm = False

            generator = None
            if seed is not None:
                generator = torch.Generator()
                generator.manual_seed(seed)

            # Block 1 keeps the flat names, so a depth-1 model is state-dict identical to
            # the previous single-block version and old checkpoints still load.
            n_in = input_dim
            for i, h in enumerate(dims):
                suffix = "" if i == 0 else f"_{i+1}"
                bimap = BiMap(n_in=n_in, n_out=h, parametrized=False,
                              dtype=torch.float32, generator=generator)
                # Drop the generator reference: torch._C.Generator is not picklable on
                # some torch versions, which would break FLClient.set_model's deepcopy.
                if getattr(bimap, "generator", None) is not None:
                    bimap.generator = None
                setattr(self, f"bimap{suffix}", bimap)
                setattr(self, f"reig{suffix}", ReEig(eps=eps[i], dim=h))
                n_in = h

            self.batch_norm = (BatchNormSPD(n_features=dims[-1])
                               if (use_batch_norm and BATCHNORM_AVAILABLE) else None)
            self.logeig = LogEig()
            self.vech = Vech()

            # Size the classifier from the ACTUAL flattened width rather than a formula.
            # After LogEig the matrix is symmetric, so Vech yields h(h+1)/2 features, not
            # h**2.  LogEig / ReEig / BN are dimension-preserving, so only logeig + vech
            # matter, and BN is skipped so its running statistics are untouched at init.
            with torch.no_grad():
                probe = torch.eye(dims[-1], dtype=torch.float32).unsqueeze(0)
                self.feature_dim = int(self.vech(self.logeig(probe)).shape[-1])
            self.classifier = nn.Linear(self.feature_dim, n_classes, dtype=torch.float32)

        # ---- block access ---------------------------------------------------
        def _block(self, i: int):
            suffix = "" if i == 0 else f"_{i+1}"
            return getattr(self, f"bimap{suffix}"), getattr(self, f"reig{suffix}")

        def bimaps(self) -> List[nn.Module]:
            return [self._block(i)[0] for i in range(self.depth)]

        @staticmethod
        def _f32(x: torch.Tensor) -> torch.Tensor:
            return x if x.dtype == torch.float32 else x.float()

        @torch.no_grad()
        def project_stiefel(self) -> None:
            """Re-project EVERY BiMap weight onto the Stiefel manifold (polar factor).

            Called after each optimiser step by both training loops, since the weights are
            unparametrized.  Data-independent, so under DP it is post-processing of an
            already-private iterate and free in the budget.
            """
            for bimap in self.bimaps():
                bimap.weight.data.copy_(polar_projection(bimap.weight.data))

        # ---- diagnostics ----------------------------------------------------
        def reset_clip_stats(self) -> None:
            self._clip_activity = [0.0] * self.depth
            self._clip_calls = 0

        def reeig_activity(self) -> List[float]:
            """Mean relative change ||ReEig(X) - X||_F / ||X||_F per block.

            EXACTLY ZERO means the ReEig of that block is the identity on the data, so the
            block adds no nonlinearity and, by the collapse argument in the module
            docstring, contributes nothing beyond a congruence.  Requires
            track_clipping=True.
            """
            if not self._clip_calls:
                return [float("nan")] * self.depth
            return [a / self._clip_calls for a in self._clip_activity]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self._f32(x)
            if self.trace_normalize:
                trace = x.diagonal(dim1=-2, dim2=-1).sum(-1).clamp(min=1e-8)
                x = x / trace.unsqueeze(-1).unsqueeze(-1)

            for i in range(self.depth):
                bimap, reig = self._block(i)
                x = self._f32(bimap(x))
                if self.track_clipping:
                    before = x
                    x = self._f32(reig(x))
                    with torch.no_grad():
                        num = torch.norm(x - before)
                        den = torch.norm(before).clamp(min=1e-12)
                        self._clip_activity[i] += float(num / den)
                else:
                    x = self._f32(reig(x))
            if self.track_clipping:
                self._clip_calls += 1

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
        hidden_dims=None,
        epsilons=None,
        track_clipping: bool = False,
        strict_epsilons: bool = True,
    ) -> "SPDNet":
        """Factory.  `hidden_dims`/`epsilons` (lists) override `hidden_dim`/`epsilon`.

        The scalar arguments are kept so existing callers and get_model_params() keep
        working unchanged; passing the lists is what selects a deeper model.
        `hidden_dim` defaults to max(2, n_channels // 2).
        """
        dims = parse_int_list(hidden_dims, None)
        if dims is None:
            if hidden_dim is None:
                hidden_dim = max(2, n_channels // 2)
                print(f"[SPDNet] hidden_dim not given; using {n_channels} -> {hidden_dim}")
            dims = [int(hidden_dim)]

        eps = parse_float_list(epsilons, None)
        if eps is None:
            eps = [float(epsilon)] * len(dims)
        if len(eps) == 1 and len(dims) > 1:
            raise ValueError(
                f"{len(dims)} blocks but a single ReEig threshold: with semi-orthogonal "
                "weights the later ReEig layers would be the identity and depth would "
                "buy nothing. Pass one strictly increasing threshold per block.")

        return SPDNet(
            input_dim=n_channels, n_classes=n_classes, hidden_dims=dims,
            use_batch_norm=use_batch_norm, epsilons=eps, seed=seed,
            trace_normalize=trace_normalize, track_clipping=track_clipping,
            strict_epsilons=strict_epsilons,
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

    x = torch.randn(4, 22, 22)
    x = x @ x.transpose(-2, -1) + 0.1 * torch.eye(22)

    # ---- depth 1: state dict IDENTICAL to the previous single-block version ----
    model = create_spdnet(n_classes=4, n_channels=22, hidden_dim=11, seed=0)
    assert model.depth == 1 and model.hidden_dim == 11
    assert set(model.state_dict()) == {
        "bimap.weight", "classifier.weight", "classifier.bias"}, set(model.state_dict())
    assert model.bimap.weight.shape == (22, 11), model.bimap.weight.shape
    assert model(x).shape == (4, 4)

    # ---- depth 2 ----
    deep = create_spdnet(n_classes=4, n_channels=22, hidden_dims=[16, 8],
                         epsilons=[1e-4, 1e-2], seed=0, track_clipping=True)
    assert deep.depth == 2
    keys = set(deep.state_dict())
    assert {"bimap.weight", "bimap_2.weight"} <= keys, keys
    assert deep.bimap.weight.shape == (22, 16) and deep.bimap_2.weight.shape == (16, 8)
    assert deep(x).shape == (4, 4)

    # Every BiMap must be visible to the aggregation, which matches on 'bimap'.
    stiefel = [k for k in keys if "bimap" in k.lower() and k.endswith(".weight")]
    assert len(stiefel) == 2, stiefel

    # project_stiefel restores orthonormality on EVERY block after an off-manifold
    # perturbation (which is what a fedavg round hands back to the clients).
    with torch.no_grad():
        for b in deep.bimaps():
            b.weight.add_(0.1 * torch.randn_like(b.weight))
    deep.project_stiefel()
    for b in deep.bimaps():
        W = b.weight.detach()
        err = float(torch.norm(W.T @ W - torch.eye(W.shape[1])))
        assert err < 1e-4, err

    # ---- a non-increasing schedule must be refused ----
    for bad in ([1e-2, 1e-2], [1e-2, 1e-4]):
        try:
            create_spdnet(n_classes=4, n_channels=22, hidden_dims=[16, 8], epsilons=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"non-increasing epsilons accepted: {bad}")

    # ---- and so must a deep model with a single threshold ----
    try:
        create_spdnet(n_classes=4, n_channels=22, hidden_dims=[16, 8], epsilon=1e-4)
    except ValueError:
        pass
    else:
        raise AssertionError("depth > 1 accepted with one epsilon")

    # No dropout anywhere: the DP per-sample pass and the non-private pass must see the
    # same deterministic forward.
    assert not any(isinstance(m, nn.Dropout) for m in deep.modules()), "SPDNet has dropout"

    act = deep.reeig_activity()
    print(f"models/spdnet.py: ok (depth-1 keys unchanged, depth-2 forward ok, "
          f"ReEig relative activity per block = "
          f"{['%.3g' % a for a in act]})")
    if act[0] == 0.0:
        print("  NOTE: block 1 ReEig changed nothing on this input -- with unit-trace "
              "data the eigenvalues sit far above eps, so the nonlinearity is inert.")
