# file: tests/test_dp_grad.py
"""Tests for per-sample tangent clip + noise primitives (toy model, no SPDNet dep)."""
import math
import numpy as np
import torch
import torch.nn as nn
import pytest

from geometry.stiefel import tangent_projection, polar_projection
from federated.privacy.dp_grad import (
    federated_param_groups, tangent_noise, per_sample_fed_norms, privatized_fed_grads,
)


# --- toy model with a BiMap-named Stiefel weight, a BN, and a classifier -------
class ToyBiMap(nn.Module):
    def __init__(self, n, p):
        super().__init__()
        W, _ = torch.linalg.qr(torch.randn(n, p))
        self.weight = nn.Parameter(W)           # (n, p), column-orthonormal

    def forward(self, x):                        # (B, n) -> (B, p)
        return x @ self.weight


class ToyNet(nn.Module):
    def __init__(self, n=8, p=4, c=3):
        super().__init__()
        self.bimap = ToyBiMap(n, p)
        self.bn = nn.BatchNorm1d(p)
        self.classifier = nn.Linear(p, c)

    def forward(self, x):
        return self.classifier(self.bn(self.bimap(x)))


def _batch(n=8, B=16, c=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, n, generator=g)
    y = torch.randint(0, c, (B,), generator=g)
    return x, y


def test_partition_full_vs_bimap_only():
    m = ToyNet()
    full = {n for (n, _, _) in federated_param_groups(m, federate_classifier=True)}
    bimap_only = {n for (n, _, _) in federated_param_groups(m, federate_classifier=False)}
    assert "bimap.weight" in full and "classifier.weight" in full and "classifier.bias" in full
    assert all("bn." not in n for n in full)                      # BN always local
    assert bimap_only == {"bimap.weight"}                         # FC excluded
    # stiefel flag only on the BiMap weight
    flags = {n: st for (n, _, st) in federated_param_groups(m, True)}
    assert flags["bimap.weight"] and not flags["classifier.weight"]


def test_tangent_noise_is_tangent_for_stiefel():
    W, _ = torch.linalg.qr(torch.randn(8, 4))
    v = tangent_noise(W, sigma=1.0, is_stiefel=True,
                      generator=torch.Generator().manual_seed(1))
    # tangency: W^T v + v^T W = 0
    assert torch.norm(W.T @ v + v.T @ W) < 1e-5
    # euclidean param: noise returned untouched (identity projection)
    e = tangent_noise(torch.zeros(5), sigma=1.0, is_stiefel=False,
                      generator=torch.Generator().manual_seed(1))
    assert e.shape == (5,)


def test_sensitivity_substitution_bound():
    # Substituting one record changes the averaged clipped grad by <= 2C/B.
    m = ToyNet(); m.eval()
    crit = nn.CrossEntropyLoss()
    x, y = _batch(B=16)
    groups = federated_param_groups(m, federate_classifier=True)
    C, B = 0.5, x.shape[0]

    def flatten(d):
        return torch.cat([d[n].reshape(-1) for (n, _, _) in groups])

    g = privatized_fed_grads(m, x, y, crit, groups, C=C, sigma=0.0)
    # adversarial substitution of record 0 by a very different one
    x2 = x.clone(); y2 = y.clone()
    x2[0] = 10.0 * torch.randn(x.shape[1]); y2[0] = (int(y[0]) + 1) % 3
    g2 = privatized_fed_grads(m, x2, y2, crit, groups, C=C, sigma=0.0)
    change = torch.norm(flatten(g) - flatten(g2)).item()
    assert change <= 2 * C / B + 1e-5, f"sensitivity {change} exceeds 2C/B={2*C/B}"


def test_per_sample_norms_and_clip_scope():
    m = ToyNet(); m.eval()
    crit = nn.CrossEntropyLoss()
    x, y = _batch(B=12)
    groups = federated_param_groups(m, federate_classifier=False)   # bimap only
    norms = per_sample_fed_norms(m, x, y, crit, groups)
    assert len(norms) == 12 and all(n >= 0 for n in norms)
    # clip caps the JOINT per-sample tangent norm at C
    C = float(np.median(norms))
    # recompute clipped average and check no single contribution exceeds C in norm
    # (indirect: averaged clipped grad norm <= C)
    g = privatized_fed_grads(m, x, y, crit, groups, C=C, sigma=0.0)
    flat = torch.sqrt(sum((g[n] ** 2).sum() for (n, _, _) in groups))
    assert flat <= C + 1e-5


def test_noise_scale_on_average():
    # With clipping fixed, Var(g_tilde - g_bar) ~ sigma^2 on a Euclidean fed param.
    m = ToyNet(); m.eval()
    crit = nn.CrossEntropyLoss()
    x, y = _batch(B=8)
    groups = federated_param_groups(m, federate_classifier=True)
    C, sigma = 1e9, 0.3                                            # no clip, pure noise readout
    g0 = privatized_fed_grads(m, x, y, crit, groups, C=C, sigma=0.0)
    samples = []
    for s in range(200):
        gs = privatized_fed_grads(m, x, y, crit, groups, C=C, sigma=sigma,
                                  generator=torch.Generator().manual_seed(s))
        samples.append((gs["classifier.bias"] - g0["classifier.bias"]).numpy())
    emp_std = np.std(np.stack(samples))
    assert abs(emp_std - sigma) < 0.05                            # ~sigma on the average


def test_sigma0_Cinf_reduces_to_tangent_mean():
    # C=inf, sigma=0 -> plain tangent minibatch gradient of the federated params.
    m = ToyNet(); m.eval()
    crit = nn.CrossEntropyLoss()
    x, y = _batch(B=10)
    groups = federated_param_groups(m, federate_classifier=True)
    g = privatized_fed_grads(m, x, y, crit, groups, C=math.inf, sigma=0.0)
    # reference: mean over samples of per-sample tangent grads
    params = [p for (_, p, _) in groups]
    ref = [torch.zeros_like(p) for p in params]
    for i in range(x.shape[0]):
        gi = torch.autograd.grad(crit(m(x[i:i+1]), y[i:i+1]), params)
        for k, (_, p, st) in enumerate(groups):
            ref[k] += (tangent_projection(p.detach(), gi[k]) if st else gi[k])
    for k, (n, _, _) in enumerate(groups):
        assert torch.allclose(g[n], ref[k] / x.shape[0], atol=1e-6)


# --- DP local step + median-C (toy) -------------------------------------------
def test_dp_local_step_updates_local_and_federated():
    torch.manual_seed(0)
    m = ToyNet(); crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(m.parameters(), lr=0.1)
    from federated.privacy.dp_grad import dp_local_step
    x, y = _batch(B=12)
    groups = federated_param_groups(m, federate_classifier=False)   # bimap_only: FC local
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    loss = dp_local_step(m, opt, x, y, crit, groups, C=1.0, sigma=0.2,
                         generator=torch.Generator().manual_seed(3))
    after = {n: p.detach() for n, p in m.named_parameters()}
    assert math.isfinite(loss)
    # federated (bimap) moved; local (bn, classifier) also moved (ordinary step)
    assert not torch.allclose(before["bimap.weight"], after["bimap.weight"])
    assert not torch.allclose(before["bn.weight"], after["bn.weight"])
    assert not torch.allclose(before["classifier.weight"], after["classifier.weight"])
    # bimap weight stays (approx) column-orthonormal? ToyBiMap has no project_stiefel,
    # so only assert it changed; Stiefel re-projection is SPDNet's project_stiefel().


def test_estimate_global_clip_median_toy():
    from federated.privacy.clipping import estimate_global_clip_median

    class FakeClient:
        def __init__(self, n=8, B=16, c=3, seed=0):
            x, y = _batch(n=n, B=B, c=c, seed=seed)
            ds = torch.utils.data.TensorDataset(x, y)
            self.train_loader = torch.utils.data.DataLoader(ds, batch_size=B)
            self.val_loader = self.train_loader
            self.test_loader = self.train_loader

    m = ToyNet(); crit = nn.CrossEntropyLoss()
    clients = [FakeClient(seed=s) for s in range(3)]
    C_full = estimate_global_clip_median(clients, m, crit, torch.device("cpu"),
                                         federate_classifier=True, max_per_client=16)
    C_bimap = estimate_global_clip_median(clients, m, crit, torch.device("cpu"),
                                          federate_classifier=False, max_per_client=16)
    assert C_full > 0 and C_bimap > 0
    # excluding the FC head removes its (typically larger) gradient norm -> C smaller
    assert C_bimap <= C_full + 1e-6
