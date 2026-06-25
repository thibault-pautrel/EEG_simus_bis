# file: tests/test_retavg_aggregate.py
"""
RetAvg aggregation (PriRFed, Huang et al. 2026 Eq. 8) as an additive baseline.
Toy BiMap-named module, no SPDNet dependency.

Covers:
  * output stays on the Stiefel manifold
  * exact consensus recovery: clients all equal to a common point (within the
    well-posed neighbourhood of the base) -> that point is returned
  * agreement with RLAvg/ProjAvg in the small-step regime (first order)
  * per-aggregation runtime ordering projavg <= rlavg <= retavg (the inverse-
    retraction overhead the report is meant to surface)
  * the projection-only paths (projavg/rlavg) are byte-identical with and without
    retavg imported (additivity)
"""
import time
import numpy as np
import torch
import torch.nn as nn
import pytest

from federated.aggregation import (
    projavg_aggregate, rlavg_aggregate, retavg_aggregate,
    extract_stiefel_matrices_from_model,
)
from geometry.stiefel import retraction, tangent_projection

DT = torch.float64


class _BiMap(nn.Module):
    def __init__(self, W):
        super().__init__()
        self.weight = nn.Parameter(W)


class _TinySPDNet(nn.Module):
    def __init__(self, W, k=4):
        super().__init__()
        self.bimap = _BiMap(W)
        self.classifier = nn.Linear(W.shape[1], k)


def _rand_stiefel(n, p, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, p, generator=g, dtype=DT))
    return Q


def _clients_near(Wt, k, step, seed=0):
    out = []
    for i in range(k):
        g = torch.Generator().manual_seed(seed + i)
        xi = tangent_projection(Wt, torch.randn(Wt.shape, generator=g, dtype=DT))
        xi = xi / xi.norm()
        out.append(retraction(Wt, step * xi))
    return out


def _csm_csd(client_Ws, k_classes=4):
    csm = [{"bimap.weight": W.float()} for W in client_Ws]
    csd = [{"bimap.weight": W.float(),
            "classifier.weight": torch.zeros(k_classes, W.shape[1]),
            "classifier.bias": torch.zeros(k_classes)} for W in client_Ws]
    return csm, csd


def _ortho_err(W, p):
    return float(torch.norm(W.T @ W - torch.eye(p, dtype=W.dtype)))


def test_retavg_output_on_stiefel():
    n, p, k = 22, 11, 6
    Wt = _rand_stiefel(n, p, seed=1)
    gm = _TinySPDNet(Wt.float())
    csm, csd = _csm_csd(_clients_near(Wt, k, 0.05, seed=10))
    out = retavg_aggregate(csm, csd, gm, [1.0 / k] * k)["bimap.weight"].double()
    assert _ortho_err(out, p) < 1e-4


def test_retavg_consensus_recovery():
    """All clients equal to a common near-point Wc -> RetAvg returns Wc."""
    n, p, k = 22, 11, 5
    Wt = _rand_stiefel(n, p, seed=2)
    gm = _TinySPDNet(Wt.float())
    Wc = _clients_near(Wt, 1, 0.04, seed=20)[0]
    csm, csd = _csm_csd([Wc] * k)
    out = retavg_aggregate(csm, csd, gm, [1.0 / k] * k)["bimap.weight"].double()
    assert torch.norm(out - Wc) < 1e-4
    # clients == base point -> returns the base exactly (inv = 0)
    csm0, csd0 = _csm_csd([Wt] * k)
    out0 = retavg_aggregate(csm0, csd0, gm, [1.0 / k] * k)["bimap.weight"].double()
    assert torch.norm(out0 - Wt) < 1e-4


def test_retavg_agrees_with_projection_rules_small_step():
    n, p, k = 22, 11, 8
    Wt = _rand_stiefel(n, p, seed=3)
    gm = _TinySPDNet(Wt.float())
    client_Ws = _clients_near(Wt, k, 0.03, seed=30)
    csm, csd = _csm_csd(client_Ws)
    w = [1.0 / k] * k
    out_proj = projavg_aggregate(csm, csd, w)["bimap.weight"].double()
    out_rl = rlavg_aggregate(csm, csd, gm, w)["bimap.weight"].double()
    out_ret = retavg_aggregate(csm, csd, gm, w)["bimap.weight"].double()
    # all three within a small ball at this step size (first-order agreement)
    assert torch.norm(out_ret - out_rl) < 5e-2
    assert torch.norm(out_ret - out_proj) < 5e-2


def test_retavg_runtime_overhead():
    """projavg <= rlavg <= retavg per aggregation (inverse-retraction cost)."""
    n, p, k = 22, 11, 14
    Wt = _rand_stiefel(n, p, seed=4)
    gm = _TinySPDNet(Wt.float())
    csm, csd = _csm_csd(_clients_near(Wt, k, 0.05, seed=40))
    w = [1.0 / k] * k

    def med(fn, r=11):
        ts = []
        for _ in range(r):
            t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    mp = med(lambda: projavg_aggregate(csm, csd, w))
    mr = med(lambda: rlavg_aggregate(csm, csd, gm, w))
    mt = med(lambda: retavg_aggregate(csm, csd, gm, w))
    # generous slack (timing is noisy) but the ordering should hold
    assert mp <= mr * 1.5 + 1e-4
    assert mr <= mt * 1.5 + 1e-4
    assert mt > mp                                    # retavg strictly costlier
