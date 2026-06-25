# file: tests/test_retavg_privacy_invariance.py
"""
The geometry-free reduction, exercised end to end: the realized DP budget must be
IDENTICAL across aggregation rules, because the aggregator enters only the
deterministic post-processing Psi, never the privacy of the gradient payload.
This is precisely what licenses dropping PriRFed's RetAvg in under our shared
accountant (Option B / shared-sigma) without changing the per-release budget.

Needs the real yetanotherspdnet (custom BiMap autograd) + the FL stack; synthetic
SPD matrices, no MOABB.  Mirrors test_dp_spdnet.py conventions.

Covers:
  * setup_dp returns the SAME (sigma, mu0, realized_eps) for fl_aggregation in
    {projavg, rlavg, retavg} at fixed (C, B, m_star, T, tau, target)
  * a DP round under retavg keeps the BiMap weight on the Stiefel manifold and
    produces finite metrics (the inverse-retraction aggregation is wired correctly)
  * the per-aggregation wall-clock is recorded in round metrics/history
"""
import math
import numpy as np
import torch
import pytest

pytest.importorskip("yetanotherspdnet",
                    reason="SPDNet tests need yetanotherspdnet (install editable from a pinned tag)")

from models.spdnet import create_spdnet, SPDNET_AVAILABLE
from federated.fl_config import FLConfig
from federated.privacy.dp_client import DPFLClient
from federated.privacy.orchestration import setup_dp
from federated.server import FLServer, _client_class
from utils.reproducibility import set_seed

CRIT = torch.nn.CrossEntropyLoss()
pytestmark = pytest.mark.skipif(not SPDNET_AVAILABLE, reason="SPDNet unavailable")


def _spd_splits(n=60, d=12, k=4, seed=0):
    rng = np.random.RandomState(seed)
    A = rng.randn(n, d, d).astype("float32")
    X = np.einsum("nij,nkj->nik", A, A) + 0.1 * np.eye(d, dtype="float32")[None]
    y = rng.randint(0, k, size=n).astype("int64")
    a, b = int(0.7 * n), int(0.85 * n)
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])


def _cfg(agg, **kw):
    c = FLConfig(experiment_name="t", run_name="t", dataset="synthetic", subjects=[],
                 data_type="spd", model_type="spdnet", batch_size=8, learning_rate=1e-3,
                 fl_rounds=2, fl_local_epochs=2, device="cpu", seed=0, data_split_seed=0,
                 spdnet_hidden_dim=6, spdnet_dropout=0.0, fl_aggregation=agg,
                 dp_enabled=True, dp_target_eps=5.0, dp_target_delta=1e-5,
                 dp_accountant_h=0.05)
    for kk, vv in kw.items():
        setattr(c, kk, vv)
    return c


def _build_clients(cfg, sizes=(56, 64, 48)):
    clients = []
    for cid, n in enumerate(sizes):
        c = DPFLClient(client_id=cid, subjects=[cid], dataset_name="synthetic",
                       config=cfg, device=torch.device("cpu"),
                       use_fedbn=True, use_local_fc=False)
        (Xtr, ytr), (Xv, yv), (Xte, yte) = _spd_splits(n=n, seed=cid)
        c.prepare_data_from_splits(Xtr, ytr, Xv, yv, Xte, yte, verbose=False)
        clients.append(c)
    return clients


def test_budget_invariant_across_aggregators():
    """sigma / mu0 / realized_eps identical for projavg, rlavg, retavg."""
    budgets = {}
    for agg in ("projavg", "rlavg", "retavg"):
        set_seed(0)
        cfg = _cfg(agg)
        clients = _build_clients(cfg)
        gm = create_spdnet(n_classes=4, n_channels=12, hidden_dim=6, seed=0, dropout=0.0)
        for c in clients:
            c.set_model(gm)
        budgets[agg] = setup_dp(cfg, clients, gm, CRIT, torch.device("cpu"), verbose=False)

    ref = budgets["projavg"]
    for agg in ("rlavg", "retavg"):
        assert budgets[agg]["sigma"] == pytest.approx(ref["sigma"], rel=1e-9), agg
        assert budgets[agg]["mu0"] == pytest.approx(ref["mu0"], rel=1e-9), agg
        assert budgets[agg]["realized_eps"] == pytest.approx(ref["realized_eps"], rel=1e-9), agg
        assert budgets[agg]["q"] == pytest.approx(ref["q"], rel=1e-9), agg
        assert budgets[agg]["n_steps"] == ref["n_steps"], agg


def test_retavg_dp_round_stays_on_stiefel_and_times():
    """A DP round under RetAvg: BiMap stays on Stiefel, metrics finite, agg timed."""
    set_seed(0)
    cfg = _cfg("retavg")
    clients = _build_clients(cfg)
    gm = create_spdnet(n_classes=4, n_channels=12, hidden_dim=6, seed=0, dropout=0.0)
    for c in clients:
        c.set_model(gm)
    assert _client_class(cfg) is DPFLClient

    budget = setup_dp(cfg, clients, gm, CRIT, torch.device("cpu"), verbose=False)
    assert budget["sigma"] > 0 and budget["realized_eps"] <= 5.0 + 1e-2

    server = FLServer(global_model=gm, config=cfg, device=torch.device("cpu"))
    for r in (1, 2):
        m = server.run_round(round_num=r, clients=clients, criterion=CRIT, verbose=False)
        assert math.isfinite(m["avg_val_acc"]) and math.isfinite(m["global_test_acc"])
        assert "agg_seconds" in m and m["agg_seconds"] >= 0.0      # timing recorded
    W = server.global_model.bimap.weight.detach()
    assert torch.norm(W.T @ W - torch.eye(W.shape[1])) < 1e-3     # on Stiefel post-RetAvg
    assert len(server.round_history["agg_seconds"]) == 2
