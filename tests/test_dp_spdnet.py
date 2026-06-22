# file: tests/test_dp_spdnet.py
"""
SPDNet DP-path tests — the pieces that need the real yetanotherspdnet library
(and therefore could not run in the torch-free / EEGNet-only sandbox).

No MOABB needed: synthetic SPD matrices are fed through data_type='spd'
(SPDMatrixDataset passthrough), so these run anywhere yetanotherspdnet is
installed. Covers:
  * per-sample autograd.grad THROUGH the custom BiMap/ReEig/LogEig/Vech backward
  * privatized BiMap gradient is finite and tangent to the Stiefel manifold
  * dp_local_step keeps the BiMap weight on the Stiefel manifold (project_stiefel)
  * federated-parameter partition (full vs bimap_only)
  * sigma=0 & C=inf reproduces the non-private FLClient bit-for-bit on SPDNet
  * full federated DP pipeline (dispatch -> setup_dp -> noisy projavg -> eval)
"""
import math
import numpy as np
import torch
import pytest

pytest.importorskip("yetanotherspdnet",
                    reason="SPDNet tests need yetanotherspdnet (install editable from a pinned tag)")

from models.spdnet import create_spdnet, SPDNET_AVAILABLE
from federated.fl_config import FLConfig
from federated.client import FLClient
from federated.privacy.dp_client import DPFLClient
from federated.privacy.dp_grad import (
    federated_param_groups, per_sample_fed_norms, privatized_fed_grads, dp_local_step,
)
from utils.reproducibility import set_seed

CRIT = torch.nn.CrossEntropyLoss()
pytestmark = pytest.mark.skipif(not SPDNET_AVAILABLE, reason="SPDNet unavailable")


def _spd(n, d=12, k=4, seed=0):
    rng = np.random.RandomState(seed)
    A = rng.randn(n, d, d).astype("float32")
    X = np.einsum("nij,nkj->nik", A, A) + 0.1 * np.eye(d, dtype="float32")[None]
    y = rng.randint(0, k, size=n).astype("int64")
    return X, y


def _spd_splits(n=60, d=12, k=4, seed=0):
    X, y = _spd(n, d, k, seed)
    a, b = int(0.7 * n), int(0.85 * n)
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])


def _model(d=12, hidden=6, k=4, seed=0):
    return create_spdnet(n_classes=k, n_channels=d, hidden_dim=hidden, seed=seed, dropout=0.0)


def _cfg(**kw):
    c = FLConfig(experiment_name="t", run_name="t", dataset="synthetic", subjects=[],
                 data_type="spd", model_type="spdnet", batch_size=8, learning_rate=1e-3,
                 fl_rounds=1, fl_local_epochs=2, device="cpu", seed=0, data_split_seed=0,
                 spdnet_hidden_dim=6, spdnet_dropout=0.0)
    for kk, vv in kw.items():
        setattr(c, kk, vv)
    return c


def _client(cls, cfg, splits, d=12):
    (Xtr, ytr), (Xv, yv), (Xte, yte) = splits
    c = cls(client_id=0, subjects=[0], dataset_name="synthetic", config=cfg,
            device=torch.device("cpu"), use_fedbn=True, use_local_fc=False)
    c.prepare_data_from_splits(Xtr, ytr, Xv, yv, Xte, yte, verbose=False)
    return c


# --------------------------------------------------------------------------- #
def test_spdnet_partition():
    m = _model()
    full = {n: st for (n, _, st) in federated_param_groups(m, federate_classifier=True)}
    bonly = {n for (n, _, _) in federated_param_groups(m, federate_classifier=False)}
    assert full.get("bimap.weight") is True                  # BiMap is Stiefel
    assert full.get("classifier.weight") is False            # FC is Euclidean
    assert bonly == {"bimap.weight"}                          # bimap_only excludes FC


def test_spdnet_per_sample_autograd_through_custom_ops():
    """autograd.grad per sample must compose with BiMap/ReEig/LogEig custom backward."""
    m = _model(); m.eval()
    X, y = _spd(8)
    x = torch.from_numpy(X); yt = torch.from_numpy(y)
    groups = federated_param_groups(m, federate_classifier=False)
    norms = per_sample_fed_norms(m, x, yt, CRIT, groups)
    assert len(norms) == 8 and all(math.isfinite(n) and n >= 0 for n in norms)


def test_spdnet_privatized_grad_is_tangent():
    m = _model(); m.eval()
    X, y = _spd(8)
    groups = federated_param_groups(m, federate_classifier=False)
    gt = privatized_fed_grads(m, torch.from_numpy(X), torch.from_numpy(y), CRIT,
                              groups, C=1.0, sigma=0.5,
                              generator=torch.Generator().manual_seed(1))
    W = m.bimap.weight.detach(); g = gt["bimap.weight"]
    assert torch.isfinite(g).all()
    assert torch.norm(W.T @ g + g.T @ W) < 1e-4              # tangent: W^T g + g^T W = 0


def test_spdnet_dp_step_stays_on_stiefel():
    m = _model()
    X, y = _spd(8)
    groups = federated_param_groups(m, federate_classifier=False)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss = dp_local_step(m, opt, torch.from_numpy(X), torch.from_numpy(y), CRIT,
                         groups, C=1.0, sigma=0.5,
                         generator=torch.Generator().manual_seed(2), apply_constraints=True)
    W = m.bimap.weight.detach()
    assert math.isfinite(loss)
    assert torch.norm(W.T @ W - torch.eye(W.shape[1])) < 1e-4   # project_stiefel held


def test_spdnet_sigma0_Cinf_bit_for_bit():
    """DP path with sigma=0 & C=inf must equal non-private FLClient exactly (SPDNet)."""
    splits = _spd_splits()

    set_seed(0); m0 = _model(seed=0)
    c0 = _client(FLClient, _cfg(), splits); c0.set_model(m0)
    set_seed(123)
    sd0, _ = c0.train_local(2, CRIT, 1e-3, is_spdnet=True)

    set_seed(0); m1 = _model(seed=0)
    c1 = _client(DPFLClient, _cfg(dp_enabled=True, dp_clip_C=math.inf, dp_sigma=0.0), splits)
    c1.set_model(m1)
    set_seed(123)
    sd1, _ = c1.train_local(2, CRIT, 1e-3, is_spdnet=True)

    assert set(sd0) == set(sd1)
    for k in sd0:
        assert torch.equal(sd0[k], sd1[k]), f"mismatch at {k}"


def test_spdnet_federated_dp_pipeline():
    """Full pipeline on SPDNet: DP dispatch -> setup_dp -> noisy projavg -> eval."""
    from federated.privacy.orchestration import setup_dp
    from federated.server import FLServer, _client_class

    set_seed(0)
    cfg = _cfg(fl_rounds=2, fl_local_epochs=2, fl_aggregation="projavg",
               dp_enabled=True, dp_target_eps=5.0, dp_target_delta=1e-5,
               dp_accountant_h=0.05)
    assert _client_class(cfg) is DPFLClient

    clients = []
    for cid, n in enumerate([56, 64, 48]):
        c = DPFLClient(client_id=cid, subjects=[cid], dataset_name="synthetic",
                       config=cfg, device=torch.device("cpu"),
                       use_fedbn=True, use_local_fc=False)
        (Xtr, ytr), (Xv, yv), (Xte, yte) = _spd_splits(n=n, seed=cid)
        c.prepare_data_from_splits(Xtr, ytr, Xv, yv, Xte, yte, verbose=False)
        clients.append(c)

    gm = _model(seed=0); gm.to("cpu")
    for c in clients:
        c.set_model(gm)

    budget = setup_dp(cfg, clients, gm, CRIT, torch.device("cpu"), verbose=False)
    assert 0 < budget["m_star"] <= budget["m_max"]           # smallest <= largest train size
    assert budget["sigma"] > 0 and budget["realized_eps"] <= 5.0 + 1e-2
    assert cfg.dp_sigma > 0 and math.isfinite(cfg.dp_clip_C)

    server = FLServer(global_model=gm, config=cfg, device=torch.device("cpu"))
    for r in (1, 2):
        m = server.run_round(round_num=r, clients=clients, criterion=CRIT, verbose=False)
        assert math.isfinite(m["avg_val_acc"]) and math.isfinite(m["global_test_acc"])
    # BiMap weight stayed on the Stiefel manifold through noisy aggregation
    W = server.global_model.bimap.weight.detach()
    assert torch.norm(W.T @ W - torch.eye(W.shape[1])) < 1e-3
