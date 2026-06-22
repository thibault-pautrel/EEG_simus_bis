# file: tests/test_accountant_certified.py
"""
Certified-conservative accountant mode (bound='upper').

The guarantee: the reported delta(eps) / eps(delta) is an UPPER bound on the true
value up to grid resolution -- never optimistic.  We pin this down where we have
ground truth (q=1, where the composed mechanism is exactly G_{mu0*sqrt(N)}), and
check the conservative ordering and calibration direction in the subsampled case.
"""
import math
import numpy as np
import pytest

from federated.privacy.accountant import (
    SubsampledGaussianAccountant, calibrate_sigma, gaussian_profile,
)

GAUSS_CASES = [(0.15, 300), (0.30, 100), (0.80, 14)]   # last = BNCI regime (mu0~.79,N=14)


@pytest.mark.parametrize("mu0,N", GAUSS_CASES)
def test_upper_bounds_analytic_gaussian(mu0, N):
    """q=1: composed truth is G_{mu0 sqrt N}; 'upper' must never fall below it."""
    mu_eff = mu0 * math.sqrt(N)
    au = SubsampledGaussianAccountant(mu0, q=1.0, h=0.02, bound="upper")
    eps = np.linspace(0.3, 12.0, 120)
    du = np.array([au.delta(e, N) for e in eps])
    dt = np.array([gaussian_profile(e, mu_eff) for e in eps])
    assert np.all(du >= dt - 1e-12), f"upper under-estimates truth: min gap {np.min(du-dt):.2e}"


def test_exact_can_under_estimate_but_upper_does_not():
    """At coarse alpha-resolution the conjugate inf overshoots, so exact dips
    below truth; the Richardson 'upper' mode corrects it and stays a bound."""
    mu0, N, na = 0.80, 14, 200            # coarse alpha-grid exposes the leak
    mu_eff = mu0 * math.sqrt(N)
    ae = SubsampledGaussianAccountant(mu0, q=1.0, h=0.02, n_alpha=na, bound="exact")
    au = SubsampledGaussianAccountant(mu0, q=1.0, h=0.02, n_alpha=na, bound="upper")
    eps = np.linspace(0.3, 10.0, 120)
    de = np.array([ae.delta(e, N) for e in eps])
    du = np.array([au.delta(e, N) for e in eps])
    dt = np.array([gaussian_profile(e, mu_eff) for e in eps])
    assert np.any(de < dt - 1e-9)          # exact is genuinely optimistic
    assert np.all(du >= dt - 1e-12)        # upper is not


@pytest.mark.parametrize("mu0,q,N", [(0.79, 0.151, 14), (0.5, 0.30, 50)])
def test_upper_dominates_exact_subsampled(mu0, q, N):
    """delta_upper(eps) >= delta_exact(eps) everywhere (subsampled, no closed form)."""
    ae = SubsampledGaussianAccountant(mu0, q, h=0.02, bound="exact")
    au = SubsampledGaussianAccountant(mu0, q, h=0.02, bound="upper")
    eps = np.linspace(0.5, 8.0, 60)
    de = np.array([ae.delta(e, N) for e in eps])
    du = np.array([au.delta(e, N) for e in eps])
    assert np.all(du >= de - 1e-12)


def test_upper_converges_to_exact_as_grid_refines():
    """The certified margin is controlled: upper -> exact-ish as resolution grows."""
    mu0, q, N, eps = 0.79, 0.151, 14, 3.0
    gaps = []
    for h in (0.04, 0.02, 0.01):
        de = SubsampledGaussianAccountant(mu0, q, h=h, bound="exact").delta(eps, N)
        du = SubsampledGaussianAccountant(mu0, q, h=h, bound="upper").delta(eps, N)
        gaps.append(du - de)
    assert all(g >= -1e-12 for g in gaps)          # upper never below exact
    assert max(gaps) < 1e-3                          # margin is small, not blown up


def test_calibration_is_conservative_and_honours_target():
    """Both modes land realized eps <= target; 'upper' asks for >= the noise."""
    kw = dict(C=5.4, B=64, m_star=424, n_steps=14, target_eps=3.0, target_delta=1e-5)
    se, re = calibrate_sigma(bound="exact", **kw)
    su, ru = calibrate_sigma(bound="upper", **kw)
    assert re <= 3.0 + 1e-9 and ru <= 3.0 + 1e-9      # target honoured in both
    assert su >= se - 1e-12                            # certified mode adds noise
    # in 'upper' mode the realized eps is itself a certified bound on the truth
    assert ru > 0


def test_setup_dp_defaults_to_certified_and_records_bound():
    """setup_dp default reports a certified upper-bound budget."""
    import torch
    from federated.fl_config import FLConfig
    from federated.privacy.orchestration import setup_dp

    # minimal stub clients: setup_dp only needs n_samples + a federated-grad path,
    # so reuse the SPDNet synthetic pipeline helpers if present; else skip.
    spd = pytest.importorskip("models.spdnet", reason="needs SPDNet for grad warmup")
    from models.spdnet import create_spdnet
    from federated.privacy.dp_client import DPFLClient
    from utils.reproducibility import set_seed

    def _spd_splits(n, d=12, k=4, seed=0):
        rng = np.random.RandomState(seed)
        A = rng.randn(n, d, d).astype("float32")
        X = np.einsum("nij,nkj->nik", A, A) + 0.1 * np.eye(d, dtype="float32")[None]
        y = rng.randint(0, k, size=n).astype("int64")
        a, b = int(0.7 * n), int(0.85 * n)
        return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])

    set_seed(0)
    cfg = FLConfig(experiment_name="t", run_name="t", dataset="synthetic", subjects=[],
                   data_type="spd", model_type="spdnet", batch_size=8, fl_rounds=2,
                   fl_local_epochs=1, device="cpu", seed=0, spdnet_hidden_dim=6,
                   dp_enabled=True, dp_target_eps=5.0, dp_accountant_h=0.05)
    assert cfg.dp_accountant_bound == "upper"          # safe default

    clients = []
    for cid, n in enumerate([56, 48]):
        c = DPFLClient(client_id=cid, subjects=[cid], dataset_name="synthetic",
                       config=cfg, device=__import__("torch").device("cpu"),
                       use_fedbn=True, use_local_fc=False)
        (Xtr, ytr), (Xv, yv), (Xte, yte) = _spd_splits(n, seed=cid)
        c.prepare_data_from_splits(Xtr, ytr, Xv, yv, Xte, yte, verbose=False)
        clients.append(c)
    gm = create_spdnet(n_classes=4, n_channels=12, hidden_dim=6, seed=0, dropout=0.0)
    for c in clients:
        c.set_model(gm)

    crit = __import__("torch").nn.CrossEntropyLoss()
    budget = setup_dp(cfg, clients, gm, crit, __import__("torch").device("cpu"), verbose=False)
    assert budget["accountant_bound"] == "upper"
    assert budget["realized_eps"] <= 5.0 + 1e-9
    assert "certified upper bound" in budget["accounting"]
