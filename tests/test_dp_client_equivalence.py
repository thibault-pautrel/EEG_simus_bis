# file: tests/test_dp_client_equivalence.py
"""End-to-end DPFLClient tests on synthetic raw EEG + EEGNet (real FLClient stack).

Run on a machine with torch (and the repo's data/training stack); no MOABB needed
because prepare_data_from_splits consumes numpy arrays directly.
"""
import math
import copy
import numpy as np
import torch
import pytest

from federated.fl_config import FLConfig
from federated.client import FLClient
from federated.privacy.dp_client import DPFLClient
from models.eegnet import create_eegnet
from utils.reproducibility import set_seed

CRIT = torch.nn.CrossEntropyLoss()


def _cfg(**kw):
    c = FLConfig(experiment_name="t", run_name="t", dataset="synthetic", subjects=[],
                 data_type="raw", model_type="eegnet", batch_size=8, learning_rate=1e-3,
                 fl_rounds=1, fl_local_epochs=2, device="cpu", seed=0, data_split_seed=0)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _synth(n=48, ch=8, T=64, k=3, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, ch, T).astype("float32")
    y = rng.randint(0, k, size=n).astype("int64")
    a, b = int(0.7 * n), int(0.85 * n)
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])


def _client(cls, cfg, data):
    (Xtr, ytr), (Xv, yv), (Xte, yte) = data
    c = cls(client_id=0, subjects=[0], dataset_name="synthetic", config=cfg,
            device=torch.device("cpu"), use_fedbn=True, use_local_fc=False)
    c.prepare_data_from_splits(Xtr, ytr, Xv, yv, Xte, yte, verbose=False)
    return c


def _fresh_model():
    return create_eegnet(n_classes=3, n_channels=8, n_timepoints=64, sampling_rate=128)


def test_sigma0_Cinf_is_bit_for_bit():
    """dp_enabled=True with sigma=0 & C=inf must reproduce FLClient exactly."""
    data = _synth()

    set_seed(0); m0 = _fresh_model()
    c0 = _client(FLClient, _cfg(), data); c0.set_model(m0)
    set_seed(123)
    sd0, _ = c0.train_local(2, CRIT, 1e-3, is_spdnet=False)

    set_seed(0); m1 = _fresh_model()
    c1 = _client(DPFLClient, _cfg(dp_enabled=True, dp_clip_C=math.inf, dp_sigma=0.0), data)
    c1.set_model(m1)
    set_seed(123)
    sd1, _ = c1.train_local(2, CRIT, 1e-3, is_spdnet=False)

    assert set(sd0) == set(sd1)
    for k in sd0:
        assert torch.equal(sd0[k], sd1[k]), f"mismatch at {k}"


def test_dp_active_runs_and_differs():
    """sigma>0, finite C: runs end-to-end, finite params, and differs from non-private."""
    data = _synth()

    set_seed(0); m_ref = _fresh_model()
    c_ref = _client(FLClient, _cfg(), data); c_ref.set_model(m_ref)
    set_seed(7)
    sd_ref, _ = c_ref.train_local(2, CRIT, 1e-3, is_spdnet=False)

    set_seed(0); m_dp = _fresh_model()
    c_dp = _client(DPFLClient, _cfg(dp_enabled=True, dp_clip_C=1.0, dp_sigma=0.5), data)
    c_dp.set_model(m_dp)
    set_seed(7)
    sd_dp, metrics = c_dp.train_local(2, CRIT, 1e-3, is_spdnet=False)

    assert metrics["dp_local_steps"] > 0
    for k, v in sd_dp.items():
        assert torch.isfinite(v).all(), f"non-finite at {k}"
    # noise + clipping must move the trajectory away from the non-private one
    diff = sum(float((sd_dp[k] - sd_ref[k]).abs().sum())
               for k in sd_ref if sd_ref[k].dtype.is_floating_point)
    assert diff > 0


def test_dp_exact_B_steps_only():
    """Every DP step uses exactly B records (undersized trailing batch skipped)."""
    data = _synth(n=50)               # 35 train; B=8 -> 4 full steps/epoch, 3 left over
    set_seed(0); m = _fresh_model()
    c = _client(DPFLClient, _cfg(dp_enabled=True, dp_clip_C=1.0, dp_sigma=0.1), data)
    c.set_model(m)
    set_seed(1)
    _, metrics = c.train_local(2, CRIT, 1e-3, is_spdnet=False)
    assert metrics["dp_local_steps"] == 2 * (35 // 8)    # floor(m/B) per epoch
