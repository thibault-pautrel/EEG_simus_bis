# file: tests/test_local_fc_clip.py
"""
Local-FC (classifier-stays-local) behaviour, for BOTH EEGNet and SPDNet.

Verifies the three things we rely on:
  1. the classifier head is identified architecture-agnostically (named 'classifier');
  2. with local-FC the head is excluded from the federated param groups -> excluded
     from the clip-norm C, from clipping, and from noise;  BN is always excluded;
  3. the head is never uploaded (train_local strips classifier.* from the payload);
and the quantitative claim:
  4. the global clip constant C (median per-sample federated-grad norm) is STRICTLY
     LARGER with the FC in scope than without it -- so local-FC means less noise.
"""
import math
import numpy as np
import torch
import pytest

from federated.param_groups import (
    identify_classifier_param_names, identify_bn_param_names,
)
from federated.privacy.dp_grad import federated_param_groups, per_sample_fed_norms
from federated.privacy.clipping import estimate_global_clip_median

CRIT = torch.nn.CrossEntropyLoss()


# --------------------------------------------------------------------------- #
#  model + data builders
# --------------------------------------------------------------------------- #
def _eegnet():
    from models.eegnet import create_eegnet
    torch.manual_seed(0)
    m = create_eegnet(n_classes=4, n_channels=22, n_timepoints=128, dropout_rate=0.0)
    m.eval()
    X = torch.randn(96, 22, 128)            # (N, C, T); EEGNet.forward adds the singleton
    y = torch.randint(0, 4, (96,))
    return m, X, y


def _spdnet():
    pytest.importorskip("yetanotherspdnet")
    from models.spdnet import create_spdnet, SPDNET_AVAILABLE
    if not SPDNET_AVAILABLE:
        pytest.skip("SPDNet unavailable")
    torch.manual_seed(0)
    d, k = 22, 4
    m = create_spdnet(n_classes=k, n_channels=d, hidden_dim=11, seed=0, dropout=0.0)
    m.eval()
    rng = np.random.RandomState(0)
    A = rng.randn(96, d, d).astype("float32")
    X = torch.from_numpy(np.einsum("nij,nkj->nik", A, A) + 0.1 * np.eye(d, dtype="float32")[None])
    y = torch.from_numpy(rng.randint(0, k, size=96).astype("int64"))
    return m, X, y


MODELS = {"eegnet": _eegnet, "spdnet": _spdnet}


# --------------------------------------------------------------------------- #
#  1. identification
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", list(MODELS))
def test_classifier_identified(name):
    m, _, _ = MODELS[name]()
    fc = identify_classifier_param_names(m)
    assert fc == {"classifier.weight", "classifier.bias"}, f"{name}: got {fc}"


# --------------------------------------------------------------------------- #
#  2. local-FC excludes the head (and BN) from the federated/DP scope
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", list(MODELS))
def test_fed_groups_exclude_fc_when_local(name):
    m, _, _ = MODELS[name]()
    full = {n for (n, _, _) in federated_param_groups(m, federate_classifier=True)}
    local = {n for (n, _, _) in federated_param_groups(m, federate_classifier=False)}
    bn = set(identify_bn_param_names(m))
    assert "classifier.weight" in full and "classifier.bias" in full
    assert "classifier.weight" not in local and "classifier.bias" not in local
    assert full - local == {"classifier.weight", "classifier.bias"}   # only the head differs
    assert not (full & bn) and not (local & bn)                        # BN never federated


# --------------------------------------------------------------------------- #
#  3. the head is never uploaded under local-FC
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", list(MODELS))
def test_head_not_uploaded_when_local_fc(name):
    from federated.client import FLClient
    from federated.fl_config import FLConfig
    m, X, y = MODELS[name]()
    is_spd = (name == "spdnet")
    cfg = FLConfig(experiment_name="t", run_name="t", dataset="synthetic", subjects=[],
                   data_type=("spd" if is_spd else "raw"),
                   model_type=name, batch_size=16, fl_rounds=1, fl_local_epochs=1,
                   device="cpu", seed=0)
    Xn, yn = X.numpy(), y.numpy()
    a, b = 64, 80

    def make(use_local_fc):
        c = FLClient(client_id=0, subjects=[0], dataset_name="synthetic", config=cfg,
                     device=torch.device("cpu"), use_fedbn=True, use_local_fc=use_local_fc)
        c.prepare_data_from_splits(Xn[:a], yn[:a], Xn[a:b], yn[a:b], Xn[b:], yn[b:], verbose=False)
        c.set_model(m)
        return c

    sd_local, _ = make(True).train_local(1, CRIT, 1e-3, is_spdnet=is_spd)
    sd_full, _ = make(False).train_local(1, CRIT, 1e-3, is_spdnet=is_spd)
    assert not any(k.startswith("classifier.") for k in sd_local), "head leaked into upload!"
    assert any(k.startswith("classifier.") for k in sd_full), "full mode should upload the head"


# --------------------------------------------------------------------------- #
#  4. C is strictly larger WITH the FC than without  (the utility argument)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", list(MODELS))
def test_C_inflated_by_fc(name):
    m, X, y = MODELS[name]()
    g_full = federated_param_groups(m, federate_classifier=True)
    g_loc = federated_param_groups(m, federate_classifier=False)
    C_full = float(np.median(per_sample_fed_norms(m, X, y, CRIT, g_full)))
    C_loc = float(np.median(per_sample_fed_norms(m, X, y, CRIT, g_loc)))
    print(f"\n[{name}] median per-sample fed-norm (=C):  with FC = {C_full:.4f}   "
          f"local FC = {C_loc:.4f}   ratio = {C_full / max(C_loc, 1e-12):.2f}x")
    assert C_full > C_loc, f"{name}: expected C_with_FC > C_local_FC"


# --------------------------------------------------------------------------- #
#  same effect through the public clip helper (median over a client population)
# --------------------------------------------------------------------------- #
def test_global_clip_helper_excludes_fc_eegnet():
    from models.eegnet import create_eegnet
    from federated.fl_config import FLConfig
    from federated.client import FLClient
    torch.manual_seed(0)
    m = create_eegnet(n_classes=4, n_channels=22, n_timepoints=128, dropout_rate=0.0)
    cfg = FLConfig(experiment_name="t", run_name="t", dataset="synthetic", subjects=[],
                   data_type="raw", model_type="eegnet", batch_size=32,
                   fl_rounds=1, fl_local_epochs=1, device="cpu", seed=0)
    clients = []
    for cid in range(3):
        rng = np.random.RandomState(cid)
        X = rng.randn(80, 22, 128).astype("float32"); yv = rng.randint(0, 4, 80).astype("int64")
        c = FLClient(client_id=cid, subjects=[cid], dataset_name="synthetic", config=cfg,
                     device=torch.device("cpu"), use_fedbn=True, use_local_fc=False)
        c.prepare_data_from_splits(X[:56], yv[:56], X[56:68], yv[56:68], X[68:], yv[68:], verbose=False)
        c.set_model(m); clients.append(c)

    C_full = estimate_global_clip_median(clients, m, CRIT, torch.device("cpu"),
                                         federate_classifier=True, source="train")
    C_loc = estimate_global_clip_median(clients, m, CRIT, torch.device("cpu"),
                                        federate_classifier=False, source="train")
    print(f"\n[eegnet/global-median] C with FC = {C_full:.4f}   local FC = {C_loc:.4f}")
    assert C_full > C_loc
