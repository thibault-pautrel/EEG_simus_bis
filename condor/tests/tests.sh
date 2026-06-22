#!/bin/bash
# local_fc_check.sh — verify the classifier-stays-local (DP) behaviour and show
# that the clip constant C is larger WITH the FC than without it (disposable).
set -e
cd /uds_data/listic/thibaultp/EEG_simus_bis
source /uds_data/listic/thibaultp/EEG_simus_bis/venv/bin/activate
export MNE_DATA=/uds_data/listic/thibaultp/mne_data
export TMPDIR=/uds_data/listic/thibaultp/tmp
export PYTHONUNBUFFERED=1

echo "== host =="; hostname
python -c "import sys,torch; print('python',sys.version.split()[0],'| torch',torch.__version__)" \
  || { echo "FATAL: venv not active"; exit 2; }

fail=0
run() { echo; echo ">>> $*"; if "$@"; then echo "OK"; else echo "!!! FAILED: $*"; fail=1; fi; }

# (1) Assertions: head identified, excluded from fed/DP scope + clip-norm + upload,
#     and C_with_FC > C_local for BOTH EEGNet and SPDNet.  -s shows the C numbers.
run python -m pytest tests/test_local_fc_clip.py -v -s

# (2) Standalone C table (independent of pytest), printed plainly so you can read it.
echo
echo "================= C (median per-sample federated-grad norm) ================="
python - << 'PY'
import numpy as np, torch
from federated.privacy.dp_grad import federated_param_groups, per_sample_fed_norms
crit = torch.nn.CrossEntropyLoss()

def C_both(model, X, y, tag):
    gf = federated_param_groups(model, federate_classifier=True)   # FC in scope
    gl = federated_param_groups(model, federate_classifier=False)  # FC local
    Cf = float(np.median(per_sample_fed_norms(model, X, y, crit, gf)))
    Cl = float(np.median(per_sample_fed_norms(model, X, y, crit, gl)))
    fed_full = [n for (n,_,_) in gf]; fed_loc = [n for (n,_,_) in gl]
    print(f"  {tag:8s}  C(with FC)={Cf:8.4f}   C(local FC)={Cl:8.4f}   ratio={Cf/max(Cl,1e-12):5.2f}x")
    print(f"            federated params: full={len(fed_full)}  local-FC={len(fed_loc)} "
          f"(dropped: {sorted(set(fed_full)-set(fed_loc))})")

torch.manual_seed(0)
from models.eegnet import create_eegnet
me = create_eegnet(n_classes=4, n_channels=22, n_timepoints=128, dropout_rate=0.0).eval()
C_both(me, torch.randn(96,22,128), torch.randint(0,4,(96,)), "EEGNet")

try:
    from models.spdnet import create_spdnet, SPDNET_AVAILABLE
    if SPDNET_AVAILABLE:
        d=22; rng=np.random.RandomState(0); A=rng.randn(96,d,d).astype("float32")
        Xs=torch.from_numpy(np.einsum("nij,nkj->nik",A,A)+0.1*np.eye(d,dtype="float32")[None])
        ys=torch.from_numpy(rng.randint(0,4,96).astype("int64"))
        ms=create_spdnet(n_classes=4,n_channels=d,hidden_dim=11,seed=0,dropout=0.0).eval()
        C_both(ms, Xs, ys, "SPDNet")
    else:
        print("  SPDNet: unavailable (skipped)")
except Exception as e:
    print(f"  SPDNet: skipped ({e})")
print("  -> larger C means larger sigma=2C/(B*mu0): keeping the FC local reduces noise.")
print("============================================================================")
PY

echo
if [ "$fail" -eq 0 ]; then echo "===== LOCAL-FC CHECK PASSED ====="; else echo "===== CHECK FAILED ====="; fi
exit $fail