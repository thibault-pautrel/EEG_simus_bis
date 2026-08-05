#!/bin/bash
# file: condor/dp_fed/probe_domain.sh
# One-off diagnostic: is retavg's inverse-retraction domain governed by the ORIENTATION
# of the client update (skew part of W^T Y) or by its MAGNITUDE (||Y - W||)?
# Runs on a worker, writes a short report next to itself. No dataset, no training.
set -uo pipefail
BASE=/uds_data/listic/thibaultp/EEG_simus_bis
cd "$BASE" || { echo "FATAL cd"; exit 1; }
source "$BASE/venv/bin/activate" || { echo "FATAL venv"; exit 1; }
export PYTHONUNBUFFERED=1
OUT="$BASE/condor/dp_fed/probe_domain.out.txt"

python3 - > "$OUT" 2>&1 <<'PY'
import torch
from geometry.stiefel import polar_projection   # this exists in the ORIGINAL stiefel.py

# min eig of sym(W^T Y): the invertibility margin of the inverse polar retraction.
# Computed inline so this probe runs against the UNPATCHED tree (no new imports needed).
def _min_eig(W, Y):
    M = W.T @ Y
    return float(torch.linalg.eigvalsh(0.5 * (M + M.T)).min())

# ---- adjust p to Weibo's SPDNet BiMap output dim if it differs (hidden_dim=20 -> p=20)
n, p = 22, 20
torch.manual_seed(0)
W, _ = torch.linalg.qr(torch.randn(n, p))

def report(tag, Y):
    M = W.T @ Y
    sym  = 0.5 * (M + M.T)
    skew = 0.5 * (M - M.T)
    mineig = _min_eig(W, Y)
    print(f"{tag:24} ||Y-W||={torch.norm(Y-W):6.3f}  "
          f"min eig sym(WtY)={mineig:+.3f}  "
          f"||skew||/||sym||={float(torch.norm(skew)/torch.norm(sym)):.2f}  "
          f"{'IN-DOMAIN' if mineig>1e-9 else 'OUT (retavg crashes)'}")

print("Same Frobenius displacement, two DIRECTIONS. If the coherent rotation goes")
print("OUT while equal-magnitude isotropic noise stays IN, the domain is orientation-")
print("governed -> structured (non-DP) updates crash, isotropic DP noise does not.\n")

# match the magnitude to what the logs showed at round 1 (client_disp ~ 1-2.5)
for mag in (0.6, 1.0, 1.6, 2.4):
    print(f"-- displacement magnitude ~ {mag} " + "-"*30)
    # (a) COHERENT rotation: rotate W's column space in a single 2-plane (structured, grad-like)
    th = torch.tensor(mag / (2.0**0.5) / 1.0)   # angle scaled to hit ~mag Frobenius
    G = torch.eye(n)
    c, s = torch.cos(th), torch.sin(th)
    G[0,0]=c; G[1,1]=c; G[0,1]=-s; G[1,0]=s
    Yc = polar_projection(G @ W)
    # rescale direction to the target magnitude for a fair comparison
    Yc = polar_projection(W + (Yc - W) / torch.norm(Yc - W) * mag)
    report("coherent rotation", Yc)
    # (b) ISOTROPIC noise: same magnitude, random direction (DP-like)
    D = torch.randn(n, p); D = D / torch.norm(D) * mag
    report("isotropic (DP-like)", polar_projection(W + D))
    print()

# average over many random isotropic draws to show it's not luck
import statistics
outs = []
for _ in range(200):
    D = torch.randn(n, p); D = D / torch.norm(D) * 1.6
    M = W.T @ polar_projection(W + D)
    outs.append(float(torch.linalg.eigvalsh(0.5*(M+M.T)).min()))
frac_out = sum(1 for x in outs if x <= 1e-9) / len(outs)
print(f"isotropic @mag 1.6: {100*frac_out:.0f}% of 200 random draws land OUT of domain "
      f"(mean min-eig {statistics.mean(outs):+.3f})")
print("=> if this fraction is small, isotropic moves usually stay in-domain, unlike the")
print("   coherent rotation which is deterministic-out -- confirming orientation, not size.")
PY
echo "wrote $OUT"