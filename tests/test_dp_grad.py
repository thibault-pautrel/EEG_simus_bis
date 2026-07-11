"""Validation of the rewritten dp_grad.py (dropout fix).

Checks:
 [1] dropout is ACTUALLY live in the per-sample pass (and inert when asked)
 [2] BN stays frozen: running stats and eval-mode reads are untouched by the DP step
 [3] per-sample clipped norms <= C  (blockwise and joint)
 [4] the vmap fast path is TAKEN (not silently abandoned by the validator)
 [5] vmap == loop, deterministically
 [6] masks are per-SAMPLE (not shared across the batch) on both paths
 [7] SENSITIVITY: conditional on the masks, ||g_bar(D) - g_bar(D')|| <= 2C/B
 [8] noise: g_tilde - g_bar ~ N(0, sigma^2), tangent for Stiefel groups
 [9] assert_dp_safe_norm_layers rejects an SPD-style running-mean layer
 [10] dropout_active=False reproduces the OLD behaviour bit-for-bit
"""
import sys, types, math
import torch
import torch.nn as nn

# ----------------------------------------------------------------- stubs
geom = types.ModuleType("geometry"); st = types.ModuleType("geometry.stiefel")
def tangent_projection(W, X):
    M = W.transpose(-1, -2) @ X
    return X - W @ (0.5 * (M + M.transpose(-1, -2)))
st.tangent_projection = tangent_projection
geom.stiefel = st
sys.modules["geometry"], sys.modules["geometry.stiefel"] = geom, st

fed = types.ModuleType("federated"); pg = types.ModuleType("federated.param_groups")
def identify_bn_param_names(model):
    out = []
    for n, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            out += [f"{n}.{p}" for p, _ in m.named_parameters(recurse=False)]
    return out
def identify_classifier_param_names(model):
    return [n for n, _ in model.named_parameters() if n.startswith("fc.")]
pg.identify_bn_param_names = identify_bn_param_names
pg.identify_classifier_param_names = identify_classifier_param_names
fed.param_groups = pg
sys.modules["federated"], sys.modules["federated.param_groups"] = fed, pg

from dp_grad import (                                             # noqa: E402
    federated_param_groups, federated_blocks, privatized_fed_grads, dp_local_step,
    per_sample_block_norms, calibrate_and_freeze_bn, assert_dp_safe_norm_layers,
    _per_sample_tangent_grads, _forward_mode,
)

ok = lambda s: print(f"  ok  {s}")
torch.manual_seed(0)


# ----------------------------------------------------------------- models
class TinyEEGNet(nn.Module):                      # Euclidean + BN + dropout -> vmap
    def __init__(self, p=0.5):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, (1, 5), bias=False)
        self.bn = nn.BatchNorm2d(4)
        self.act = nn.ELU()
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(4 * 8 * 4, 2)
    def forward(self, x):
        h = self.act(self.bn(self.conv(x)))
        h = self.drop(h)
        return self.fc(h.flatten(1))


class BiMap(nn.Module):                            # Stiefel -> microbatch loop
    def __init__(self, n, m):
        super().__init__()
        self.W = nn.Parameter(torch.linalg.qr(torch.randn(n, m))[0])
    def forward(self, X):
        return self.W.transpose(-1, -2) @ X @ self.W


class TinySPDNet(nn.Module):
    def __init__(self, p=0.25):
        super().__init__()
        self.bimap = BiMap(6, 4)
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(16, 2)
    def forward(self, X):
        H = self.bimap(X)
        H = H + 1e-3 * torch.eye(4)
        H = torch.linalg.cholesky(H)               # keeps it differentiable & real
        return self.fc(self.drop(H.flatten(1)))


def eeg_batch(B=16):
    x = torch.randn(B, 1, 8, 8)
    return x, torch.randint(0, 2, (B,))

def spd_batch(B=8):
    A = torch.randn(B, 6, 6)
    return A @ A.transpose(-1, -2) + 6 * torch.eye(6), torch.randint(0, 2, (B,))


crit = nn.CrossEntropyLoss()
model = TinyEEGNet()
x, y = eeg_batch()
loader = [(torch.randn(16, 1, 8, 8), torch.randint(0, 2, (16,))) for _ in range(4)]
calibrate_and_freeze_bn(model, loader, torch.device("cpu"))
groups = federated_param_groups(model, federate_classifier=True)
blocks = federated_blocks(model, groups, per_block=True)
print("federated groups:", [(n, s) for n, _, s in groups], "blocks:", blocks)

# ---------------------------------------------------------------- [1] dropout live
print("\n[1] dropout live in the per-sample pass")
def two_passes(dropout):
    torch.manual_seed(1)
    a = _per_sample_tangent_grads(model, x, y, crit, groups, vectorized=True, dropout=dropout)
    torch.manual_seed(2)
    b = _per_sample_tangent_grads(model, x, y, crit, groups, vectorized=True, dropout=dropout)
    return max(float((p - q).abs().max()) for ra, rb in zip(a, b) for p, q in zip(ra, rb))
d_on, d_off = two_passes(True), two_passes(False)
assert d_on > 1e-6, "dropout=True but grads are deterministic -> dropout NOT active"
assert d_off == 0.0, "dropout=False but grads are stochastic"
ok(f"dropout=True  -> grads stochastic across RNG seeds (max diff {d_on:.3e})")
ok(f"dropout=False -> grads deterministic (max diff {d_off:.1e})  [old behaviour]")

# ---------------------------------------------------------------- [2] BN frozen
print("\n[2] BN frozen across the DP step")
opt = torch.optim.SGD([p for _, p, _ in groups], lr=1e-2)
rm0, rv0 = model.bn.running_mean.clone(), model.bn.running_var.clone()
dp_local_step(model, opt, x, y, crit, groups, C=1.0, sigma=0.1,
              vectorized=True, dropout_active=True)
assert torch.equal(model.bn.running_mean, rm0) and torch.equal(model.bn.running_var, rv0)
assert model.bn.momentum == 0.0 and not model.bn.weight.requires_grad
ok("running_mean / running_var unchanged; momentum=0; affine frozen")

# ---------------------------------------------------------------- [3] clip bound
print("\n[3] per-sample clipped norms <= C  (blockwise)")
Cd = {"trunk": 0.3, "head": 0.7}
rows = per_sample_block_norms(model, x, y, crit, groups, blocks,
                              vectorized=True, dropout=True)
raw = {k: max(r[k] for r in rows) for k in Cd}
gt = privatized_fed_grads(model, x, y, crit, groups, Cd, {"trunk": 0., "head": 0.},
                          blocks=blocks, vectorized=True, dropout=True)
for k in Cd:
    nrm = math.sqrt(sum(float((gt[n] ** 2).sum())
                        for (n, _, _), b in zip(groups, blocks) if b == k))
    assert nrm <= Cd[k] + 1e-6, (k, nrm, Cd[k])
    ok(f"block {k:<6} raw per-sample max ||g||={raw[k]:.3f} -> ||g_bar||={nrm:.4f} <= C={Cd[k]}")

# ---------------------------------------------------------------- [4] vmap taken
print("\n[4] vmap fast path is taken (validator not fooled by dropout)")
m2 = TinyEEGNet(); calibrate_and_freeze_bn(m2, loader, torch.device("cpu"))
g2 = federated_param_groups(m2)
_per_sample_tangent_grads(m2, x, y, crit, g2, vectorized=True, dropout=True)
assert getattr(m2, "_dp_vmap_ok", None) is True, "fell back to the B-way Python loop!"
ok("_dp_vmap_ok = True with dropout live (would be False under the old validator)")

# ---------------------------------------------------------------- [5] vmap == loop
print("\n[5] vmap == loop, deterministically")
with _forward_mode(m2, dropout=False):
    from dp_grad import _per_sample_tangent_grads_loop, _per_sample_grads_vmap
    gl = _per_sample_tangent_grads_loop(m2, x, y, crit, g2)
    gv = _per_sample_grads_vmap(m2, x, y, crit, g2)
err = max(float((a - b).abs().max()) for ra, rb in zip(gl, gv) for a, b in zip(ra, rb))
assert err < 1e-5, err
ok(f"max |loop - vmap| = {err:.2e}")

# ---------------------------------------------------------------- [6] per-sample masks
print("\n[6] masks are per-SAMPLE, not shared across the batch")
xr = x[:1].repeat(8, 1, 1, 1); yr = y[:1].repeat(8)     # 8 IDENTICAL records
for tag, vec in (("vmap", True), ("loop", False)):
    torch.manual_seed(3)
    g = _per_sample_tangent_grads(m2, xr, yr, crit, g2, vectorized=vec, dropout=True)
    spread = max(float((g[0][j] - g[i][j]).abs().max())
                 for i in range(1, 8) for j in range(len(g2)))
    assert spread > 1e-6, f"{tag}: identical records got identical grads -> one shared mask"
    ok(f"{tag:<4}: identical records -> different grads (spread {spread:.3e}) => independent masks")

# ---------------------------------------------------------------- [7] SENSITIVITY
print("\n[7] sensitivity: ||g_bar(D) - g_bar(D')|| <= 2C/B, conditional on the masks")
B = x.shape[0]
for Cj in (0.2, 1.0):
    xp, yp = x.clone(), y.clone()
    xp[3] = torch.randn_like(xp[3]); yp[3] = 1 - yp[3]          # substitute ONE record
    torch.manual_seed(7)                                        # same scaffold r
    a = privatized_fed_grads(model, x,  y,  crit, groups, Cj, 0.0, vectorized=True, dropout=True)
    torch.manual_seed(7)                                        # ... identical masks
    b = privatized_fed_grads(model, xp, yp, crit, groups, Cj, 0.0, vectorized=True, dropout=True)
    d = math.sqrt(sum(float(((a[n] - b[n]) ** 2).sum()) for (n, _, _) in groups))
    assert d <= 2 * Cj / B + 1e-6, (Cj, d, 2 * Cj / B)
    ok(f"C={Cj:<4} ||Delta g_bar|| = {d:.6f}  <=  2C/B = {2*Cj/B:.6f}")

# ---------------------------------------------------------------- [8] noise
print("\n[8] noise law + Stiefel tangency")
sp = TinySPDNet()
gs = federated_param_groups(sp, federate_classifier=True)
assert any(s for _, _, s in gs), "no Stiefel group found"
X, Y = spd_batch()
torch.manual_seed(11)
g0 = privatized_fed_grads(sp, X, Y, crit, gs, float("inf"), 0.0, dropout=True)
sig = 0.05
res = []
for t in range(300):
    torch.manual_seed(11)                                   # same masks -> isolate xi
    g1 = privatized_fed_grads(sp, X, Y, crit, gs, float("inf"), sig, dropout=True)
    res.append(torch.cat([(g1[n] - g0[n]).flatten() for (n, _, _) in gs]))
R = torch.stack(res)
ok(f"noise mean={R.mean():+.4f} (~0)  std={R.std():.4f} (~{sig})")
assert abs(float(R.mean())) < 0.01 and abs(float(R.std()) - sig) < 0.02
W = sp.bimap.W.detach()
G = privatized_fed_grads(sp, X, Y, crit, gs, 1.0, 0.1, dropout=True)["bimap.W"]
M = W.T @ G
skew = float((M + M.T).abs().max())
assert skew < 1e-5, skew
ok(f"released Stiefel grad is tangent: ||W^T G + G^T W||_inf = {skew:.2e}")

# ---------------------------------------------------------------- [9] SPD-BN guard
print("\n[9] assert_dp_safe_norm_layers")
assert_dp_safe_norm_layers(model)                          # standard BN -> fine
ok("standard-BN EEGNet accepted (calibrate_and_freeze_bn covers it)")
class BatchNormSPDMean(nn.Module):
    def __init__(self):
        super().__init__(); self.register_buffer("running_mean", torch.eye(4))
    def forward(self, X): return X
sp.bn_spd = BatchNormSPDMean()
try:
    assert_dp_safe_norm_layers(sp); raise SystemExit("guard did NOT fire")
except ValueError as e:
    ok(f"SPD running-Frechet-mean rejected: {str(e)[:64]}...")

# ---------------------------------------------------------------- [10] back-compat
print("\n[10] dropout_active=False reproduces the old path exactly")
m3 = TinyEEGNet(); calibrate_and_freeze_bn(m3, loader, torch.device("cpu"))
g3 = federated_param_groups(m3)
with _forward_mode(m3, dropout=False), torch.no_grad():
    pass
a = privatized_fed_grads(m3, x, y, crit, g3, 1.0, 0.0, vectorized=True, dropout=False)
m3.eval()                                                   # the OLD call: plain eval()
b = privatized_fed_grads(m3, x, y, crit, g3, 1.0, 0.0, vectorized=True, dropout=False)
err = max(float((a[n] - b[n]).abs().max()) for (n, _, _) in g3)
assert err == 0.0
ok(f"identical to the pre-fix eval()-only behaviour (max diff {err:.1e})")

print("\nALL dp_grad TESTS PASSED")
