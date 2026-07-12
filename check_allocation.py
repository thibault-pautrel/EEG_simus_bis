#!/usr/bin/env python3
"""Standalone check of the block-allocation refactor (no torch needed).

Verifies, for the BNCI2014_001 / SPDNet / eps=20 cell:
  1. the new parametrisation (C_eff = 1, sigma_g = C_g * s / sqrt(w_g)) reproduces
     the OLD per-block numbers EXACTLY at w_g = 1/G  -> backward compatible;
  2. the mu0 identity holds for every allocation;
  3. the SNR table the sweep will explore.
"""
import math

# --- the cell (from fl_results.json, per-block run) --------------------------
B = 24
mu0_target = 1.1202768110348182          # what the old code calibrated to
C = {"head": 31.345972061157227, "trunk": 4.356581687927246}
# effective dims: head = classifier params; trunk = STIEFEL TANGENT dim at W in St(22,16)
d = {"head": 4 * (16 * 17 // 2) + 4, "trunk": 22 * 16 - 16 * 17 // 2}
G = len(C)

# old code: C_eff = sqrt(G), sigma_g = C_g * s
s_old = 2.0 * math.sqrt(G) / (B * mu0_target)
sigma_old = {k: C[k] * s_old for k in C}

# new code: C_eff = 1, sigma_g = C_g * s / sqrt(w_g)
s_new = 2.0 / (B * mu0_target)


def sigmas(w):
    return {k: C[k] * s_new / math.sqrt(w[k]) for k in C}


def mu0_of(sig):
    return (2.0 / B) * math.sqrt(sum((C[k] / sig[k]) ** 2 for k in C))


def snr(sig):
    return {k: C[k] / (sig[k] * math.sqrt(d[k])) for k in C}


# 1. backward compatibility at w = 1/G
w_eq = {k: 1.0 / G for k in C}
sig_eq = sigmas(w_eq)
for k in C:
    assert abs(sig_eq[k] - sigma_old[k]) < 1e-9, (k, sig_eq[k], sigma_old[k])
print(f"[ok] equal_sensitivity reproduces the old per-block sigmas exactly")
print(f"     sigma_head={sig_eq['head']:.6f}  sigma_trunk={sig_eq['trunk']:.6f}")
print(f"     (logged run: 3.297541, 0.458305)\n")

# 2 + 3. the allocation family
w_snr = {k: d[k] / float(sum(d.values())) for k in C}
rules = [
    ("equal_sensitivity (current)", w_eq),
    ("equal_snr  (w ~ d_g)       ", w_snr),
    ("manual w_head=0.85         ", {"head": 0.85, "trunk": 0.15}),
    ("manual w_head=0.95         ", {"head": 0.95, "trunk": 0.05}),
]
print(f"{'rule':30s} {'mu0':>7s} {'sig_head':>9s} {'sig_trunk':>10s} "
      f"{'SNRhead':>8s} {'SNRtrunk':>9s}")
for name, w in rules:
    assert abs(sum(w.values()) - 1.0) < 1e-12
    sig = sigmas(w)
    m = mu0_of(sig)
    assert abs(m - mu0_target) < 1e-9, (name, m)     # budget invariant
    r = snr(sig)
    print(f"{name:30s} {m:7.4f} {sig['head']:9.3f} {sig['trunk']:10.3f} "
          f"{r['head']:8.3f} {r['trunk']:9.3f}")

# joint reference (old code, Doc 2)
Cj, sj = 31.675670623779297, 2.369351065374961
print(f"{'JOINT (Doc 2, reference)':30s} {2*Cj/(B*sj):7.4f} {sj:9.3f} {sj:10.3f} "
      f"{Cj/(sj*math.sqrt(d['head'])):8.3f} {C['trunk']/(sj*math.sqrt(d['trunk'])):9.3f}")
print("\n[ok] mu0 invariant across every allocation -> same (eps, delta), same accountant.")
