"""Verify prirfed_accountant.py against Huang et al. (2026), Machine Learning 115:84.

Theorem 7 (disjoint, independent local datasets -- our setting):
    eps' = min( T*et,  sqrt(2T log(1/dhat))*et + T*et*(exp(et) - 1) )
    delta' = dhat + T*dt,          for any dhat in (0,1)
    et = log(1 + rho*(exp(eps) - 1)),   dt = rho*delta,   rho = s/N

Theorem 5 (general; overlapping/dependent local datasets) differs ONLY in
    et = log(1 + rho*(exp(s*eps) - 1)),   dt = rho*s*delta
i.e. Thm 5 pays the sequential composition over the s selected agents, Thm 7
replaces it with parallel composition.  Using Thm 7 is the correct (and tighter)
choice here: subject-based partitioning makes the client datasets disjoint.
"""
import math
import numpy as np
from federated.privacy.accountant import (
    SubsampledGaussianAccountant, mu0_from_clip, subsampling_rate,
)
from federated.privacy.prirfed_accountant import (
    prirfed_theorem7_epsilon, calibrate_sigma_prirfed, compare_accountants, _amplify,
)

ok = lambda s: print(f"  ok  {s}")


# --------------------------------------------------------------- paper, verbatim
def paper_thm(acc, tau, T, target_delta, rho, s=None, theorem=7, n_dhat=20001):
    """min over dhat of the paper's eps', transcribed straight from the statement."""
    best, best_info = math.inf, None
    # basic branch (Thm 2): dhat = 0, delta' = T*dt
    dt = target_delta / T
    delta = dt / rho if theorem == 7 else dt / (rho * s)
    if 0 < delta < 1:
        try:
            eps = acc.epsilon(delta, tau)
            et = (math.log1p(rho * math.expm1(eps)) if theorem == 7
                  else math.log1p(rho * math.expm1(s * eps)))
            if math.isfinite(et):
                best, best_info = T * et, ("basic", 0.0, delta, eps, et)
        except ValueError:
            pass
    # advanced branch (Thm 3)
    for dhat in np.logspace(math.log10(target_delta) - 12, math.log10(target_delta) - 1e-9,
                            n_dhat):
        dt = (target_delta - dhat) / T
        delta = dt / rho if theorem == 7 else dt / (rho * s)
        if not (0 < delta < 1):
            continue
        try:
            eps = acc.epsilon(delta, tau)
        except ValueError:
            continue
        if not math.isfinite(eps) or eps <= 0:
            continue
        et = (math.log1p(rho * math.expm1(eps)) if theorem == 7
              else math.log1p(rho * math.expm1(s * eps)))
        if not math.isfinite(et) or et <= 0:
            continue
        e = math.sqrt(2 * T * math.log(1 / dhat)) * et + T * et * (math.exp(et) - 1)
        if e < best:
            best, best_info = e, ("advanced", dhat, delta, eps, et)
    return best, best_info


CELLS = [
    # (name, C, B, m_star, m_max, T, local_epochs, N, frac)
    ("BNCI  spdnet", 1.0, 24, 300, 340, 154, 1, 9, 1.0),
    ("Cho   eegnet", 2.5, 32, 400, 460, 100, 1, 10, 0.5),
    ("Weibo spdnet", 0.6, 16, 200, 240, 200, 1, 4, 1.0),
]
DELTA = 1e-5

print("[1] prirfed_theorem7_epsilon == the paper's Theorem 7, transcribed")
for name, C, B, ms, mx, T, E, N, frac in CELLS:
    tau = E * math.ceil(mx / B)
    q = subsampling_rate(B, ms)
    for sigma in (1.0, 4.0):
        acc = SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma), q, h=0.01)
        got, info = prirfed_theorem7_epsilon(acc, tau, T, DELTA, rho=1.0)
        ref, rinfo = paper_thm(acc, tau, T, DELTA, rho=1.0, theorem=7)
        rel = abs(got - ref) / max(ref, 1e-12)
        assert rel < 5e-3, (name, sigma, got, ref, info, rinfo)
        assert info["branch"] == rinfo[0], (info["branch"], rinfo[0])
        print(f"  {name:<13} sigma={sigma:<4} eps'(code)={got:9.4f}  "
              f"eps'(paper)={ref:9.4f}  rel={rel:.1e}  branch={info['branch']}")
ok("Theorem 7, rho=1: code reproduces the paper to <0.5% (grid resolution)")

print("\n[2] rho < 1 amplification == log(1 + rho(e^eps - 1))")
for eps in (0.1, 1.0, 5.0):
    for rho in (0.25, 0.5, 1.0):
        got = _amplify(eps, rho)
        ref = math.log(1 + rho * (math.exp(eps) - 1))
        assert abs(got - ref) < 1e-12, (eps, rho, got, ref)
ok("_amplify matches Lemma 1 / Thm 7 exactly; rho=1 -> identity")

print("\n[3] rho<1 end-to-end vs the paper")
name, C, B, ms, mx, T, E, N, frac = CELLS[1]
tau = E * math.ceil(mx / B)
acc = SubsampledGaussianAccountant(mu0_from_clip(C, B, 2.0), subsampling_rate(B, ms), h=0.01)
s_sel = math.ceil(N * frac); rho = s_sel / N
got, info = prirfed_theorem7_epsilon(acc, tau, T, DELTA, rho=rho)
ref, _ = paper_thm(acc, tau, T, DELTA, rho=rho, theorem=7)
assert abs(got - ref) / ref < 5e-3, (got, ref)
ok(f"rho={rho} (s={s_sel}/{N}): eps'(code)={got:.4f}  eps'(paper)={ref:.4f}")

print("\n[4] Thm 7 is TIGHTER than Thm 5 (parallel vs sequential over the s agents)")
ref7, _ = paper_thm(acc, tau, T, DELTA, rho=rho, s=s_sel, theorem=7)
ref5, _ = paper_thm(acc, tau, T, DELTA, rho=rho, s=s_sel, theorem=5)
assert ref7 <= ref5 + 1e-9, (ref7, ref5)
ok(f"eps'(Thm7)={ref7:.4f}  <=  eps'(Thm5)={ref5:.4f}   "
   f"-> using Thm 7 (disjoint clients) is correct AND favourable to PriRFed")

print("\n[5] dhat optimum is INTERIOR to the search grid (not clipped)")
for name, C, B, ms, mx, T, E, N, frac in CELLS:
    tau = E * math.ceil(mx / B)
    acc = SubsampledGaussianAccountant(mu0_from_clip(C, B, 2.0),
                                       subsampling_rate(B, ms), h=0.01)
    _, info = prirfed_theorem7_epsilon(acc, tau, T, DELTA, rho=1.0, n_dhat=96)
    lo, hi = DELTA * 1e-6, DELTA
    if info["branch"] == "advanced":
        frac_pos = math.log10(info["dhat"] / lo) / math.log10(hi / lo)
        assert 0.02 < frac_pos < 0.98, (name, info["dhat"], "dhat pinned at a grid edge")
        print(f"  {name:<13} dhat={info['dhat']:.3e}  ({frac_pos*100:.0f}% into the grid)")
    else:
        print(f"  {name:<13} basic branch tight (no dhat)")
ok("the dhat grid brackets the optimum")

print("\n[6] SANITY: at T=1 the Thm-7 tax must vanish (sigma_A == sigma_B)")
cmp1 = compare_accountants(C=1.0, B=24, m_star=300, m_max=340, T=1, local_epochs=1,
                           target_eps=3.0, target_delta=DELTA, n_clients=9,
                           client_fraction=1.0)
assert abs(cmp1.sigma_ratio - 1.0) < 0.02, cmp1.sigma_ratio
ok(f"T=1: sigma_A/sigma_B = {cmp1.sigma_ratio:.4f} ~ 1  "
   f"(both reduce to one exact C_q(G_mu0)^tau tensor)")

print("\n[7] the tax grows with T, and sigma_A >= sigma_B always")
prev = 0.0
for T in (1, 10, 50, 154):
    c = compare_accountants(C=1.0, B=24, m_star=300, m_max=340, T=T, local_epochs=1,
                            target_eps=3.0, target_delta=DELTA, n_clients=9,
                            client_fraction=1.0)
    assert c.sigma_ratio >= 1.0 - 1e-6, (T, c.sigma_ratio)
    assert c.sigma_ratio >= prev - 1e-6
    prev = c.sigma_ratio
    print(f"  T={T:<4} sigma_B={c.sigma_ours:.4f}  sigma_A={c.sigma_prirfed:.4f}  "
          f"tax x{c.sigma_ratio:.2f}  branch={c.prirfed_branch}")
ok("tax >= 1 and non-decreasing in T")

print("\nALL PriRFed ACCOUNTING CHECKS PASSED")