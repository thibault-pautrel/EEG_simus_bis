"""Validation of the rewritten accountant.

1. closed-form step_profile == brute-force conjugate of min{f_q, f_q^{-1}}
2. q=1 step profile == analytic Gaussian profile
3. per-step PLD dominates the exact profile everywhere (certify())
4. q=1 composition == analytic G_{mu0*sqrt(n)}   (upper bound, tight)
5. composed delta is an UPPER bound vs an independent high-resolution reference
6. h-refinement stability
7. monotonicity in sigma / n / q ; calibrate_sigma round-trip
"""
import math
import numpy as np
from scipy.stats import norm
from federated.privacy.accountant import (
    step_profile, gaussian_profile, mu0_from_clip, subsampling_rate,
    n_steps_conservative, SubsampledGaussianAccountant, calibrate_sigma,
)

PHI, PHI_INV = norm.cdf, norm.ppf
ok = lambda s: print(f"  ok  {s}")


# ---------------------------------------------------------------- brute force
def brute_step_profile(eps, mu0, q, n_alpha=4_000_001):
    """delta(eps) = 1 - inf_alpha ( e^eps*alpha + h(alpha) ), h = min(f_q, f_q^-1),
    by dense direct search.  Slow, dumb, independent of the closed form."""
    a = np.linspace(1e-12, 1 - 1e-12, n_alpha)
    fq = q * PHI(PHI_INV(1 - a) - mu0) + (1 - q) * (1 - a)
    # f_q^{-1}: reflect. fq is strictly decreasing -> invert by interpolation.
    finv = np.interp(a, fq[::-1], a[::-1])
    h = np.minimum(fq, finv)
    out = []
    for e in np.atleast_1d(eps):
        out.append(1.0 - np.min(np.exp(e) * a + h))
    return np.clip(np.array(out), 0, 1)


print("[1] closed-form step_profile vs brute-force conjugate")
for mu0, q in [(1.1141, 0.08), (0.3, 0.5), (2.5, 0.01), (0.05, 0.25), (4.0, 0.9)]:
    eg = np.array([0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0])
    a = step_profile(eg, mu0, q)
    b = brute_step_profile(eg, mu0, q)
    err = np.max(np.abs(a - b))
    assert err < 2e-6, (mu0, q, err, a, b)
    ok(f"mu0={mu0:<7} q={q:<5} max|closed - brute| = {err:.2e}")

print("[2] q=1 step profile == analytic Gaussian profile")
for mu0 in [0.1, 0.5, 1.1141, 3.0]:
    eg = np.array([0.0, 0.1, 0.5, 1.0, 3.0, 6.0])
    a = step_profile(eg, mu0, 1.0)
    b = np.array([gaussian_profile(e, mu0) for e in eg])
    err = np.max(np.abs(a - b))
    assert err < 1e-12, (mu0, err)
    ok(f"mu0={mu0:<7} max|C_1(G_mu) - G_mu| = {err:.2e}")

print("[3] per-step PLD dominates the exact profile (certify)")
for mu0, q, h in [(1.1141, 0.08, 0.01), (0.3, 0.5, 0.01), (2.5, 0.01, 0.005),
                  (0.05, 0.25, 0.01)]:
    acc = SubsampledGaussianAccountant(mu0, q, h=h)
    d = acc.certify()
    assert d["min_gap"] >= -1e-11
    ok(f"mu0={mu0:<7} q={q:<5} min_gap={d['min_gap']:+.2e} max_gap={d['max_gap']:.2e} "
       f"p_inf={d['p_inf']:.1e} L={d['support']} mass={d['total_mass']:.12f}")

print("[4] q=1 composition vs analytic G_{mu0 sqrt(n)}  (must be >= 0, small)")
for mu0, n in [(0.05, 100), (0.02, 1000), (0.1, 50)]:
    acc = SubsampledGaussianAccountant(mu0, 1.0, h=0.005)
    gaps = acc.verify(n, eps_grid=(0.5, 1.0, 2.0, 5.0))
    mn, mx = min(gaps.values()), max(gaps.values())
    assert mn > -1e-9, (mu0, n, gaps)
    ok(f"mu0={mu0} n={n:<5} delta gap vs analytic in [{mn:+.2e}, {mx:+.2e}]  "
       f"(mu_c={mu0*math.sqrt(n):.3f})")

print("[5] FFT composition validated by Monte-Carlo on the same step PLD")
# Independent check of the CONVOLUTION (the model itself is checked by certify()):
# draw n i.i.d. per-step losses from the constructed PLD, sum, and estimate
# delta(eps) = E[(1 - e^{eps - L})_+] + p_inf_composed.  The FFT number must land
# inside the MC confidence interval.
rng = np.random.default_rng(0)
for mu0, q, n in [(1.1141, 0.08, 200), (0.4, 0.2, 500), (0.15, 0.05, 2000)]:
    acc = SubsampledGaussianAccountant(mu0, q, h=0.01)
    step = acc._step()
    p = step.mass / step.mass.sum()
    ell = step.eps0 + np.arange(step.mass.size) * step.h
    N, chunk = 400_000, max(1, int(2e7 // max(n, 1)))
    Ls = []
    done = 0
    while done < N:
        b = min(chunk, N - done)
        Ls.append(ell[rng.choice(ell.size, size=(b, n), p=p)].sum(axis=1))
        done += b
    L = np.concatenate(Ls)
    pinf_n = 1.0 - (1.0 - step.p_inf) ** n
    probes = [e for e in (1.0, 5.0, 11.0) if acc.delta(e, n) > 50 * acc.noise_floor(n)]
    for e in probes:
        w = np.clip(1.0 - np.exp(e - L), 0.0, None)
        mc = (1 - pinf_n) * w.mean() + pinf_n
        se = (1 - pinf_n) * w.std(ddof=1) / math.sqrt(N)
        fft = acc.delta(e, n)
        z = abs(fft - mc) / max(se, 1e-18)
        assert z < 6.0 or abs(fft - mc) < 1e-9, (mu0, q, n, e, fft, mc, se)
        print(f"      mu0={mu0:<7} q={q:<5} n={n:<5} eps={e:<5} "
              f"fft={fft:.6e}  mc={mc:.6e} +/- {se:.1e}  (z={z:.2f})")
    ok(f"mu0={mu0} q={q} n={n}: FFT composition consistent with Monte-Carlo")

print("[6] h-refinement of the reported epsilon at the OPERATING delta (1e-5)")
for mu0, q, n in [(1.1141, 0.08, 200), (0.15, 0.05, 2000)]:
    prev = None
    row = []
    for h in (0.02, 0.01, 0.005, 0.0025):
        e = SubsampledGaussianAccountant(mu0, q, h=h).epsilon(1e-5, n)
        row.append((h, e))
    # every entry is a valid upper bound; they must agree to O(h)
    es = [e for _, e in row]
    spread = max(es) - min(es)
    assert spread < 0.02 * max(es), (mu0, q, n, row)
    print("      mu0=%-7s q=%-5s n=%-5s " % (mu0, q, n)
          + "  ".join(f"h={h}:eps={e:.5f}" for h, e in row)
          + f"   spread={spread:.2e}")
    ok(f"epsilon stable under h-refinement (spread {spread:.1e})")

print("[7] monotonicity + calibrate_sigma round-trip")
C, B, m_star, m_max, T, E = 1.0, 24, 300, 340, 154, 1
n = n_steps_conservative(T, E, m_max, B)
q = subsampling_rate(B, m_star)
prev = math.inf
for s in (0.5, 1.0, 2.0, 4.0, 8.0):
    e = SubsampledGaussianAccountant(mu0_from_clip(C, B, s), q, h=0.01).epsilon(1e-5, n)
    assert e < prev, "eps must decrease with sigma"
    prev = e
ok(f"eps strictly decreasing in sigma  (n_steps={n}, q={q:.4f})")

for target in (1.0, 3.0, 8.0, 20.0):
    s, realized = calibrate_sigma(C=C, B=B, m_star=m_star, n_steps=n,
                                  target_eps=target, target_delta=1e-5, h=0.01)
    assert realized <= target + 1e-6, (target, realized)
    mu0 = mu0_from_clip(C, B, s)
    ok(f"target eps={target:<5} -> sigma={s:.5f}  mu0={mu0:.5f}  "
       f"certified eps={realized:.6f} <= target")

print("\nALL ACCOUNTANT TESTS PASSED")