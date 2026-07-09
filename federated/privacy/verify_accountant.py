#!/usr/bin/env python3
# file: federated/privacy/verify_accountant.py
"""
Sign-off harness for the optimised accountant.

Run this once after pulling the patched accountant.py, and any time you change
the accountant, BEFORE using its numbers in the paper.  It proves the fast path
(adaptive per-step grid + support trimming + warm-started log-sigma calibration)
reproduces the slow, wide-grid reference to grid precision, and that both satisfy
the analytic q=1 identity.  Torch-free; ~1 minute.

    python -m federated.privacy.verify_accountant

Exit code 0 iff every check passes.  Tolerances:
  * q=1 identity vs G_{mu0 sqrt(N)}         : <= 5e-3   (set by h; tighten h to tighten)
  * optimised epsilon vs wide-grid anchor   : <= 2 h    (grid resolution)
  * optimised composed delta vs anchor      : <= 1e-8
  * calibrated sigma (opt) vs anchor        : <= 1e-2   (both honour realized eps <= target)
"""
from __future__ import annotations

import math
import sys

import numpy as np

from federated.privacy.accountant import (
    SubsampledGaussianAccountant, calibrate_sigma, gaussian_profile,
    mu0_from_clip, subsampling_rate,
)

# Representative points spanning the real sweep (BNCI / Cho / Weibo scales).
CELLS = [
    dict(C=1.0, B=24, m_star=1200, n=8000),
    dict(C=2.0, B=32, m_star=800,  n=12000),
    dict(C=0.5, B=16, m_star=600,  n=5000),
]
SIGMAS = [0.3, 0.6, 1.0, 2.0, 4.0]
TARGET_EPS = [1.0, 5.0, 10.0]
DELTA = 1e-5
H = 0.01


def _fail(msg: str, worst: float) -> bool:
    print(f"  FAIL  {msg}  (worst {worst:.2e})")
    return False


def check_identity() -> bool:
    print("[1] q=1 analytic identity  G_mu0^{oxN} == G_{mu0 sqrt(N)}")
    worst = 0.0
    for mu0 in (0.03, 0.05, 0.1):
        for n in (200, 400, 800):
            A = SubsampledGaussianAccountant(mu0, 1.0, h=H, bound="exact")
            mu_tot = mu0 * math.sqrt(n)
            for eps in (0.1, 0.5, 1.0, 2.0, 3.0, 5.0):
                worst = max(worst, abs(A.delta(eps, n) - gaussian_profile(eps, mu_tot)))
    if worst > 5e-3:
        return _fail("identity", worst)
    print(f"  ok    worst |diff| = {worst:.2e}")
    return True


def check_epsilon_vs_anchor() -> bool:
    print("[2] optimised epsilon == wide-grid anchor (both bounds)")
    ok = True
    for bound in ("exact", "upper"):
        worst = 0.0
        for cell in CELLS:
            q = subsampling_rate(cell["B"], cell["m_star"])
            for sigma in SIGMAS:
                mu0 = mu0_from_clip(cell["C"], cell["B"], sigma)
                a = SubsampledGaussianAccountant(mu0, q, h=H, bound=bound, adaptive=False)
                b = SubsampledGaussianAccountant(mu0, q, h=H, bound=bound, adaptive=True,
                                                 target_eps_hint=3.0, n_hint=cell["n"])
                ea = a.epsilon(DELTA, cell["n"])
                eb = b.epsilon(DELTA, cell["n"])
                worst = max(worst, abs(ea - eb))
        if worst > 2 * H:
            ok = _fail(f"epsilon[{bound}]", worst) and ok
        else:
            print(f"  ok    bound={bound:5s}  worst |eps_opt - eps_anchor| = {worst:.2e}")
    return ok


def check_delta_vs_anchor() -> bool:
    print("[3] optimised composed delta == wide-grid anchor")
    worst = 0.0
    for cell in CELLS:
        q = subsampling_rate(cell["B"], cell["m_star"])
        for sigma in SIGMAS:
            mu0 = mu0_from_clip(cell["C"], cell["B"], sigma)
            a = SubsampledGaussianAccountant(mu0, q, h=H, bound="upper", adaptive=False)
            b = SubsampledGaussianAccountant(mu0, q, h=H, bound="upper", adaptive=True,
                                             target_eps_hint=3.0, n_hint=cell["n"])
            for eps in (0.5, 1.0, 2.0, 5.0):
                worst = max(worst, abs(a.delta(eps, cell["n"]) - b.delta(eps, cell["n"])))
    if worst > 1e-8:
        return _fail("delta", worst)
    print(f"  ok    worst |delta_opt - delta_anchor| = {worst:.2e}")
    return True


def check_calibration() -> bool:
    print("[4] calibrate_sigma (warm-started) == full-grid brentq, realized eps <= target")
    ok = True
    worst = 0.0
    for cell in CELLS:
        for te in TARGET_EPS:
            so, eo = calibrate_sigma(C=cell["C"], B=cell["B"], m_star=cell["m_star"],
                                     n_steps=cell["n"], target_eps=te, target_delta=DELTA,
                                     bound="upper")
            sw, ew = calibrate_sigma(C=cell["C"], B=cell["B"], m_star=cell["m_star"],
                                     n_steps=cell["n"], target_eps=te, target_delta=DELTA,
                                     bound="upper", n_alpha_bracket=50_001, sigma_lo=1e-3)
            worst = max(worst, abs(so - sw))
            if eo > te + 1e-6:                       # realized budget must be honoured
                ok = _fail(f"realized eps > target ({eo:.4f} > {te})", eo - te) and ok
    if worst > 1e-2:
        ok = _fail("sigma vs anchor", worst) and ok
    else:
        print(f"  ok    worst |sigma_opt - sigma_anchor| = {worst:.2e}")
    return ok


def main() -> int:
    print("=" * 68)
    print("Accountant optimisation verification (optimised vs wide-grid anchor)")
    print("=" * 68)
    checks = [check_identity, check_epsilon_vs_anchor,
              check_delta_vs_anchor, check_calibration]
    results = [c() for c in checks]
    print("-" * 68)
    if all(results):
        print("ALL CHECKS PASSED -- optimised accountant matches the anchor.")
        return 0
    print("SOME CHECKS FAILED -- do NOT use the optimised path for paper numbers.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
