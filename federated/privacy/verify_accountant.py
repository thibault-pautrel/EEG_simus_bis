#!/usr/bin/env python3
# file: federated/privacy/verify_accountant.py
"""
Sign-off harness for the accountant.  Run it before any number from accountant.py
goes into the paper, and after any change to it.

    python -m federated.privacy.verify_accountant

Exit code 0 iff every check passes.  Torch-free; about a minute.

WHAT IT CHECKS, AND WHY EACH ONE IS THE RIGHT CHECK

[1] CERTIFICATION.  The composed epsilon is an upper bound only because the per-step PLD
    DOMINATES the exact profile.  certify() re-derives the profile from the constructed
    PLD on a dense probe grid and requires the gap to be >= 0 everywhere.  This is the
    load-bearing check: if it fails, every reported epsilon is unjustified, and no amount
    of agreement elsewhere rescues it.

[2] q = 1 ANALYTIC IDENTITY.  Without subsampling the composition has a closed form:
    G_mu0^{otimes n} = G_{mu0 sqrt(n)}.  The accountant must reproduce it, from ABOVE
    (it is an upper bound) and to within the lattice resolution.  This catches
    lattice-offset and composition bugs that certification alone would not.

[3] MONOTONICITY.  epsilon must decrease in sigma and increase in n_steps.  Cheap, and
    it catches sign errors and cache-key collisions in the composed-PLD memo.

[4] CALIBRATION HONOURS THE TARGET.  calibrate_sigma must return a sigma whose CERTIFIED
    epsilon is <= target_eps -- never a hair above it.  The calibrator brackets and then
    bumps sigma up until this holds, so a failure here means the guard is broken and the
    reported budget is optimistic.

[5] C-LINEARITY.  C and sigma enter only through mu0 = 2C/(B sigma), so sigma is linear in
    C: sigma(C) = C * sigma(1).  orchestration.py relies on this when it calibrates at the
    real clip constant, and prirfed_accountant.py relies on it when it claims the
    accounting tax is C-invariant.  Verifying it here pins both.

[6] NOISE FLOOR.  The composed delta cannot be resolved below the accountant's own p_inf:
    delta(eps) = E[(1 - e^{eps - ell})_+] + p_inf >= p_inf for EVERY eps.  A target delta
    below that floor is therefore unachievable at any finite epsilon, and the accountant
    must say so -- by raising, or by returning +inf.  What it must never do is return a
    finite epsilon, which would be pure round-off dressed up as a privacy guarantee.
"""

from __future__ import annotations

import math
import sys

from federated.privacy.accountant import (
    SubsampledGaussianAccountant,
    calibrate_sigma,
    gaussian_profile,
    mu0_from_clip,
    subsampling_rate,
)

# Cells spanning the real sweep (BNCI / Cho / Weibo scales).
CELLS = [
    dict(C=1.0, B=24, m_star=1200, n=8000),
    dict(C=2.0, B=32, m_star=800, n=12000),
    dict(C=0.5, B=16, m_star=600, n=5000),
]
SIGMAS = [0.3, 0.6, 1.0, 2.0, 4.0]
DELTA = 1e-5
H = 0.01

# calibrate_sigma root-finds, so every call is many epsilon() evaluations.  The
# properties being checked (does the guard honour the target? is sigma linear in C?)
# are structural and hold at any n_steps, so the calibration checks run on a smaller
# composition budget -- which keeps the whole harness at a couple of minutes rather
# than half an hour.
CALIB_CELLS = [
    dict(C=1.0, B=24, m_star=1200, n=2000),
    dict(C=2.0, B=32, m_star=800, n=2000),
]
TARGET_EPS = [1.0, 3.0]


def _ok(msg: str) -> bool:
    print(f"  ok    {msg}")
    return True


def _fail(msg: str) -> bool:
    print(f"  FAIL  {msg}")
    return False


def check_certification() -> bool:
    print("[1] per-step PLD dominates the exact profile (the certificate)")
    worst = math.inf
    for cell in CELLS:
        q = subsampling_rate(cell["B"], cell["m_star"])
        for sigma in SIGMAS:
            mu0 = mu0_from_clip(cell["C"], cell["B"], sigma)
            try:
                gap = SubsampledGaussianAccountant(mu0, q, h=H).certify()["min_gap"]
            except AssertionError as e:
                return _fail(f"certify() raised: {e}")
            worst = min(worst, gap)
    # Exactly-zero gaps are expected at the lattice points; only a real shortfall
    # (beyond double-precision round-off) breaks the bound.
    if worst < -1e-11:
        return _fail(f"PLD undershoots the exact profile (min gap {worst:.2e})")
    return _ok(f"worst min_gap = {worst:.2e}  (>= -1e-11 required)")


def check_identity() -> bool:
    print("[2] q = 1 analytic identity:  G_mu0^{otimes n} == G_{mu0 sqrt(n)}")
    worst_over = 0.0
    worst_under = 0.0
    for mu0 in (0.03, 0.05, 0.1):
        for n in (200, 400, 800):
            acc = SubsampledGaussianAccountant(mu0, 1.0, h=H)
            mu_total = mu0 * math.sqrt(n)
            for eps in (0.1, 0.5, 1.0, 2.0, 3.0, 5.0):
                diff = acc.delta(eps, n) - gaussian_profile(eps, mu_total)
                worst_over = max(worst_over, diff)
                worst_under = min(worst_under, diff)
    if worst_under < -1e-9:
        return _fail(f"accountant reports delta BELOW the analytic truth "
                     f"({worst_under:.2e}): the bound is not an upper bound")
    if worst_over > 5e-3:
        return _fail(f"accountant is loose by {worst_over:.2e} (> 5e-3); tighten h")
    return _ok(f"upper bound, slack in [0, {worst_over:.2e}]")


def check_monotonicity() -> bool:
    print("[3] epsilon decreases in sigma, increases in n_steps")
    for cell in CELLS:
        q = subsampling_rate(cell["B"], cell["m_star"])
        eps_by_sigma = []
        for sigma in SIGMAS:
            mu0 = mu0_from_clip(cell["C"], cell["B"], sigma)
            eps_by_sigma.append(
                SubsampledGaussianAccountant(mu0, q, h=H).epsilon(DELTA, cell["n"]))
        if any(a < b - 1e-6 for a, b in zip(eps_by_sigma, eps_by_sigma[1:])):
            return _fail(f"epsilon not decreasing in sigma: {eps_by_sigma}")

        mu0 = mu0_from_clip(cell["C"], cell["B"], 1.0)
        acc = SubsampledGaussianAccountant(mu0, q, h=H)
        eps_by_n = [acc.epsilon(DELTA, n) for n in (1000, 2000, 4000, 8000)]
        if any(a > b + 1e-6 for a, b in zip(eps_by_n, eps_by_n[1:])):
            return _fail(f"epsilon not increasing in n_steps: {eps_by_n}")
    return _ok("monotone in both arguments")


def check_calibration() -> bool:
    print("[4] calibrate_sigma honours the target (realized eps <= target)")
    worst_overshoot = 0.0
    for cell in CALIB_CELLS:
        for target in TARGET_EPS:
            sigma, realized = calibrate_sigma(
                C=cell["C"], B=cell["B"], m_star=cell["m_star"], n_steps=cell["n"],
                target_eps=target, target_delta=DELTA, h=H)
            if realized > target + 1e-6:
                return _fail(f"realized eps {realized:.6f} > target {target} "
                             f"at sigma={sigma:.4f}")
            worst_overshoot = max(worst_overshoot, target - realized)
    return _ok(f"every realized eps <= target (worst slack {worst_overshoot:.2e})")


def check_c_linearity() -> bool:
    print("[5] sigma is linear in C  (orchestration + PriRFed tax both depend on this)")
    worst = 0.0
    for cell in CALIB_CELLS:
        for target in TARGET_EPS:
            s_unit, _ = calibrate_sigma(
                C=1.0, B=cell["B"], m_star=cell["m_star"], n_steps=cell["n"],
                target_eps=target, target_delta=DELTA, h=H)
            s_real, _ = calibrate_sigma(
                C=cell["C"], B=cell["B"], m_star=cell["m_star"], n_steps=cell["n"],
                target_eps=target, target_delta=DELTA, h=H)
            rel = abs(s_unit * cell["C"] - s_real) / max(s_real, 1e-12)
            worst = max(worst, rel)
    if worst > 1e-6:
        return _fail(f"sigma(C) != C * sigma(1): worst relative error {worst:.2e}")
    return _ok(f"sigma(C) == C * sigma(1) to {worst:.2e} relative")


def check_noise_floor() -> bool:
    print("[6] a target delta below the numerical noise floor is REFUSED")
    cell = CELLS[0]
    q = subsampling_rate(cell["B"], cell["m_star"])
    acc = SubsampledGaussianAccountant(
        mu0_from_clip(cell["C"], cell["B"], 1.0), q, h=H)
    floor = acc.noise_floor(cell["n"])
    if floor <= 0.0:
        return _ok("noise floor is exactly 0 (nothing to refuse)")

    # Either refusal is correct: raising, or returning +inf (no finite eps achieves a
    # delta below p_inf).  A FINITE eps here would be round-off masquerading as privacy.
    try:
        eps = acc.epsilon(floor / 10.0, cell["n"])
    except ValueError:
        return _ok(f"delta below the floor ({floor:.2e}) raises, as it must")
    if math.isinf(eps):
        return _ok(f"delta below the floor ({floor:.2e}) returns +inf: unachievable "
                   "at any finite eps, which is the correct refusal")
    return _fail(f"an unresolvable delta ({floor / 10:.2e} < floor {floor:.2e}) "
                 f"returned a FINITE eps = {eps:.4f}; that number is round-off")


def main() -> int:
    print("=" * 72)
    print("Accountant sign-off  (certification, identity, monotonicity, calibration)")
    print("=" * 72)
    checks = [
        check_certification,
        check_identity,
        check_monotonicity,
        check_calibration,
        check_c_linearity,
        check_noise_floor,
    ]
    results = [check() for check in checks]
    print("-" * 72)
    if all(results):
        print("ALL CHECKS PASSED -- the reported epsilon is a certified upper bound.")
        return 0
    print("SOME CHECKS FAILED -- do NOT use these numbers.")
    return 1


if __name__ == "__main__":
    sys.exit(main())