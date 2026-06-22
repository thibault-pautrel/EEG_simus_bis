# file: tests/test_accountant.py
"""Unit tests for the f-DP/GDP subsampled-Gaussian accountant (paper-faithful)."""
import numpy as np
import pytest
from federated.privacy.accountant import (
    SubsampledGaussianAccountant, calibrate_sigma, gaussian_profile,
    mu0_from_clip, subsampling_rate, n_steps_conservative, cq_gmu_tradeoff,
)


def test_mu0_and_sensitivity():
    # Delta = 2C/B, mu0 = 2C/(B sigma)
    C, B, sigma = 1.5, 64, 2.0
    assert mu0_from_clip(C, B, sigma) == pytest.approx(2 * C / (B * sigma))
    assert mu0_from_clip(C, B, 0.0) == float("inf")          # sigma=0 -> no privacy


def test_subsampling_rate_and_steps():
    assert subsampling_rate(64, 256) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        subsampling_rate(300, 256)                            # B > m_star
    # tau = E_local * ceil(m_max/B); n = T*tau  (conservative, m_max)
    assert n_steps_conservative(T=50, local_epochs=6, m_max=300, B=64) == 50 * 6 * 5


def test_q1_reduces_to_gaussian_single_step():
    # C_1(G_mu) = G_mu : single-step delta must equal the Gaussian profile.
    mu0 = 1.3
    acc = SubsampledGaussianAccountant(mu0, q=1.0, h=0.01)
    for eps in [0.5, 1.0, 2.0, 3.0]:
        assert acc.delta(eps, 1) == pytest.approx(gaussian_profile(eps, mu0), abs=2e-3)


def test_gaussian_composition_golden():
    # GOLDEN: G_mu0^{otimes N} = G_{mu0 sqrt(N)} exactly.
    mu0, N = 0.20, 400
    acc = SubsampledGaussianAccountant(mu0, q=1.0, h=0.01, eps_lo=-20, eps_hi=40)
    mu_eff = mu0 * np.sqrt(N)
    for eps in [0.5, 1.0, 2.0, 3.0, 4.0]:
        assert acc.delta(eps, N) == pytest.approx(gaussian_profile(eps, mu_eff), abs=5e-4)


def test_tail_epsilon_at_1e_5():
    # eps(delta=1e-5) after composition must match the analytic Gaussian inverse.
    mu0, N = 0.10, 900
    acc = SubsampledGaussianAccountant(mu0, q=1.0, h=0.01, eps_lo=-25, eps_hi=60)
    mu_eff = mu0 * np.sqrt(N)
    from scipy.optimize import brentq
    eps_ana = brentq(lambda e: gaussian_profile(e, mu_eff) - 1e-5, 0.1, 50)
    eps_num = acc.epsilon(1e-5, N)
    assert eps_num == pytest.approx(eps_ana, abs=0.05)        # eps accurate to <0.05


def test_subsampling_monotone_in_q():
    # delta(eps) is non-decreasing in q (rarer participation -> more privacy).
    mu0, N, eps = 0.5, 200, 2.0
    deltas = [SubsampledGaussianAccountant(mu0, q, h=0.02).delta(eps, N)
              for q in (0.1, 0.25, 0.5, 0.75, 1.0)]
    assert all(d1 <= d2 + 1e-9 for d1, d2 in zip(deltas, deltas[1:]))


def test_tradeoff_symmetric_and_bounds():
    a = np.linspace(1e-4, 1 - 1e-4, 5001)
    f = cq_gmu_tradeoff(a, mu0=1.0, q=0.3)
    assert np.all(f >= -1e-9) and np.all(f <= 1 + 1e-9)
    assert np.all(np.diff(f) <= 1e-6)                          # non-increasing
    # symmetry of the trade-off function: f(f(a)) ~ a
    f_of_f = np.interp(f, a, f)
    assert np.max(np.abs(f_of_f - a)) < 5e-2


def test_calibrate_sigma_roundtrip():
    C, B, m_star, n = 1.0, 64, 256, 300
    sigma, eps = calibrate_sigma(C=C, B=B, m_star=m_star, n_steps=n,
                                 target_eps=3.0, target_delta=1e-5, h=0.02)
    assert sigma > 0
    acc = SubsampledGaussianAccountant(mu0_from_clip(C, B, sigma),
                                       subsampling_rate(B, m_star), h=0.02)
    assert acc.epsilon(1e-5, n) == pytest.approx(3.0, abs=0.05)


def test_sigma_zero_is_no_privacy_budget_object():
    # mu0=0 (sigma=inf path) -> delta 0 for any eps (vacuous), used as the
    # non-private control's accountant sentinel.
    acc = SubsampledGaussianAccountant(0.0, q=0.25)
    assert acc.delta(0.0, 1000) == 0.0
