# file: tests/test_prirfed_accountant.py
"""
PriRFed-native accounting (Theorem 7, full participation) as a comparison baseline.
Torch-free (numpy/scipy), like test_accountant.py.

The central correctness pin is the T=1 coincidence: with no outer composition,
PriRFed's budget equals DP-FedRie's exactly, so sigma_A == sigma_B.  As T grows,
PriRFed's scalarise-per-round-then-compose wrapper can only LOSE relative to the
single T*tau-fold tensor, so sigma_A >= sigma_B and the ratio is non-decreasing.

Covers:
  * T=1: sigma_prirfed == sigma_ours (ratio == 1) and realized eps match
  * T>1: sigma_prirfed >= sigma_ours (accounting tax >= 1)
  * ratio monotone non-decreasing in T
  * Theorem-7 epsilon is monotone decreasing in sigma (calibration well-posed)
  * the chosen branch is reported ('basic' or 'advanced')
"""
import math
import numpy as np
import pytest

from federated.privacy.accountant import (
    SubsampledGaussianAccountant, mu0_from_clip, subsampling_rate,
)
from federated.privacy.prirfed_accountant import (
    prirfed_theorem7_epsilon, calibrate_sigma_prirfed, compare_accountants,
)

# small sizes keep n_steps tiny so the FFT compositions are fast; the identities
# are scale-free.
SMALL = dict(C=2.0, B=8, m_star=64, m_max=72, local_epochs=1,
             target_eps=3.0, target_delta=1e-5, bound="exact", h=0.1)


def test_T1_coincidence_exact():
    """At T=1 the two accountants must give the same sigma (no outer composition)."""
    b = compare_accountants(T=1, **SMALL)
    assert b.sigma_ratio == pytest.approx(1.0, abs=1e-3)
    assert b.sigma_prirfed == pytest.approx(b.sigma_ours, rel=2e-3)
    assert b.realized_eps_prirfed == pytest.approx(b.realized_eps_ours, abs=5e-2)


@pytest.mark.parametrize("T", [2, 4, 8])
def test_prirfed_never_tighter_than_ours(T):
    """sigma_A >= sigma_B for T>1: PriRFed's wrapper cannot beat the exact tensor."""
    b = compare_accountants(T=T, **SMALL)
    assert b.sigma_prirfed >= b.sigma_ours - 1e-6
    assert b.sigma_ratio >= 1.0 - 1e-6


def test_ratio_monotone_in_T():
    """The accounting tax is non-decreasing in the number of rounds."""
    ratios = [compare_accountants(T=T, **SMALL).sigma_ratio for T in (1, 2, 4, 8)]
    assert ratios[0] == pytest.approx(1.0, abs=1e-3)
    for a, b in zip(ratios, ratios[1:]):
        assert b >= a - 1e-3                       # non-decreasing (within tol)


def test_theorem7_epsilon_monotone_in_sigma():
    """eps' decreases as sigma grows (so sigma-calibration is a valid root-find)."""
    q = subsampling_rate(8, 64)
    tau, T = 9, 4
    eps_prev = math.inf
    for sigma in (0.3, 0.6, 1.0, 2.0, 4.0):
        acc = SubsampledGaussianAccountant(mu0_from_clip(2.0, 8, sigma), q,
                                           h=0.1, bound="exact")
        e, info = prirfed_theorem7_epsilon(acc, tau, T, 1e-5, n_dhat=48)
        assert e <= eps_prev + 1e-6                # non-increasing in sigma
        assert info["branch"] in ("basic", "advanced")
        eps_prev = e


def test_calibrate_prirfed_honours_target():
    sigma, realized, info = calibrate_sigma_prirfed(
        C=2.0, B=8, m_star=64, tau=9, T=4,
        target_eps=3.0, target_delta=1e-5, h=0.1, bound="exact", n_dhat=48)
    assert sigma > 0
    assert realized <= 3.0 + 1e-2                  # target honoured (conservative)
    assert info["branch"] in ("basic", "advanced")


def test_full_participation_no_client_amplification():
    """Sanity: the wrapper is the rho=1 form (eps_tilde = eps_r), so at T=1 with
    one local step it is just the single-release subsampled-Gaussian budget."""
    q = subsampling_rate(8, 64)
    acc = SubsampledGaussianAccountant(mu0_from_clip(2.0, 8, 1.0), q, h=0.1, bound="exact")
    e_prirfed, _ = prirfed_theorem7_epsilon(acc, tau=1, T=1, target_delta=1e-5, n_dhat=48)
    e_direct = acc.epsilon(1e-5, 1)                # one release, no composition
    assert e_prirfed == pytest.approx(e_direct, abs=5e-2)
