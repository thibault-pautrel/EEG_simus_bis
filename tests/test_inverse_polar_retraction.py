# file: tests/test_inverse_polar_retraction.py
"""
Inverse polar retraction on Stiefel (the R_x^{-1} that PriRFed's RetAvg needs and
that ProjAvg/RLAvg avoid).  No SPDNet dependency — pure geometry on synthetic
column-orthonormal matrices.

Covers:
  * inverse_polar_retraction(W, W) == 0
  * EXACT round trip R_W(R_W^{-1}(Y)) == Y within the well-posed neighbourhood
    (machine precision, not first-order)
  * the recovered tangent vector is genuinely tangent at W
  * agreement with the RLAvg first-order lifting in the small-step regime, with a
    gap that shrinks as the step shrinks
  * the well-posedness guard raises for a far target (M + M^T not SPD)
"""
import torch
import pytest

from geometry.stiefel import (
    polar_projection, tangent_projection, lifting, retraction,
    inverse_polar_retraction,
)

DT = torch.float64


def _rand_stiefel(n, p, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, p, generator=g, dtype=DT))
    return Q


def _near(W, eps, seed=0):
    """A genuine Stiefel point at geodesic-ish distance ~eps from W."""
    g = torch.Generator().manual_seed(seed)
    Xi = tangent_projection(W, torch.randn(W.shape, generator=g, dtype=DT))
    Xi = Xi / Xi.norm()
    return retraction(W, eps * Xi)


def test_inverse_at_base_is_zero():
    W = _rand_stiefel(22, 11, seed=1)
    V = inverse_polar_retraction(W, W)
    assert torch.norm(V) < 1e-10


@pytest.mark.parametrize("eps", [1e-3, 1e-2, 5e-2, 1e-1, 2e-1])
def test_round_trip_exact(eps):
    W = _rand_stiefel(22, 11, seed=2)
    Y = _near(W, eps, seed=3)
    V = inverse_polar_retraction(W, Y)
    Yhat = retraction(W, V)
    assert torch.norm(Yhat - Y) < 1e-9                       # exact inverse


@pytest.mark.parametrize("eps", [1e-2, 1e-1, 2e-1])
def test_recovered_vector_is_tangent(eps):
    W = _rand_stiefel(18, 7, seed=4)
    Y = _near(W, eps, seed=5)
    V = inverse_polar_retraction(W, Y)
    assert torch.norm(W.T @ V + V.T @ W) < 1e-8              # tangency at W


def test_agrees_with_lifting_to_first_order_and_diverges():
    """inverse polar and the P_W lifting agree as step->0; gap grows with step."""
    W = _rand_stiefel(22, 11, seed=6)
    rels = []
    for eps in (1e-3, 1e-2, 1e-1):
        Y = _near(W, eps, seed=7)
        v_inv = inverse_polar_retraction(W, Y)
        v_lift = lifting(W, Y)
        rels.append(float((v_inv - v_lift).norm() / v_inv.norm()))
    assert rels[0] < 1e-4                                     # tiny at small step
    assert rels[0] < rels[1] < rels[2]                       # monotone in step


def test_guard_raises_for_far_target():
    """Far target -> M + M^T not SPD -> the retraction is not invertible there."""
    W = _rand_stiefel(22, 11, seed=8)
    Y = _rand_stiefel(22, 11, seed=999)                      # essentially unrelated
    with pytest.raises(ValueError, match="positive definite"):
        inverse_polar_retraction(W, Y)


def test_shape_and_tall_checks():
    W = _rand_stiefel(10, 4, seed=10)
    with pytest.raises(ValueError):
        inverse_polar_retraction(W, _rand_stiefel(10, 5, seed=11))   # shape mismatch
    with pytest.raises(ValueError):
        inverse_polar_retraction(torch.randn(4, 10, dtype=DT),
                                 torch.randn(4, 10, dtype=DT))       # wide, not tall
