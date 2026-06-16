# file: geometry/stiefel.py
"""
Stiefel-manifold primitives for Riemannian federated aggregation.

These four functions are the geometric core of the RFedProj / RFedRL
aggregation rules (Table 5 of the paper).  They are kept here, isolated from
any orchestration or model code, so they can be unit-tested on their own and
reused by both the non-DP and DP aggregation paths without duplication.

Conventions
-----------
A point on the (compact) Stiefel manifold St(n, p) is a tall matrix
``W`` of shape ``(n, p)`` with ``n >= p`` and ``W.T @ W = I_p`` (column-
orthonormal).  This matches the BiMap weight convention
``Sigma -> W^T Sigma W`` with ``W in St(n_chan, d)`` used by SPDNet.

All functions operate on a single 2-D matrix (not a batch).  Callers iterate
over named parameters and apply these per weight.

Verified numerically (orthogonality / tangency residuals ~1e-6; RFedRL is a
first-order retraction, so its consensus-recovery error is O(eps^2) in the
base-point-to-client distance — exact only in the small-step regime that
federated rounds operate in).
"""

from __future__ import annotations

import torch

__all__ = [
    "polar_projection",
    "tangent_projection",
    "lifting",
    "retraction",
]


def polar_projection(X: torch.Tensor) -> torch.Tensor:
    """Orthogonal polar factor ``uf(X)`` = nearest column-orthonormal matrix.

    Computes ``U @ Vh`` from the thin SVD ``X = U S Vh``, i.e. the orthogonal
    factor of the polar decomposition ``X = (U Vh)(V S Vh)``.  This is the
    paper's ``uf(.)`` and the solution of the orthogonal Procrustes problem
    ``argmin_{Q^T Q = I} ||Q - X||_F``.  Idempotent on orthonormal input.

    Convention: this module assumes a TALL matrix ``W`` of shape ``(n, p)`` with
    ``n >= p`` and ``W^T W = I_p`` (column-orthonormal), matching the BiMap
    weight ``W in St(n_in, n_out)`` with forward ``Sigma -> W^T Sigma W``.  The
    tangent / lifting / retraction routines below all rely on this column-
    orthonormal convention; a wide matrix would silently use the wrong tangent
    algebra, so we assert ``n >= p`` here to fail loudly instead.

    Args:
        X: Matrix of shape ``(n, p)`` with ``n >= p``.

    Returns:
        Column-orthonormal matrix of the same shape as ``X``.
    """
    if X.shape[0] < X.shape[1]:
        raise ValueError(
            f"polar_projection expects a tall (n >= p) matrix, got {tuple(X.shape)}. "
            "BiMap Stiefel weights are (n_in, n_out) with n_out <= n_in.")
    X = X.clone()
    U, _S, Vh = torch.linalg.svd(X, full_matrices=False)
    return U @ Vh


def tangent_projection(W: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Project ``X`` onto the tangent space of St(n, p) at ``W``.

    The tangent space at ``W`` is ``{V : W^T V + V^T W = 0}`` and the
    orthogonal projector is ``P_W(X) = X - W * sym(W^T X)`` where
    ``sym(A) = (A + A^T) / 2``.

    Args:
        W: Point on the Stiefel manifold, shape ``(n, p)``.
        X: Matrix to project, same shape as ``W``.

    Returns:
        Tangent vector at ``W``, same shape as ``W``.
    """
    W = W.clone()
    X = X.clone()
    # W^T X + X^T W == 2 * sym(W^T X); the 0.5 below cancels the factor of 2.
    wtx_sym = W.T @ X + X.T @ W
    return X - 0.5 * W @ wtx_sym


def lifting(W: torch.Tensor, W_target: torch.Tensor) -> torch.Tensor:
    """First-order log map: tangent vector at ``W`` pointing toward ``W_target``.

    ``L_W(W_target) = P_W(W_target - W)``.  Used by RFedRL to lift each client
    weight into the tangent space at the current global point before averaging.

    Args:
        W: Base point on the Stiefel manifold.
        W_target: Target point on the Stiefel manifold.

    Returns:
        Tangent vector at ``W``.
    """
    return tangent_projection(W, W_target.clone() - W.clone())


def retraction(W: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Polar retraction of tangent vector ``V`` at ``W`` back to the manifold.

    ``R_W(V) = uf(W + V)``.  Used by RFedRL after averaging tangent vectors.

    Args:
        W: Base point on the Stiefel manifold.
        V: Tangent vector at ``W``.

    Returns:
        Point on the Stiefel manifold.
    """
    return polar_projection(W.clone() + V.clone())


# --------------------------------------------------------------------------- #
#  Self-test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(0)

    def _rand_stiefel(n: int, p: int) -> torch.Tensor:
        Q, _ = torch.linalg.qr(torch.randn(n, p))
        return Q

    n, p = 22, 8
    I = torch.eye(p)
    W = _rand_stiefel(n, p)
    W2 = _rand_stiefel(n, p)

    U = polar_projection(torch.randn(n, p))
    assert torch.norm(U.T @ U - I) < 1e-4, "polar not orthonormal"

    V = tangent_projection(W, torch.randn(n, p))
    assert torch.norm(W.T @ V + V.T @ W) < 1e-4, "not tangent"
    assert torch.norm(tangent_projection(W, V) - V) < 1e-4, "not idempotent"

    assert torch.norm(retraction(W, lifting(W, W2)).T @ retraction(W, lifting(W, W2)) - I) < 1e-4

    # ProjAvg recovers a common point exactly
    avg = sum(W2.clone() for _ in range(5)) / 5
    assert torch.norm(polar_projection(avg) - W2) < 1e-4, "ProjAvg consensus failed"

    print("geometry/stiefel.py: all self-tests passed")