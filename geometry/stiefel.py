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
    "inverse_polar_retraction",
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


def inverse_polar_retraction(W: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Inverse of the polar retraction: the tangent vector ``V`` at ``W`` with
    ``R_W(V) = uf(W + V) = Y``.

    This is the ``R_x^{-1}`` that PriRFed's RetAvg aggregation (Huang et al. 2026,
    Eq. 8) requires and that the projection-based ProjAvg/RLAvg rules deliberately
    avoid.  It exists so the RetAvg baseline can be built without touching the
    projection-only paths.

    Derivation (polar retraction, column-orthonormal convention).  Writing the
    polar factor as ``W + V = Y S`` with ``S`` symmetric positive definite (the
    SPD factor of the polar decomposition of ``W + V``), the retraction condition
    ``uf(W + V) = Y`` fixes the orthonormal factor to ``Y``.  Imposing tangency at
    ``W``, ``W^T V + V^T W = 0`` with ``V = Y S - W``, gives

        W^T Y S + S Y^T W = 2 I_p ,        i.e.   M S + S M^T = 2 I_p ,

    a continuous Lyapunov equation in the SPD unknown ``S`` with ``M := W^T Y``.
    It has a unique SPD solution when ``M`` has spectrum in the open right half
    plane (equivalently ``M + M^T succ 0``), which holds whenever ``Y`` is close
    enough to ``W`` -- the small-step regime federated rounds operate in, the same
    domain caveat as the first-order RLAvg lifting above.  Then ``V = Y S - W`` is
    tangent at ``W`` by construction and ``uf(W + V) = uf(Y S) = Y`` since ``S`` is
    SPD, so ``R_W(V) = Y``.

    Consistency:  ``inverse_polar_retraction(W, W) = 0`` (``M = I`` gives
    ``S = I``), and ``retraction(W, inverse_polar_retraction(W, Y)) = Y`` exactly
    within the well-posed neighbourhood.

    Args:
        W: Base point on the Stiefel manifold, shape ``(n, p)`` with ``n >= p``.
        Y: Target point on the Stiefel manifold, same shape as ``W``.

    Returns:
        Tangent vector ``V`` at ``W`` with ``uf(W + V) = Y``.

    Raises:
        ValueError: if ``M + M^T`` is not positive definite (``Y`` outside the
            well-posed neighbourhood of ``W``), where the polar retraction is not
            invertible.
    """
    if W.shape != Y.shape:
        raise ValueError(f"shape mismatch: W {tuple(W.shape)} vs Y {tuple(Y.shape)}")
    if W.shape[0] < W.shape[1]:
        raise ValueError(
            f"inverse_polar_retraction expects tall (n >= p) matrices, got "
            f"{tuple(W.shape)}.")
    W = W.detach().clone()
    Y = Y.detach().clone()
    M = W.T @ Y                                   # (p, p)
    sym_M = 0.5 * (M + M.T)
    # Well-posedness: M + M^T must be SPD for a unique SPD Lyapunov solution.
    evals = torch.linalg.eigvalsh(sym_M)
    if float(evals.min()) <= 1e-9:
        raise ValueError(
            "inverse_polar_retraction: M + M^T is not positive definite "
            f"(min eig {float(evals.min()):.3e}); Y is outside the well-posed "
            "neighbourhood of W where the polar retraction is invertible.")
    S = _solve_lyapunov_spd(M, 2.0 * torch.eye(M.shape[0], dtype=M.dtype, device=M.device))
    S = 0.5 * (S + S.T)                           # re-symmetrise against round-off
    return Y @ S - W


def _solve_lyapunov_spd(M: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Solve the continuous Lyapunov equation ``M S + S M^T = Q`` for ``S``.

    Solved by eigendecomposition of the symmetric part is not valid for general
    ``M``; we use the standard Bartels--Stewart-style spectral solution via the
    (real) eigdecomposition of ``M``.  For the small ``p x p`` BiMap blocks here
    (p = hidden_dim, typically <= ~16) this is cheap and accurate.  We assemble
    the solution from the Kronecker form ``(I (x) M + M (x) I) vec(S) = vec(Q)``,
    which is well conditioned precisely when ``M`` has no two eigenvalues summing
    to zero -- guaranteed by the SPD ``M + M^T`` check in the caller.
    """
    p = M.shape[0]
    I = torch.eye(p, dtype=M.dtype, device=M.device)
    # (I kron M) + (M kron I) acting on vec(S) (column-major vec via reshape T trick).
    K = torch.kron(I, M) + torch.kron(M, I)
    s = torch.linalg.solve(K, Q.reshape(-1))
    return s.reshape(p, p)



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