# file: geometry/stiefel.py
"""
Stiefel-manifold primitives for the Riemannian federated aggregation rules and for
the DP tangent projection.

Isolated from any model or orchestration code, so they can be unit-tested on their own
and reused by the non-private and the DP paths without duplication.

CONVENTION.  A point on the compact Stiefel manifold St(n, p) is a TALL matrix W of
shape (n, p) with n >= p and W^T W = I_p (column-orthonormal).  This matches the BiMap
weight W in St(n_in, n_out) with forward Sigma -> W^T Sigma W.  A wide matrix would
silently use the wrong tangent algebra, so the routines below assert n >= p and fail
loudly instead.

All functions act on a SINGLE 2-D matrix, not a batch; callers iterate over named
parameters.

WHERE EACH ONE IS USED
    polar_projection         uf(.): SPDNet's post-step re-projection; the final step of
                             projavg / rlavg / retavg.
    tangent_projection       P_W: the DP mechanism -- per-sample gradients are projected
                             BEFORE clipping, and the ambient noise is projected after
                             being drawn (federated/privacy/dp_grad.py).
    lifting, retraction      rlavg (RFedRL).
    inverse_polar_retraction retavg (PriRFed baseline) only.

RFedRL's lifting is a FIRST-ORDER retraction, so its consensus-recovery error is
O(eps^2) in the base-point-to-client distance -- exact only in the small-step regime
federated rounds operate in.  RetAvg's inverse retraction is exact within the
neighbourhood where the polar retraction is invertible.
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
    """Orthogonal polar factor uf(X): the nearest column-orthonormal matrix.

    U @ Vh from the thin SVD X = U S Vh, i.e. the orthogonal factor of the polar
    decomposition X = (U Vh)(V S Vh).  This is the paper's uf(.) and the solution of the
    orthogonal Procrustes problem argmin_{Q^T Q = I} ||Q - X||_F.  Idempotent on
    orthonormal input.

    Args:
        X: matrix of shape (n, p) with n >= p.

    Returns:
        A column-orthonormal matrix of the same shape.
    """
    if X.shape[0] < X.shape[1]:
        raise ValueError(
            f"polar_projection expects a tall (n >= p) matrix, got {tuple(X.shape)}. "
            "BiMap Stiefel weights are (n_in, n_out) with n_out <= n_in.")
    U, _S, Vh = torch.linalg.svd(X.clone(), full_matrices=False)
    return U @ Vh


def tangent_projection(W: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """Project X onto the tangent space of St(n, p) at W.

    The tangent space at W is {V : W^T V + V^T W = 0}, and the orthogonal projector onto
    it is P_W(X) = X - W sym(W^T X), with sym(A) = (A + A^T)/2.

    This is the P_x of the DP mechanism.  Being an ORTHOGONAL projector is what makes the
    privacy argument work: it is evaluated at the current iterate, hence identical for
    neighbouring datasets, so clipping the projected per-sample gradients still gives
    Delta = 2C/B; and the projected ambient noise is i.i.d. N(0, sigma^2) in any
    orthonormal basis of the tangent space, so mu0 is unchanged.

    Args:
        W: a point on St(n, p).
        X: a matrix of the same shape (an ambient gradient, or ambient noise).

    Returns:
        A tangent vector at W.
    """
    W = W.clone()
    X = X.clone()
    # W^T X + X^T W == 2 sym(W^T X); the 0.5 below cancels that factor of 2.
    return X - 0.5 * W @ (W.T @ X + X.T @ W)


def lifting(W: torch.Tensor, W_target: torch.Tensor) -> torch.Tensor:
    """First-order log map: L_W(W_target) = P_W(W_target - W).

    Lifts a client weight into the tangent space at the current global point, so RFedRL
    can average the displacements there.
    """
    return tangent_projection(W, W_target.clone() - W.clone())


def retraction(W: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Polar retraction of the tangent vector V at W: R_W(V) = uf(W + V)."""
    return polar_projection(W.clone() + V.clone())


def inverse_polar_retraction(W: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """The tangent vector V at W with R_W(V) = uf(W + V) = Y.

    This is the R_x^{-1} that PriRFed's RetAvg aggregation (Huang et al. 2026, Eq. 8)
    requires and that the projection-based ProjAvg / RLAvg rules deliberately avoid.  It
    exists so the RetAvg baseline can be built without touching the projection-only paths.

    DERIVATION (polar retraction, column-orthonormal convention).  Write the polar
    decomposition W + V = Y S with S symmetric positive definite; the retraction condition
    uf(W + V) = Y fixes the orthonormal factor to Y.  Imposing tangency at W,
    W^T V + V^T W = 0 with V = Y S - W, gives

        W^T Y S + S Y^T W = 2 I_p ,        i.e.   M S + S M^T = 2 I_p ,   M := W^T Y,

    a continuous Lyapunov equation with a unique SPD solution whenever M has spectrum in
    the open right half plane (equivalently M + M^T > 0) -- which holds whenever Y is
    close enough to W, the small-step regime federated rounds operate in, the same domain
    caveat as RLAvg's first-order lifting.  Then V = Y S - W is tangent at W by
    construction, and uf(W + V) = uf(Y S) = Y because S is SPD.

    Consistency: inverse_polar_retraction(W, W) = 0 (M = I gives S = I), and
    retraction(W, inverse_polar_retraction(W, Y)) = Y exactly, inside the well-posed
    neighbourhood.

    Raises:
        ValueError: if M + M^T is not positive definite, i.e. Y lies outside the
            neighbourhood of W where the polar retraction is invertible.
    """
    if W.shape != Y.shape:
        raise ValueError(f"shape mismatch: W {tuple(W.shape)} vs Y {tuple(Y.shape)}")
    if W.shape[0] < W.shape[1]:
        raise ValueError(
            f"inverse_polar_retraction expects tall (n >= p) matrices, got "
            f"{tuple(W.shape)}.")

    W = W.detach().clone()
    Y = Y.detach().clone()
    M = W.T @ Y                                    # (p, p)

    sym_M = 0.5 * (M + M.T)
    evals = torch.linalg.eigvalsh(sym_M)
    if float(evals.min()) <= 1e-9:
        raise ValueError(
            "inverse_polar_retraction: M + M^T is not positive definite "
            f"(min eig {float(evals.min()):.3e}); Y is outside the well-posed "
            "neighbourhood of W where the polar retraction is invertible.")

    S = _solve_lyapunov_spd(
        M, 2.0 * torch.eye(M.shape[0], dtype=M.dtype, device=M.device))
    S = 0.5 * (S + S.T)                            # re-symmetrise against round-off
    return Y @ S - W


def _solve_lyapunov_spd(M: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Solve the continuous Lyapunov equation M S + S M^T = Q for S.

    Solved directly in Kronecker form: vec(M S + S M^T) = (I (x) M + M (x) I) vec(S),
    so S is recovered from a single p^2 x p^2 linear solve.  The system is non-singular
    precisely when no two eigenvalues of M sum to zero, which the caller's M + M^T > 0
    check guarantees.

    A Bartels-Stewart / spectral solver would be the right choice at scale, but the BiMap
    blocks here are small (p = hidden_dim, typically <= ~16, so the Kronecker system is at
    most 256 x 256) and the direct solve is both cheaper to trust and accurate.  Note that
    diagonalising the SYMMETRIC PART of M would NOT be valid: M is not symmetric in general.
    """
    p = M.shape[0]
    eye = torch.eye(p, dtype=M.dtype, device=M.device)
    K = torch.kron(eye, M) + torch.kron(M, eye)
    s = torch.linalg.solve(K, Q.reshape(-1))
    return s.reshape(p, p)


if __name__ == "__main__":
    torch.manual_seed(0)

    def _rand_stiefel(n: int, p: int) -> torch.Tensor:
        Q, _ = torch.linalg.qr(torch.randn(n, p))
        return Q

    n, p = 22, 8
    I = torch.eye(p)
    W = _rand_stiefel(n, p)
    W2 = _rand_stiefel(n, p)

    # polar projection lands on the manifold and is idempotent there
    U = polar_projection(torch.randn(n, p))
    assert torch.norm(U.T @ U - I) < 1e-4, "polar factor is not orthonormal"
    assert torch.norm(polar_projection(U) - U) < 1e-5, "uf is not idempotent"

    # tangent projection is a projector onto the tangent space
    V = tangent_projection(W, torch.randn(n, p))
    assert torch.norm(W.T @ V + V.T @ W) < 1e-4, "not tangent"
    assert torch.norm(tangent_projection(W, V) - V) < 1e-4, "not idempotent"
    # ... and it is an ORTHOGONAL projector: it never lengthens a vector.  This is what
    # makes clipping AFTER the projection at least as informative as clipping before.
    X = torch.randn(n, p)
    assert torch.norm(tangent_projection(W, X)) <= torch.norm(X) + 1e-5, "not a contraction"

    # rlavg: lift then retract stays on the manifold
    R = retraction(W, lifting(W, W2))
    assert torch.norm(R.T @ R - I) < 1e-4, "rlavg retraction left the manifold"

    # projavg recovers a common point exactly (consensus)
    avg = sum(W2.clone() for _ in range(5)) / 5
    assert torch.norm(polar_projection(avg) - W2) < 1e-4, "ProjAvg consensus failed"

    # retavg: the inverse retraction is an exact right inverse near W
    assert torch.norm(inverse_polar_retraction(W, W)) < 1e-5, "R^-1(W, W) != 0"
    W_near = polar_projection(W + 0.05 * torch.randn(n, p))
    V_inv = inverse_polar_retraction(W, W_near)
    assert torch.norm(W.T @ V_inv + V_inv.T @ W) < 1e-4, "R^-1 is not tangent"
    assert torch.norm(retraction(W, V_inv) - W_near) < 1e-4, "R(R^-1(Y)) != Y"

    # rlavg's first-order lifting agrees with the exact inverse retraction to O(eps^2)
    err = torch.norm(lifting(W, W_near) - V_inv) / torch.norm(V_inv)
    assert err < 0.1, f"first-order lifting is off by {float(err):.3f} at eps=0.05"

    print("geometry/stiefel.py: all self-tests passed "
          f"(first-order lifting vs exact R^-1 at eps=0.05: {float(err):.1e} relative)")