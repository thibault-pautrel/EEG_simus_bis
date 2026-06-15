# file: data/datasets.py
"""
PyTorch Dataset classes and a single factory that routes any data source to
the right one.

The factory `build_dataset(X, y, kind)` is the linchpin of the synthetic/real
modularity: every code path (centralized or federated, real EEG or synthetic
Wishart) calls it, so SPDNet input is constructed identically regardless of
origin and precomputed SPD matrices are never re-covarianced.

    kind = 'raw'         -> RawEEGDataset       (EEGNet; input (N, C, T))
    kind = 'covariance'  -> CovarianceDataset   (SPDNet; estimate cov from (N, C, T))
    kind = 'spd'         -> SPDMatrixDataset    (SPDNet; passthrough (N, d, d))
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

__all__ = [
    "RawEEGDataset",
    "CovarianceDataset",
    "SPDMatrixDataset",
    "build_dataset",
    "make_loader",
]


# --------------------------------------------------------------------------- #
#  Raw EEG (EEGNet)
# --------------------------------------------------------------------------- #
class RawEEGDataset(Dataset):
    """Raw EEG trials for EEGNet, with z-score normalization.

    Args:
        X: (N, C, T) raw signals.
        y: (N,) integer labels.
        normalize: apply z-score normalization.
        normalization_type: 'per_trial' (each trial/channel independently) or
            'global' (training-set statistics across trials).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray,
                 normalize: bool = True, normalization_type: str = "per_trial"):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3:
            raise ValueError(f"RawEEGDataset expects (N, C, T), got {X.shape}")
        if normalize:
            if normalization_type == "per_trial":
                mean = X.mean(axis=-1, keepdims=True)
                std = np.maximum(X.std(axis=-1, keepdims=True), 1e-8)
                X = ((X - mean) / std).astype(np.float32)
            elif normalization_type == "global":
                mean = X.mean(axis=(0, 2), keepdims=True)
                std = np.maximum(X.std(axis=(0, 2), keepdims=True), 1e-8)
                X = ((X - mean) / std).astype(np.float32)
            else:
                raise ValueError(f"Unknown normalization_type: {normalization_type!r}")
        self.X = X
        self.y = np.asarray(y, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx]).float().unsqueeze(0)  # (1, C, T)
        return x, torch.tensor(self.y[idx], dtype=torch.long)


# --------------------------------------------------------------------------- #
#  Covariance from raw EEG (SPDNet)
# --------------------------------------------------------------------------- #
class CovarianceDataset(Dataset):
    """Estimate per-trial spatial covariances from raw EEG for SPDNet.

    Args:
        X: (N, C, T) raw signals.
        y: (N,) labels.
        estimator: 'scm' (sample covariance) or 'lwf' (Ledoit-Wolf shrinkage).
        shrinkage: shrinkage intensity for 'lwf'.
        regularization: diagonal floor for strict PD (default 1e-6).
        scale: divide covariances by this (numerical stability for LogEig).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray,
                 estimator: str = "scm", shrinkage: float = 0.0,
                 regularization: float = 1e-6, scale: float = 1.0):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3:
            raise ValueError(f"CovarianceDataset expects raw (N, C, T), got {X.shape}. "
                             "For precomputed SPD matrices use SPDMatrixDataset / kind='spd'.")
        self.covs = self._compute(X, estimator, shrinkage, regularization)
        if scale != 1.0:
            self.covs = (self.covs / np.float32(scale)).astype(np.float32)
        self.y = np.asarray(y, dtype=np.int64)

    @staticmethod
    def _compute(X, estimator, shrinkage, reg):
        N, C, _T = X.shape
        T = X.shape[2]
        covs = np.empty((N, C, C), dtype=np.float32)
        eye = np.eye(C, dtype=np.float32)
        for i in range(N):
            tr = X[i] - X[i].mean(axis=1, keepdims=True)
            cov = (tr @ tr.T) / (T - 1)
            cov = 0.5 * (cov + cov.T)  # enforce exact symmetry
            if estimator == "scm":
                covs[i] = cov + reg * eye
            elif estimator == "lwf":
                shrunk = (1 - shrinkage) * cov + shrinkage * (np.trace(cov) / C) * eye
                covs[i] = shrunk + reg * eye
            else:
                raise ValueError(f"Unknown estimator: {estimator!r}. Use 'scm' or 'lwf'.")
        return covs

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        return torch.from_numpy(self.covs[idx]).float(), torch.tensor(self.y[idx], dtype=torch.long)


# --------------------------------------------------------------------------- #
#  Precomputed SPD (SPDNet) — synthetic Wishart or externally estimated
# --------------------------------------------------------------------------- #
class SPDMatrixDataset(Dataset):
    """Passthrough dataset for PRE-COMPUTED SPD matrices.

    Input X is already (N, d, d) SPD and is fed to SPDNet unchanged.  Do NOT
    route precomputed SPD data through CovarianceDataset — that would estimate
    a covariance of the matrix rows and destroy it.

    Args:
        X: (N, d, d) SPD matrices.
        y: (N,) labels.
        regularization: optional diagonal floor (default 0.0; the synthetic
            generator already adds its own floor).
        scale: optional divisor for parity with CovarianceDataset.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray,
                 regularization: float = 0.0, scale: float = 1.0):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3 or X.shape[1] != X.shape[2]:
            raise ValueError(f"SPDMatrixDataset expects (N, d, d) SPD input, got {X.shape}")
        if regularization and regularization > 0.0:
            X = X + np.float32(regularization) * np.eye(X.shape[1], dtype=np.float32)[None]
        if scale != 1.0:
            X = (X / np.float32(scale)).astype(np.float32)
        self.covs = X
        self.y = np.asarray(y, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        return torch.from_numpy(self.covs[idx]).float(), torch.tensor(self.y[idx], dtype=torch.long)


# --------------------------------------------------------------------------- #
#  Factory
# --------------------------------------------------------------------------- #
def build_dataset(
    X: np.ndarray,
    y: np.ndarray,
    kind: str,
    *,
    normalization_type: str = "per_trial",
    estimator: str = "scm",
    shrinkage: float = 0.0,
    regularization: Optional[float] = None,
    scale: float = 1.0,
) -> Dataset:
    """Construct the right Dataset for the given data `kind`.

    `kind`:
        'raw'        -> RawEEGDataset (EEGNet)
        'covariance' -> CovarianceDataset (SPDNet; estimate from raw EEG)
        'spd'        -> SPDMatrixDataset (SPDNet; precomputed SPD passthrough)

    `regularization` defaults to 1e-6 for 'covariance' and 0.0 for 'spd' when
    left as None.
    """
    kind = kind.lower()
    if kind == "raw":
        return RawEEGDataset(X, y, normalize=True, normalization_type=normalization_type)
    if kind == "covariance":
        reg = 1e-6 if regularization is None else regularization
        return CovarianceDataset(X, y, estimator=estimator, shrinkage=shrinkage,
                                 regularization=reg, scale=scale)
    if kind in ("spd", "spd_precomputed"):
        reg = 0.0 if regularization is None else regularization
        return SPDMatrixDataset(X, y, regularization=reg, scale=scale)
    raise ValueError(f"Unknown data kind {kind!r}. Use 'raw', 'covariance', or 'spd'.")


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool,
                num_workers: int = 0) -> DataLoader:
    """Standard DataLoader (eval loaders use 2x batch size by convention)."""
    return DataLoader(
        dataset,
        batch_size=batch_size if shuffle else batch_size * 2,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


if __name__ == "__main__":
    # SPD passthrough preserves matrices exactly; covariance path produces SPD.
    rng = np.random.RandomState(0)
    d = 8
    spd = np.stack([(lambda Z: (Z @ Z.T) / 20 + 1e-6 * np.eye(d))(rng.randn(d, 20))
                    for _ in range(5)]).astype(np.float32)
    y = rng.randint(0, 3, size=5)

    ds_spd = build_dataset(spd, y, "spd")
    x0, _ = ds_spd[0]
    assert np.allclose(x0.numpy(), spd[0]), "SPD passthrough altered the matrix"

    raw = rng.randn(5, d, 100).astype(np.float32)
    ds_cov = build_dataset(raw, y, "covariance")
    c0, _ = ds_cov[0]
    assert c0.shape == (d, d)
    assert (np.linalg.eigvalsh(c0.numpy()) > 0).all(), "covariance not PD"

    ds_raw = build_dataset(raw, y, "raw")
    r0, _ = ds_raw[0]
    assert r0.shape == (1, d, 100)
    print("data/datasets.py: ok")
