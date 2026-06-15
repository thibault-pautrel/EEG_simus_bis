# file: data/synthetic.py
"""
Synthetic SPD data generator for SPDNet experiments.

Produces controlled SPD covariance matrices with well-separated classes, for
use as direct SPDNet input.  This replaces the two previous generators
(generate_synthetic_spd_data.py and the large multisource
generate_synthetic_eeg_data.py); there is no synthetic *raw-EEG* path anymore,
because the synthetic study only targets SPDNet on controlled covariances.

Class model (Toeplitz rho-per-class)
------------------------------------
Each class k is assigned a correlation parameter rho_k, evenly spaced in
[rho_min, rho_max].  Its population scale matrix is the AR(1) Toeplitz matrix

    (Sigma_k)_{ij} = rho_k^{|i - j|},

which is SPD for |rho_k| < 1 and gives each class a distinct correlation-decay
signature carried by every off-diagonal entry.  Per-class samples are drawn as

    S ~ Wishart(Sigma_k, df) / df            (centred near Sigma_k)

so `df` controls within-class spread: larger df -> tighter clusters.  A small
diagonal floor (`regularization`) keeps every sample strictly positive definite
for the SPDNet ReEig / LogEig layers.

Partitioning
------------
  - 'iid'    : samples distributed uniformly across clients.
  - 'noniid' : each client applies a fixed orthogonal congruence S -> R S R^T
               (eigenvalues preserved, eigenvectors rotated), modelling
               inter-subject spatial variability.

Output
------
A dict with the same split layout the FL/centralized code expects:

    {
      'data_kind': 'spd',
      'clients': [ {X_train,y_train, X_val,y_val, X_test,y_test}, ... ],
      'class_scale_matrices': [Sigma_0, ..., Sigma_{K-1}],
      'metadata': {...},
    }

`X_*` arrays are float32 of shape (N, d, d).  This is consumed directly by
data.datasets.build_dataset(..., kind='spd') with no covariance re-estimation.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Optional

import numpy as np

__all__ = [
    "make_class_scale_matrices",
    "sample_wishart_spd",
    "generate_synthetic_spd",
    "save_dataset",
    "load_dataset",
    "load_clients",
]


# --------------------------------------------------------------------------- #
#  Core generative pieces
# --------------------------------------------------------------------------- #
def make_class_scale_matrices(
    n_channels: int,
    n_classes: int,
    rho_min: float = 0.1,
    rho_max: float = 0.7,
) -> List[np.ndarray]:
    """AR(1)-Toeplitz population scale matrices, one per class."""
    d = n_channels
    if n_classes == 1:
        rhos = [0.5 * (rho_min + rho_max)]
    else:
        rhos = [rho_min + k * (rho_max - rho_min) / (n_classes - 1)
                for k in range(n_classes)]

    idx = np.arange(d)
    exponent = np.abs(idx[:, None] - idx[None, :])
    return [(rho ** exponent).astype(np.float64) for rho in rhos]


def sample_wishart_spd(
    scale_matrix: np.ndarray,
    df: int,
    n_samples: int,
    rng: np.random.RandomState,
    regularization: float = 1e-6,
) -> np.ndarray:
    """Draw `n_samples` from Wishart(scale_matrix, df) / df.

    Returns (n_samples, d, d) float32 SPD matrices centred near `scale_matrix`.
    """
    d = scale_matrix.shape[0]
    if df < d:
        raise ValueError(f"df={df} must be >= d={d} for a non-degenerate Wishart")

    L = np.linalg.cholesky(scale_matrix)
    out = np.empty((n_samples, d, d), dtype=np.float32)
    eye = np.eye(d, dtype=np.float64)
    for i in range(n_samples):
        Z = rng.randn(d, df)
        X = L @ Z
        S = (X @ X.T) / df + regularization * eye
        out[i] = S.astype(np.float32)
    return out


def _random_client_rotation(
    n_channels: int, strength: float, rng: np.random.RandomState
) -> np.ndarray:
    """Orthogonal matrix interpolated between I and a random rotation."""
    R_rand, _ = np.linalg.qr(rng.randn(n_channels, n_channels))
    R_interp = (1.0 - strength) * np.eye(n_channels) + strength * R_rand
    R_orth, _ = np.linalg.qr(R_interp)
    return R_orth


def _apply_rotation(spd: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Congruence S -> R S R^T for a batch (n, d, d); resymmetrized."""
    rotated = np.einsum("ij,njk,lk->nil", R, spd, R)
    return (0.5 * (rotated + np.transpose(rotated, (0, 2, 1)))).astype(np.float32)


# --------------------------------------------------------------------------- #
#  Dataset assembly
# --------------------------------------------------------------------------- #
def generate_synthetic_spd(
    n_clients: int,
    samples_per_client: int,
    n_channels: int,
    n_classes: int,
    df_factor: float = 2.0,
    rho_min: float = 0.1,
    rho_max: float = 0.7,
    mode: str = "iid",
    rotation_strength: float = 0.3,
    regularization: float = 1e-6,
    val_ratio: float = 0.10,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict:
    """Generate a complete per-client synthetic SPD dataset.

    Args:
        n_clients: Number of FL clients (use 1 for a centralized pool).
        samples_per_client: Approx. TRAINING samples per client (val/test added on top).
        n_channels: SPD dimension d.
        n_classes: Number of classes K.
        df_factor: Wishart df = max(d, round(df_factor * d)); higher -> tighter clusters.
        rho_min, rho_max: Per-class Toeplitz correlation range (class separation knob).
        mode: 'iid' or 'noniid'.
        rotation_strength: Non-IID congruence strength in [0, 1] (0 = identity).
        regularization: Diagonal floor added to every sample for strict PD.
        val_ratio, test_ratio: Per-client split fractions.
        seed: RNG seed.

    Returns:
        Dataset dict (see module docstring).
    """
    if mode not in ("iid", "noniid"):
        raise ValueError(f"mode must be 'iid' or 'noniid', got {mode!r}")

    rng = np.random.RandomState(seed)
    df = max(n_channels, int(round(df_factor * n_channels)))

    total_per_client = int(round(samples_per_client / (1.0 - val_ratio - test_ratio)))
    per_class = max(1, total_per_client // n_classes)

    scale_matrices = make_class_scale_matrices(n_channels, n_classes, rho_min, rho_max)

    rotations = (
        [_random_client_rotation(n_channels, rotation_strength, rng) for _ in range(n_clients)]
        if mode == "noniid" else [None] * n_clients
    )

    clients: List[Dict[str, np.ndarray]] = []
    for c in range(n_clients):
        X_parts, y_parts = [], []
        for k in range(n_classes):
            samples = sample_wishart_spd(scale_matrices[k], df, per_class, rng, regularization)
            if rotations[c] is not None:
                samples = _apply_rotation(samples, rotations[c])
            X_parts.append(samples)
            y_parts.append(np.full(per_class, k, dtype=np.int64))

        X = np.concatenate(X_parts, axis=0)
        y = np.concatenate(y_parts, axis=0)
        perm = rng.permutation(len(y))
        X, y = X[perm], y[perm]

        n_total = len(y)
        n_test = int(n_total * test_ratio)
        n_val = int(n_total * val_ratio)
        n_train = n_total - n_val - n_test

        clients.append({
            "X_train": X[:n_train],                    "y_train": y[:n_train],
            "X_val":   X[n_train:n_train + n_val],      "y_val":   y[n_train:n_train + n_val],
            "X_test":  X[n_train + n_val:],             "y_test":  y[n_train + n_val:],
        })

    metadata = {
        "data_kind": "spd",
        "n_clients": n_clients,
        "n_channels": n_channels,
        "n_classes": n_classes,
        "samples_per_client_train": int(clients[0]["X_train"].shape[0]),
        "df": df,
        "rho_min": rho_min,
        "rho_max": rho_max,
        "mode": mode,
        "rotation_strength": rotation_strength if mode == "noniid" else 0.0,
        "regularization": regularization,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
    }

    return {
        "data_kind": "spd",
        "clients": clients,
        "class_scale_matrices": scale_matrices,
        "metadata": metadata,
    }


# --------------------------------------------------------------------------- #
#  Persistence
# --------------------------------------------------------------------------- #
def save_dataset(dataset: Dict, output_path: str) -> None:
    """Save to a compressed .npz (per-client splits + metadata JSON)."""
    save_dict: Dict[str, np.ndarray] = {}
    for i, cd in enumerate(dataset["clients"]):
        for key in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"):
            save_dict[f"client_{i}_{key}"] = cd[key]
    for k, Sigma in enumerate(dataset["class_scale_matrices"]):
        save_dict[f"scale_matrix_{k}"] = Sigma
    save_dict["metadata_json"] = np.array(json.dumps(dataset["metadata"]))
    np.savez_compressed(output_path, **save_dict)


def load_dataset(path: str) -> Dict:
    """Load a dataset previously written by `save_dataset`."""
    data = np.load(path, allow_pickle=True)
    metadata = json.loads(str(data["metadata_json"]))
    n_clients = metadata["n_clients"]
    n_classes = metadata["n_classes"]

    clients = [{
        "X_train": data[f"client_{i}_X_train"], "y_train": data[f"client_{i}_y_train"],
        "X_val":   data[f"client_{i}_X_val"],   "y_val":   data[f"client_{i}_y_val"],
        "X_test":  data[f"client_{i}_X_test"],  "y_test":  data[f"client_{i}_y_test"],
    } for i in range(n_clients)]

    scale_matrices = [data[f"scale_matrix_{k}"] for k in range(n_classes)]
    return {
        "data_kind": "spd",
        "clients": clients,
        "class_scale_matrices": scale_matrices,
        "metadata": metadata,
    }


def load_clients(source) -> List[Dict[str, np.ndarray]]:
    """Return the per-client split list from a path or an in-memory dataset dict."""
    if isinstance(source, str):
        source = load_dataset(source)
    return source["clients"]


def pool_clients(dataset: Dict):
    """Concatenate all clients into a single centralized (X, y) split dict."""
    clients = dataset["clients"]
    out = {}
    for split in ("train", "val", "test"):
        X = np.concatenate([c[f"X_{split}"] for c in clients], axis=0)
        y = np.concatenate([c[f"y_{split}"] for c in clients], axis=0)
        out[split] = (X, y)
    return out


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="Generate synthetic Wishart-SPD data for SPDNet")
    p.add_argument("--n-clients", type=int, default=10)
    p.add_argument("--samples-per-client", type=int, default=400)
    p.add_argument("--n-channels", type=int, default=22)
    p.add_argument("--n-classes", type=int, default=4)
    p.add_argument("--df-factor", type=float, default=2.0)
    p.add_argument("--rho-min", type=float, default=0.1)
    p.add_argument("--rho-max", type=float, default=0.7)
    p.add_argument("--mode", choices=["iid", "noniid"], default="iid")
    p.add_argument("--rotation-strength", type=float, default=0.3)
    p.add_argument("--regularization", type=float, default=1e-6)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, default="synthetic_spd.npz")
    args = p.parse_args()

    ds = generate_synthetic_spd(
        n_clients=args.n_clients, samples_per_client=args.samples_per_client,
        n_channels=args.n_channels, n_classes=args.n_classes, df_factor=args.df_factor,
        rho_min=args.rho_min, rho_max=args.rho_max, mode=args.mode,
        rotation_strength=args.rotation_strength, regularization=args.regularization,
        val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed,
    )
    save_dataset(ds, args.output)

    cd0 = ds["clients"][0]
    ev = np.linalg.eigvalsh(cd0["X_train"][0])
    print(f"Saved {args.output}")
    print(f"  clients={args.n_clients}  train/client={ds['metadata']['samples_per_client_train']}"
          f"  d={args.n_channels}  K={args.n_classes}  df={ds['metadata']['df']}  mode={args.mode}")
    print(f"  sample-0 eigenvalues: min={ev.min():.4f} max={ev.max():.4f}  SPD={bool((ev > 0).all())}")


if __name__ == "__main__":
    main()
