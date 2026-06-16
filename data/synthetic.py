# file: data/synthetic.py
"""
Synthetic SPD data generator for SPDNet experiments.

Produces controlled SPD covariance matrices that are *non-trivially* separable,
so that the choice of federated aggregation (fedavg / projavg / rlavg) is
actually measurable rather than saturating at ~100 %.

Class model (shared base + low-rank class signal)
--------------------------------------------------
All classes share a common AR(1)-Toeplitz "nuisance" structure

    (B)_{ij} = rho^{|i - j|}                       (SPD for |rho| < 1),

and a class k is distinguished only by a small low-rank bump in a
class-specific orthonormal subspace V_k (shape (d, signal_rank)):

    Sigma_k = B + signal_strength * V_k V_k^T.

Sigma_k is SPD (SPD base + PSD bump).  Because the discriminative signal lives
in a low-dimensional subspace buried under the shared base and within-class
Wishart noise, a trivial tangent-space mean classifier cannot solve the task —
a *learned* projection (the SPDNet BiMap layer) is required.  Separability is
controlled by ``signal_strength`` (up) and ``df_factor`` (down: smaller df ->
fatter within-class clusters).  Per-class samples are

    S ~ Wishart(Sigma_k, df) / df,   df = max(d, round(df_factor * d)).

Federated heterogeneity (two independent, realistic mechanisms)
---------------------------------------------------------------
  * label skew  : each client draws its class proportions from a
                  Dirichlet(label_skew_alpha) — smaller alpha => more skew.
                  This is the canonical FL non-IID setting (quantity/label
                  distribution shift).  None => balanced labels.
  * channel gain: each client applies a fixed *non-isometric* diagonal
                  congruence  S -> D_c S D_c  with D_c = diag(exp(N(0, g)))
                  (g = channel_gain_std).  This changes the eigenvalue spectrum
                  (unlike the old orthogonal rotation, which was an isometry and
                  therefore benign), modelling per-subject channel-gain
                  differences in EEG.  0.0 => off.

``mode`` is a convenience preset:
  * 'noniid' (default): label_skew_alpha=0.5, channel_gain_std=0.1 unless given.
  * 'iid'             : both off (homogeneous clients) — a baseline.
Explicit ``label_skew_alpha`` / ``channel_gain_std`` always override the preset.

Output
------
A dict consumed directly by data.datasets.build_dataset(..., kind='spd'):

    {
      'data_kind': 'spd',
      'clients': [ {X_train,y_train, X_val,y_val, X_test,y_test}, ... ],
      'class_scale_matrices': [Sigma_0, ..., Sigma_{K-1}],
      'metadata': {...},
    }

`X_*` arrays are float32 of shape (N, d, d).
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
    "pool_clients",
]


# --------------------------------------------------------------------------- #
#  Core generative pieces
# --------------------------------------------------------------------------- #
def make_class_scale_matrices(
    n_channels: int,
    n_classes: int,
    rho: float = 0.6,
    signal_strength: float = 0.4,
    signal_rank: int = 1,
    seed: int = 0,
) -> List[np.ndarray]:
    """Shared AR(1)-Toeplitz base + per-class low-rank bump, one matrix per class.

    Args:
        n_channels: SPD dimension d.
        n_classes: Number of classes K.
        rho: Shared base correlation in (-1, 1) (the common nuisance structure).
        signal_strength: Magnitude of the class-specific low-rank bump.
        signal_rank: Rank of each class bump (dimension of the class subspace).
        seed: Seed for the (fixed) orthonormal direction basis.

    Returns:
        List of K float64 SPD matrices of shape (d, d).
    """
    d = n_channels
    if not -1.0 < rho < 1.0:
        raise ValueError(f"rho must be in (-1, 1), got {rho}")
    if signal_rank < 1 or signal_rank * n_classes > d:
        raise ValueError(
            f"signal_rank={signal_rank} * n_classes={n_classes} must be <= d={d} "
            "so that class subspaces fit (and are disjoint)")

    idx = np.arange(d)
    base = (rho ** np.abs(idx[:, None] - idx[None, :])).astype(np.float64)

    # A fixed orthonormal basis; each class gets `signal_rank` disjoint columns.
    rng = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rng.randn(d, d))

    scales: List[np.ndarray] = []
    for k in range(n_classes):
        cols = [k * signal_rank + r for r in range(signal_rank)]
        V = Q[:, cols]                                   # (d, signal_rank)
        scales.append(base + signal_strength * (V @ V.T))
    return scales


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
    if n_samples == 0:
        return np.empty((0, d, d), dtype=np.float32)

    L = np.linalg.cholesky(scale_matrix)
    out = np.empty((n_samples, d, d), dtype=np.float32)
    eye = np.eye(d, dtype=np.float64)
    for i in range(n_samples):
        Z = rng.randn(d, df)
        X = L @ Z
        S = (X @ X.T) / df + regularization * eye
        out[i] = S.astype(np.float32)
    return out


def _client_class_counts(
    per_class: int, n_classes: int, alpha: Optional[float], rng: np.random.RandomState
) -> np.ndarray:
    """Per-class sample counts for one client.

    alpha is None  -> balanced (per_class for every class).
    alpha is float -> Dirichlet(alpha) label skew, preserving the total
                      n_classes * per_class budget.
    """
    total = per_class * n_classes
    if alpha is None:
        return np.full(n_classes, per_class, dtype=int)
    p = rng.dirichlet([alpha] * n_classes)
    counts = np.floor(p * total).astype(int)
    # distribute the rounding remainder onto the largest-probability classes
    remainder = total - int(counts.sum())
    for j in np.argsort(-p)[:max(remainder, 0)]:
        counts[j] += 1
    return counts


def _channel_gain(d: int, gain_std: float, rng: np.random.RandomState) -> Optional[np.ndarray]:
    """Per-client positive diagonal D = diag(exp(N(0, gain_std))) (non-isometric)."""
    if gain_std <= 0.0:
        return None
    return np.exp(rng.normal(0.0, gain_std, size=d)).astype(np.float64)


def _apply_gain(spd: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Diagonal congruence S -> D S D for a batch (n, d, d)."""
    out = spd.astype(np.float64) * D[None, :, None] * D[None, None, :]
    return out.astype(np.float32)


# --------------------------------------------------------------------------- #
#  Dataset assembly
# --------------------------------------------------------------------------- #
def generate_synthetic_spd(
    n_clients: int,
    samples_per_client: int,
    n_channels: int,
    n_classes: int,
    rho: float = 0.6,
    signal_strength: float = 0.4,
    signal_rank: int = 1,
    df_factor: float = 1.5,
    mode: str = "noniid",
    label_skew_alpha: Optional[float] = None,
    channel_gain_std: Optional[float] = None,
    regularization: float = 1e-6,
    val_ratio: float = 0.10,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict:
    """Generate a complete per-client synthetic SPD dataset.

    Args:
        n_clients: Number of FL clients (use 1 for a centralized pool).
        samples_per_client: Approx. TRAINING samples per client (val/test on top).
        n_channels: SPD dimension d.
        n_classes: Number of classes K.
        rho, signal_strength, signal_rank: class-separation knobs (see
            make_class_scale_matrices). Defaults give a ~0.75-0.80 ceiling for a
            tangent-mean classifier at d=22, K=4.
        df_factor: Wishart df = max(d, round(df_factor * d)); lower -> harder.
        mode: 'noniid' (default; presets skew+gain) or 'iid' (homogeneous).
        label_skew_alpha: Dirichlet concentration for label skew; overrides the
            mode preset. None under 'iid' = balanced.
        channel_gain_std: per-client non-isometric diagonal congruence strength;
            overrides the mode preset. 0.0 = off.
        regularization, val_ratio, test_ratio, seed: as before.

    Returns:
        Dataset dict (see module docstring).
    """
    if mode not in ("iid", "noniid"):
        raise ValueError(f"mode must be 'iid' or 'noniid', got {mode!r}")

    # Resolve heterogeneity knobs from the mode preset unless explicitly given.
    if label_skew_alpha is None:
        label_skew_alpha = 0.5 if mode == "noniid" else None
    if channel_gain_std is None:
        channel_gain_std = 0.1 if mode == "noniid" else 0.0

    rng = np.random.RandomState(seed)
    df = max(n_channels, int(round(df_factor * n_channels)))

    total_per_client = int(round(samples_per_client / (1.0 - val_ratio - test_ratio)))
    per_class = max(1, total_per_client // n_classes)

    scale_matrices = make_class_scale_matrices(
        n_channels, n_classes, rho=rho,
        signal_strength=signal_strength, signal_rank=signal_rank, seed=seed)

    clients: List[Dict[str, np.ndarray]] = []
    for _c in range(n_clients):
        counts = _client_class_counts(per_class, n_classes, label_skew_alpha, rng)
        gain = _channel_gain(n_channels, channel_gain_std, rng)

        X_parts, y_parts = [], []
        for k in range(n_classes):
            if counts[k] == 0:
                continue
            samples = sample_wishart_spd(scale_matrices[k], df, int(counts[k]), rng, regularization)
            if gain is not None:
                samples = _apply_gain(samples, gain)
            X_parts.append(samples)
            y_parts.append(np.full(int(counts[k]), k, dtype=np.int64))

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
        "rho": rho,
        "signal_strength": signal_strength,
        "signal_rank": signal_rank,
        "mode": mode,
        "label_skew_alpha": label_skew_alpha,
        "channel_gain_std": channel_gain_std,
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
    p.add_argument("--rho", type=float, default=0.6)
    p.add_argument("--signal-strength", type=float, default=0.4)
    p.add_argument("--signal-rank", type=int, default=1)
    p.add_argument("--df-factor", type=float, default=1.5)
    p.add_argument("--mode", choices=["iid", "noniid"], default="noniid")
    p.add_argument("--label-skew-alpha", type=float, default=None,
                   help="Dirichlet concentration for label skew (overrides mode preset).")
    p.add_argument("--channel-gain-std", type=float, default=None,
                   help="Per-client non-isometric diagonal congruence std (overrides preset).")
    p.add_argument("--regularization", type=float, default=1e-6)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, default="synthetic_spd.npz")
    args = p.parse_args()

    ds = generate_synthetic_spd(
        n_clients=args.n_clients, samples_per_client=args.samples_per_client,
        n_channels=args.n_channels, n_classes=args.n_classes,
        rho=args.rho, signal_strength=args.signal_strength, signal_rank=args.signal_rank,
        df_factor=args.df_factor, mode=args.mode,
        label_skew_alpha=args.label_skew_alpha, channel_gain_std=args.channel_gain_std,
        regularization=args.regularization, val_ratio=args.val_ratio,
        test_ratio=args.test_ratio, seed=args.seed,
    )
    save_dataset(ds, args.output)

    m = ds["metadata"]
    cd0 = ds["clients"][0]
    ev = np.linalg.eigvalsh(cd0["X_train"][0])
    print(f"Saved {args.output}")
    print(f"  clients={args.n_clients}  train/client={m['samples_per_client_train']}"
          f"  d={args.n_channels}  K={args.n_classes}  df={m['df']}  mode={args.mode}")
    print(f"  rho={m['rho']}  signal_strength={m['signal_strength']}  signal_rank={m['signal_rank']}")
    print(f"  label_skew_alpha={m['label_skew_alpha']}  channel_gain_std={m['channel_gain_std']}")
    print(f"  sample-0 eigenvalues: min={ev.min():.4f} max={ev.max():.4f}  SPD={bool((ev > 0).all())}")


if __name__ == "__main__":
    main()