# EEG_simus_bis — Riemannian Federated Learning for EEG Motor Imagery

Centralized and **federated** training of geometric deep-learning models for EEG
motor-imagery (MI) classification, with a focus on **Riemannian aggregation of
SPDNet on the Stiefel manifold**. The repository pairs a single-layer SPDNet
(covariance-based, Riemannian) with EEGNet (raw-signal, Euclidean) and evaluates
several federated aggregation rules — including the manifold-aware **ProjAvg
(RFedProj)** and **RLAvg (RFedRL)** — against a strictly matched centralized
baseline.

<p>
<img alt="Python" src="https://img.shields.io/badge/python-3.9-blue">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.8%20%2B%20cu128-ee4c2c">
<img alt="status" src="https://img.shields.io/badge/status-research-orange">
</p>

---

## Overview

The project studies a single question end to end: **how should the
Stiefel-constrained BiMap weights of an SPDNet be aggregated across federated
clients?** To answer it fairly, the centralized and federated pipelines share
the *same* data split, preprocessing, optimizer, and model-selection policy, so
that the only variable between them is the aggregation rule.

Two model families are supported:

- **SPDNet** (Riemannian): per-trial spatial covariance matrices → a single
  BiMap dimension-reduction block on the Stiefel manifold → matrix-log →
  half-vectorization → linear classifier. Built on
  [`yetanotherspdnet`](https://github.com/Yet-Another-Research-Organisation/yetanotherspdnet).
- **EEGNet** (Euclidean): a faithful PyTorch port of Lawhern *et al.* (2018),
  operating on raw band-pass-filtered trials.

Data comes either from real EEG via **MOABB** or from a controlled
**synthetic Wishart-SPD generator** with tunable non-IID heterogeneity, so that
aggregation strategies can be compared on a task where the answer is *measurable*
rather than saturated.

> **Differential privacy** (DP-RFedProj) is a planned extension; the non-DP
> federated/centralized stack documented here is complete and self-contained.

---

## Key features

- **Single-layer SPDNet** with an explicit Stiefel constraint: the BiMap weight
  is an *unparametrized* tall matrix `W ∈ St(n, p)` (`WᵀW = I`), re-projected onto
  the manifold by the orthogonal **polar factor** after every optimizer step
  (projected-gradient / retraction scheme — *not* a Riemannian optimizer).
- **Three aggregation strategies** sharing one weighting switch, so comparisons
  isolate aggregation *geometry* rather than the weighting scheme.
- **FedBN** throughout: BatchNorm parameters/buffers are never aggregated; they
  stay local to each client. An optional **personalized classifier head**
  (`--local-fc`) keeps the FC layer local too.
- **Matched centralized ↔ federated protocol**: identical global train/val/test
  split for a given seed, identical per-trial covariance estimation, identical
  Adam + Stiefel-projection local steps, validation-accuracy model selection on
  both sides, and a **sample-pooled** test accuracy that is directly comparable
  across the two regimes.
- **Synthetic SPD benchmark** with two independent, realistic non-IID mechanisms
  (Dirichlet label skew + per-client non-isometric channel gain).
- **Reproducibility**: global seeding, deterministic algorithms, and full
  environment + git-commit logging per run.

---

## Repository structure

```
EEG_simus_bis/
├── data/
│   ├── registry.py        # single source of truth for dataset metadata (MOABB)
│   ├── data_utils.py      # MOABB loading, band-pass, resample, splits, task filtering
│   ├── datasets.py        # RawEEG / Covariance / SPDMatrix datasets + build_dataset()
│   └── synthetic.py       # Wishart-SPD generator with label-skew + channel-gain non-IID
├── models/
│   ├── spdnet.py          # single-layer SPDNet (BiMap→ReEig→[BN]→LogEig→Vech→FC)
│   └── eegnet.py          # EEGNet (Lawhern et al. 2018), faithful PyTorch port
├── geometry/
│   └── stiefel.py         # polar_projection (uf), tangent_projection, lifting, retraction
├── federated/
│   ├── fl_config.py       # FLConfig (extends ExperimentConfig) + client/subject mapping
│   ├── client.py          # FLClient: local training, FedBN-aware eval
│   ├── server.py          # FLServer: rounds, aggregation routing, metric pooling
│   ├── aggregation.py     # fedavg / projavg (RFedProj) / rlavg (RFedRL)
│   └── param_groups.py    # type-based BN / classifier parameter identification
├── training/
│   ├── train_loop.py      # centralized training loop (Adam + Stiefel projection)
│   ├── evaluation.py      # metrics, confusion matrices, per-class scores
│   ├── selection.py       # unified val-metric model-selection policy
│   └── checkpointing.py   # checkpoint save / load / resume
├── utils/
│   ├── config.py          # ExperimentConfig dataclass (hash, save/load, summary)
│   └── reproducibility.py # seeding, determinism, environment + git logging
└── experiments/
    ├── run_centralized_experiment.py
    └── run_federated_experiment.py
```

---

## Installation

The scientific stack is platform-neutral, but **PyTorch must be installed first
from the CUDA index** (a generic `pip freeze` will pull a CPU-only build). The
recipe below is the one validated on an NVIDIA Quadro P6000 (CUDA 12.8, AlmaLinux 9).

```bash
# 1. virtual environment (Python 3.9)
python3.9 -m venv venv
source venv/bin/activate
pip install --upgrade pip wheel setuptools

# 2. GPU PyTorch FIRST, from the CUDA 12.8 index
pip install torch==2.4.1+cu121 torchvision==0.19.1+cu121 torchaudio==2.4.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

# 3. the rest of the scientific stack (torch already satisfied)
pip install -r requirements.txt

# 4. SPDNet backend
pip install git+https://github.com/Yet-Another-Research-Organisation/yetanotherspdnet.git
```

> **Do not** pin `torch` in `requirements.txt` — that can silently downgrade the
> GPU build to CPU. Verify with `pip show torch | grep Version` → expect
> `2.8.0+cu128`.

**Verify the environment** (must run on a GPU for the CUDA check):

```bash
python -m models.spdnet
# expected: "models/spdnet.py: ok (forward (4, 4), post-projection ortho_err=...)"
```

This exercises `create_spdnet`, a forward pass, the `bimap.weight` state-dict key,
and the Stiefel orthonormality constraint — and is the acceptance gate for the
`yetanotherspdnet` API.

---

## Data

Real EEG datasets are downloaded on first use via MOABB/MNE and cached locally.
Metadata (sampling rate, events, subjects, sessions) is centralized in
`data/registry.py`:

| Dataset             | Classes | Native rate | Subjects | Sessions |
|---------------------|:-------:|:-----------:|:--------:|:--------:|
| `BNCI2014_001`      |    4    |   250 Hz    |    9     |    2     |
| `Weibo2014`         |    7    |   200 Hz    |   10     |    —     |
| `Cho2017`           |    2    |   512 Hz    |   52     |    —     |
| `Schirrmeister2017` |    4    |   500 Hz    |   14     |    2     |
| `PhysionetMI`       |    4    |   160 Hz    |  ~106    |    —     |
| `Stieger2021`       |    4    |  1000 Hz    |   62     |    2     |
| `Lee2019_MI`        |    2    |  1000 Hz    |   54     |    2     |

**Preprocessing.** Trials are band-pass filtered to **8–32 Hz** and resampled to
**128 Hz** by default (never upsampled). Three input representations are produced
by a single factory, `build_dataset(X, y, kind)`:

- `raw` → z-scored trials `(N, C, T)` for **EEGNet**.
- `covariance` → per-trial spatial covariance (SCM or Ledoit–Wolf) `(N, C, C)` for
  **SPDNet**. Estimation is per-trial, so it introduces **no train→test leakage**.
- `spd` → pass-through for **precomputed SPD** matrices (synthetic Wishart data).

---

## Quick start

### Centralized baseline

```bash
python -m experiments.run_centralized_experiment \
    --dataset BNCI2014_001 \
    --model spdnet \
    --task all_classes \
    --device cuda
# see --help for the full flag set (split sizes, covariance estimator, etc.)
```

### Federated training

```bash
# Riemannian aggregation (RFedProj) on real EEG, one client per subject
python -m experiments.run_federated_experiment \
    --dataset BNCI2014_001 \
    --model spdnet \
    --aggregation projavg \
    --subjects-per-client 1 \
    --rounds 50 --local-epochs 6 \
    --device cuda

# Synthetic SPD clients (each stored client becomes an FL client)
python -m experiments.run_federated_experiment \
    --synthetic-clients synthetic_spd.npz \
    --model spdnet --aggregation rlavg \
    --rounds 50 --local-epochs 6
```

The federated and centralized runs share `--val-size`/`--test-size` and the data
split seed, so their results are directly comparable. Report
**`best_test_acc`** (validation-selected round, sample-pooled accuracy) to match
the centralized `load_best → test` protocol.

### Generate a synthetic SPD dataset

```bash
python -m data.synthetic \
    --n-clients 10 --samples-per-client 400 \
    --n-channels 22 --n-classes 4 \
    --mode noniid --output synthetic_spd.npz
```

---

## Models

### SPDNet (single block, by design)

```
SPD input (d × d)
  → [trace-normalize]
  → BiMap(d → h)        Σ ↦ Wᵀ Σ W,   W ∈ St(d, h),  h ≤ d,  WᵀW = I
  → ReEig(ε)            eigenvalue floor (ε = 1e-4) → PD downstream
  → [BatchNormSPD]      optional, kept local under FedBN
  → LogEig → Vech       symmetric matrix log → half-vectorization
  → Dropout → Linear(h(h+1)/2 → n_classes)
```

The BiMap weight is **unparametrized** and re-projected onto the Stiefel manifold
via the polar factor `uf(·)` after each optimizer step. This keeps the geometry
explicit and makes the ProjAvg/RLAvg write-back provably consistent with the
local constraint (the same `uf` map is used on both client and server).

### EEGNet

A faithful port of Lawhern *et al.* (2018): temporal conv → depthwise spatial
conv → separable conv, with max-norm constraints on the spatial and dense layers
applied after each optimizer step.

---

## Federated aggregation strategies

All strategies use a single weighting switch (`--weight-by-samples`,
default uniform `1/k`) applied identically, so comparisons isolate the
aggregation *geometry*. BatchNorm is excluded from every strategy (FedBN).

| Strategy  | Rule (BiMap weights)                                            | Manifold | Notes |
|-----------|----------------------------------------------------------------|:--------:|-------|
| `fedavg`  | extrinsic Euclidean average, **no projection**                 |    ✗     | Naive SPDNet baseline (off-manifold); plain FedAvg for EEGNet |
| `projavg` | `uf( Σ wᵢ Wᵢ )`                                                |    ✓     | **RFedProj** — projection of the extrinsic mean (exact consensus) |
| `rlavg`   | `uf( Wₜ + Σ wᵢ · P_{Wₜ}(Wᵢ − Wₜ) )`                            |    ✓     | **RFedRL** — retraction of the averaged tangent (first-order Fréchet step) |

The Stiefel primitives (`polar_projection`, `tangent_projection`, `lifting`,
`retraction`) live in `geometry/stiefel.py` and are unit-tested standalone.

---

## Synthetic SPD benchmark

`data/synthetic.py` builds a task that is non-trivially separable, so the
aggregation rule is *measurable* rather than saturating at ~100 %. All classes
share an AR(1)-Toeplitz nuisance base; each class adds a small low-rank bump in a
class-specific orthonormal subspace, with within-class Wishart noise. Two
independent non-IID mechanisms model federated heterogeneity:

- **Label skew** — per-client class proportions drawn from a Dirichlet
  distribution (`--label-skew-alpha`).
- **Channel gain** — per-client non-isometric diagonal congruence
  `S ↦ D S D`, modelling per-subject channel-gain differences (`--channel-gain-std`).

A single dataset can be `pool_clients`-ed for centralized training or consumed
client-by-client for federated training, guaranteeing the two regimes see an
identical partition.

---

## Methodology notes (fair comparison)

- **Identical data partition.** The federated global split is computed with the
  same stratified split and seed as the centralized split; clients receive the
  subset of that split corresponding to their subjects. The union of client test
  sets equals the centralized test set.
- **Identical local optimization.** Both regimes use Adam with a polar Stiefel
  projection after every step; the federated local step is the centralized step
  restricted to one client's data.
- **Comparable metrics.** The primary federated test metric is a **sample-pooled**
  accuracy over all clients' predictions (matching the centralized estimator and
  the pooled macro-F1). A client-uniform mean is also logged as a secondary
  pFL-style statistic.
- **Model selection on validation.** Both regimes select the best epoch/round by
  validation accuracy and report the corresponding test metrics — the test set
  is never used for selection.

---

## Reproducibility

`utils/reproducibility.py` seeds Python/NumPy/PyTorch, enables deterministic
algorithms, and logs the full environment (library versions, CUDA, platform) and
the current git commit alongside every run. Each `ExperimentConfig` is saved to
JSON with an 8-character content hash for run identification.

---

## Roadmap

- [ ] **DP-RFedProj** — differentially private Riemannian federated aggregation
      (per-sample clipping, noise calibration, f-DP/GDP accounting).
- [ ] Session-held-out split option propagated through both regimes.
- [ ] Multi-seed aggregation utilities for reporting mean ± std across runs.

---

## Citation

If you use this code, please cite the associated work:

```bibtex
@inproceedings{pautrel_fedspdnet,
  title     = {Federated Learning of SPD Neural Networks for EEG Classification},
  author    = {Pautrel, Thibault and others},
  booktitle = {EUSIPCO},
  year      = {2026}
}
```

*(Update with the final reference / DOI once available.)*

---

## Acknowledgements

- [`yetanotherspdnet`](https://github.com/Yet-Another-Research-Organisation/yetanotherspdnet)
  for the SPD neural-network layers.
- [MOABB](https://moabb.neurotechx.com/) and [MNE-Python](https://mne.tools/) for
  EEG datasets and preprocessing.
- EEGNet: Lawhern *et al.*, *J. Neural Eng.* (2018).

---

## License

Released under the terms of the `LICENSE` file in this repository.
*(Add a license file if none is present — MIT or BSD-3-Clause are common for research code.)*