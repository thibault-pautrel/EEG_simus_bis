# file: data/registry.py
"""
Single source of truth for dataset metadata.

Previously the sampling rates and covariance-scaling factors were duplicated
across data_utils.py, federated/client.py and experiments/run_centralized_*.py,
which drifted (e.g. the client copy silently omitted Stieger2021/Lee2019_MI,
producing KeyErrors).  Everything now reads from DATASET_CONFIGS here.

The MOABB dataset *classes* are imported lazily (inside get_moabb_class) so
that importing this registry does not require moabb/mne to be installed — the
synthetic-only workflow needs the sampling rate / cov-scale tables but never
touches moabb.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
#  Metadata tables (moabb-free)
# --------------------------------------------------------------------------- #
# `cov_scale` divides covariances before they reach SPDNet, to bring
# eigenvalues into a numerically stable range for LogEig.  `sampling_rate` is
# the native rate (Hz).  `events` is the canonical MOABB event list.
#
# NOTE on PhysionetMI: MOABB exposes 5 labels (incl. 'rest'); we use the 4
# balanced imagery classes (left/right hand, both hands, feet) per the paper's
# Table 1. 'rest' is excluded because it makes the otherwise-balanced set
# imbalanced. The 4-class event list below drives MotorImagery at load time.
DATASET_CONFIGS: Dict[str, Dict[str, Any]] = {
    "BNCI2014_001": {
        "n_classes": 4,
        "events": ["left_hand", "right_hand", "feet", "tongue"],
        "subjects": list(range(1, 10)),
        "sampling_rate": 250,
        "cov_scale": 1.0,
        "has_sessions": True,
    },
    "Weibo2014": {
        "n_classes": 7,
        "events": ["left_hand", "right_hand", "hands", "feet",
                   "left_hand_right_foot", "right_hand_left_foot", "rest"],
        "subjects": list(range(1, 11)),
        "sampling_rate": 200,
        "cov_scale": 1.0,
        "has_sessions": False,
    },
    "Cho2017": {
        "n_classes": 2,
        "events": ["left_hand", "right_hand"],
        "subjects": list(range(1, 53)),
        "sampling_rate": 512,
        "cov_scale": 1000.0,   # large eigenvalues -> scale down for LogEig
        "has_sessions": False,
    },
    "Schirrmeister2017": {
        "n_classes": 4,
        "events": ["left_hand", "right_hand", "feet", "rest"],
        "subjects": list(range(1, 15)),
        "sampling_rate": 500,
        "cov_scale": 1.0,
        "has_sessions": True,
    },
    "PhysionetMI": {
        # 4 balanced motor-imagery classes (paper Table 1). 'rest' is dropped:
        # the four imagery classes are balanced, whereas including 'rest'
        # makes the dataset imbalanced.
        "n_classes": 4,
        "events": ["left_hand", "right_hand", "hands", "feet"],
        "subjects": [s for s in range(1, 110) if s not in (88, 92, 100)],
        "sampling_rate": 160,
        "cov_scale": 100.0,
        "has_sessions": False,
        "tmin": 0.0,
        "tmax": 3.0,
    },
    "Stieger2021": {
        "n_classes": 4,
        "events": ["left_hand", "right_hand", "both_hand", "rest"],
        "subjects": list(range(1, 63)),
        "sampling_rate": 1000,
        "n_channels": 62,
        "cov_scale": 1.0,
        "has_sessions": True,
        "sessions": [1, 2],
        "tmin": 0.0,
        "tmax": 3.0,
    },
    "Lee2019_MI": {
        "n_classes": 2,
        "events": ["left_hand", "right_hand"],
        "subjects": list(range(1, 55)),
        "sampling_rate": 1000,
        "cov_scale": 1.0,
        "has_sessions": True,
        "sessions": None,
        "tmin": 0.0,
        "tmax": 4.0,
    },
}


def is_known_dataset(name: str) -> bool:
    return name in DATASET_CONFIGS


def get_config(name: str) -> Dict[str, Any]:
    if name not in DATASET_CONFIGS:
        raise KeyError(
            f"Unknown dataset '{name}'. Known: {sorted(DATASET_CONFIGS)}. "
            "(Synthetic datasets carry their own metadata and are not in the registry.)"
        )
    return DATASET_CONFIGS[name]


def get_sampling_rate(name: str, default: Optional[float] = None) -> Optional[float]:
    """Native sampling rate (Hz). Returns `default` for unknown/synthetic names."""
    cfg = DATASET_CONFIGS.get(name)
    return cfg["sampling_rate"] if cfg else default


def get_cov_scale(name: str, default: float = 1.0) -> float:
    """Covariance scaling factor for SPDNet. Returns `default` for unknown names."""
    cfg = DATASET_CONFIGS.get(name)
    return cfg.get("cov_scale", default) if cfg else default


def get_events(name: str) -> List[str]:
    return list(get_config(name)["events"])


def get_subjects(name: str) -> List[int]:
    return list(get_config(name)["subjects"])


def get_moabb_class(name: str):
    """Lazily import and return the MOABB dataset class (requires moabb)."""
    import moabb.datasets as mds
    return getattr(mds, name)


if __name__ == "__main__":
    for ds in DATASET_CONFIGS:
        print(f"{ds:18s} fs={get_sampling_rate(ds):>5} Hz  "
              f"cov_scale={get_cov_scale(ds):>7}  classes={get_config(ds)['n_classes']}")
    assert get_sampling_rate("synthetic_does_not_exist", default=None) is None
    assert get_cov_scale("synthetic_does_not_exist") == 1.0
    print("data/registry.py: ok")
