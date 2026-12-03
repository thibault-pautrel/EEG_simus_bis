# file: data_utils.py
"""
Utility functions for loading and preparing MOABB motor imagery datasets
for PyTorch training with EEGNet and SPDNet.

Handles: BNCI2014_001, Weibo2014, Cho2017, Schirrmeister2017, PhysionetMI,
         Stieger2021 (subjects 1-20, sessions 1-2 only, 4 classes: left_hand/right_hand/both_hand/rest),
         Lee2019_MI
"""

import os
import numpy as np
import pandas as pd
import torch
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
import time
from typing import Tuple, Any, Dict, Optional, List

# Suppress common warnings
warnings.filterwarnings("ignore", message=r"warnEpochs .*", module=r"moabb\.datasets\.preprocessing")
warnings.filterwarnings("ignore", message=r"Could not acquire lock file.*", category=RuntimeWarning)

# ======================== MOABB / MNE (lazy) ========================
# moabb and mne are imported lazily so the SYNTHETIC-SPD stack
# (data/synthetic.py -> data/datasets.py -> federated client/server) runs with
# NO moabb/mne dependency. Real-EEG loading triggers the import + MNE data-dir
# configuration on first use via _ensure_moabb().
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
MNE_DATA_DIR = PROJECT_ROOT / 'mne_data'
_MOABB_READY = False


def _ensure_moabb():
    """Import + configure moabb/mne once, on first real-EEG access."""
    global _MOABB_READY
    if _MOABB_READY:
        return
    import moabb
    # The environment only: mne.set_config would rewrite ~/.mne/mne-python.json, and
    # parallel condor jobs writing it at once corrupt it.  The condor scripts export
    # MNE_DATA and the MNE_DATASETS_*_PATH of every dataset.
    if 'MNE_DATA' not in os.environ:
        MNE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        os.environ['MNE_DATA'] = str(MNE_DATA_DIR)
    moabb.set_log_level("warning")
    print(f"MNE data directory set to: {os.environ['MNE_DATA']}")
    _MOABB_READY = True


def _get_moabb_class(name: str):
    """Return the MOABB dataset class for `name` (lazy import)."""
    import moabb.datasets as mds
    return getattr(mds, name)


# ======================== Dataset Configuration ========================
# Metadata (sampling rate, classes, events, cov scale, sessions, tmin/tmax) is
# the single source of truth in data/registry.py. The MOABB class is attached
# lazily via _get_moabb_class() inside load_moabb_dataset (no eager moabb dep).
from data.registry import DATASET_CONFIGS


# ======================== PyTorch Datasets ========================
# Canonical definitions live in data/datasets.py so every code path
# (centralized/federated, real/synthetic) builds inputs identically.
# Re-exported here for backward compatibility.
from data.datasets import (
    RawEEGDataset,
    CovarianceDataset,
    SPDMatrixDataset,
    build_dataset,
    make_loader,
)


# ======================== Session Filtering ========================

def _apply_session_filter(
    X: np.ndarray,
    y: np.ndarray,
    meta,
    dataset_name: str,
    verbose: bool = True
):
    """
    Filter (X, y, meta) to keep only the sessions listed in
    DATASET_CONFIGS[dataset_name]['sessions'].
    If the key is absent or None, data is returned unchanged.

    Comparison is done via string conversion so it works regardless of whether
    MOABB stored sessions as ints (e.g. Stieger2021: 0, 1) or strings ('0', '1').
    This acts as a safety net; for Stieger2021 the dataset constructor already
    restricts downloads to the configured sessions.
    """
    config = DATASET_CONFIGS[dataset_name]
    sessions = config.get('sessions', None)
    if sessions is None:
        return X, y, meta

    # Normalise to strings for a dtype-safe comparison
    sessions_str = {str(s) for s in sessions}
    session_mask = meta['session'].astype(str).isin(sessions_str)
    n_before = len(y)
    X    = X[session_mask.values]
    y    = y[session_mask.values]
    meta = meta[session_mask].reset_index(drop=True)
    n_after = len(y)

    if verbose:
        print(f"[{dataset_name}] Session filter: kept sessions {sessions} "
              f"→ {n_after}/{n_before} trials")
    return X, y, meta


# ======================== Data Loading with Retry Logic ========================

def _get_eeg_channel_names(dataset, subj: int, session=None) -> list:
    """Return EEG channel names for one subject/session, excluding bads.

    Mirrors what the paradigm does: pick_types(eeg=True, exclude='bads').
    Uses dataset.get_data() which reads from on-disk cache (no re-download).
    """
    orig_sessions = dataset.sessions
    if session is not None:
        dataset.sessions = [session]
    try:
        raw_dict = dataset.get_data(subjects=[subj])
    finally:
        dataset.sessions = orig_sessions

    for sess_data in raw_dict[subj].values():
        for raw in sess_data.values():
            ch_types = raw.get_channel_types()
            bads = set(raw.info['bads'])
            return [c for c, t in zip(raw.ch_names, ch_types)
                    if t == 'eeg' and c not in bads]
    return []


def resolve_resample(requested: Optional[float], native: Optional[float]) -> Optional[float]:
    """Resolve the effective sampling rate for loading.

    - requested is None or <= 0  -> native (no resampling)
    - never upsample: requested >= native -> native
    - otherwise                  -> requested

    Returns `requested` unchanged when `native` is unknown (e.g. synthetic).
    """
    if native is None:
        return requested
    if requested is None or requested <= 0:
        return native
    return float(requested) if requested < native else native


def load_moabb_dataset(
    dataset_name: str,
    subjects: Optional[List[int]] = None,
    resample: Optional[float] = None,
    fmin: float = 8.0,
    fmax: float = 32.0,
    max_retries: int = 3,
    retry_delay: int = 5,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Load a MOABB motor imagery dataset with retry logic for network issues.
    
    Args:
        dataset_name: Name of dataset (e.g., 'BNCI2014_001')
        subjects: List of subject IDs. If None, loads first 2 subjects.
        resample: Resampling frequency in Hz (None = keep original)
        fmin: High-pass filter cutoff (Hz)
        fmax: Low-pass filter cutoff (Hz)
        max_retries: Maximum number of download retry attempts
        retry_delay: Delay between retries in seconds
        verbose: Whether to print information
        
    Returns:
        X: EEG data of shape (N, C, T)
        y: Labels as integers of shape (N,)
        meta: Metadata dictionary
    """
    if dataset_name not in DATASET_CONFIGS:
        available = ', '.join(DATASET_CONFIGS.keys())
        raise ValueError(f"Unknown dataset: '{dataset_name}'. "
                        f"Available: {available}")
    
    config = DATASET_CONFIGS[dataset_name]
    
    # Default to first 2 subjects for faster testing
    if subjects is None:
        subjects = config['subjects'][:2]
        if verbose:
            print(f"No subjects specified, using first 2: {subjects}")
    
    # Validate subject IDs
    invalid = [s for s in subjects if s not in config['subjects']]
    if invalid:
        raise ValueError(f"Invalid subject IDs: {invalid}. "
                        f"Valid range: {min(config['subjects'])}-{max(config['subjects'])}")
    
    # Initialize dataset and paradigm
    if verbose:
        print(f"\nLoading {dataset_name}...")
        print(f"Subjects: {subjects}")
        print(f"Classes: {config['n_classes']} {config['events']}")
        print(f"Filters: {fmin}-{fmax} Hz")
        if resample:
            print(f"Resampling: {resample} Hz")
    
    # Initialize dataset — pass sessions kwarg if the class constructor accepts it.
    # This prevents MOABB from downloading/loading unneeded session files at source
    # (e.g. Stieger2021 accepts sessions=[0,1] and skips all other session files in data_path).
    import inspect as _inspect
    _ensure_moabb()
    from moabb.paradigms import MotorImagery
    cls = _get_moabb_class(dataset_name)
    init_sig = _inspect.signature(cls.__init__).parameters
    dataset_kwargs = {}
    if 'sessions' in init_sig and config.get('sessions') is not None:
        dataset_kwargs['sessions'] = config['sessions']  # ints for Stieger2021 (MOABB 1.2.0 supports this)
    # Note: 'subjects' is NOT in Stieger2021.__init__ in MOABB 1.2.0 — subject filtering
    # is handled via paradigm.get_data(subjects=subjects) below.
    dataset = cls(**dataset_kwargs)
    paradigm = MotorImagery(
        n_classes=config['n_classes'],
        events=config['events'],
        resample=resample,
        fmin=fmin,
        fmax=fmax,
        tmin=config.get('tmin', 0.0),
        tmax=config.get('tmax', None)
    )
    
    # Load data with retry logic
    X, y, meta = None, None, None
    last_error = None
    
    for attempt in range(max_retries):
        try:
            if attempt > 0:
                print(f"\nRetry attempt {attempt + 1}/{max_retries}...")
                time.sleep(retry_delay)
            
            X, y, meta = paradigm.get_data(dataset, subjects=subjects)
            break  # Success!
            
        except Exception as e:
            last_error = e
            error_msg = str(e)
            
            # Channel mismatch: can be inter-subject OR intra-subject across sessions
            # (e.g. Stieger2021 has variable channel counts per subject per session).
            # Fall back to per-(subject, session) loading, then stack using channel intersection.
            if "dimensions" in error_msg or "concatenat" in error_msg.lower():
                if verbose:
                    print(f"  ⚠️  Group loading failed (channel mismatch): {e}")
                    print(f"  Falling back to per-(subject, session) loading "
                          f"with channel intersection...")

                sessions_to_try = config.get('sessions', None)

                # Each entry: (Xi, yi, mi, ch_names_list)
                chunks = []

                for subj in subjects:
                    # Try whole subject first (fast path)
                    try:
                        Xi, yi, mi = paradigm.get_data(dataset, subjects=[subj])
                        ch_names = _get_eeg_channel_names(dataset, subj,
                                                          sessions_to_try[0]
                                                          if sessions_to_try else None)
                        chunks.append((Xi, yi, mi, ch_names))
                        continue
                    except Exception:
                        pass  # fall through to session-by-session

                    # Per-session fallback for this subject
                    if sessions_to_try is not None:
                        orig_sessions = dataset.sessions
                        for sess in sessions_to_try:
                            dataset.sessions = [sess]
                            try:
                                Xi, yi, mi = paradigm.get_data(dataset, subjects=[subj])
                                ch_names = _get_eeg_channel_names(dataset, subj, sess)
                                chunks.append((Xi, yi, mi, ch_names))
                                if verbose:
                                    print(f"    Subject {subj} session {sess}: "
                                          f"shape {Xi.shape}, "
                                          f"{len(ch_names)} ch ✅")
                            except Exception as e_sess:
                                if verbose:
                                    print(f"    Subject {subj} session {sess}: "
                                          f"skipped ({e_sess})")
                            finally:
                                dataset.sessions = orig_sessions
                    else:
                        if verbose:
                            print(f"    Subject {subj}: skipped "
                                  f"(no session list to iterate)")

                if not chunks:
                    raise RuntimeError(
                        f"All subjects/sessions failed to load for {dataset_name}."
                    )

                # Compute channel intersection across all chunks
                ch_sets = [set(ch) for _, _, _, ch in chunks]
                common_channels = sorted(set.intersection(*ch_sets))
                if verbose:
                    all_channels = sorted(set.union(*ch_sets))
                    dropped_ch = sorted(set(all_channels) - set(common_channels))
                    print(f"  Channel intersection: {len(common_channels)} channels "
                          f"(dropped {len(dropped_ch)}: {dropped_ch})")

                # Slice each chunk to the common channel set
                X_slices, y_slices, meta_slices = [], [], []
                for Xi, yi, mi, ch_names in chunks:
                    idx = [ch_names.index(c) for c in common_channels]
                    X_slices.append(Xi[:, idx, :])
                    y_slices.append(yi)
                    meta_slices.append(mi)

                X    = np.concatenate(X_slices, axis=0)
                y    = np.concatenate(y_slices, axis=0)
                meta = pd.concat(meta_slices, ignore_index=True)
                if verbose:
                    print(f"  Final shape after intersection: {X.shape}")
                break  # Success via fallback!

            elif 'timeout' in error_msg.lower() or 'timed out' in error_msg.lower():
                if verbose:
                    print(f"Download timeout (attempt {attempt + 1}/{max_retries})")
                    if attempt < max_retries - 1:
                        print(f"   Retrying in {retry_delay} seconds...")
            else:
                raise
    
    if X is None:
        raise RuntimeError(
            f"Failed to load dataset after {max_retries} attempts.\n"
            f"Last error: {last_error}\n\n"
            f"Possible solutions:\n"
            f"1. Check your internet connection\n"
            f"2. Try again later (server may be temporarily down)\n"
            f"3. Use a VPN if you're on a restricted network\n"
            f"4. Manually download from: http://bnci-horizon-2020.eu/database/data-sets/"
        )
    
    # Restrict to configured sessions (e.g. sessions 1-2 for Stieger2021)
    X, y, meta = _apply_session_filter(X, y, meta, dataset_name, verbose)
    
    # Encode labels
    y = np.asarray(y)
    if not np.issubdtype(y.dtype, np.integer):
        le = LabelEncoder().fit(y)
        if verbose:
            print(f"Label mapping: {dict(zip(le.classes_, range(len(le.classes_))))}")
        y = le.transform(y)
    
    if verbose:
        print(f"Data loaded successfully!")
        print(f"Shape: {X.shape} (trials, channels, timepoints)")
        print(f"Labels: {len(y)} trials, {len(np.unique(y))} classes")
    
    return X, y, meta
def filter_binary_task(
    X: np.ndarray,
    y: np.ndarray,
    meta: Dict,
    task: str = 'binary',
    dataset_name: str = None,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Filter data for binary (left vs right), all classes, or exclude rest.
    
    Args:
        X: EEG data of shape (N, C, T)
        y: Labels of shape (N,)
        meta: Metadata dictionary
        task: 'binary' for left vs right only, 
              'all_classes' for all classes,
              'no_rest' to exclude the rest class
        dataset_name: Name of the dataset (for logging)
        verbose: Print filtering information
        
    Returns:
        X_filtered, y_filtered, meta_filtered
    """
    if task == 'binary':
        # For datasets with 4 classes, keep only left_hand (0) and right_hand (1)
        # Assuming standard MOABB encoding: 0=left_hand, 1=right_hand, 2=feet, 3=tongue/rest
        binary_mask = (y == 0) | (y == 1)
        
        if binary_mask.sum() < len(y):
            X = X[binary_mask]
            y = y[binary_mask]
            meta = meta.iloc[binary_mask].reset_index(drop=True)
            
            if verbose:
                print(f"\nFiltered to binary task (left vs right hand)")
                print(f"  Kept {binary_mask.sum()}/{len(binary_mask)} trials")
                print(f"  Class distribution: {np.bincount(y)}")
        else:
            if verbose:
                print(f"\nDataset already binary (left vs right hand)")
    
    elif task == 'no_rest':
        # Exclude the 'rest' class
        # Find the rest class label from meta if available
        if 'event' in meta.columns:
            rest_mask = meta['event'].str.lower() == 'rest'
            keep_mask = ~rest_mask
            if verbose:
                print(f"  Found 'rest' in meta['event'] column")
        else:
            # Use dataset config to identify rest class
            # The label encoder uses alphabetical ordering, so we need to find
            # where 'rest' falls in the sorted event list
            if dataset_name and dataset_name in DATASET_CONFIGS:
                events = sorted(DATASET_CONFIGS[dataset_name]['events'])
                if 'rest' in events:
                    rest_label = events.index('rest')
                    if verbose:
                        print(f"  Found 'rest' at label {rest_label} from dataset config (sorted events: {events})")
                    keep_mask = y != rest_label
                else:
                    raise ValueError(f"Dataset {dataset_name} has no 'rest' class in config: {events}")
            else:
                # Last resort fallback: assume rest is the majority class
                # WARNING: This is unreliable and may filter the wrong class!
                unique, counts = np.unique(y, return_counts=True)
                rest_label = unique[np.argmax(counts)]
                if verbose:
                    print(f"  WARNING: No 'event' column and no dataset config.")
                    print(f"  Assuming rest class is label {rest_label} (most frequent) - THIS MAY BE WRONG!")
                keep_mask = y != rest_label
        
        n_original = len(y)
        X = X[keep_mask]
        y_filtered = y[keep_mask]
        meta = meta.iloc[keep_mask].reset_index(drop=True)
        
        # Remap labels to be contiguous (0, 1, 2, ...)
        unique_labels = np.unique(y_filtered)
        label_map = {old: new for new, old in enumerate(unique_labels)}
        y = np.array([label_map[label] for label in y_filtered])
        
        if verbose:
            print(f"\nExcluded 'rest' class")
            print(f"  Kept {keep_mask.sum()}/{n_original} trials")
            print(f"  Label remapping: {label_map}")
            print(f"  Class distribution: {np.bincount(y)}")
    
    elif task == 'all_classes':
        if verbose:
            print(f"\nUsing all classes")
            print(f"  Class distribution: {np.bincount(y)}")
    
    else:
        raise ValueError(f"Unknown task: {task}. Use 'binary', 'all_classes', or 'no_rest'")
    
    return X, y, meta

def create_splits(
    X: np.ndarray,
    y: np.ndarray,
    meta: Dict,
    split_type: str = 'session',
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    verbose: bool = True
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Create train/val/test splits for single-split experiments.

    This function is for non-CV experiments or baseline comparisons.
    
    Args:
        X, y, meta: Data from load_moabb_dataset
        split_type: 'session', 'subject', 'cross-subject', or 'random'
        val_size: Validation set proportion
        test_size: Test set proportion
        random_state: Random seed
        verbose: Print split information
        
    Returns:
        Dictionary with 'train', 'val', 'test' keys, each containing (X, y)
    """
    n_trials = len(y)
    
    if len(np.unique(y)) < 2:
        raise ValueError("Need at least 2 classes for stratified split")
    
    # Initialize masks
    train_mask = None
    val_mask = None
    test_mask = None
    
    if split_type == 'session':
        if 'session' not in meta.columns:
            if verbose:
                print(f"No 'session' column, falling back to 'random' split")
            split_type = 'random'
        else:
            session = np.asarray(meta['session'])
            unique_sessions = sorted(set(session))
            
            if verbose:
                print(f"\nSession-based split:")
                print(f"Unique sessions: {unique_sessions}")
            
            # Identify train/test sessions
            train_sessions = []
            test_sessions = []
            
            for s in unique_sessions:
                s_str = str(s).lower()
                if 'train' in s_str or 'session_t' in s_str or s_str in ['0', 'session_0']:
                    train_sessions.append(s)
                elif 'test' in s_str or 'session_e' in s_str or 'eval' in s_str or s_str in ['1', 'session_1']:
                    test_sessions.append(s)
            
            # Fallback if not found
            if not train_sessions or not test_sessions:
                if len(unique_sessions) >= 2:
                    train_sessions = unique_sessions[:-1]
                    test_sessions = [unique_sessions[-1]]
                    if verbose:
                        print(f"Using fallback: first sessions for train, last for test")
                else:
                    if verbose:
                        print(f"Only one session, falling back to 'random' split")
                    split_type = 'random'
            
            # If still session split, create the masks
            if split_type == 'session':
                if verbose:
                    print(f"Train sessions: {train_sessions}")
                    print(f"Test sessions: {test_sessions}")
                
                train_mask = np.isin(session, train_sessions)
                test_mask = np.isin(session, test_sessions)
                
                # Create validation from training data
                train_indices = np.where(train_mask)[0]
                if len(train_indices) > 20:
                    train_idx, val_idx = train_test_split(
                        train_indices,
                        test_size=val_size/(1-test_size),
                        random_state=random_state,
                        stratify=y[train_indices]
                    )
                    train_mask = np.zeros(n_trials, dtype=bool)
                    train_mask[train_idx] = True
                    val_mask = np.zeros(n_trials, dtype=bool)
                    val_mask[val_idx] = True
                else:
                    val_mask = np.zeros(n_trials, dtype=bool)
    
    if split_type == 'subject' and train_mask is None:
        if 'subject' not in meta.columns:
            raise ValueError("No 'subject' column. Use split_type='random'")
        
        subjects = np.asarray(meta['subject'])
        train_mask = np.zeros(n_trials, dtype=bool)
        val_mask = np.zeros(n_trials, dtype=bool)
        test_mask = np.zeros(n_trials, dtype=bool)
        
        for subj in np.unique(subjects):
            subj_mask = subjects == subj
            subj_indices = np.where(subj_mask)[0]
            
            if len(subj_indices) < 10:
                if verbose:
                    print(f"Subject {subj} has only {len(subj_indices)} trials, skipping")
                continue
            
            train_idx, test_idx = train_test_split(
                subj_indices, test_size=test_size,
                random_state=random_state, stratify=y[subj_indices]
            )
            train_idx, val_idx = train_test_split(
                train_idx, test_size=val_size/(1-test_size),
                random_state=random_state, stratify=y[train_idx]
            )
            
            train_mask[train_idx] = True
            val_mask[val_idx] = True
            test_mask[test_idx] = True
        
        if verbose:
            print(f"\nWithin-subject split for {len(np.unique(subjects))} subjects")
    
    if split_type == 'cross-subject' and train_mask is None:
        if 'subject' not in meta.columns:
            raise ValueError("No 'subject' column. Use split_type='random'")
        
        subjects = np.asarray(meta['subject'])
        unique_subjects = sorted(np.unique(subjects))
        
        n_test_subjects = max(1, int(len(unique_subjects) * test_size))
        test_subjects = unique_subjects[-n_test_subjects:]
        train_val_subjects = unique_subjects[:-n_test_subjects]
        
        test_mask = np.isin(subjects, test_subjects)
        train_val_mask = np.isin(subjects, train_val_subjects)
        
        train_val_indices = np.where(train_val_mask)[0]
        train_idx, val_idx = train_test_split(
            train_val_indices, test_size=val_size/(1-test_size),
            random_state=random_state, stratify=y[train_val_indices]
        )
        
        train_mask = np.zeros(n_trials, dtype=bool)
        train_mask[train_idx] = True
        val_mask = np.zeros(n_trials, dtype=bool)
        val_mask[val_idx] = True
        
        if verbose:
            print(f"\nCross-subject split:")
            print(f"Train subjects: {train_val_subjects}")
            print(f"Test subjects: {test_subjects}")
    
    if split_type == 'random' and train_mask is None:
        train_idx, test_idx = train_test_split(
            np.arange(n_trials), test_size=test_size,
            random_state=random_state, stratify=y
        )
        train_idx, val_idx = train_test_split(
            train_idx, test_size=val_size/(1-test_size),
            random_state=random_state, stratify=y[train_idx]
        )
        
        train_mask = np.zeros(n_trials, dtype=bool)
        train_mask[train_idx] = True
        val_mask = np.zeros(n_trials, dtype=bool)
        val_mask[val_idx] = True
        test_mask = np.zeros(n_trials, dtype=bool)
        test_mask[test_idx] = True
        
        if verbose:
            print(f"\nRandom stratified split")
    
    # Validation check
    if train_mask is None:
        raise ValueError(f"Failed to create splits with split_type='{split_type}'")
    
    if verbose:
        print(f"Split sizes - Train: {train_mask.sum()}, "
              f"Val: {val_mask.sum()}, Test: {test_mask.sum()}")
        print(f"Proportions - Train: {train_mask.sum()/n_trials:.1%}, "
              f"Val: {val_mask.sum()/n_trials:.1%}, "
              f"Test: {test_mask.sum()/n_trials:.1%}")
    
    return {
        'train': (X[train_mask], y[train_mask]),
        'val': (X[val_mask], y[val_mask]) if val_mask.sum() > 0 else (X[train_mask][:0], y[train_mask][:0]),
        'test': (X[test_mask], y[test_mask])
    }