# file: utils/reproducibility.py
"""
Reproducibility utilities for EEG motor imagery experiments.

Ensures deterministic behavior across all libraries (Python, NumPy, PyTorch).
Provides environment tracking and Git integration for full reproducibility.
"""

import os
import sys
import json
import random
import hashlib
import platform
import subprocess
from datetime import datetime
from typing import Dict, Any, Optional
import warnings

import numpy as np
import torch


# ======================== Random Seed Management ========================

def set_seed(seed: int, deterministic: bool = True, warn: bool = True):
    """
    Set random seed for reproducibility across all libraries.
    
    This function sets seeds for:
    - Python's built-in random module
    - NumPy
    - PyTorch (CPU and CUDA)
    - PyTorch's cuDNN backend
    
    Args:
        seed: Random seed value
        deterministic: If True, enables deterministic behavior in PyTorch
                      (may reduce performance but ensures reproducibility)
        warn: If True, print warnings about performance trade-offs
    
    Example:
        >>> set_seed(42)
        >>> # All subsequent random operations will be reproducible
    """
    # Python random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
    
    if deterministic:
        # Make cuDNN deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Set PyTorch to use deterministic algorithms
        if hasattr(torch, 'use_deterministic_algorithms'):
            try:
                torch.use_deterministic_algorithms(True)
            except RuntimeError as e:
                if warn:
                    warnings.warn(
                        f"Could not enable deterministic algorithms: {e}\n"
                        "Some operations may still be non-deterministic."
                    )
        
        # Set environment variable for some operations
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        
        if warn:
            print(f"Deterministic mode enabled (seed={seed})")
            print("Note: This may reduce performance but ensures reproducibility")
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        if warn:
            print(f"Seed set to {seed}")
            print("Note: cuDNN benchmark enabled for better performance")


def get_random_states() -> Dict[str, Any]:
    """
    Get current random states from all libraries.
    
    Useful for checkpointing random states during training.
    
    Returns:
        Dictionary containing random states for Python, NumPy, and PyTorch
    """
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_random_states(states: Dict[str, Any]):
    """
    Restore random states from a dictionary.
    
    Args:
        states: Dictionary containing random states (from get_random_states())
    """
    random.setstate(states['python'])
    np.random.set_state(states['numpy'])
    torch.set_rng_state(states['torch'])
    if states['torch_cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states['torch_cuda'])


# ======================== Environment Logging ========================

def get_environment_info() -> Dict[str, Any]:
    """
    Collect comprehensive environment information.
    
    Returns:
        Dictionary with system, Python, and library information
    """
    info = {
        'timestamp': datetime.now().isoformat(),
        'system': {
            'platform': platform.platform(),
            'system': platform.system(),
            'release': platform.release(),
            'version': platform.version(),
            'machine': platform.machine(),
            'processor': platform.processor(),
            'python_version': sys.version,
            'python_implementation': platform.python_implementation(),
        },
        'python': {
            'version': sys.version,
            'executable': sys.executable,
        },
        'libraries': {
            'numpy': np.__version__,
            'torch': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
        }
    }
    
    # Add CUDA info if available
    if torch.cuda.is_available():
        info['cuda'] = {
            'version': torch.version.cuda,
            'device_count': torch.cuda.device_count(),
            'devices': [
                {
                    'id': i,
                    'name': torch.cuda.get_device_name(i),
                    'capability': torch.cuda.get_device_capability(i),
                    'total_memory_gb': torch.cuda.get_device_properties(i).total_memory / 1e9,
                }
                for i in range(torch.cuda.device_count())
            ],
            'current_device': torch.cuda.current_device(),
        }
    
    # Try to get additional library versions
    try:
        import sklearn
        info['libraries']['sklearn'] = sklearn.__version__
    except ImportError:
        pass
    
    try:
        import moabb
        info['libraries']['moabb'] = moabb.__version__
    except ImportError:
        pass
    
    try:
        import mne
        info['libraries']['mne'] = mne.__version__
    except ImportError:
        pass
    
    try:
        import geoopt
        info['libraries']['geoopt'] = geoopt.__version__
    except ImportError:
        pass
    
    return info


def get_git_info() -> Dict[str, Optional[str]]:
    """
    Get Git repository information.
    
    Returns:
        Dictionary with Git commit hash, branch, and status
    """
    git_info = {
        'commit_hash': None,
        'branch': None,
        'has_uncommitted_changes': None,
        'remote_url': None,
    }
    
    try:
        # Get commit hash
        git_info['commit_hash'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL
        ).decode('utf-8').strip()
        
        # Get branch name
        git_info['branch'] = subprocess.check_output(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            stderr=subprocess.DEVNULL
        ).decode('utf-8').strip()
        
        # Check for uncommitted changes
        status = subprocess.check_output(
            ['git', 'status', '--porcelain'],
            stderr=subprocess.DEVNULL
        ).decode('utf-8').strip()
        git_info['has_uncommitted_changes'] = len(status) > 0
        
        # Get remote URL
        try:
            git_info['remote_url'] = subprocess.check_output(
                ['git', 'config', '--get', 'remote.origin.url'],
                stderr=subprocess.DEVNULL
            ).decode('utf-8').strip()
        except subprocess.CalledProcessError:
            pass
        
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Git not available or not a git repository
        pass
    
    return git_info


def log_environment(save_dir: str, filename: str = 'environment.json') -> Dict[str, Any]:
    """
    Log complete environment information to a JSON file.
    
    Args:
        save_dir: Directory to save the environment file
        filename: Name of the environment file
    
    Returns:
        Dictionary containing environment and git information
    """
    os.makedirs(save_dir, exist_ok=True)
    
    env_info = {
        'environment': get_environment_info(),
        'git': get_git_info(),
    }
    
    save_path = os.path.join(save_dir, filename)
    with open(save_path, 'w') as f:
        json.dump(env_info, f, indent=2)
    
    print(f"Environment information logged to: {save_path}")
    
    # Warn about uncommitted changes
    if env_info['git']['has_uncommitted_changes']:
        warnings.warn(
            "Git repository has uncommitted changes. "
            "Consider committing changes for full reproducibility."
        )
    
    return env_info


# ======================== Verification ========================

def verify_reproducibility(
    seed: int = 42,
    deterministic: bool = True,
    num_trials: int = 3
) -> bool:
    """
    Verify that the seed produces reproducible results.
    
    Runs the same random operations multiple times with the same seed
    and checks if results are identical.
    
    Args:
        seed: Random seed to test
        deterministic: Whether to use deterministic mode
        num_trials: Number of trials to run
    
    Returns:
        True if reproducible, False otherwise
    """
    print(f"Verifying reproducibility with {num_trials} trials...")
    
    results = []
    for trial in range(num_trials):
        set_seed(seed, deterministic=deterministic, warn=False)
        
        # Perform some random operations
        np_random = np.random.randn(100)
        torch_random = torch.randn(100)
        
        # Compute hash of results
        combined = np.concatenate([np_random, torch_random.numpy()])
        result_hash = hashlib.md5(combined.tobytes()).hexdigest()
        results.append(result_hash)
    
    # Check if all results are identical
    is_reproducible = len(set(results)) == 1
    
    if is_reproducible:
        print("Reproducibility verified!")
    else:
        print("Reproducibility check failed!")
        print(f"Got {len(set(results))} different results across {num_trials} trials")
    
    return is_reproducible


# ======================== Example Usage ========================

if __name__ == '__main__':
    print("Testing reproducibility utilities\n")
    print("="*70)
    
    # Test seed setting
    print("Setting seed to 42...")
    set_seed(42, deterministic=True)
    
    # Verify reproducibility
    print("\n" + "="*70)
    verify_reproducibility(seed=42, num_trials=5)
    
    # Log environment
    print("\n" + "="*70)
    print("Logging environment information...")
    env_info = log_environment('./test_logs')
    
    print("\nEnvironment summary:")
    print(f"  Python: {env_info['environment']['system']['python_version'].split()[0]}")
    print(f"  PyTorch: {env_info['environment']['libraries']['torch']}")
    print(f"  CUDA available: {env_info['environment']['libraries']['cuda_available']}")
    
    if env_info['git']['commit_hash']:
        print(f"  Git commit: {env_info['git']['commit_hash'][:8]}")
        print(f"  Git branch: {env_info['git']['branch']}")
    
    print("\n" + "="*70)
    print("All tests completed!")