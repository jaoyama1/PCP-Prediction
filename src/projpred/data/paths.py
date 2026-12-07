"""Path resolution utilities for PCP-Prediction.

Never hardcode dataset paths. This module reads the dataset root directory
from the PROJPRED_DATA_DIR environment variable, falling back to '<repo_root>/data'.
All path manipulations use pathlib.Path.
"""

from __future__ import annotations

import os
from pathlib import Path

# Attempt to load environment variables from .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def get_repo_root() -> Path:
    """Return the absolute path to the repository root directory."""
    # src/projpred/data/paths.py -> 3 parents up is repo root
    return Path(__file__).resolve().parent.parent.parent.parent


def get_data_dir() -> Path:
    """Return the data root directory.

    Order of precedence:
    1. PROJPRED_DATA_DIR environment variable (if set, non-empty, and exists on disk).
    2. Fallback to '<repo_root>/data'. If PROJPRED_DATA_DIR is set to a non-existent path,
       gracefully falls back to '<repo_root>/data' when that directory exists.
    """
    repo_data = (get_repo_root() / "data").resolve()
    env_dir = os.environ.get("PROJPRED_DATA_DIR", "").strip()
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if candidate.exists():
            return candidate
        if repo_data.exists():
            return repo_data
        return candidate
    return repo_data


def get_raw_data_dir() -> Path:
    """Return the directory containing raw / downloaded dataset files."""
    return get_data_dir() / "raw"


def get_processed_data_dir() -> Path:
    """Return the directory containing processed AnnData / tabular objects."""
    return get_data_dir() / "processed"


def get_results_dir() -> Path:
    """Return the directory containing generated results (tables, figures, models)."""
    return (get_repo_root() / "results").resolve()
