"""Cross-validation splitting strategies with data leakage prevention.

CRITICAL PITFALL - DATA LEAKAGE:
Single-cell RNA-seq profiles from the same mouse/animal share animal-specific
covariates, sequencing batch effects, and background correlations.
Splitting randomly at the cell level leaks these technical and biological
signatures between train and test sets, causing grossly inflated evaluation metrics.
All cross-validation splits MUST partition at the ANIMAL/GROUP level, never the cell level.
"""

from __future__ import annotations

from collections.abc import Generator

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut


def get_leave_one_animal_out_splits(
    animal_ids: np.ndarray | pd.Series | list[str],
) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
    """Generate train/test index splits using Leave-One-Animal-Out cross-validation.

    Parameters
    ----------
    animal_ids : np.ndarray | pd.Series | list[str]
        Array-like sequence of animal identifiers corresponding to each cell (length N).

    Yields
    ------
    train_idx : np.ndarray
        Integer array of indices for the training partition.
    test_idx : np.ndarray
        Integer array of indices for the testing partition (cells from exactly one held-out animal).
    """
    groups = np.asarray(animal_ids)
    if len(groups) == 0:
        raise ValueError("animal_ids cannot be empty.")

    unique_animals = np.unique(groups)
    if len(unique_animals) < 2:
        raise ValueError(
            f"Need at least 2 distinct animals for Leave-One-Animal-Out CV, got {len(unique_animals)}."
        )

    logo = LeaveOneGroupOut()
    # logo.split needs X as placeholder of appropriate length
    dummy_x = np.zeros(len(groups))
    yield from logo.split(dummy_x, groups=groups)
