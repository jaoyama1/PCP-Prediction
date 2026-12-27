"""Tests for data splitting and leakage prevention."""

from __future__ import annotations

import numpy as np
import pytest

from projpred.data.splits import get_leave_one_animal_out_splits


def test_leave_one_animal_out_no_leakage():
    """Verify that train and test partitions never share animals (zero leakage)."""
    # 6 mice, 10 cells each = 60 cells total
    animals = np.repeat([f"mouse_{i}" for i in range(1, 7)], 10)

    splits = list(get_leave_one_animal_out_splits(animals))
    assert len(splits) == 6, "Expected 6 folds for 6 mice"

    all_test_indices = []
    for fold, (train_idx, test_idx) in enumerate(splits):
        train_animals = set(animals[train_idx])
        test_animals = set(animals[test_idx])

        # Core leakage check: disjoint animal sets
        overlap = train_animals.intersection(test_animals)
        assert len(overlap) == 0, f"Fold {fold} leaked animals between train and test: {overlap}"

        # Test set must contain cells from exactly 1 held-out animal
        assert len(test_animals) == 1, (
            f"Fold {fold} test set has {len(test_animals)} animals; expected 1"
        )
        assert len(test_idx) == 10, f"Fold {fold} test set has {len(test_idx)} cells; expected 10"
        assert len(train_idx) == 50, (
            f"Fold {fold} train set has {len(train_idx)} cells; expected 50"
        )

        all_test_indices.extend(test_idx)

    # Exhaustive check: all cells evaluated exactly once
    assert sorted(all_test_indices) == list(range(len(animals)))


def test_leave_one_animal_out_insufficient_animals():
    """Verify that an error is raised when fewer than 2 distinct animals are provided."""
    with pytest.raises(ValueError, match="Need at least 2 distinct animals"):
        list(get_leave_one_animal_out_splits(["mouse_1"] * 20))
