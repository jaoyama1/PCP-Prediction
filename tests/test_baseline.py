"""Unit tests for MultiLabelGaussianNB baseline model and LOAO CV harness."""

from __future__ import annotations

import numpy as np
import pytest

from projpred.evaluation.cross_validation import CrossValidationResult, run_loao_cross_validation
from projpred.models.baseline import MultiLabelGaussianNB

RNG = np.random.default_rng(0)
TARGET_NAMES = ["AI", "DMS", "BLA", "MD", "LH"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def toy_dataset() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Small toy dataset: 60 cells, 20 features, 5 binary targets, 3 animals."""
    n_cells, n_features = 60, 20
    # 3 animals, 20 cells each
    animal_ids = ["mouse_A"] * 20 + ["mouse_B"] * 20 + ["mouse_C"] * 20
    X = RNG.standard_normal((n_cells, n_features)).astype(np.float64)
    y = RNG.integers(0, 2, size=(n_cells, 5))
    # Ensure at least 1 positive per target so metrics are defined
    y[:5] = 1
    y[5:10] = 0
    return X, y, animal_ids


# ---------------------------------------------------------------------------
# MultiLabelGaussianNB unit tests
# ---------------------------------------------------------------------------


class TestMultiLabelGaussianNB:
    def test_fit_returns_self(self, toy_dataset):
        X, y, _ = toy_dataset
        model = MultiLabelGaussianNB()
        result = model.fit(X, y, target_names=TARGET_NAMES)
        assert result is model

    def test_fitted_attributes_populated(self, toy_dataset):
        X, y, _ = toy_dataset
        model = MultiLabelGaussianNB()
        model.fit(X, y, target_names=TARGET_NAMES)
        assert len(model.estimators_) == 5
        assert model.n_targets_ == 5
        assert model.target_names_ == TARGET_NAMES

    def test_predict_proba_shape(self, toy_dataset):
        X, y, _ = toy_dataset
        model = MultiLabelGaussianNB()
        model.fit(X, y, target_names=TARGET_NAMES)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 5)

    def test_predict_proba_in_range(self, toy_dataset):
        X, y, _ = toy_dataset
        model = MultiLabelGaussianNB()
        model.fit(X, y, target_names=TARGET_NAMES)
        proba = model.predict_proba(X)
        assert np.all(proba >= 0.0) and np.all(proba <= 1.0)

    def test_predict_binary_shape(self, toy_dataset):
        X, y, _ = toy_dataset
        model = MultiLabelGaussianNB()
        model.fit(X, y, target_names=TARGET_NAMES)
        preds = model.predict(X)
        assert preds.shape == (len(X), 5)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_predict_before_fit_raises(self):
        model = MultiLabelGaussianNB()
        X = RNG.standard_normal((10, 5))
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict_proba(X)

    def test_x_must_be_2d(self, toy_dataset):
        X, y, _ = toy_dataset
        model = MultiLabelGaussianNB()
        with pytest.raises(ValueError, match="2-D"):
            model.fit(X.ravel(), y)

    def test_y_must_be_2d(self, toy_dataset):
        X, y, _ = toy_dataset
        model = MultiLabelGaussianNB()
        with pytest.raises(ValueError, match="2-D"):
            model.fit(X, y[:, 0])  # 1-D y

    def test_x_y_row_mismatch_raises(self, toy_dataset):
        X, y, _ = toy_dataset
        model = MultiLabelGaussianNB()
        with pytest.raises(ValueError, match="same number of rows"):
            model.fit(X[:10], y)  # mismatched row counts

    def test_target_names_length_mismatch_raises(self, toy_dataset):
        X, y, _ = toy_dataset
        model = MultiLabelGaussianNB()
        with pytest.raises(ValueError, match="target_names length"):
            model.fit(X, y, target_names=["AI", "DMS"])  # only 2 names for 5 targets

    def test_zero_positive_target_logs_warning(self, toy_dataset, caplog):
        X, y, _ = toy_dataset
        y_all_neg = y.copy()
        y_all_neg[:, 2] = 0  # BLA has zero positives
        model = MultiLabelGaussianNB()
        import logging

        with caplog.at_level(logging.WARNING, logger="projpred.models.baseline"):
            model.fit(X, y_all_neg, target_names=TARGET_NAMES)
        assert any("zero positive" in msg.lower() for msg in caplog.messages)

    def test_default_target_names_assigned(self, toy_dataset):
        X, y, _ = toy_dataset
        model = MultiLabelGaussianNB()
        model.fit(X, y)  # no target_names
        assert model.target_names_ == ["T0", "T1", "T2", "T3", "T4"]


# ---------------------------------------------------------------------------
# LOAO cross-validation harness tests
# ---------------------------------------------------------------------------


class TestLoaoCrossValidation:
    def test_returns_correct_type(self, toy_dataset):
        X, y, animal_ids = toy_dataset
        result = run_loao_cross_validation(
            X,
            y,
            animal_ids,
            MultiLabelGaussianNB,
            TARGET_NAMES,
        )
        assert isinstance(result, CrossValidationResult)

    def test_number_of_folds(self, toy_dataset):
        X, y, animal_ids = toy_dataset
        result = run_loao_cross_validation(
            X,
            y,
            animal_ids,
            MultiLabelGaussianNB,
            TARGET_NAMES,
        )
        # 3 unique animals → 3 folds
        assert len(result.folds) == 3
        assert result.n_animals == 3

    def test_fold_sizes_sum_to_total(self, toy_dataset):
        X, y, animal_ids = toy_dataset
        result = run_loao_cross_validation(
            X,
            y,
            animal_ids,
            MultiLabelGaussianNB,
            TARGET_NAMES,
        )
        total_test = sum(fr.n_test for fr in result.folds)
        assert total_test == len(X), "Sum of held-out fold sizes must equal total cells"

    def test_no_animal_overlap_per_fold(self, toy_dataset):
        """Train indices must not contain any test animal's cells."""
        X, y, animal_ids = toy_dataset
        animal_arr = np.asarray(animal_ids)
        result = run_loao_cross_validation(
            X,
            y,
            animal_ids,
            MultiLabelGaussianNB,
            TARGET_NAMES,
        )
        for fr in result.folds:
            test_animals = set(animal_arr[fr.test_indices])
            # Reconstruct train indices from non-test cells
            all_idx = set(range(len(X)))
            train_idx = all_idx - set(fr.test_indices)
            train_animals = set(animal_arr[list(train_idx)])
            assert len(test_animals & train_animals) == 0, (
                f"Data leakage detected in fold {fr.fold_index}: "
                f"animals {test_animals & train_animals} appear in both train and test."
            )

    def test_oof_metrics_populated(self, toy_dataset):
        X, y, animal_ids = toy_dataset
        result = run_loao_cross_validation(
            X,
            y,
            animal_ids,
            MultiLabelGaussianNB,
            TARGET_NAMES,
        )
        assert result.oof_metrics is not None
        assert len(result.oof_metrics.per_target) == 5

    def test_mean_metrics_df_shape(self, toy_dataset):
        X, y, animal_ids = toy_dataset
        result = run_loao_cross_validation(
            X,
            y,
            animal_ids,
            MultiLabelGaussianNB,
            TARGET_NAMES,
        )
        df = result.mean_metrics_df
        # 5 targets + macro_avg + micro_avg
        assert df is not None
        assert len(df) == 7
        assert "auroc_mean" in df.columns
        assert "auroc_std" in df.columns

    def test_held_out_animals_cover_all(self, toy_dataset):
        X, y, animal_ids = toy_dataset
        result = run_loao_cross_validation(
            X,
            y,
            animal_ids,
            MultiLabelGaussianNB,
            TARGET_NAMES,
        )
        held_out_set = {fr.held_out_animal for fr in result.folds}
        expected = {"mouse_A", "mouse_B", "mouse_C"}
        assert held_out_set == expected
