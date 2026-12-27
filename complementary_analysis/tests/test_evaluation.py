"""Unit tests for multi-label evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from projpred.evaluation.metrics import (
    MultiLabelMetrics,
    compute_multilabel_metrics,
)

TARGET_NAMES = ["AI", "DMS", "BLA", "MD", "LH"]
RNG = np.random.default_rng(42)


@pytest.fixture
def perfect_predictions() -> tuple[np.ndarray, np.ndarray]:
    """y_true == y_pred_proba (after thresholding): all metrics should be 1.0."""
    y_true = np.array(
        [[1, 0, 1, 0, 1], [0, 1, 0, 1, 0], [1, 1, 0, 0, 1], [0, 0, 1, 1, 0]], dtype=int
    )
    # Perfect probabilities: 0.95 for positives, 0.05 for negatives
    y_proba = np.where(y_true == 1, 0.95, 0.05).astype(float)
    return y_true, y_proba


@pytest.fixture
def all_zero_target() -> tuple[np.ndarray, np.ndarray]:
    """Dataset where one target has zero positives — AUROC should be NaN."""
    y_true = np.array(
        [[1, 0, 0, 0, 1], [0, 0, 0, 1, 0], [1, 0, 0, 0, 1]], dtype=int
    )  # BLA col (idx 2) is all-zero
    y_proba = RNG.uniform(0, 1, size=y_true.shape)
    return y_true, y_proba


@pytest.fixture
def random_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Moderate-size random dataset for shape and type checks."""
    n_cells, n_targets = 200, 5
    y_true = RNG.integers(0, 2, size=(n_cells, n_targets))
    # Ensure at least 1 positive per target to avoid NaN in most checks
    y_true[:5] = 1
    y_proba = np.clip(RNG.normal(loc=y_true * 0.6 + 0.2, scale=0.2), 0, 1)
    return y_true, y_proba


# ---------------------------------------------------------------------------
# Shape and type tests
# ---------------------------------------------------------------------------


def test_metrics_output_shape(random_predictions):
    y_true, y_proba = random_predictions
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    assert isinstance(result, MultiLabelMetrics)
    assert len(result.per_target) == len(TARGET_NAMES)
    df = result.to_dataframe()
    # 5 targets + macro_avg + micro_avg
    assert len(df) == 7
    assert set(["target", "auroc", "pr_auc", "f1", "precision", "recall"]).issubset(df.columns)


def test_metrics_target_names_preserved(random_predictions):
    y_true, y_proba = random_predictions
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    names = [t.target for t in result.per_target]
    assert names == TARGET_NAMES


# ---------------------------------------------------------------------------
# Value range tests
# ---------------------------------------------------------------------------


def test_auroc_in_range(random_predictions):
    y_true, y_proba = random_predictions
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    for t in result.per_target:
        if not np.isnan(t.auroc):
            assert 0.0 <= t.auroc <= 1.0, f"AUROC out of range for target {t.target}"


def test_prauc_in_range(random_predictions):
    y_true, y_proba = random_predictions
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    for t in result.per_target:
        if not np.isnan(t.pr_auc):
            assert 0.0 <= t.pr_auc <= 1.0


def test_f1_in_range(random_predictions):
    y_true, y_proba = random_predictions
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    for t in result.per_target:
        assert 0.0 <= t.f1 <= 1.0


# ---------------------------------------------------------------------------
# Perfect prediction tests
# ---------------------------------------------------------------------------


def test_perfect_predictions_auroc(perfect_predictions):
    y_true, y_proba = perfect_predictions
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    for t in result.per_target:
        if not np.isnan(t.auroc):
            assert t.auroc == pytest.approx(1.0, abs=1e-6), (
                f"Expected AUROC=1.0 for perfect predictions, got {t.auroc} for {t.target}"
            )


def test_perfect_predictions_macro_auroc(perfect_predictions):
    y_true, y_proba = perfect_predictions
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    assert result.macro_auroc == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Zero-positive target edge case
# ---------------------------------------------------------------------------


def test_zero_positive_target_auroc_is_nan(all_zero_target):
    y_true, y_proba = all_zero_target
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    # BLA (index 2) should be NaN
    bla = next(t for t in result.per_target if t.target == "BLA")
    assert np.isnan(bla.auroc), "AUROC should be NaN when target has zero positives"
    assert np.isnan(bla.pr_auc), "PR-AUC should be NaN when target has zero positives"


def test_zero_positive_macro_ignores_nan(all_zero_target):
    y_true, y_proba = all_zero_target
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    # macro should be computed only over non-NaN targets
    assert not np.isnan(result.macro_auroc), (
        "macro AUROC should not be NaN when some targets are valid"
    )


# ---------------------------------------------------------------------------
# Shape mismatch guard
# ---------------------------------------------------------------------------


def test_shape_mismatch_raises():
    y_true = np.zeros((10, 5))
    y_proba = np.zeros((10, 4))  # wrong n_targets
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)


def test_target_names_length_mismatch_raises():
    y_true = np.zeros((10, 5))
    y_proba = np.zeros((10, 5))
    with pytest.raises(ValueError, match="target_names length"):
        compute_multilabel_metrics(y_true, y_proba, ["AI", "DMS"])  # only 2 names


# ---------------------------------------------------------------------------
# to_dataframe and summary_string smoke tests
# ---------------------------------------------------------------------------


def test_to_dataframe_no_error(random_predictions):
    y_true, y_proba = random_predictions
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    df = result.to_dataframe()
    assert "auroc" in df.columns
    assert len(df) == 7


def test_summary_string_no_error(random_predictions):
    y_true, y_proba = random_predictions
    result = compute_multilabel_metrics(y_true, y_proba, TARGET_NAMES)
    s = result.summary_string()
    assert isinstance(s, str)
    assert "AUROC" in s
    for t in TARGET_NAMES:
        assert t in s
