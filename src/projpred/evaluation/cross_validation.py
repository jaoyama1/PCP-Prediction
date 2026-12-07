"""Leave-One-Animal-Out cross-validation harness for multi-label projection models.

Orchestrates per-fold fitting and evaluation, accumulates out-of-fold predictions,
and returns both per-fold and aggregate metric summaries.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from projpred.data.splits import get_leave_one_animal_out_splits
from projpred.evaluation.metrics import (
    MultiLabelMetrics,
    compute_multilabel_metrics,
)

logger = logging.getLogger(__name__)


@runtime_checkable
class MultiLabelClassifier(Protocol):
    """Structural protocol for any multi-label classifier used in this project.

    Any object with ``fit(X, y)`` and ``predict_proba(X)`` methods satisfies this protocol.
    """

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: object) -> object:
        """Fit the classifier on training data."""
        ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability estimates of shape (n_cells, n_targets)."""
        ...


@dataclass
class FoldResult:
    """Results from a single Leave-One-Animal-Out cross-validation fold.

    Parameters
    ----------
    fold_index : int
        Zero-based fold index.
    held_out_animal : str
        Animal ID of the held-out test cohort.
    n_train : int
        Number of training cells in this fold.
    n_test : int
        Number of test cells (held-out animal) in this fold.
    test_indices : np.ndarray
        Integer indices into the original dataset identifying held-out cells.
    y_true : np.ndarray
        Ground-truth binary labels for held-out cells, shape (n_test, n_targets).
    y_pred_proba : np.ndarray
        Predicted probabilities for held-out cells, shape (n_test, n_targets).
    metrics : MultiLabelMetrics
        Computed metrics for this fold.
    """

    fold_index: int
    held_out_animal: str
    n_train: int
    n_test: int
    test_indices: np.ndarray
    y_true: np.ndarray
    y_pred_proba: np.ndarray
    metrics: MultiLabelMetrics


@dataclass
class CrossValidationResult:
    """Aggregated result from a full Leave-One-Animal-Out cross-validation run.

    Parameters
    ----------
    folds : list[FoldResult]
        Per-fold results.
    oof_metrics : MultiLabelMetrics
        Out-of-fold (OOF) metrics: predictions assembled across all folds
        and evaluated as if on a single held-out set.
    mean_metrics_df : pd.DataFrame
        DataFrame with per-target and aggregate metrics averaged over folds,
        with standard deviation columns.
    model_name : str
        Display name of the model evaluated.
    feature_set : str
        Name of the feature set used.
    n_animals : int
        Number of LOAO folds (equals number of distinct animals).
    """

    folds: list[FoldResult] = field(default_factory=list)
    oof_metrics: MultiLabelMetrics | None = None
    mean_metrics_df: pd.DataFrame | None = None
    model_name: str = "unknown"
    feature_set: str = "unknown"
    n_animals: int = 0


def run_loao_cross_validation(
    X: np.ndarray,
    y: np.ndarray,
    animal_ids: np.ndarray | list[str],
    model_factory: type[MultiLabelClassifier] | callable,
    target_names: list[str],
    model_name: str = "model",
    feature_set: str = "features",
    threshold: float = 0.5,
    model_kwargs: dict | None = None,
) -> CrossValidationResult:
    """Run Leave-One-Animal-Out cross-validation for a multi-label classifier.

    For each fold, one animal's cells are held out as a test set while all
    remaining animals form the training set. This strictly prevents data leakage
    from animal-specific batch effects or correlated transcriptional signatures.

    Parameters
    ----------
    X : np.ndarray
        Full feature matrix of shape (n_cells, n_features).
    y : np.ndarray
        Full multi-label binary target matrix of shape (n_cells, n_targets).
    animal_ids : np.ndarray | list[str]
        Animal identifier for each cell (length n_cells).
    model_factory : type | callable
        Class or callable that produces a fresh, untrained estimator when called
        with ``**model_kwargs``. Must satisfy the ``MultiLabelClassifier`` protocol.
    target_names : list[str]
        Names of each projection target (length n_targets).
    model_name : str, default='model'
        Display label for logging and result metadata.
    feature_set : str, default='features'
        Feature set label for result metadata.
    threshold : float, default=0.5
        Decision threshold for binary predictions used in F1/Precision/Recall.
    model_kwargs : dict | None, default=None
        Keyword arguments forwarded to ``model_factory()`` when constructing each
        fold's estimator.

    Returns
    -------
    CrossValidationResult
        Contains per-fold results, out-of-fold aggregate metrics, and averaged metrics.
    """
    X_raw = np.asarray(X)
    X = np.asarray(X_raw, dtype=np.float64) if np.issubdtype(X_raw.dtype, np.number) else X_raw
    y = np.asarray(y)
    animal_ids = np.asarray(animal_ids)
    model_kwargs = model_kwargs or {}

    n_cells = X.shape[0]
    n_targets = y.shape[1]
    unique_animals = np.unique(animal_ids)
    n_animals = len(unique_animals)

    logger.info(
        "Starting LOAO CV: model='%s', features='%s', %d animals, %d cells, %d targets.",
        model_name,
        feature_set,
        n_animals,
        n_cells,
        n_targets,
    )

    # Pre-allocate out-of-fold arrays (we'll fill them in fold order)
    oof_proba = np.full((n_cells, n_targets), fill_value=float("nan"))
    oof_true = y.copy()

    fold_results: list[FoldResult] = []

    for fold_idx, (train_idx, test_idx) in enumerate(get_leave_one_animal_out_splits(animal_ids)):
        held_out = str(animal_ids[test_idx[0]])
        n_train = len(train_idx)
        n_test = len(test_idx)

        logger.info(
            "Fold %d/%d: held-out animal='%s'  (%d train, %d test cells).",
            fold_idx + 1,
            n_animals,
            held_out,
            n_train,
            n_test,
        )

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Instantiate a fresh model for this fold
        model = model_factory(**model_kwargs)
        model.fit(X_train, y_train, target_names=target_names)

        y_pred = model.predict_proba(X_test)
        oof_proba[test_idx] = y_pred

        fold_metrics = compute_multilabel_metrics(
            y_true=y_test,
            y_pred_proba=y_pred,
            target_names=target_names,
            threshold=threshold,
        )

        fold_results.append(
            FoldResult(
                fold_index=fold_idx,
                held_out_animal=held_out,
                n_train=n_train,
                n_test=n_test,
                test_indices=test_idx,
                y_true=y_test,
                y_pred_proba=y_pred,
                metrics=fold_metrics,
            )
        )

        logger.info(
            "  Fold %d done: macro AUROC=%.3f  macro PR-AUC=%.3f  macro F1=%.3f",
            fold_idx + 1,
            fold_metrics.macro_auroc,
            fold_metrics.macro_pr_auc,
            fold_metrics.macro_f1,
        )

    # Out-of-fold aggregate: combine predictions assembled across all folds
    oof_metrics = compute_multilabel_metrics(
        y_true=oof_true,
        y_pred_proba=oof_proba,
        target_names=target_names,
        threshold=threshold,
    )
    logger.info(
        "OOF aggregate: macro AUROC=%.3f  PR-AUC=%.3f  F1=%.3f",
        oof_metrics.macro_auroc,
        oof_metrics.macro_pr_auc,
        oof_metrics.macro_f1,
    )

    # Mean ± SD over folds
    mean_metrics_df = _aggregate_fold_metrics(fold_results, target_names)

    return CrossValidationResult(
        folds=fold_results,
        oof_metrics=oof_metrics,
        mean_metrics_df=mean_metrics_df,
        model_name=model_name,
        feature_set=feature_set,
        n_animals=n_animals,
    )


def _aggregate_fold_metrics(
    fold_results: list[FoldResult], target_names: list[str]
) -> pd.DataFrame:
    """Compute mean and standard deviation of per-target metrics across folds.

    Parameters
    ----------
    fold_results : list[FoldResult]
        Results from each LOAO fold.
    target_names : list[str]
        Names of projection targets.

    Returns
    -------
    pd.DataFrame
        Rows are targets + aggregates; columns are metric_mean and metric_std pairs.
    """
    metric_keys = ["auroc", "pr_auc", "f1", "precision", "recall", "balanced_accuracy"]

    # Gather all fold DataFrames (without aggregate rows)
    fold_dfs = []
    for fr in fold_results:
        df = fr.metrics.to_dataframe()
        # Keep only per-target rows (exclude macro_avg / micro_avg)
        df = df[~df["target"].str.contains("avg")].copy()
        df["fold"] = fr.fold_index
        df["held_out_animal"] = fr.held_out_animal
        fold_dfs.append(df)

    all_folds = pd.concat(fold_dfs, ignore_index=True)

    rows = []
    for target in list(target_names) + ["macro_avg", "micro_avg"]:
        if "avg" in target:
            # Pull macro/micro from each fold's metrics object
            if "macro" in target:
                vals = {k: [] for k in ["auroc", "pr_auc", "f1"]}
                for fr in fold_results:
                    vals["auroc"].append(fr.metrics.macro_auroc)
                    vals["pr_auc"].append(fr.metrics.macro_pr_auc)
                    vals["f1"].append(fr.metrics.macro_f1)
            else:
                vals = {k: [] for k in ["auroc", "pr_auc", "f1"]}
                for fr in fold_results:
                    vals["auroc"].append(fr.metrics.micro_auroc)
                    vals["pr_auc"].append(fr.metrics.micro_pr_auc)
                    vals["f1"].append(fr.metrics.micro_f1)
            row = {"target": target}
            for k, vs in vals.items():
                arr = np.array([v for v in vs if not np.isnan(v)])
                row[f"{k}_mean"] = float(np.mean(arr)) if len(arr) > 0 else float("nan")
                row[f"{k}_std"] = float(np.std(arr)) if len(arr) > 0 else float("nan")
            rows.append(row)
        else:
            subset = all_folds[all_folds["target"] == target]
            row = {"target": target}
            for k in metric_keys:
                arr = subset[k].dropna().values
                row[f"{k}_mean"] = float(np.mean(arr)) if len(arr) > 0 else float("nan")
                row[f"{k}_std"] = float(np.std(arr)) if len(arr) > 0 else float("nan")
            rows.append(row)

    return pd.DataFrame(rows)
