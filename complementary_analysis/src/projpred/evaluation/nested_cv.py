"""Nested Leave-One-Animal-Out cross-validation with leakage-free HVG selection.

For each outer fold (1 held-out test animal, remaining animals in train):
1. Rank Highly Variable Genes (HVGs) using ONLY the outer training animals.
2. Run inner LOAO CV across the training animals to select the best
   (n_hvgs, model_kwargs) pair by inner pooled OOF macro PR-AUC (or AUROC).
3. Refit on all outer training animals with the selected HVG subset and
   hyperparameters, then evaluate on the untouched outer test animal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc

from projpred.data.splits import get_leave_one_animal_out_splits
from projpred.evaluation.cross_validation import (
    CrossValidationResult,
    FoldResult,
    _aggregate_fold_metrics,
)
from projpred.evaluation.metrics import compute_bootstrap_ci, compute_multilabel_metrics

logger = logging.getLogger(__name__)


@dataclass
class NestedFoldSelection:
    """Record of inner-CV model & HVG selection for one outer fold."""

    outer_fold: int
    held_out_animal: str
    selected_n_hvgs: int
    selected_params: dict[str, Any]
    inner_score: float
    inner_metric: str


@dataclass
class NestedCVResult:
    """Complete result from nested LOAO cross-validation."""

    cv_result: CrossValidationResult
    selections: list[NestedFoldSelection] = field(default_factory=list)
    bootstrap_ci_df: pd.DataFrame | None = None
    inner_history_df: pd.DataFrame | None = None


def rank_hvgs_on_subset(
    adata_train: sc.AnnData,
    layer: str = "log1p",
    max_genes: int = 2000,
) -> list[str]:
    """Rank genes by Seurat VST / dispersion strictly within a training AnnData subset.

    Parameters
    ----------
    adata_train : sc.AnnData
        Training-only AnnData slice (must NOT contain held-out test cells).
    layer : str, default='log1p'
        Expression layer used for HVG computation.
    max_genes : int, default=2000
        Maximum number of ranked genes to return.

    Returns
    -------
    list[str]
        Gene names ordered from most variable to least variable.
    """
    sub = sc.AnnData(
        X=adata_train.layers[layer].copy() if layer in adata_train.layers else adata_train.X.copy(),
        obs=adata_train.obs[[]].copy(),
        var=adata_train.var[[]].copy(),
    )
    sub.var_names = adata_train.var_names.copy()

    # Filter genes with zero variance in this training subset (sparse-safe)
    if hasattr(sub.X, "toarray"):
        from sklearn.utils.sparsefuncs import mean_variance_axis

        _, gene_var = mean_variance_axis(sub.X, axis=0)
        nonzero_mask = gene_var > 0
    else:
        gene_std = np.std(np.asarray(sub.X), axis=0)
        nonzero_mask = gene_std > 0
    sub = sub[:, nonzero_mask].copy()

    n_top = min(max_genes, sub.n_vars)
    sc.pp.highly_variable_genes(sub, flavor="seurat", n_top_genes=n_top, subset=False)

    hvg_df = sub.var.sort_values(
        by=["highly_variable", "dispersions_norm"],
        ascending=[False, False],
    )
    return list(hvg_df.index[:n_top])


def _extract_matrix_for_genes(
    adata: sc.AnnData,
    gene_names: list[str],
    layer: str = "log1p",
) -> np.ndarray:
    """Extract dense float64 expression matrix for an ordered gene list."""
    sub = adata[:, gene_names]
    mat = sub.layers[layer] if layer in sub.layers else sub.X
    return (
        mat.toarray().astype(np.float64)
        if hasattr(mat, "toarray")
        else np.asarray(mat, dtype=np.float64)
    )


def run_nested_loao_cv(
    adata: sc.AnnData,
    y: np.ndarray,
    animal_ids: np.ndarray,
    model_factory: callable,
    target_names: list[str],
    model_name: str,
    n_hvgs_grid: list[int],
    param_grid: list[dict[str, Any]],
    layer: str = "log1p",
    selection_metric: str = "macro_pr_auc",
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> NestedCVResult:
    """Run strict nested Leave-One-Animal-Out CV with leakage-free HVG selection.

    Parameters
    ----------
    adata : sc.AnnData
        Full AnnData object aligned row-for-row with ``y`` and ``animal_ids``.
    y : np.ndarray
        Binary multi-label target matrix of shape (n_cells, n_targets).
    animal_ids : np.ndarray
        Animal cohort identifier per cell.
    model_factory : callable
        Factory accepting ``**params`` and returning an untrained classifier.
    target_names : list[str]
        Target names aligned with columns of ``y``.
    model_name : str
        Display name for logging and summary tables.
    n_hvgs_grid : list[int]
        Candidate HVG counts to evaluate inside inner CV.
    param_grid : list[dict[str, Any]]
        Candidate hyperparameter dicts for ``model_factory``.
    layer : str, default='log1p'
        Expression layer to extract.
    selection_metric : {'macro_pr_auc', 'macro_auroc'}, default='macro_pr_auc'
        Inner OOF metric used to select ``(n_hvgs, params)``.
    threshold : float, default=0.5
        Decision threshold for binary metrics.
    n_bootstrap : int, default=1000
        Bootstrap resamples for pooled outer OOF confidence intervals.
    random_state : int, default=42
        Random seed for bootstrap CIs.

    Returns
    -------
    NestedCVResult
        Outer CV results, chosen hyperparameters per fold, and bootstrap CIs.
    """
    if selection_metric not in {"macro_pr_auc", "macro_auroc"}:
        raise ValueError(f"Unsupported selection_metric: {selection_metric}")

    y = np.asarray(y)
    animal_ids = np.asarray(animal_ids)
    n_cells, n_targets = y.shape
    n_animals = len(np.unique(animal_ids))
    max_hvgs = max(n_hvgs_grid)

    oof_proba = np.full((n_cells, n_targets), np.nan, dtype=np.float64)
    fold_results: list[FoldResult] = []
    selections: list[NestedFoldSelection] = []
    inner_rows: list[dict[str, object]] = []

    for outer_idx, (train_idx, test_idx) in enumerate(get_leave_one_animal_out_splits(animal_ids)):
        held_out = str(animal_ids[test_idx[0]])
        adata_outer_train = adata[train_idx]
        y_outer_train = y[train_idx]
        animals_outer_train = animal_ids[train_idx]

        # 1. Leakage-free HVG ranking strictly on outer training animals
        ranked_genes = rank_hvgs_on_subset(adata_outer_train, layer=layer, max_genes=max_hvgs)

        # Pre-extract max_hvgs matrix once per outer fold for fast inner slicing
        X_outer_train_full = _extract_matrix_for_genes(adata_outer_train, ranked_genes, layer=layer)
        X_outer_test_full = _extract_matrix_for_genes(adata[test_idx], ranked_genes, layer=layer)

        best_score = -np.inf
        best_n_hvgs = n_hvgs_grid[0]
        best_params = dict(param_grid[0])

        # 2. Inner LOAO CV over (n_hvgs, params)
        for n_hvgs in n_hvgs_grid:
            k = min(n_hvgs, len(ranked_genes))
            X_inner_all = X_outer_train_full[:, :k]

            for params in param_grid:
                inner_oof = np.full_like(y_outer_train, np.nan, dtype=np.float64)
                for in_tr, in_val in get_leave_one_animal_out_splits(animals_outer_train):
                    clf = model_factory(**params)
                    clf.fit(X_inner_all[in_tr], y_outer_train[in_tr], target_names=target_names)
                    inner_oof[in_val] = clf.predict_proba(X_inner_all[in_val])

                inner_m = compute_multilabel_metrics(
                    y_true=y_outer_train,
                    y_pred_proba=inner_oof,
                    target_names=target_names,
                    threshold=threshold,
                )
                score = (
                    inner_m.macro_pr_auc
                    if selection_metric == "macro_pr_auc"
                    else inner_m.macro_auroc
                )
                inner_rows.append(
                    {
                        "outer_fold": outer_idx,
                        "held_out_animal": held_out,
                        "n_hvgs": k,
                        "params": str(params),
                        "inner_macro_auroc": inner_m.macro_auroc,
                        "inner_macro_pr_auc": inner_m.macro_pr_auc,
                    }
                )
                if score > best_score:
                    best_score = score
                    best_n_hvgs = k
                    best_params = dict(params)

        logger.info(
            "Outer fold %d (%s): selected n_hvgs=%d, params=%s (inner %s=%.4f)",
            outer_idx + 1,
            held_out,
            best_n_hvgs,
            best_params,
            selection_metric,
            best_score,
        )
        selections.append(
            NestedFoldSelection(
                outer_fold=outer_idx,
                held_out_animal=held_out,
                selected_n_hvgs=best_n_hvgs,
                selected_params=best_params,
                inner_score=float(best_score),
                inner_metric=selection_metric,
            )
        )

        # 3. Refit on outer training animals with selected configuration and predict test animal
        clf_final = model_factory(**best_params)
        clf_final.fit(
            X_outer_train_full[:, :best_n_hvgs],
            y_outer_train,
            target_names=target_names,
        )
        y_pred = clf_final.predict_proba(X_outer_test_full[:, :best_n_hvgs])
        oof_proba[test_idx] = y_pred

        fold_metrics = compute_multilabel_metrics(
            y_true=y[test_idx],
            y_pred_proba=y_pred,
            target_names=target_names,
            threshold=threshold,
        )
        fold_results.append(
            FoldResult(
                fold_index=outer_idx,
                held_out_animal=held_out,
                n_train=len(train_idx),
                n_test=len(test_idx),
                test_indices=test_idx,
                y_true=y[test_idx],
                y_pred_proba=y_pred,
                metrics=fold_metrics,
            )
        )

    oof_metrics = compute_multilabel_metrics(
        y_true=y,
        y_pred_proba=oof_proba,
        target_names=target_names,
        threshold=threshold,
    )
    mean_df = _aggregate_fold_metrics(fold_results, target_names)
    boot_df = compute_bootstrap_ci(
        y_true=y,
        y_pred_proba=oof_proba,
        target_names=target_names,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )

    cv_res = CrossValidationResult(
        folds=fold_results,
        oof_metrics=oof_metrics,
        mean_metrics_df=mean_df,
        model_name=model_name,
        feature_set=f"nested_{selection_metric}",
        n_animals=n_animals,
    )
    return NestedCVResult(
        cv_result=cv_res,
        selections=selections,
        bootstrap_ci_df=boot_df,
        inner_history_df=pd.DataFrame(inner_rows),
    )
