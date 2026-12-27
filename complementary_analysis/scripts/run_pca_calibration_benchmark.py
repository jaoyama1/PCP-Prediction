#!/usr/bin/env python3
"""Optional additive benchmark: in-fold PCA, probability calibration, and nonbiological gene filtering.

Preserves all existing benchmark outputs by writing only to dedicated new tables:
- results/tables/pca_calibration_loao_comparison.csv
- results/tables/pca_calibration_spider_seq_transfer.csv
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from projpred.data.paths import get_processed_data_dir, get_results_dir
from projpred.data.preprocessing import TARGET_NAMES, filter_nonbiological_genes
from projpred.data.splits import get_leave_one_animal_out_splits
from projpred.evaluation.metrics import compute_multilabel_metrics
from projpred.evaluation.nested_cv import _extract_matrix_for_genes, rank_hvgs_on_subset
from projpred.models.baseline import MultiLabelGaussianNB
from projpred.models.classifiers import (
    MultiLabelElasticNet,
    MultiLabelFeaturePipeline,
    MultiLabelXGBoost,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_pca_calibration_benchmark")


def _to_log1p_10k(adata: sc.AnnData, layer: str = "log1p") -> np.ndarray:
    """Re-normalize expression matrix to exact CP10k log1p scale."""
    mat = adata.layers[layer] if layer in adata.layers else adata.X
    dense = (
        mat.toarray().astype(np.float64)
        if sparse.issparse(mat)
        else np.asarray(mat, dtype=np.float64)
    )
    lin = np.expm1(dense)
    row_sums = np.maximum(lin.sum(axis=1, keepdims=True), 1e-12)
    return np.log1p(10000.0 * lin / row_sums)


def _zscore_by_group(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Standardize each gene within each animal cohort."""
    X_out = np.zeros_like(X, dtype=np.float64)
    for g in np.unique(groups):
        mask = groups == g
        sub = X[mask]
        std = sub.std(axis=0)
        std[std < 1e-8] = 1.0
        X_out[mask] = (sub - sub.mean(axis=0)) / std
    return X_out


def _zscore_global(X: np.ndarray) -> np.ndarray:
    """Standardize each gene globally across the training set."""
    std = X.std(axis=0)
    std[std < 1e-8] = 1.0
    return (X - X.mean(axis=0)) / std


def _run_merge_loao_comparison(
    adata: sc.AnnData,
    exclude_nonbio: bool = True,
) -> pd.DataFrame:
    """Evaluate raw HVGs vs. in-fold PCA and sigmoid calibration under strict 4-fold LOAO."""
    if exclude_nonbio:
        clean_genes = filter_nonbiological_genes(list(adata.var_names))
        logger.info(
            "Filtered nonbiological genes: %d -> %d retained.", adata.n_vars, len(clean_genes)
        )
        work_adata = adata[:, clean_genes].copy()
    else:
        work_adata = adata

    y = np.asarray(work_adata.obsm["targets"])
    animal_ids = work_adata.obs["animal_id"].values
    target_names = list(TARGET_NAMES)

    configs: list[tuple[str, str, int, callable]] = [
        (
            "Gaussian-NB",
            "HVG-500 (raw)",
            500,
            lambda: MultiLabelGaussianNB(var_smoothing=0.1),
        ),
        (
            "Gaussian-NB",
            "In-Fold PCA-50 (from 2000 HVGs)",
            2000,
            lambda: MultiLabelFeaturePipeline(
                MultiLabelGaussianNB,
                base_params={"var_smoothing": 0.1},
                n_pca_components=50,
            ),
        ),
        (
            "Gaussian-NB",
            "In-Fold PCA-50 + Sigmoid Cal.",
            2000,
            lambda: MultiLabelFeaturePipeline(
                MultiLabelGaussianNB,
                base_params={"var_smoothing": 0.1},
                n_pca_components=50,
                calibration_method="sigmoid",
            ),
        ),
        (
            "Elastic-Net",
            "HVG-500 (raw)",
            500,
            lambda: MultiLabelElasticNet(C=0.05, l1_ratio=0.5, max_iter=300, tol=5e-3),
        ),
        (
            "Elastic-Net",
            "In-Fold PCA-50 (from 2000 HVGs)",
            2000,
            lambda: MultiLabelFeaturePipeline(
                MultiLabelElasticNet,
                base_params={"C": 0.05, "l1_ratio": 0.5, "max_iter": 300, "tol": 5e-3},
                n_pca_components=50,
            ),
        ),
        (
            "Elastic-Net",
            "In-Fold PCA-50 + Sigmoid Cal.",
            2000,
            lambda: MultiLabelFeaturePipeline(
                MultiLabelElasticNet,
                base_params={"C": 0.05, "l1_ratio": 0.5, "max_iter": 300, "tol": 5e-3},
                n_pca_components=50,
                calibration_method="sigmoid",
            ),
        ),
        (
            "XGBoost",
            "HVG-500 (raw)",
            500,
            lambda: MultiLabelXGBoost(
                n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=5.0
            ),
        ),
        (
            "XGBoost",
            "In-Fold PCA-100 (from 2000 HVGs)",
            2000,
            lambda: MultiLabelFeaturePipeline(
                MultiLabelXGBoost,
                base_params={
                    "n_estimators": 100,
                    "max_depth": 3,
                    "learning_rate": 0.05,
                    "reg_lambda": 5.0,
                },
                n_pca_components=100,
            ),
        ),
        (
            "XGBoost",
            "In-Fold PCA-100 + Sigmoid Cal.",
            2000,
            lambda: MultiLabelFeaturePipeline(
                MultiLabelXGBoost,
                base_params={
                    "n_estimators": 100,
                    "max_depth": 3,
                    "learning_rate": 0.05,
                    "reg_lambda": 5.0,
                },
                n_pca_components=100,
                calibration_method="sigmoid",
            ),
        ),
    ]

    # Precompute per-fold top-2000 HVG rankings once for clean, identical fold comparisons
    splits = list(get_leave_one_animal_out_splits(animal_ids))
    fold_genes = [
        rank_hvgs_on_subset(work_adata[tr], layer="log1p", max_genes=2000) for tr, _ in splits
    ]

    rows: list[dict[str, object]] = []
    for model_label, feat_label, n_hvgs, factory in configs:
        oof_proba = np.full_like(y, np.nan, dtype=np.float64)
        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            genes = fold_genes[fold_idx][:n_hvgs]
            X_tr = _extract_matrix_for_genes(work_adata[tr_idx], genes, layer="log1p")
            X_te = _extract_matrix_for_genes(work_adata[te_idx], genes, layer="log1p")
            clf = factory()
            clf.fit(X_tr, y[tr_idx], target_names=target_names)
            oof_proba[te_idx] = clf.predict_proba(X_te)

        m = compute_multilabel_metrics(y, oof_proba, target_names=target_names)
        logger.info(
            "LOAO | %-11s | %-31s | AUROC=%.3f PR-AUC=%.3f Brier=%.3f MicroF1=%.3f",
            model_label,
            feat_label,
            m.macro_auroc,
            m.macro_pr_auc,
            m.macro_brier_score,
            m.micro_f1,
        )
        rows.append(
            {
                "model": model_label,
                "feature_pipeline": feat_label,
                "exclude_nonbio": exclude_nonbio,
                "macro_auroc": m.macro_auroc,
                "macro_pr_auc": m.macro_pr_auc,
                "macro_brier_score": m.macro_brier_score,
                "micro_f1": m.micro_f1,
                "exact_set_accuracy_positive": m.exact_set_accuracy_positive,
                "mean_cardinality_error": m.mean_cardinality_error,
            }
        )

    return pd.DataFrame(rows)


def _run_spider_pca_transfer(
    merge_adata: sc.AnnData,
    spider_adata: sc.AnnData,
    exclude_nonbio: bool = True,
) -> pd.DataFrame:
    """Compare raw shared HVGs vs. MERGE-fit PCA and calibration on SPIDER-Seq transfer."""
    shared = sorted(set(merge_adata.var_names).intersection(spider_adata.var_names))
    if exclude_nonbio:
        shared = filter_nonbiological_genes(shared)
    logger.info(
        "SPIDER-Seq shared gene universe (exclude_nonbio=%s): %d", exclude_nonbio, len(shared)
    )

    merge_sub = merge_adata[:, shared].copy()
    merge_sub.layers["log1p_10k"] = _to_log1p_10k(merge_sub, layer="log1p")
    ranked_2000 = rank_hvgs_on_subset(merge_sub, layer="log1p_10k", max_genes=2000)

    def _get_mat(ad_obj: sc.AnnData, genes: list[str], layer: str) -> np.ndarray:
        m = ad_obj[:, genes].layers[layer]
        return (
            m.toarray().astype(np.float64)
            if sparse.issparse(m)
            else np.asarray(m, dtype=np.float64)
        )

    X_tr_500 = _zscore_global(_get_mat(merge_sub, ranked_2000[:500], "log1p_10k"))
    X_te_500 = _zscore_by_group(
        _get_mat(spider_adata, ranked_2000[:500], "log1p_10k"),
        spider_adata.obs["animal_id"].values,
    )
    X_tr_2000 = _zscore_global(_get_mat(merge_sub, ranked_2000, "log1p_10k"))
    X_te_2000 = _zscore_by_group(
        _get_mat(spider_adata, ranked_2000, "log1p_10k"),
        spider_adata.obs["animal_id"].values,
    )

    target_names = list(TARGET_NAMES)
    y_tr = np.vstack([merge_sub.obs[f"target_{t}"].values for t in target_names]).T
    valid_mask = spider_adata.obs["author_valid_cell"].values.astype(bool)

    configs: list[tuple[str, str, object, np.ndarray, np.ndarray]] = [
        (
            "Elastic-Net",
            "HVG-500 (per-mouse z)",
            MultiLabelElasticNet(C=0.05, l1_ratio=0.5, max_iter=300, tol=5e-3),
            X_tr_500,
            X_te_500,
        ),
        (
            "Elastic-Net",
            "MERGE-PCA-50 (per-mouse z)",
            MultiLabelFeaturePipeline(
                MultiLabelElasticNet,
                base_params={"C": 0.05, "l1_ratio": 0.5, "max_iter": 300, "tol": 5e-3},
                n_pca_components=50,
            ),
            X_tr_2000,
            X_te_2000,
        ),
        (
            "Elastic-Net",
            "MERGE-PCA-50 + Sigmoid Cal.",
            MultiLabelFeaturePipeline(
                MultiLabelElasticNet,
                base_params={"C": 0.05, "l1_ratio": 0.5, "max_iter": 300, "tol": 5e-3},
                n_pca_components=50,
                calibration_method="sigmoid",
            ),
            X_tr_2000,
            X_te_2000,
        ),
        (
            "XGBoost",
            "HVG-500 (per-mouse z)",
            MultiLabelXGBoost(n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=5.0),
            X_tr_500,
            X_te_500,
        ),
        (
            "XGBoost",
            "MERGE-PCA-100 (per-mouse z)",
            MultiLabelFeaturePipeline(
                MultiLabelXGBoost,
                base_params={
                    "n_estimators": 100,
                    "max_depth": 3,
                    "learning_rate": 0.05,
                    "reg_lambda": 5.0,
                },
                n_pca_components=100,
            ),
            X_tr_2000,
            X_te_2000,
        ),
    ]

    rows: list[dict[str, object]] = []
    for model_label, feat_label, clf, X_tr, X_te in configs:
        clf.fit(X_tr, y_tr, target_names=target_names)
        y_prob = clf.predict_proba(X_te)

        aurocs, prs, briers = [], [], []
        for j, t in enumerate(target_names):
            eval_mask = valid_mask & spider_adata.obs[f"injected_{t}"].values.astype(bool)
            yt = spider_adata.obs[f"target_{t}"].values[eval_mask].astype(int)
            yp = y_prob[eval_mask, j]
            aurocs.append(float(roc_auc_score(yt, yp)))
            prs.append(float(average_precision_score(yt, yp)))
            briers.append(float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0))))

        macro_auc = float(np.mean(aurocs))
        macro_pr = float(np.mean(prs))
        macro_brier = float(np.mean(briers))
        logger.info(
            "SPIDER | %-11s | %-28s | AUROC=%.3f PR-AUC=%.3f Brier=%.3f",
            model_label,
            feat_label,
            macro_auc,
            macro_pr,
            macro_brier,
        )
        rows.append(
            {
                "model": model_label,
                "feature_pipeline": feat_label,
                "exclude_nonbio": exclude_nonbio,
                "macro_auroc": macro_auc,
                "macro_pr_auc": macro_pr,
                "macro_brier_score": macro_brier,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run optional additive PCA + calibration + nonbiological filter benchmark."
    )
    parser.add_argument(
        "--keep-nonbio",
        action="store_true",
        help="Disable mitochondrial/hemoglobin/viral gene filtering.",
    )
    parser.add_argument(
        "--skip-spider",
        action="store_true",
        help="Skip SPIDER-Seq transfer comparison.",
    )
    args = parser.parse_args()

    proc_dir = get_processed_data_dir()
    tables_dir = get_results_dir() / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    merge_path = proc_dir / "merge_seq_processed.h5ad"
    if not merge_path.exists():
        logger.error("Processed MERGE-seq file not found at %s", merge_path)
        return 1

    merge_adata = sc.read_h5ad(merge_path)
    exclude_nonbio = not args.keep_nonbio

    loao_df = _run_merge_loao_comparison(merge_adata, exclude_nonbio=exclude_nonbio)
    loao_out = tables_dir / "pca_calibration_loao_comparison.csv"
    loao_df.to_csv(loao_out, index=False)
    logger.info("Saved %s", loao_out)

    spider_path = proc_dir / "spider_seq_adult_ex.h5ad"
    if not args.skip_spider and spider_path.exists():
        spider_adata = sc.read_h5ad(spider_path)
        spider_df = _run_spider_pca_transfer(
            merge_adata, spider_adata, exclude_nonbio=exclude_nonbio
        )
        spider_out = tables_dir / "pca_calibration_spider_seq_transfer.csv"
        spider_df.to_csv(spider_out, index=False)
        logger.info("Saved %s", spider_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
