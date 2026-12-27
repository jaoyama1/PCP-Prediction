#!/usr/bin/env python3
"""Unified LOAO model benchmark with nested HVG/hyperparameter selection.

Compares on identical Leave-One-Animal-Out folds:
1. Broad Cell-Type Baseline (IT / ET_PT / CT)
2. Fine Cluster Cell-Type Baseline (7 transcriptomic clusters)
3. Gaussian Naive Bayes (Paper 50 HVGs reference + Nested HVG selection)
4. Elastic-Net Logistic Regression (Nested HVG + regularization selection)
5. XGBoost (Nested HVG + depth/lr selection)

Also evaluates within-IT prediction (excluding CT and ET/PT cells) to isolate
projection-specific transcriptomic signal from broad cell-type identity.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from projpred.data.paths import get_processed_data_dir, get_results_dir
from projpred.data.preprocessing import TARGET_NAMES, get_feature_matrix
from projpred.evaluation.cross_validation import run_loao_cross_validation
from projpred.evaluation.metrics import compute_bootstrap_ci
from projpred.evaluation.nested_cv import run_nested_loao_cv
from projpred.models.baseline import MultiLabelGaussianNB
from projpred.models.classifiers import (
    MultiLabelCellTypeBaseline,
    MultiLabelElasticNet,
    MultiLabelXGBoost,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_model_benchmark")

CLUSTER_TO_BROAD_CLASS: dict[str, str] = {
    "L2/3-Calb1": "IT",
    "L2/3-Rorb": "IT",
    "L5-S100b": "IT",
    "L6-Npy": "IT",
    "L5-Bcl6": "ET_PT",
    "L5-Htr2c": "ET_PT",
    "L6-Syt6": "CT",
}


def _build_summary_rows(
    model_label: str,
    boot_df: pd.DataFrame,
    mean_df: pd.DataFrame,
    selections_note: str = "",
) -> list[dict[str, object]]:
    """Combine pooled OOF bootstrap CIs and fold-averaged metrics into unified rows."""
    rows: list[dict[str, object]] = []
    for _, b_row in boot_df.iterrows():
        target = str(b_row["target"])
        m_row = mean_df[mean_df["target"] == target].iloc[0]
        rows.append(
            {
                "model": model_label,
                "target": target,
                "n_positive": int(b_row["n_positive"]),
                "n_total": int(b_row["n_total"]),
                "oof_auroc": float(b_row["auroc"]),
                "oof_auroc_ci_low": float(b_row["auroc_ci_low"]),
                "oof_auroc_ci_high": float(b_row["auroc_ci_high"]),
                "oof_pr_auc": float(b_row["pr_auc"]),
                "oof_pr_auc_ci_low": float(b_row["pr_auc_ci_low"]),
                "oof_pr_auc_ci_high": float(b_row["pr_auc_ci_high"]),
                "fold_auroc_mean": float(m_row["auroc_mean"]),
                "fold_auroc_std": float(m_row["auroc_std"]),
                "fold_pr_auc_mean": float(m_row["pr_auc_mean"]),
                "fold_pr_auc_std": float(m_row["pr_auc_std"]),
                "notes": selections_note,
            }
        )
    return rows


def run_benchmark_suite(
    adata: sc.AnnData,
    target_names: list[str],
    suite_name: str,
    cluster_col: str = "cluster",
    include_broad_baseline: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all baseline and nested-CV models on the provided AnnData subset."""
    y_indices = [list(TARGET_NAMES).index(t) for t in target_names]
    y = np.asarray(adata.obsm["targets"])[:, y_indices]
    animal_ids = adata.obs["animal_id"].values
    n_hvgs_grid = [50, 100, 250, 500]

    summary_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []

    # 1. Broad Cell-Type Baseline (IT / ET_PT / CT)
    if include_broad_baseline:
        broad_labels = (
            adata.obs[cluster_col].astype(str).map(CLUSTER_TO_BROAD_CLASS).fillna("Other").values
        )
        X_broad = broad_labels.reshape(-1, 1)
        cv_broad = run_loao_cross_validation(
            X=X_broad,
            y=y,
            animal_ids=animal_ids,
            model_factory=MultiLabelCellTypeBaseline,
            target_names=target_names,
            model_name="CellType (Broad IT/ET/CT)",
            feature_set="broad_class",
        )
        oof_y = np.vstack([fr.y_true for fr in cv_broad.folds])
        oof_p = np.vstack([fr.y_pred_proba for fr in cv_broad.folds])
        # Note: CV fold order matches test_indices, restore original order for bootstrap consistency
        order = np.concatenate([fr.test_indices for fr in cv_broad.folds])
        inv = np.argsort(order)
        boot_broad = compute_bootstrap_ci(oof_y[inv], oof_p[inv], target_names, random_state=42)
        summary_rows.extend(
            _build_summary_rows("CellType (IT/ET/CT)", boot_broad, cv_broad.mean_metrics_df)
        )

    # 2. Fine Cluster Cell-Type Baseline
    X_cluster = adata.obs[cluster_col].astype(str).values.reshape(-1, 1)
    cv_cl = run_loao_cross_validation(
        X=X_cluster,
        y=y,
        animal_ids=animal_ids,
        model_factory=MultiLabelCellTypeBaseline,
        target_names=target_names,
        model_name="CellType (Cluster)",
        feature_set="cluster",
    )
    order = np.concatenate([fr.test_indices for fr in cv_cl.folds])
    inv = np.argsort(order)
    boot_cl = compute_bootstrap_ci(
        np.vstack([fr.y_true for fr in cv_cl.folds])[inv],
        np.vstack([fr.y_pred_proba for fr in cv_cl.folds])[inv],
        target_names,
        random_state=42,
    )
    summary_rows.extend(_build_summary_rows("CellType (Cluster)", boot_cl, cv_cl.mean_metrics_df))

    # 3. Reference: Paper 50 HVGs GaussianNB (only when all 5 targets match or full data)
    X_50, _, _ = get_feature_matrix(adata, feature_set="paper_hvg_50", layer="log1p")
    cv_nb50 = run_loao_cross_validation(
        X=X_50,
        y=y,
        animal_ids=animal_ids,
        model_factory=MultiLabelGaussianNB,
        target_names=target_names,
        model_name="Naive Bayes (Paper 50 HVGs)",
        feature_set="paper_hvg_50",
    )
    order = np.concatenate([fr.test_indices for fr in cv_nb50.folds])
    inv = np.argsort(order)
    boot_nb50 = compute_bootstrap_ci(
        np.vstack([fr.y_true for fr in cv_nb50.folds])[inv],
        np.vstack([fr.y_pred_proba for fr in cv_nb50.folds])[inv],
        target_names,
        random_state=42,
    )
    summary_rows.extend(
        _build_summary_rows("Naive Bayes (Paper 50)", boot_nb50, cv_nb50.mean_metrics_df)
    )

    # 4. Nested CV: Gaussian Naive Bayes
    nb_grid = [{"var_smoothing": vs} for vs in [1e-9, 1e-4, 1e-2, 1e-1]]
    res_nb = run_nested_loao_cv(
        adata=adata,
        y=y,
        animal_ids=animal_ids,
        model_factory=MultiLabelGaussianNB,
        target_names=target_names,
        model_name="Naive Bayes (Nested)",
        n_hvgs_grid=n_hvgs_grid,
        param_grid=nb_grid,
        selection_metric="macro_pr_auc",
    )
    note_nb = "; ".join(
        f"{s.held_out_animal}:k={s.selected_n_hvgs},{s.selected_params}" for s in res_nb.selections
    )
    summary_rows.extend(
        _build_summary_rows(
            "Naive Bayes (Nested)",
            res_nb.bootstrap_ci_df,
            res_nb.cv_result.mean_metrics_df,
            selections_note=note_nb,
        )
    )
    for s in res_nb.selections:
        selection_rows.append(
            {
                "suite": suite_name,
                "model": "Naive Bayes (Nested)",
                "outer_fold": s.outer_fold,
                "held_out_animal": s.held_out_animal,
                "selected_n_hvgs": s.selected_n_hvgs,
                "selected_params": str(s.selected_params),
                "inner_macro_pr_auc": s.inner_score,
            }
        )

    # 5. Nested CV: Elastic-Net Logistic Regression
    en_grid = [
        {
            "C": c,
            "l1_ratio": l1,
            "class_weight": "balanced",
            "max_iter": 300,
            "tol": 5e-3,
            "random_state": 42,
        }
        for c in [0.01, 0.05, 0.2]
        for l1 in [0.2, 0.5]
    ]
    res_en = run_nested_loao_cv(
        adata=adata,
        y=y,
        animal_ids=animal_ids,
        model_factory=MultiLabelElasticNet,
        target_names=target_names,
        model_name="Elastic-Net (Nested)",
        n_hvgs_grid=n_hvgs_grid,
        param_grid=en_grid,
        selection_metric="macro_pr_auc",
    )
    note_en = "; ".join(
        f"{s.held_out_animal}:k={s.selected_n_hvgs},C={s.selected_params['C']},l1={s.selected_params['l1_ratio']}"
        for s in res_en.selections
    )
    summary_rows.extend(
        _build_summary_rows(
            "Elastic-Net (Nested)",
            res_en.bootstrap_ci_df,
            res_en.cv_result.mean_metrics_df,
            selections_note=note_en,
        )
    )
    for s in res_en.selections:
        selection_rows.append(
            {
                "suite": suite_name,
                "model": "Elastic-Net (Nested)",
                "outer_fold": s.outer_fold,
                "held_out_animal": s.held_out_animal,
                "selected_n_hvgs": s.selected_n_hvgs,
                "selected_params": str(s.selected_params),
                "inner_macro_pr_auc": s.inner_score,
            }
        )

    # 6. Nested CV: XGBoost
    xgb_grid = [
        {
            "n_estimators": 100,
            "max_depth": d,
            "learning_rate": lr,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 5.0,
            "auto_scale_pos_weight": True,
            "random_state": 42,
        }
        for d in [2, 3]
        for lr in [0.05, 0.1]
    ]
    res_xgb = run_nested_loao_cv(
        adata=adata,
        y=y,
        animal_ids=animal_ids,
        model_factory=MultiLabelXGBoost,
        target_names=target_names,
        model_name="XGBoost (Nested)",
        n_hvgs_grid=n_hvgs_grid,
        param_grid=xgb_grid,
        selection_metric="macro_pr_auc",
    )
    note_xgb = "; ".join(
        f"{s.held_out_animal}:k={s.selected_n_hvgs},d={s.selected_params['max_depth']},lr={s.selected_params['learning_rate']}"
        for s in res_xgb.selections
    )
    summary_rows.extend(
        _build_summary_rows(
            "XGBoost (Nested)",
            res_xgb.bootstrap_ci_df,
            res_xgb.cv_result.mean_metrics_df,
            selections_note=note_xgb,
        )
    )
    for s in res_xgb.selections:
        selection_rows.append(
            {
                "suite": suite_name,
                "model": "XGBoost (Nested)",
                "outer_fold": s.outer_fold,
                "held_out_animal": s.held_out_animal,
                "selected_n_hvgs": s.selected_n_hvgs,
                "selected_params": str(s.selected_params),
                "inner_macro_pr_auc": s.inner_score,
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(selection_rows)


def plot_comparison_chart(
    df: pd.DataFrame,
    target_order: list[str],
    title: str,
    out_path: Path,
) -> None:
    """Plot grouped bar chart of OOF AUROC and OOF PR-AUC with 95% bootstrap CIs."""
    models = list(dict.fromkeys(df["model"]))
    targets = target_order + ["macro_avg"]
    x = np.arange(len(targets))
    width = 0.8 / len(models)
    palette = ["#7f8c8d", "#95a5a6", "#3498db", "#2980b9", "#2ecc71", "#e67e22"][: len(models)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    for metric_idx, (metric, label) in enumerate(
        [
            ("oof_auroc", "Pooled OOF AUROC (95% CI)"),
            ("oof_pr_auc", "Pooled OOF PR-AUC / AP (95% CI)"),
        ]
    ):
        ax = axes[metric_idx]
        for m_idx, (model, color) in enumerate(zip(models, palette, strict=True)):
            sub = df[df["model"] == model].set_index("target").loc[targets]
            vals = sub[metric].values
            err_low = np.maximum(0.0, vals - sub[f"{metric}_ci_low"].values)
            err_high = np.maximum(0.0, sub[f"{metric}_ci_high"].values - vals)
            offset = (m_idx - (len(models) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                color=color,
                label=model,
                yerr=[err_low, err_high],
                capsize=2.5,
                error_kw={"lw": 0.9, "alpha": 0.8},
            )
        if metric == "oof_auroc":
            ax.axhline(0.5, color="#444444", linestyle="--", lw=1, alpha=0.7)
            ax.set_ylim(0.35, 1.0)
        else:
            ax.set_ylim(0.0, 0.95)
        ax.set_xticks(x)
        ax.set_xticklabels(targets, fontsize=10)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(label, fontsize=11.5, fontweight="bold")
        ax.legend(fontsize=8.5, frameon=True, loc="best")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved comparison figure to %s", out_path)


def main() -> int:
    data_path = get_processed_data_dir() / "merge_seq_processed.h5ad"
    if not data_path.exists():
        logger.error("Processed MERGE-seq data not found at %s", data_path)
        return 1

    adata = sc.read_h5ad(data_path)
    results_dir = get_results_dir()
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    # Suite 1: Full MERGE-seq (all 1,853 cells, 5 targets)
    logger.info("=== Running Suite 1: Full MERGE-seq (n=%d) ===", adata.n_obs)
    full_df, full_sel = run_benchmark_suite(
        adata=adata,
        target_names=list(TARGET_NAMES),
        suite_name="full_merge_seq",
        include_broad_baseline=True,
    )
    full_df.to_csv(tables_dir / "model_comparison_nested_loao.csv", index=False)
    full_sel.to_csv(tables_dir / "nested_cv_selected_configs.csv", index=False)
    plot_comparison_chart(
        full_df,
        target_order=list(TARGET_NAMES),
        title="MERGE-seq LOAO Benchmark: Cell-Type Baselines vs. Nested-CV Models",
        out_path=figures_dir / "model_comparison_loao.png",
    )

    # Suite 2: Within-IT Neurons Only (isolating wiring genes from IT/ET/CT cell class)
    it_mask = adata.obs["cluster"].astype(str).map(CLUSTER_TO_BROAD_CLASS).values == "IT"
    adata_it = adata[it_mask].copy()
    it_targets = ["AI", "DMS", "BLA"]
    logger.info(
        "=== Running Suite 2: Within-IT Neurons Only (n=%d, targets=%s) ===",
        adata_it.n_obs,
        it_targets,
    )
    it_df, it_sel = run_benchmark_suite(
        adata=adata_it,
        target_names=it_targets,
        suite_name="within_it",
        include_broad_baseline=False,
    )
    it_df.to_csv(tables_dir / "within_it_model_comparison.csv", index=False)
    it_sel.to_csv(tables_dir / "within_it_selected_configs.csv", index=False)
    plot_comparison_chart(
        it_df,
        target_order=it_targets,
        title="Within-IT Neurons Only (n=1,093): Predicting Projections Beyond Broad Class",
        out_path=figures_dir / "within_it_model_comparison.png",
    )

    # Extract top predictive genes within IT neurons using Elastic-Net
    from projpred.evaluation.nested_cv import _extract_matrix_for_genes, rank_hvgs_on_subset

    ranked_it_genes = rank_hvgs_on_subset(adata_it, layer="log1p", max_genes=500)
    X_it = _extract_matrix_for_genes(adata_it, ranked_it_genes, layer="log1p")
    y_it = np.asarray(adata_it.obsm["targets"])[
        :, [list(TARGET_NAMES).index(t) for t in it_targets]
    ]
    en_it = MultiLabelElasticNet(C=0.05, l1_ratio=0.5, max_iter=1000, tol=1e-3, random_state=42)
    en_it.fit(X_it, y_it, target_names=it_targets)

    gene_rows: list[dict[str, object]] = []
    for t_idx, t_name in enumerate(it_targets):
        coefs = en_it.estimators_[t_idx].named_steps["clf"].coef_[0]
        top_idx = np.argsort(np.abs(coefs))[::-1][:15]
        for rank, g_idx in enumerate(top_idx, start=1):
            gene_rows.append(
                {
                    "target": t_name,
                    "rank": rank,
                    "gene": ranked_it_genes[g_idx],
                    "coef": float(coefs[g_idx]),
                    "abs_coef": float(abs(coefs[g_idx])),
                }
            )
    pd.DataFrame(gene_rows).to_csv(tables_dir / "within_it_top_genes.csv", index=False)
    logger.info(
        "Saved top within-IT predictive genes to %s", tables_dir / "within_it_top_genes.csv"
    )

    logger.info("Full benchmark suite complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
