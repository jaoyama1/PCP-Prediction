#!/usr/bin/env python3
"""Generate MERGE-seq EDA and baseline diagnostic figures.

Produces:
- results/figures/baseline_roc_pr_curves.png (fixed step-function AP + OOF ROC)
- results/figures/merge_seq_umap_cohort_celltype.png (UMAP by animal_id & layer)
- results/figures/merge_seq_umap_targets.png (UMAP colored by each of 5 targets)
- results/figures/merge_seq_coprojection_heatmap.png (co-projection counts & correlation)
- results/figures/baseline_bla_score_diagnostics.png (Naive Bayes score saturation check)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

from projpred.data.paths import get_processed_data_dir, get_results_dir
from projpred.data.preprocessing import TARGET_NAMES, get_feature_matrix
from projpred.evaluation.cross_validation import run_loao_cross_validation
from projpred.evaluation.metrics import compute_bootstrap_ci
from projpred.models.baseline import MultiLabelGaussianNB

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_eda")


def plot_roc_pr_and_bla_diagnostics(
    adata: sc.AnnData,
    figures_dir: Path,
    tables_dir: Path,
) -> None:
    """Plot corrected pooled OOF ROC/PR curves and BLA score saturation diagnostics."""
    X, y, _ = get_feature_matrix(adata, feature_set="paper_hvg_50", layer="log1p")
    cv_res = run_loao_cross_validation(
        X=X,
        y=y,
        animal_ids=adata.obs["animal_id"].values,
        model_factory=MultiLabelGaussianNB,
        target_names=list(TARGET_NAMES),
        model_name="GaussianNB",
        feature_set="paper_hvg_50",
    )

    all_y_true = np.vstack([fr.y_true for fr in cv_res.folds])
    all_y_pred = np.vstack([fr.y_pred_proba for fr in cv_res.folds])

    boot_df = compute_bootstrap_ci(
        all_y_true, all_y_pred, list(TARGET_NAMES), n_bootstrap=1000, random_state=42
    )
    boot_path = tables_dir / "baseline_naive_bayes_paper_hvg_50_oof_bootstrap_ci.csv"
    boot_df.to_csv(boot_path, index=False)
    logger.info("Saved bootstrap CIs to %s", boot_path)

    colors = ["#2ecc71", "#3498db", "#9b59b6", "#e67e22", "#e74c3c"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for i, (target, color) in enumerate(zip(TARGET_NAMES, colors, strict=True)):
        fpr, tpr, _ = roc_curve(all_y_true[:, i], all_y_pred[:, i])
        target_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{target} (OOF AUROC = {target_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], color="#999999", lw=1.5, linestyle="--", label="Chance (0.50)")
    axes[0].set_xlim([0.0, 1.0])
    axes[0].set_ylim([0.0, 1.05])
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    axes[0].set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    axes[0].set_title("Pooled Out-of-Fold ROC Curves (LOAO CV)", fontsize=12, fontweight="bold")
    axes[0].legend(loc="lower right", frameon=True)

    for i, (target, color) in enumerate(zip(TARGET_NAMES, colors, strict=True)):
        precision, recall, _ = precision_recall_curve(all_y_true[:, i], all_y_pred[:, i])
        ap_score = average_precision_score(all_y_true[:, i], all_y_pred[:, i])
        prevalence = float(np.mean(all_y_true[:, i]))
        axes[1].step(
            recall,
            precision,
            where="post",
            color=color,
            lw=2,
            label=f"{target} (OOF AP = {ap_score:.3f}, Prev={prevalence:.1%})",
        )

    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].set_xlabel("Recall (Sensitivity)", fontsize=11)
    axes[1].set_ylabel("Precision (Positive Predictive Value)", fontsize=11)
    axes[1].set_title(
        "Pooled Out-of-Fold Precision-Recall Curves (Step AP)", fontsize=12, fontweight="bold"
    )
    axes[1].legend(loc="upper right", frameon=True)

    plt.tight_layout()
    out_roc = figures_dir / "baseline_roc_pr_curves.png"
    plt.savefig(out_roc, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_roc)

    # BLA Score saturation & var_smoothing sensitivity
    bla_idx = list(TARGET_NAMES).index("BLA")
    p_bla = all_y_pred[:, bla_idx]
    y_bla = all_y_true[:, bla_idx]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(p_bla[y_bla == 0], bins=30, alpha=0.6, label="BLA Negative (n=1793)", density=True)
    axes[0].hist(p_bla[y_bla == 1], bins=30, alpha=0.7, label="BLA Positive (n=60)", density=True)
    axes[0].set_xlabel("Predicted P(BLA=1 | X)")
    axes[0].set_ylabel("Density")
    axes[0].set_title(
        f"GaussianNB BLA Score Saturation (var_smoothing=1e-9)\n"
        f"Unique scores (6dp): {len(np.unique(np.round(p_bla, 6)))} | P=1.0: {(p_bla == 1).sum()}",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].legend()

    smoothings = [1e-9, 1e-6, 1e-4, 1e-2, 1e-1, 1.0]
    ap_vals, auc_vals, uniq_counts = [], [], []
    for vs in smoothings:
        cv_vs = run_loao_cross_validation(
            X=X,
            y=y,
            animal_ids=adata.obs["animal_id"].values,
            model_factory=MultiLabelGaussianNB,
            target_names=list(TARGET_NAMES),
            model_name="GaussianNB",
            feature_set="paper_hvg_50",
            model_kwargs={"var_smoothing": vs},
        )
        vp = np.vstack([fr.y_pred_proba for fr in cv_vs.folds])[:, bla_idx]
        vt = np.vstack([fr.y_true for fr in cv_vs.folds])[:, bla_idx]
        ap_vals.append(average_precision_score(vt, vp))
        auc_vals.append(roc_curve(vt, vp))
        uniq_counts.append(len(np.unique(np.round(vp, 6))))

    ax2 = axes[1]
    x_pos = np.arange(len(smoothings))
    ax2.plot(x_pos, ap_vals, marker="o", lw=2, color="#9b59b6", label="OOF BLA AP")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{s:.0e}" if s < 0.1 else str(s) for s in smoothings])
    ax2.set_xlabel("GaussianNB var_smoothing")
    ax2.set_ylabel("BLA OOF Average Precision", color="#9b59b6")
    ax2_r = ax2.twinx()
    ax2_r.bar(
        x_pos, uniq_counts, alpha=0.25, color="#3498db", width=0.5, label="Unique scores (6dp)"
    )
    ax2_r.set_ylabel("Unique Predicted Scores (6dp)", color="#3498db")
    ax2.set_title("BLA Score Uniqueness vs. var_smoothing", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    out_bla = figures_dir / "baseline_bla_score_diagnostics.png"
    plt.savefig(out_bla, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_bla)


def plot_umap_and_coprojection_eda(adata: sc.AnnData, figures_dir: Path) -> None:
    """Generate UMAPs by cohort, cell type, and target plus co-projection heatmap."""
    umap = np.asarray(adata.obsm["X_umap"])

    # 1. UMAP by Cohort (animal_id) and Cell Type (cluster / layer)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cohorts = sorted(adata.obs["animal_id"].unique())
    palette_cohort = sns.color_palette("Set2", n_colors=len(cohorts))
    for c, col in zip(cohorts, palette_cohort, strict=True):
        mask = adata.obs["animal_id"].values == c
        axes[0].scatter(
            umap[mask, 0], umap[mask, 1], s=10, alpha=0.7, color=col, label=f"{c} (n={mask.sum()})"
        )
    axes[0].set_title("MERGE-seq UMAP Colored by Animal Cohort", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("UMAP 1")
    axes[0].set_ylabel("UMAP 2")
    axes[0].legend(frameon=True, markerscale=1.8, fontsize=9)

    clusters = sorted(adata.obs["cluster"].astype(str).unique())
    palette_cl = sns.color_palette("tab10", n_colors=len(clusters))
    for cl, col in zip(clusters, palette_cl, strict=True):
        mask = adata.obs["cluster"].astype(str).values == cl
        axes[1].scatter(
            umap[mask, 0],
            umap[mask, 1],
            s=10,
            alpha=0.75,
            color=col,
            label=f"{cl} (n={mask.sum()})",
        )
    axes[1].set_title(
        "MERGE-seq UMAP Colored by Transcriptomic Cluster", fontsize=11.5, fontweight="bold"
    )
    axes[1].set_xlabel("UMAP 1")
    axes[1].set_ylabel("UMAP 2")
    axes[1].legend(frameon=True, markerscale=1.8, fontsize=8.5, loc="best")

    plt.tight_layout()
    out_umap_cc = figures_dir / "merge_seq_umap_cohort_celltype.png"
    plt.savefig(out_umap_cc, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_umap_cc)

    # 2. UMAP colored by each of the 5 projection targets
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for i, target in enumerate(TARGET_NAMES):
        pos = adata.obs[f"target_{target}"].values.astype(bool)
        axes[i].scatter(
            umap[~pos, 0], umap[~pos, 1], s=7, alpha=0.25, color="#cccccc", label="Negative"
        )
        axes[i].scatter(
            umap[pos, 0],
            umap[pos, 1],
            s=12,
            alpha=0.8,
            color="#d62728",
            label=f"Pos (n={pos.sum()})",
        )
        axes[i].set_title(f"Target: {target}", fontsize=11, fontweight="bold")
        axes[i].set_xlabel("UMAP 1")
        if i == 0:
            axes[i].set_ylabel("UMAP 2")
        axes[i].legend(frameon=True, fontsize=8, loc="best")

    plt.tight_layout()
    out_umap_t = figures_dir / "merge_seq_umap_targets.png"
    plt.savefig(out_umap_t, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_umap_t)

    # 3. Co-projection heatmap (Conditional probability P(col | row) + Pearson corr)
    targets_df = pd.DataFrame(adata.obsm["targets"], columns=TARGET_NAMES)
    co_counts = targets_df.T @ targets_df
    cond_prob = co_counts.div(np.diag(co_counts), axis=0)
    corr = targets_df.corr()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    annot_cond = pd.DataFrame(index=TARGET_NAMES, columns=TARGET_NAMES, dtype=object)
    for r in TARGET_NAMES:
        for c in TARGET_NAMES:
            annot_cond.loc[r, c] = f"{cond_prob.loc[r, c]:.2f}\n({int(co_counts.loc[r, c])})"

    sns.heatmap(
        cond_prob,
        annot=annot_cond,
        fmt="",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        square=True,
        ax=axes[0],
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Co-Projection P(Column | Row) & Counts", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Co-projected Target")
    axes[0].set_ylabel("Conditioned Target")

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-0.4,
        vmax=0.6,
        square=True,
        ax=axes[1],
        cbar_kws={"shrink": 0.8},
    )
    axes[1].set_title("Projection Target Pearson Correlation", fontsize=11, fontweight="bold")

    plt.tight_layout()
    out_coproj = figures_dir / "merge_seq_coprojection_heatmap.png"
    plt.savefig(out_coproj, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", out_coproj)


def main() -> int:
    data_path = get_processed_data_dir() / "merge_seq_processed.h5ad"
    if not data_path.exists():
        logger.error("Processed data not found at %s", data_path)
        return 1

    adata = sc.read_h5ad(data_path)
    results_dir = get_results_dir()
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    plot_roc_pr_and_bla_diagnostics(adata, figures_dir, tables_dir)
    plot_umap_and_coprojection_eda(adata, figures_dir)
    logger.info("EDA and diagnostic generation complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
