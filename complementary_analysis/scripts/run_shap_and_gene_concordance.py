#!/usr/bin/env python3
"""Compute TreeSHAP attributions for within-IT XGBoost and test SPIDER-Seq concordance.

Identifies genes predicting axonal targets (`AI`, `DMS`, `BLA`) strictly within
intratelencephalic (IT) excitatory neurons (removing L6 CT and L5 ET/PT class
confounding) and tests whether top MERGE-seq genes replicate directionally in
SPIDER-Seq IT neurons.
"""

from __future__ import annotations

import logging
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import shap
from scipy import sparse, stats

from projpred.data.paths import get_processed_data_dir, get_results_dir
from projpred.data.preprocessing import TARGET_NAMES
from projpred.evaluation.nested_cv import _extract_matrix_for_genes, rank_hvgs_on_subset
from projpred.models.classifiers import MultiLabelXGBoost

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_shap_and_gene_concordance")

IT_CLUSTERS = {"L2/3-Calb1", "L2/3-Rorb", "L5-S100b", "L6-Npy"}
IT_TARGETS = ["AI", "DMS", "BLA"]


def _to_log1p_10k_dense(adata: sc.AnnData, genes: list[str], layer: str = "log1p") -> np.ndarray:
    """Extract genes from MERGE-seq normalized to exact CP10k log1p scale."""
    sub = adata[:, genes]
    mat = sub.layers[layer] if layer in sub.layers else sub.X
    dense = (
        mat.toarray().astype(np.float64)
        if sparse.issparse(mat)
        else np.asarray(mat, dtype=np.float64)
    )
    # Re-normalize across ALL genes first so library sizes are accurate
    full_mat = adata.layers[layer] if layer in adata.layers else adata.X
    full_lin = np.expm1(
        full_mat.toarray().astype(np.float64)
        if sparse.issparse(full_mat)
        else np.asarray(full_mat, dtype=np.float64)
    )
    row_sums = np.maximum(full_lin.sum(axis=1, keepdims=True), 1e-12)
    gene_lin = np.expm1(dense)
    return np.log1p(10000.0 * gene_lin / row_sums)


def main() -> int:
    proc_dir = get_processed_data_dir()
    merge_path = proc_dir / "merge_seq_processed.h5ad"
    spider_path = proc_dir / "spider_seq_adult_ex.h5ad"
    if not merge_path.exists() or not spider_path.exists():
        logger.error("Missing processed datasets (%s, %s).", merge_path, spider_path)
        return 1

    merge_adata = sc.read_h5ad(merge_path)
    spider_adata = sc.read_h5ad(spider_path)

    shared_genes = sorted(
        set(map(str, merge_adata.var_names)) & set(map(str, spider_adata.var_names))
    )
    merge_it = merge_adata[
        merge_adata.obs["cluster"].astype(str).isin(IT_CLUSTERS), shared_genes
    ].copy()
    spider_it = spider_adata[
        (spider_adata.obs["Ex_subtype"].astype(str) == "IT")
        & (spider_adata.obs["author_valid_cell"].values.astype(bool))
    ].copy()

    logger.info(
        "MERGE-seq IT cells: %d | SPIDER-Seq IT valid cells: %d", merge_it.n_obs, spider_it.n_obs
    )

    # Rank 500 HVGs strictly within MERGE-seq IT neurons on shared genes
    ranked_genes = rank_hvgs_on_subset(merge_it, layer="log1p", max_genes=500)
    X_merge_it = _extract_matrix_for_genes(merge_it, ranked_genes, layer="log1p")
    y_merge_it = np.asarray(merge_it.obsm["targets"])[
        :, [list(TARGET_NAMES).index(t) for t in IT_TARGETS]
    ]

    xgb_it = MultiLabelXGBoost(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        auto_scale_pos_weight=True,
        random_state=42,
    )
    xgb_it.fit(X_merge_it, y_merge_it, target_names=IT_TARGETS)

    # Compute TreeSHAP values per target and evaluate directional concordance in SPIDER-Seq IT
    shap_rows: list[dict[str, object]] = []
    concordance_rows: list[dict[str, object]] = []

    X_spider_500 = spider_it[:, ranked_genes].layers["log1p_10k"].toarray().astype(np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for t_idx, target in enumerate(IT_TARGETS):
        clf = xgb_it.estimators_[t_idx]
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_merge_it)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        shap_vals = np.asarray(shap_vals, dtype=np.float64)

        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        top_idx = np.argsort(mean_abs_shap)[::-1][:15]

        y_t_merge = y_merge_it[:, t_idx]
        inj_mask = spider_it.obs[f"injected_{target}"].values.astype(bool)
        y_t_spider = spider_it.obs[f"target_{target}"].values[inj_mask].astype(bool)
        X_sp_t = X_spider_500[inj_mask]

        top_names, top_scores, top_colors = [], [], []
        for rank, g_idx in enumerate(top_idx, start=1):
            g_name = ranked_genes[g_idx]
            merge_diff = float(
                X_merge_it[y_t_merge == 1, g_idx].mean() - X_merge_it[y_t_merge == 0, g_idx].mean()
            )
            # Correlation between feature value and SHAP contribution gives direction
            shap_corr = float(np.corrcoef(X_merge_it[:, g_idx], shap_vals[:, g_idx])[0, 1])
            if np.isnan(shap_corr):
                shap_corr = 0.0

            sp_pos = X_sp_t[y_t_spider, g_idx]
            sp_neg = X_sp_t[~y_t_spider, g_idx]
            sp_diff = float(sp_pos.mean() - sp_neg.mean())
            _, sp_pval = stats.mannwhitneyu(sp_pos, sp_neg, alternative="two-sided")

            same_dir = (merge_diff > 0 and sp_diff > 0) or (merge_diff < 0 and sp_diff < 0)

            shap_rows.append(
                {
                    "target": target,
                    "rank": rank,
                    "gene": g_name,
                    "mean_abs_shap": float(mean_abs_shap[g_idx]),
                    "shap_feature_corr": shap_corr,
                    "merge_it_mean_diff": merge_diff,
                }
            )
            concordance_rows.append(
                {
                    "target": target,
                    "rank": rank,
                    "gene": g_name,
                    "mean_abs_shap": float(mean_abs_shap[g_idx]),
                    "merge_it_mean_diff": merge_diff,
                    "spider_it_mean_diff": sp_diff,
                    "spider_it_mwu_pval": float(sp_pval),
                    "directional_concordance": bool(same_dir),
                    "spider_n_pos": int(y_t_spider.sum()),
                    "spider_n_total": int(len(y_t_spider)),
                }
            )
            top_names.append(g_name)
            top_scores.append(float(mean_abs_shap[g_idx]))
            top_colors.append("#d62728" if merge_diff > 0 else "#1f77b4")

        ax = axes[t_idx]
        y_pos = np.arange(len(top_names))[::-1]
        ax.barh(y_pos, top_scores, color=top_colors, alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_names, fontsize=9)
        ax.set_xlabel("Mean |TreeSHAP value|", fontsize=10)
        ax.set_title(
            f"Within-IT Target: {target}\n(Red = Higher in Pos, Blue = Lower)",
            fontsize=10.5,
            fontweight="bold",
        )

    tables_dir = get_results_dir() / "tables"
    figures_dir = get_results_dir() / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    shap_df = pd.DataFrame(shap_rows)
    conc_df = pd.DataFrame(concordance_rows)
    shap_df.to_csv(tables_dir / "within_it_treeshap_top_genes.csv", index=False)
    conc_df.to_csv(tables_dir / "within_it_gene_concordance_spider_seq.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig.suptitle(
        "Within-IT XGBoost TreeSHAP Top Predictive Genes (MERGE-seq, n=1,093)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_fig = figures_dir / "within_it_treeshap_summary.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)

    for target in IT_TARGETS:
        sub = conc_df[conc_df["target"] == target]
        n_conc = int(sub["directional_concordance"].sum())
        n_sig_conc = int(
            (sub["directional_concordance"] & (sub["spider_it_mwu_pval"] < 0.05)).sum()
        )
        logger.info(
            "Within-IT %s top 15 TreeSHAP genes: %d/15 same direction in SPIDER-Seq (%d/15 p<0.05)",
            target,
            n_conc,
            n_sig_conc,
        )

    logger.info("Saved %s and %s", tables_dir / "within_it_treeshap_top_genes.csv", out_fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
