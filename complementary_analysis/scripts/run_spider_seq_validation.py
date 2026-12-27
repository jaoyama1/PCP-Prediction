#!/usr/bin/env python3
"""Zero-shot cross-platform external validation: MERGE-seq -> SPIDER-Seq (Adult.Ex).

Evaluates MERGE-seq classifiers trained on shared genes (n=16,532 intersection)
against SPIDER-Seq (GSE273066, BD Rhapsody) with:
1. Matched library-size normalization (log1p CP10k) vs. per-mouse gene z-scoring.
2. Strict per-mouse injection masking (AI->Adult2+3; DMS/BLA->Adult1+2+3; MD/LH->Adult1).
3. Cell-type baseline (IT / ET_PT / CT) vs. Naive Bayes vs. Elastic-Net vs. XGBoost.
4. Within-IT cross-platform transfer (AI, DMS, BLA) and internal SPIDER-Seq LOAO bounds.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score

from projpred.data.paths import get_processed_data_dir, get_results_dir
from projpred.data.preprocessing import TARGET_NAMES
from projpred.evaluation.nested_cv import rank_hvgs_on_subset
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
logger = logging.getLogger("run_spider_seq_validation")

CLUSTER_TO_BROAD_CLASS: dict[str, str] = {
    "L2/3-Calb1": "IT",
    "L2/3-Rorb": "IT",
    "L5-S100b": "IT",
    "L6-Npy": "IT",
    "L5-Bcl6": "ET_PT",
    "L5-Htr2c": "ET_PT",
    "L6-Syt6": "CT",
}


def _to_log1p_10k(adata: sc.AnnData, layer: str = "log1p") -> np.ndarray:
    """Re-normalize log1p expression matrix to exact CP10k log1p scale."""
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
    """Standardize each gene within each animal/cohort to remove platform & batch shift."""
    X_out = np.zeros_like(X, dtype=np.float64)
    for g in np.unique(groups):
        mask = groups == g
        sub = X[mask]
        mean = sub.mean(axis=0)
        std = sub.std(axis=0)
        std[std < 1e-8] = 1.0
        X_out[mask] = (sub - mean) / std
    return X_out


def _zscore_global(X: np.ndarray) -> np.ndarray:
    """Standardize each gene globally across the dataset."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-8] = 1.0
    return (X - mean) / std


def _bootstrap_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bootstrap: int = 400,
    random_state: int = 42,
) -> dict[str, float]:
    """Compute AUROC and Average Precision with 95% bootstrap CIs."""
    n = len(y_true)
    n_pos = int(y_true.sum())
    if n_pos == 0 or n_pos == n:
        return {
            "auroc": float("nan"),
            "auroc_ci_low": float("nan"),
            "auroc_ci_high": float("nan"),
            "pr_auc": float("nan"),
            "pr_auc_ci_low": float("nan"),
            "pr_auc_ci_high": float("nan"),
        }

    auroc_pt = float(roc_auc_score(y_true, y_score))
    pr_pt = float(average_precision_score(y_true, y_score))
    rng = np.random.default_rng(random_state)
    auc_b = np.full(n_bootstrap, np.nan)
    pr_b = np.full(n_bootstrap, np.nan)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_score[idx]
        if 0 < yt.sum() < n:
            auc_b[b] = roc_auc_score(yt, yp)
            pr_b[b] = average_precision_score(yt, yp)
    auc_v = auc_b[~np.isnan(auc_b)]
    pr_v = pr_b[~np.isnan(pr_b)]
    return {
        "auroc": auroc_pt,
        "auroc_ci_low": float(np.percentile(auc_v, 2.5)),
        "auroc_ci_high": float(np.percentile(auc_v, 97.5)),
        "pr_auc": pr_pt,
        "pr_auc_ci_low": float(np.percentile(pr_v, 2.5)),
        "pr_auc_ci_high": float(np.percentile(pr_v, 97.5)),
    }


def _evaluate_transfer(
    merge_sub: sc.AnnData,
    spider_sub: sc.AnnData,
    shared_genes: list[str],
    target_names: list[str],
    suite_label: str,
    use_author_filter: bool = True,
) -> pd.DataFrame:
    """Train models on MERGE-seq shared genes and evaluate zero-shot on SPIDER-Seq."""
    # Harmonize MERGE-seq to exact CP10k log1p scale on shared genes
    merge_shared = merge_sub[:, shared_genes].copy()
    merge_shared.layers["log1p_10k"] = _to_log1p_10k(merge_shared, layer="log1p")

    # Rank HVGs strictly on MERGE-seq shared genes
    ranked_500 = rank_hvgs_on_subset(merge_shared, layer="log1p_10k", max_genes=500)
    ranked_50 = ranked_500[:50]
    logger.info("[%s] Ranked 500 shared HVGs on MERGE-seq.", suite_label)

    def _get_mat(adata_obj: sc.AnnData, genes: list[str], layer: str) -> np.ndarray:
        m = adata_obj[:, genes].layers[layer]
        return (
            m.toarray().astype(np.float64)
            if sparse.issparse(m)
            else np.asarray(m, dtype=np.float64)
        )

    X_tr_500_raw = _get_mat(merge_shared, ranked_500, "log1p_10k")
    X_te_500_raw = _get_mat(spider_sub, ranked_500, "log1p_10k")
    X_tr_50_raw = _get_mat(merge_shared, ranked_50, "log1p_10k")
    X_te_50_raw = _get_mat(spider_sub, ranked_50, "log1p_10k")

    # Per-cohort z-scored representations
    X_tr_500_z = _zscore_global(X_tr_500_raw)
    X_te_500_z = _zscore_by_group(X_te_500_raw, spider_sub.obs["animal_id"].values)
    X_tr_50_z = _zscore_global(X_tr_50_raw)
    X_te_50_z = _zscore_by_group(X_te_50_raw, spider_sub.obs["animal_id"].values)

    y_tr = np.vstack([merge_shared.obs[f"target_{t}"].values for t in target_names]).T

    # Broad cell-type baseline
    ct_tr = merge_shared.obs["broad_class"].astype(str).values.reshape(-1, 1)
    ct_te = spider_sub.obs["broad_class"].astype(str).values.reshape(-1, 1)

    configs: list[tuple[str, str, object, np.ndarray, np.ndarray]] = [
        (
            "CellType (IT/ET/CT)",
            "categorical",
            MultiLabelCellTypeBaseline(),
            ct_tr,
            ct_te,
        ),
        (
            "Naive Bayes (k=50)",
            "log1p_10k",
            MultiLabelGaussianNB(var_smoothing=0.1),
            X_tr_50_raw,
            X_te_50_raw,
        ),
        (
            "Naive Bayes (k=500)",
            "per_mouse_zscore",
            MultiLabelGaussianNB(var_smoothing=0.1),
            X_tr_500_z,
            X_te_500_z,
        ),
        (
            "Elastic-Net (k=500)",
            "log1p_10k",
            MultiLabelElasticNet(C=0.05, l1_ratio=0.5, max_iter=500, tol=5e-3, random_state=42),
            X_tr_500_raw,
            X_te_500_raw,
        ),
        (
            "Elastic-Net (k=500)",
            "per_mouse_zscore",
            MultiLabelElasticNet(C=0.05, l1_ratio=0.5, max_iter=500, tol=5e-3, random_state=42),
            X_tr_500_z,
            X_te_500_z,
        ),
        (
            "XGBoost (k=500)",
            "log1p_10k",
            MultiLabelXGBoost(
                n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=5.0, random_state=42
            ),
            X_tr_500_raw,
            X_te_500_raw,
        ),
        (
            "XGBoost (k=500)",
            "per_mouse_zscore",
            MultiLabelXGBoost(
                n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=5.0, random_state=42
            ),
            X_tr_500_z,
            X_te_500_z,
        ),
        (
            "Naive Bayes (k=50)",
            "per_mouse_zscore",
            MultiLabelGaussianNB(var_smoothing=0.1),
            X_tr_50_z,
            X_te_50_z,
        ),
    ]

    rows: list[dict[str, object]] = []
    valid_cell_mask = (
        spider_sub.obs["author_valid_cell"].values.astype(bool)
        if use_author_filter
        else np.ones(spider_sub.n_obs, dtype=bool)
    )

    for model_name, scaling, clf, X_tr, X_te in configs:
        logger.info("[%s] Fitting & evaluating %s (%s)...", suite_label, model_name, scaling)
        clf.fit(X_tr, y_tr, target_names=target_names)
        y_prob_all = clf.predict_proba(X_te)

        aurocs, prs = [], []
        for j, t in enumerate(target_names):
            inj_mask = spider_sub.obs[f"injected_{t}"].values.astype(bool)
            eval_mask = valid_cell_mask & inj_mask
            y_true_t = spider_sub.obs[f"target_{t}"].values[eval_mask].astype(int)
            y_score_t = y_prob_all[eval_mask, j]
            m = _bootstrap_binary_metrics(y_true_t, y_score_t, n_bootstrap=400, random_state=42)
            aurocs.append(m["auroc"])
            prs.append(m["pr_auc"])
            rows.append(
                {
                    "suite": suite_label,
                    "model": model_name,
                    "scaling": scaling,
                    "target": t,
                    "n_positive": int(y_true_t.sum()),
                    "n_total": int(len(y_true_t)),
                    "prevalence": float(y_true_t.mean()),
                    **m,
                }
            )
        rows.append(
            {
                "suite": suite_label,
                "model": model_name,
                "scaling": scaling,
                "target": "macro_avg",
                "n_positive": np.nan,
                "n_total": int(valid_cell_mask.sum()),
                "prevalence": np.nan,
                "auroc": float(np.nanmean(aurocs)),
                "auroc_ci_low": np.nan,
                "auroc_ci_high": np.nan,
                "pr_auc": float(np.nanmean(prs)),
                "pr_auc_ci_low": np.nan,
                "pr_auc_ci_high": np.nan,
            }
        )

    return pd.DataFrame(rows)


def _run_spider_internal_loao(spider_adata: sc.AnnData, shared_genes: list[str]) -> pd.DataFrame:
    """Benchmark internal 3-mouse LOAO CV inside SPIDER-Seq for multi-mouse targets."""
    sub = spider_adata[
        spider_adata.obs["author_valid_cell"].values.astype(bool), shared_genes
    ].copy()
    targets_multi = ["DMS", "BLA"]  # CP-I and BLA-I are injected in all 3 mice (Adult1,2,3)
    animals = sub.obs["animal_id"].values

    rows: list[dict[str, object]] = []
    for t in targets_multi:
        y_t = sub.obs[f"target_{t}"].values.astype(int).reshape(-1, 1)

        for model_name, factory in [
            (
                "Elastic-Net (Internal SPIDER LOAO)",
                lambda: MultiLabelElasticNet(
                    C=0.05, l1_ratio=0.5, max_iter=500, tol=5e-3, random_state=42
                ),
            ),
            (
                "XGBoost (Internal SPIDER LOAO)",
                lambda: MultiLabelXGBoost(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.05,
                    reg_lambda=5.0,
                    random_state=42,
                ),
            ),
        ]:
            oof_p = np.full(len(sub), np.nan, dtype=np.float64)
            for mouse in np.unique(animals):
                tr_mask = animals != mouse
                te_mask = animals == mouse
                ranked = rank_hvgs_on_subset(sub[tr_mask], layer="log1p_10k", max_genes=500)
                X_tr = sub[tr_mask, ranked].layers["log1p_10k"].toarray().astype(np.float64)
                X_te = sub[te_mask, ranked].layers["log1p_10k"].toarray().astype(np.float64)
                X_tr_z = _zscore_by_group(X_tr, animals[tr_mask])
                X_te_z = _zscore_by_group(X_te, animals[te_mask])
                clf = factory()
                clf.fit(X_tr_z, y_t[tr_mask], target_names=[t])
                oof_p[te_mask] = clf.predict_proba(X_te_z)[:, 0]

            m = _bootstrap_binary_metrics(y_t[:, 0], oof_p, n_bootstrap=400, random_state=42)
            rows.append(
                {
                    "model": model_name,
                    "target": t,
                    "n_positive": int(y_t.sum()),
                    "n_total": int(len(y_t)),
                    "prevalence": float(y_t.mean()),
                    **m,
                }
            )
    return pd.DataFrame(rows)


def _plot_transfer_summary(df: pd.DataFrame, out_path: Path) -> None:
    """Plot zero-shot MERGE-seq -> SPIDER-Seq AUROC and PR-AUC across models."""
    plot_df = df[
        ((df["model"] == "CellType (IT/ET/CT)") | (df["scaling"] == "per_mouse_zscore"))
        & (df["target"] != "macro_avg")
    ].copy()
    models = [
        "CellType (IT/ET/CT)",
        "Naive Bayes (k=50)",
        "Elastic-Net (k=500)",
        "XGBoost (k=500)",
    ]
    targets = list(TARGET_NAMES)
    x = np.arange(len(targets))
    width = 0.8 / len(models)
    colors = ["#7f8c8d", "#3498db", "#2ecc71", "#e67e22"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for idx, (metric, title) in enumerate(
        [
            ("auroc", "Zero-Shot AUROC on SPIDER-Seq (95% CI)"),
            ("pr_auc", "Zero-Shot PR-AUC / AP on SPIDER-Seq (95% CI)"),
        ]
    ):
        ax = axes[idx]
        for m_i, (model, col) in enumerate(zip(models, colors, strict=True)):
            sub = plot_df[plot_df["model"] == model].set_index("target").loc[targets]
            vals = sub[metric].values
            lo = np.maximum(0.0, vals - sub[f"{metric}_ci_low"].values)
            hi = np.maximum(0.0, sub[f"{metric}_ci_high"].values - vals)
            offset = (m_i - (len(models) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                color=col,
                label=model,
                yerr=[lo, hi],
                capsize=2.5,
                error_kw={"lw": 0.9, "alpha": 0.8},
            )
        if metric == "auroc":
            ax.axhline(0.5, color="#444444", linestyle="--", lw=1)
            ax.set_ylim(0.35, 1.0)
        else:
            # Plot target prevalence baseline markers
            prevs = (
                plot_df[plot_df["model"] == models[0]]
                .set_index("target")
                .loc[targets]["prevalence"]
                .values
            )
            for xi, pv in zip(x, prevs, strict=True):
                ax.plot([xi - 0.38, xi + 0.38], [pv, pv], color="#222222", linestyle=":", lw=1.2)
            ax.set_ylim(0.0, 0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [
                f"{t}\n(n={int(plot_df[plot_df['target'] == t]['n_total'].iloc[0])})"
                for t in targets
            ],
            fontsize=9.5,
        )
        ax.set_ylabel(title)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.5, frameon=True)

    fig.suptitle(
        "Cross-Platform Zero-Shot Transfer: MERGE-seq (10x) -> SPIDER-Seq (BD Rhapsody, Per-Mouse Z-Scored)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def main() -> int:
    proc_dir = get_processed_data_dir()
    merge_path = proc_dir / "merge_seq_processed.h5ad"
    spider_path = proc_dir / "spider_seq_adult_ex.h5ad"
    if not merge_path.exists() or not spider_path.exists():
        logger.error("Required processed datasets missing (%s, %s).", merge_path, spider_path)
        return 1

    merge_adata = sc.read_h5ad(merge_path)
    merge_adata.obs["broad_class"] = (
        merge_adata.obs["cluster"].astype(str).map(CLUSTER_TO_BROAD_CLASS).fillna("Other")
    )
    spider_adata = sc.read_h5ad(spider_path)

    shared_genes = sorted(
        set(map(str, merge_adata.var_names)) & set(map(str, spider_adata.var_names))
    )
    logger.info("Shared gene universe: %d genes.", len(shared_genes))

    tables_dir = get_results_dir() / "tables"
    figures_dir = get_results_dir() / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full zero-shot transfer (author_valid_cell & injected cohort per target)
    transfer_df = _evaluate_transfer(
        merge_sub=merge_adata,
        spider_sub=spider_adata,
        shared_genes=shared_genes,
        target_names=list(TARGET_NAMES),
        suite_label="full_zero_shot_author_valid",
        use_author_filter=True,
    )
    transfer_df.to_csv(tables_dir / "spider_seq_zero_shot_transfer.csv", index=False)
    logger.info("Saved spider_seq_zero_shot_transfer.csv")

    # 2. Within-IT zero-shot transfer (AI, DMS, BLA)
    merge_it = merge_adata[merge_adata.obs["broad_class"].values == "IT"].copy()
    spider_it = spider_adata[spider_adata.obs["Ex_subtype"].astype(str).values == "IT"].copy()
    within_it_df = _evaluate_transfer(
        merge_sub=merge_it,
        spider_sub=spider_it,
        shared_genes=shared_genes,
        target_names=["AI", "DMS", "BLA"],
        suite_label="within_it_zero_shot",
        use_author_filter=True,
    )
    within_it_df.to_csv(tables_dir / "spider_seq_within_it_transfer.csv", index=False)
    logger.info("Saved spider_seq_within_it_transfer.csv")

    # 3. Internal SPIDER-Seq 3-mouse LOAO CV (DMS/CP-I and BLA/BLA-I)
    internal_df = _run_spider_internal_loao(spider_adata, shared_genes)
    internal_df.to_csv(tables_dir / "spider_seq_internal_loao.csv", index=False)
    logger.info("Saved spider_seq_internal_loao.csv")

    plt.style.use("seaborn-v0_8-whitegrid")
    _plot_transfer_summary(transfer_df, figures_dir / "spider_seq_external_validation.png")
    logger.info("SPIDER-Seq external validation complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
