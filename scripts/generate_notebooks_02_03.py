#!/usr/bin/env python3
"""Generate Notebooks 02 and 03 detailing nested CV, cell-type baselines, and SPIDER-Seq validation."""

from __future__ import annotations

import json

from projpred.data.paths import get_repo_root


def _make_nb(cells: list[dict]) -> dict:
    for idx, cell in enumerate(cells):
        cell["id"] = f"cell-{idx:03d}"
    return {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.12.10"},
            "kernelspec": {"name": "python3", "display_name": "Python 3 (ipykernel)"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_notebook_02() -> dict:
    """Create Notebook 02: Nested LOAO CV, Cell-Type Baselines, and Within-IT Biology."""
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 02 - Nested LOAO Benchmark, Cell-Type Baselines & Within-IT Biology\n",
                "\n",
                "**Project:** PCP-Prediction (Transcriptome-Informed Prefrontal Projection Prediction)  \n",
                "**Dataset:** MERGE-seq (Xu et al., *eLife* 2024; `n = 1,853` excitatory neurons across 4 animals `pfc_1`–`pfc_4`)  \n",
                "**Goal:** Benchmark **Cell-Type-Only Baselines**, **Naive Bayes**, **Elastic-Net**, and **XGBoost** on identical Leave-One-Animal-Out (LOAO) folds using leakage-free nested validation, and isolate within-class projection genes inside intratelencephalic (`IT`) neurons.\n",
                "\n",
                "---\n",
                "### Key Methodological Principles\n",
                "1. **Why Nested LOAO Validation Matters:** If you pick the number of Highly Variable Genes (`n_hvgs`) or regularization hyperparameters by looking at the 4-fold LOAO test scores, test metrics become optimistically biased. In `src/projpred/evaluation/nested_cv.py`, each outer fold holds out 1 animal, ranks HVGs strictly on the remaining 3 training animals, runs an **inner 3-fold LOAO loop** to select `(n_hvgs, params)`, and evaluates once on the untouched outer test animal.\n",
                "2. **Why a Cell-Type Baseline Matters:** Thalamus (`MD`) projections come heavily from L6 corticothalamic (`L6-Syt6`) neurons and hypothalamus (`LH`) projections from L5 extratelencephalic (`L5-Bcl6`) + L6 CT neurons. Comparing gene models against a cell-type-only predictor reveals how much accuracy comes from broad cell class versus projection-specific wiring genes.\n",
                "3. **Pooled OOF + 95% Bootstrap CIs:** With only `60` `BLA`-positive cells across 4 mice (`13`–`17` per fold), per-fold Average Precision is noisy. We report pooled out-of-fold (OOF) AUROC and step-function Average Precision (`average_precision_score`) with 1,000-resample 95% bootstrap confidence intervals.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import numpy as np\n",
                "import pandas as pd\n",
                "import scanpy as sc\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "from IPython.display import display\n",
                "\n",
                "from projpred.data.paths import get_processed_data_dir, get_results_dir\n",
                "from projpred.data.preprocessing import TARGET_NAMES\n",
                "\n",
                'plt.style.use("seaborn-v0_8-whitegrid")\n',
                "adata = sc.read_h5ad(get_processed_data_dir() / 'merge_seq_processed.h5ad')\n",
                "tables_dir = get_results_dir() / 'tables'\n",
                "print(f'Loaded MERGE-seq: {adata.n_obs} cells x {adata.n_vars} genes')",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Cell-Type vs. Projection Target Structure\n",
                "Before modeling, we inspect how projection targets distribute across the 7 transcriptomic clusters (`adata.obs['cluster']`) and broad classes (`IT`, `ET_PT`, `CT`).",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "broad_map = {\n",
                "    'L2/3-Calb1': 'IT', 'L2/3-Rorb': 'IT', 'L5-S100b': 'IT', 'L6-Npy': 'IT',\n",
                "    'L5-Bcl6': 'ET_PT', 'L5-Htr2c': 'ET_PT', 'L6-Syt6': 'CT',\n",
                "}\n",
                "adata.obs['broad_class'] = adata.obs['cluster'].astype(str).map(broad_map)\n",
                "target_cols = [f'target_{t}' for t in TARGET_NAMES]\n",
                "\n",
                "ct_counts = adata.obs.groupby('cluster', observed=False)[target_cols].agg(['count', 'sum'])\n",
                "summary_ct = pd.DataFrame({'n_cells': adata.obs['cluster'].value_counts()})\n",
                "for t in TARGET_NAMES:\n",
                "    summary_ct[f'{t}_pos'] = adata.obs.groupby('cluster', observed=False)[f'target_{t}'].sum().astype(int)\n",
                "    summary_ct[f'{t}_rate'] = (summary_ct[f'{t}_pos'] / summary_ct['n_cells']).round(3)\n",
                "display(summary_ct.loc[['L2/3-Calb1', 'L2/3-Rorb', 'L5-S100b', 'L6-Npy', 'L5-Bcl6', 'L5-Htr2c', 'L6-Syt6']])",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "**Observation:** `L6-Syt6` (`CT`) contains `418 / 463` (`90.3%`) of `MD` positives and `187 / 246` (`76.0%`) of `LH` positives (`L5-Bcl6` `ET_PT` adds `54 / 246`, with `67.5%` positive rate). Meanwhile, `AI` (`80.3%`), `DMS` (`74.4%`), and `BLA` (`90.0%`) reside predominantly within the `1,093` `IT` neurons.",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Full MERGE-seq Benchmark on Identical Outer LOAO Folds\n",
                "Tables below are produced by `scripts/run_model_benchmark.py`. Every nested model runs an inner 3-animal LOAO search over `n_hvgs` in `[50, 100, 250, 500]` and model hyperparameters.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "full_df = pd.read_csv(tables_dir / 'model_comparison_nested_loao.csv')\n",
                "sel_df = pd.read_csv(tables_dir / 'nested_cv_selected_configs.csv')\n",
                "\n",
                "# Pivot compact summary table (OOF AUROC and OOF PR-AUC with 95% CI)\n",
                "macro_rows = full_df[full_df['target'] == 'macro_avg'][[\n",
                "    'model', 'oof_auroc', 'oof_auroc_ci_low', 'oof_auroc_ci_high',\n",
                "    'oof_pr_auc', 'oof_pr_auc_ci_low', 'oof_pr_auc_ci_high',\n",
                "    'fold_auroc_mean', 'fold_auroc_std', 'fold_pr_auc_mean', 'fold_pr_auc_std'\n",
                "]].copy()\n",
                "display(macro_rows.round(3))\n",
                "\n",
                "auroc_piv = full_df.pivot(index='model', columns='target', values='oof_auroc')[list(TARGET_NAMES) + ['macro_avg']]\n",
                "pr_piv = full_df.pivot(index='model', columns='target', values='oof_pr_auc')[list(TARGET_NAMES) + ['macro_avg']]\n",
                "print('--- Pooled OOF AUROC ---')\n",
                "display(auroc_piv.round(3))\n",
                "print('--- Pooled OOF PR-AUC (Average Precision) ---')\n",
                "display(pr_piv.round(3))\n",
                "print('--- Inner-CV Selected Configurations per Outer Fold ---')\n",
                "display(sel_df[sel_df['suite'] == 'full_merge_seq'])",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "models = list(dict.fromkeys(full_df['model']))\n",
                "targets = list(TARGET_NAMES) + ['macro_avg']\n",
                "x = np.arange(len(targets))\n",
                "width = 0.8 / len(models)\n",
                "palette = ['#7f8c8d', '#95a5a6', '#3498db', '#2980b9', '#2ecc71', '#e67e22']\n",
                "\n",
                "fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))\n",
                "for idx, (metric, label) in enumerate([('oof_auroc', 'Pooled OOF AUROC (95% CI)'), ('oof_pr_auc', 'Pooled OOF PR-AUC / AP (95% CI)')]):\n",
                "    ax = axes[idx]\n",
                "    for m_i, (model, col) in enumerate(zip(models, palette)):\n",
                "        sub = full_df[full_df['model'] == model].set_index('target').loc[targets]\n",
                "        vals = sub[metric].values\n",
                "        lo = np.maximum(0.0, vals - sub[f'{metric}_ci_low'].values)\n",
                "        hi = np.maximum(0.0, sub[f'{metric}_ci_high'].values - vals)\n",
                "        ax.bar(x + (m_i - (len(models) - 1) / 2) * width, vals, width=width * 0.92, color=col, label=model, yerr=[lo, hi], capsize=2.5)\n",
                "    if metric == 'oof_auroc':\n",
                "        ax.axhline(0.5, color='#444444', linestyle='--', lw=1)\n",
                "        ax.set_ylim(0.35, 1.0)\n",
                "    else:\n",
                "        ax.set_ylim(0.0, 0.95)\n",
                "    ax.set_xticks(x)\n",
                "    ax.set_xticklabels(targets)\n",
                "    ax.set_title(label, fontsize=11.5, fontweight='bold')\n",
                "    ax.legend(fontsize=8.5)\n",
                "plt.suptitle('MERGE-seq Nested LOAO Benchmark vs. Cell-Type Baselines', fontsize=13, fontweight='bold', y=1.02)\n",
                "plt.tight_layout()\n",
                "plt.show()",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Within-IT Prediction (`n = 1,093`) & TreeSHAP Gene Attribution\n",
                "Restricting to `IT` neurons (`L2/3-Calb1`, `L2/3-Rorb`, `L5-S100b`, `L6-Npy`) removes broad `IT` vs. `ET_PT` vs. `CT` class separation. Here, `CellType (Cluster)` sits at chance (`0.500` macro AUROC), directly testing whether transcriptomic models capture genuine projection-specific genes.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "it_df = pd.read_csv(tables_dir / 'within_it_model_comparison.csv')\n",
                "shap_df = pd.read_csv(tables_dir / 'within_it_treeshap_top_genes.csv')\n",
                "en_genes_df = pd.read_csv(tables_dir / 'within_it_top_genes.csv')\n",
                "\n",
                "display(it_df.pivot(index='model', columns='target', values='oof_auroc')[['AI', 'DMS', 'BLA', 'macro_avg']].round(3))\n",
                "display(it_df.pivot(index='model', columns='target', values='oof_pr_auc')[['AI', 'DMS', 'BLA', 'macro_avg']].round(3))\n",
                "\n",
                "# Plot top 12 TreeSHAP genes per target within IT neurons\n",
                "fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))\n",
                "for idx, target in enumerate(['AI', 'DMS', 'BLA']):\n",
                "    sub = shap_df[shap_df['target'] == target].head(12)\n",
                "    y_pos = np.arange(len(sub))[::-1]\n",
                "    cols = ['#d62728' if d > 0 else '#1f77b4' for d in sub['merge_it_mean_diff']]\n",
                "    axes[idx].barh(y_pos, sub['mean_abs_shap'], color=cols, alpha=0.85)\n",
                "    axes[idx].set_yticks(y_pos)\n",
                "    axes[idx].set_yticklabels(sub['gene'], fontsize=9)\n",
                "    axes[idx].set_xlabel('Mean |TreeSHAP|')\n",
                "    axes[idx].set_title(f'Within-IT {target} (Red=Higher in Pos)', fontsize=10.5, fontweight='bold')\n",
                "plt.suptitle('Top Within-IT Predictive Genes (XGBoost TreeSHAP)', fontsize=12.5, fontweight='bold', y=1.02)\n",
                "plt.tight_layout()\n",
                "plt.show()\n",
                "\n",
                "print('Top 5 Elastic-Net genes per target within IT:')\n",
                "display(en_genes_df[en_genes_df['rank'] <= 5])",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Key Takeaways from Notebook 02\n",
                "1. **Cell-Type Confounding Quantified:** `CellType (IT/ET/CT)` achieves `0.712` macro OOF AUROC (`0.834` on `MD`, `0.841` on `LH`), matching `Naive Bayes (Paper 50)` (`0.835` on `MD`, `0.851` on `LH`).\n",
                "2. **Nested-CV Gains:** Selecting `k=500` HVGs and regularization inside training animals boosts `Elastic-Net` (`0.818` AUROC / `0.576` AP) and `XGBoost` (`0.817` AUROC / `0.575` AP), lifting `BLA` AP from `0.059` to `0.264`–`0.275`.\n",
                "3. **True Within-IT Signal:** Even with `CellType (Cluster)` at `0.500` AUROC inside IT neurons, `Elastic-Net` reaches `0.717` macro AUROC / `0.573` AP (`BLA` AUROC `0.832`, `DMS` `0.716`), driven by reproducible axonal/synaptic genes (`Lypd1`, `Rab3b`, `Slc1a2`, `Rgs4`, `Deptor`, `Pcdh19`, `Wfs1`).",
            ],
        },
    ]
    return _make_nb(cells)


def build_notebook_03() -> dict:
    """Create Notebook 03: SPIDER-Seq Audit, Shared-Gene Transfer & Biological Replication."""
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 03 - SPIDER-Seq External Validation & Cross-Platform Gene Replication\n",
                "\n",
                "**Project:** PCP-Prediction (Transcriptome-Informed Prefrontal Projection Prediction)  \n",
                "**External Dataset:** SPIDER-Seq (Sun et al., *Natl. Sci. Rev.* / bioRxiv doi: `10.64898/2025.12.29.696799`; GEO `GSE273066`; `ZhengTiger/SPIDER-Seq`)  \n",
                "**Prior-Work Lineage:**\n",
                "- **Retro-seq** (Tasic et al., *Nature* 2018; `GSE115746`): retrograde viral tracing paired with scRNA-seq to link cortical transcriptomic types to long-range projections.\n",
                "- **BARseq** (Chen et al., *Cell* 2019): multiplexed RNA barcoding read out *in situ* to map single-neuron projections with spatial coordinates—the direct precursor to SPIDER-Seq's viral barcoding + spatial/scRNA-seq readout.\n",
                "- **MERGE-seq** (Xu et al., *eLife* 2024; `GSE210174`): our primary 10x PFC dataset (`n = 1,853`, 4 mice, 5 targets).\n",
                "\n",
                "---\n",
                "### What This Notebook Covers\n",
                "1. **Platform & Gene Overlap Audit:** BD Rhapsody (`CP10k`) vs. MERGE-seq (`50k` scale), verifying **16,532 shared genes (`94.6%`)** in `Adult.Ex.rds` (`15,791` cells) vs. only `32` genes in spatial `sp.PFC.rds` (`124,829` cells).\n",
                "2. **Per-Mouse Injection Asymmetry:** Why `MD-I`/`LHA-I` must be evaluated only in `Adult1` and `AId-I` only in `Adult2+3`.\n",
                "3. **Zero-Shot Cross-Platform Transfer (`MERGE-seq -> SPIDER-Seq`):** Matched `log1p_10k` vs. `per_mouse_zscore` across `CellType`, `Naive Bayes`, `Elastic-Net`, and `XGBoost`.\n",
                "4. **Within-IT Cross-Platform Replication:** Both classifier transfer and directional gene-level concordance of top MERGE-seq TreeSHAP markers in SPIDER-Seq IT neurons.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import numpy as np\n",
                "import pandas as pd\n",
                "import scanpy as sc\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "from IPython.display import display\n",
                "\n",
                "from projpred.data.paths import get_processed_data_dir, get_results_dir\n",
                "from projpred.data.preprocessing import TARGET_NAMES\n",
                "\n",
                'plt.style.use("seaborn-v0_8-whitegrid")\n',
                "tables_dir = get_results_dir() / 'tables'\n",
                "spider = sc.read_h5ad(get_processed_data_dir() / 'spider_seq_adult_ex.h5ad', backed='r')\n",
                "print(f'SPIDER-Seq Adult.Ex: {spider.n_obs} cells x {spider.n_vars} genes')\n",
                "print('Mice:', spider.obs['animal_id'].value_counts().to_dict())\n",
                "print('Ex_subtype:', spider.obs['Ex_subtype'].value_counts().to_dict())",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Gene Overlap & Per-Mouse Injection Asymmetry\n",
                "Inspecting `ZhengTiger/SPIDER-Seq` (`FigureS3.R`, `Figure1.R`) revealed that the 3 mice received **different viral barcode sets**:\n",
                "- `Adult1` received PT subcortical targets (`MD-I`, `LHA-I`, `DR-I`, `RE-I`, `SC-I`, `VTA-I`) plus `CP-I`, `BLA-I`, `ACB-I`, `VIS-I`, etc.\n",
                "- `Adult2` and `Adult3` received `AId-I` (`AI`), `CP-I`, `BLA-I`, and additional cortical/contralateral targets—and **did not receive `MD-I` or `LHA-I`**. Treating `0` in an uninjected mouse as a negative would introduce severe label error, so every external evaluation masks uninjected mice per target.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "overlap_df = pd.read_csv(tables_dir / 'spider_seq_gene_overlap.csv')\n",
                "target_counts_df = pd.read_csv(tables_dir / 'spider_seq_adult_ex_target_counts.csv')\n",
                "\n",
                "print('--- Gene Overlap with MERGE-seq (17,476 genes) ---')\n",
                "display(overlap_df)\n",
                "\n",
                "mapped = ['AId-I', 'CP-I', 'BLA-I', 'MD-I', 'LHA-I']\n",
                "print('--- Overlapping Target Positive Counts per Mouse ---')\n",
                "display(target_counts_df[target_counts_df['target'].isin(mapped)])",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Zero-Shot Cross-Platform Transfer (`MERGE-seq -> SPIDER-Seq`)\n",
                "Models are trained **strictly on MERGE-seq** (`k=500` shared HVGs; `k=50` Naive Bayes reference) after harmonizing MERGE-seq to SPIDER-Seq's `CP10k` `log1p` scale (`log1p_10k`) and testing `per_mouse_zscore` alignment.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "zs_df = pd.read_csv(tables_dir / 'spider_seq_zero_shot_transfer.csv')\n",
                "sub_zs = zs_df[(zs_df['model'] == 'CellType (IT/ET/CT)') | (zs_df['scaling'] == 'per_mouse_zscore') | (zs_df['scaling'] == 'log1p_10k')]\n",
                "\n",
                "print('--- Zero-Shot AUROC on SPIDER-Seq ---')\n",
                "display(sub_zs.pivot(index=['model', 'scaling'], columns='target', values='auroc')[list(TARGET_NAMES) + ['macro_avg']].round(3))\n",
                "print('--- Zero-Shot PR-AUC (Average Precision) on SPIDER-Seq ---')\n",
                "display(sub_zs.pivot(index=['model', 'scaling'], columns='target', values='pr_auc')[list(TARGET_NAMES) + ['macro_avg']].round(3))",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plot_df = zs_df[((zs_df['model'] == 'CellType (IT/ET/CT)') | (zs_df['scaling'] == 'per_mouse_zscore')) & (zs_df['target'] != 'macro_avg')].copy()\n",
                "models = ['CellType (IT/ET/CT)', 'Naive Bayes (k=50)', 'Elastic-Net (k=500)', 'XGBoost (k=500)']\n",
                "targets = list(TARGET_NAMES)\n",
                "x = np.arange(len(targets))\n",
                "width = 0.8 / len(models)\n",
                "colors = ['#7f8c8d', '#3498db', '#2ecc71', '#e67e22']\n",
                "\n",
                "fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))\n",
                "for idx, (metric, title) in enumerate([('auroc', 'Zero-Shot AUROC (95% CI)'), ('pr_auc', 'Zero-Shot PR-AUC / AP (95% CI)')]):\n",
                "    ax = axes[idx]\n",
                "    for m_i, (model, col) in enumerate(zip(models, colors)):\n",
                "        sub = plot_df[plot_df['model'] == model].set_index('target').loc[targets]\n",
                "        vals = sub[metric].values\n",
                "        lo = np.maximum(0.0, vals - sub[f'{metric}_ci_low'].values)\n",
                "        hi = np.maximum(0.0, sub[f'{metric}_ci_high'].values - vals)\n",
                "        ax.bar(x + (m_i - (len(models) - 1) / 2) * width, vals, width=width * 0.92, color=col, label=model, yerr=[lo, hi], capsize=2.5)\n",
                "    if metric == 'auroc':\n",
                "        ax.axhline(0.5, color='#444444', linestyle='--', lw=1)\n",
                "        ax.set_ylim(0.35, 1.0)\n",
                "    else:\n",
                "        prevs = plot_df[plot_df['model'] == models[0]].set_index('target').loc[targets]['prevalence'].values\n",
                "        for xi, pv in zip(x, prevs):\n",
                "            ax.plot([xi - 0.38, xi + 0.38], [pv, pv], color='#222222', linestyle=':', lw=1.2)\n",
                "        ax.set_ylim(0.0, 0.85)\n",
                "    ax.set_xticks(x)\n",
                "    ax.set_xticklabels([f\"{t}\\n(n={int(plot_df[plot_df['target']==t]['n_total'].iloc[0])})\" for t in targets])\n",
                "    ax.set_title(title, fontsize=11, fontweight='bold')\n",
                "    ax.legend(fontsize=8.5)\n",
                "plt.suptitle('Zero-Shot Transfer: MERGE-seq -> SPIDER-Seq (Per-Mouse Z-Scored)', fontsize=12.5, fontweight='bold', y=1.02)\n",
                "plt.tight_layout()\n",
                "plt.show()",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Within-IT Transfer & Gene-Level Biological Replication\n",
                "Finally, we evaluate within-`IT` zero-shot transfer (`AI`, `DMS`, `BLA`), compare against internal 3-mouse SPIDER-Seq LOAO upper bounds, and check directional concordance of the top 15 MERGE-seq TreeSHAP genes in SPIDER-Seq `IT` neurons.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "wit_df = pd.read_csv(tables_dir / 'spider_seq_within_it_transfer.csv')\n",
                "int_df = pd.read_csv(tables_dir / 'spider_seq_internal_loao.csv')\n",
                "conc_df = pd.read_csv(tables_dir / 'within_it_gene_concordance_spider_seq.csv')\n",
                "\n",
                "print('--- Within-IT Zero-Shot AUROC (MERGE-seq IT -> SPIDER-Seq IT) ---')\n",
                "display(wit_df.pivot(index=['model', 'scaling'], columns='target', values='auroc')[['AI', 'DMS', 'BLA', 'macro_avg']].round(3))\n",
                "print('--- Within-IT Zero-Shot PR-AUC (MERGE-seq IT -> SPIDER-Seq IT) ---')\n",
                "display(wit_df.pivot(index=['model', 'scaling'], columns='target', values='pr_auc')[['AI', 'DMS', 'BLA', 'macro_avg']].round(3))\n",
                "\n",
                "print('--- Internal SPIDER-Seq 3-Mouse LOAO Bounds (CP-I, BLA-I) ---')\n",
                "display(int_df.round(3))\n",
                "\n",
                "# Plot MERGE-seq vs SPIDER-Seq within-IT mean difference for top TreeSHAP genes\n",
                "fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))\n",
                "for idx, t in enumerate(['AI', 'DMS', 'BLA']):\n",
                "    sub = conc_df[conc_df['target'] == t]\n",
                "    cols = ['#2ecc71' if (c and p < 0.05) else ('#95a5a6' if c else '#e74c3c') for c, p in zip(sub['directional_concordance'], sub['spider_it_mwu_pval'])]\n",
                "    axes[idx].axhline(0, color='#666666', lw=0.8, ls='--')\n",
                "    axes[idx].axvline(0, color='#666666', lw=0.8, ls='--')\n",
                "    axes[idx].scatter(sub['merge_it_mean_diff'], sub['spider_it_mean_diff'], c=cols, s=55, alpha=0.85)\n",
                "    for _, r in sub.head(6).iterrows():\n",
                "        axes[idx].annotate(r['gene'], (r['merge_it_mean_diff'], r['spider_it_mean_diff']), fontsize=8, xytext=(3, 3), textcoords='offset points')\n",
                "    n_c = int(sub['directional_concordance'].sum())\n",
                "    n_s = int((sub['directional_concordance'] & (sub['spider_it_mwu_pval'] < 0.05)).sum())\n",
                "    axes[idx].set_title(f'{t}: {n_c}/15 Same Sign ({n_s}/15 p<0.05)', fontsize=10.5, fontweight='bold')\n",
                "    axes[idx].set_xlabel('MERGE-seq IT Mean Diff (Pos - Neg)')\n",
                "    if idx == 0:\n",
                "        axes[idx].set_ylabel('SPIDER-Seq IT Mean Diff (Pos - Neg)')\n",
                "plt.suptitle('Cross-Platform Directional Replication of Top 15 Within-IT TreeSHAP Genes', fontsize=12.5, fontweight='bold', y=1.02)\n",
                "plt.tight_layout()\n",
                "plt.show()\n",
                "\n",
                "display(conc_df[conc_df['directional_concordance'] & (conc_df['spider_it_mwu_pval'] < 0.05)][['target', 'rank', 'gene', 'merge_it_mean_diff', 'spider_it_mean_diff', 'spider_it_mwu_pval']].head(18))",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Key Conclusions Across Both Cohorts\n",
                "1. **Shared-Gene Models Generalize Across Labs & Chemistries:** `XGBoost` (`0.783` macro AUROC / `0.323` AP `log1p_10k`; `0.779` / `0.326` `per_mouse_zscore`) and `Elastic-Net` (`0.766` AUROC `per_mouse_zscore`) outperform Naive Bayes (`0.653` / `0.592`) and `CellType` on `AI`, `DMS`, and `BLA`.\n",
                "2. **Cell-Type Baseline Explains `LH` and Diagnoses `MD` Shift:** `LH` (`LHA-I`) transfers at `0.979` CellType AUROC (`PT`-dominated), while `MD` (`MD-I`) shifts from `L6 CT` in MERGE-seq to `L5 PT` in SPIDER-Seq `Adult1` (`author_valid_cell`), causing Naive Bayes to fall below chance (`0.390`) while XGBoost still recovers `0.790` AUROC.\n",
                "3. **Within-IT Biology Replicates Across Platforms:** Within `IT` neurons, `10/15` (`AI`), `10/15` (`DMS`), and `11/15` (`BLA`) top TreeSHAP genes replicate in the exact same direction in SPIDER-Seq (`11/15` at $p < 0.05$ for `BLA`, e.g., `Rab3b`, `Slc1a2`, `Rgs4`, `Satb1`, `Tesc`, `Wfs1`, `Pcdh19`).",
            ],
        },
    ]
    return _make_nb(cells)


def main() -> int:
    nb_dir = get_repo_root() / "notebooks"
    nb_dir.mkdir(exist_ok=True)

    for fname, builder in [
        ("02_nested_cv_models_and_cell_type_baselines.ipynb", build_notebook_02),
        ("03_spider_seq_external_validation.ipynb", build_notebook_03),
    ]:
        out = nb_dir / fname
        with open(out, "w", encoding="utf-8") as f:
            json.dump(builder(), f, indent=2)
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
