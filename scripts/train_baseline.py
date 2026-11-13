#!/usr/bin/env python3
"""CLI script: reproduce the Xu et al. Naive Bayes baseline on MERGE-seq data.

Runs Leave-One-Animal-Out cross-validation with Gaussian Naive Bayes on the
top 50 paper HVGs, prints a results table, and saves metrics to disk.

Usage
-----
    python scripts/train_baseline.py
    python scripts/train_baseline.py --feature-set paper_hvg_50
    python scripts/train_baseline.py --feature-set paper_hvg_100 --threshold 0.3
    python scripts/train_baseline.py --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import scanpy as sc

# -- project imports --
from projpred.data.paths import get_processed_data_dir
from projpred.data.preprocessing import TARGET_NAMES, get_feature_matrix
from projpred.evaluation.cross_validation import run_loao_cross_validation
from projpred.models.baseline import MultiLabelGaussianNB

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_baseline")


# ---------------------------------------------------------------------------
# Reference benchmarks from Xu et al. (eLife 2024) Table / Fig. 5
# Marked UNVERIFIED — values taken from the paper's methods and results sections.
# ---------------------------------------------------------------------------
XU_ET_AL_REPORTED = {
    "AI": {"auroc": 0.74, "f1": 0.42},  # [UNVERIFIED - approximate from paper]
    "DMS": {"auroc": 0.76, "f1": 0.78},  # [UNVERIFIED]
    "BLA": {"auroc": 0.72, "f1": 0.06},  # [UNVERIFIED]
    "MD": {"auroc": 0.74, "f1": 0.35},  # [UNVERIFIED]
    "LH": {"auroc": 0.73, "f1": 0.20},  # [UNVERIFIED]
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce Naive Bayes baseline from Xu et al. (eLife 2024).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to processed AnnData (.h5ad). Defaults to data/processed/merge_seq_processed.h5ad",
    )
    parser.add_argument(
        "--feature-set",
        choices=["paper_hvg_50", "paper_hvg_100", "paper_hvg_500", "paper_hvg_2000", "scanpy_hvg"],
        default="paper_hvg_50",
        help="Feature set to extract. Use 'paper_hvg_50' for direct baseline reproduction.",
    )
    parser.add_argument(
        "--var-smoothing",
        type=float,
        default=1e-9,
        help="GaussianNB variance smoothing parameter.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold for binary predictions (F1, Precision, Recall).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for output CSV files. Defaults to results/tables/",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full pipeline but do not save any files to disk.",
    )
    return parser.parse_args()


def load_data(data_path: Path | None) -> sc.AnnData:
    """Load the processed AnnData, with a helpful error message if not found."""
    if data_path is None:
        data_path = get_processed_data_dir() / "merge_seq_processed.h5ad"

    if not data_path.exists():
        logger.error(
            "Processed dataset not found at: %s\n"
            "Please run: python scripts/preprocess_merge_seq.py",
            data_path,
        )
        sys.exit(1)

    logger.info("Loading processed AnnData from: %s", data_path)
    return sc.read_h5ad(data_path)


def print_data_summary(adata: sc.AnnData, target_names: tuple[str, ...]) -> None:
    """Log a concise overview of the loaded dataset."""
    logger.info("=" * 60)
    logger.info("Dataset Summary")
    logger.info("  Cells: %d  |  Genes: %d", adata.n_obs, adata.n_vars)
    animal_counts = adata.obs["animal_id"].value_counts().sort_index()
    logger.info("  Animals: %s", dict(animal_counts))
    logger.info("  Target label counts (positive):")
    for t in target_names:
        col = f"target_{t}"
        n_pos = int(adata.obs[col].sum())
        pct = 100 * n_pos / adata.n_obs
        logger.info("    %-6s: %4d / %d  (%.1f%%)", t, n_pos, adata.n_obs, pct)
    logger.info("=" * 60)


def print_comparison_table(
    mean_df: pd.DataFrame,
    oof_metrics_df: pd.DataFrame,
    reference: dict[str, dict[str, float]],
    target_names: tuple[str, ...],
) -> None:
    """Print a formatted side-by-side comparison with Xu et al. reported metrics."""
    header = (
        f"\n{'Target':<8} | "
        f"{'AUROC (mean±sd)':<20} {'AUROC ref':<12} | "
        f"{'F1 (mean±sd)':<20} {'F1 ref':<12} | "
        f"{'PR-AUC (mean±sd)':<22}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)

    for t in target_names:
        row = mean_df[mean_df["target"] == t].iloc[0]
        ref = reference.get(t, {})
        auroc_str = f"{row['auroc_mean']:.3f} ± {row['auroc_std']:.3f}"
        f1_str = f"{row['f1_mean']:.3f} ± {row['f1_std']:.3f}"
        prauc_str = f"{row['pr_auc_mean']:.3f} ± {row['pr_auc_std']:.3f}"
        ref_auroc = f"{ref.get('auroc', float('nan')):.3f} [UNV]"
        ref_f1 = f"{ref.get('f1', float('nan')):.3f} [UNV]"
        print(
            f"{t:<8} | {auroc_str:<20} {ref_auroc:<12} | "
            f"{f1_str:<20} {ref_f1:<12} | {prauc_str:<22}"
        )

    for agg in ["macro_avg", "micro_avg"]:
        row = mean_df[mean_df["target"] == agg].iloc[0]
        auroc_str = f"{row['auroc_mean']:.3f} ± {row['auroc_std']:.3f}"
        f1_str = f"{row['f1_mean']:.3f} ± {row['f1_std']:.3f}"
        prauc_str = f"{row['pr_auc_mean']:.3f} ± {row['pr_auc_std']:.3f}"
        print(f"{agg:<8} | {auroc_str:<20} {'—':<12} | {f1_str:<20} {'—':<12} | {prauc_str:<22}")

    print(sep)
    print("[UNV] = UNVERIFIED reference value from Xu et al. paper (approximate).\n")


def main() -> int:
    args = parse_args()

    # -------------------------------------------------------------------
    # 1. Load data
    # -------------------------------------------------------------------
    adata = load_data(args.data)
    print_data_summary(adata, TARGET_NAMES)

    # -------------------------------------------------------------------
    # 2. Extract feature matrix
    # -------------------------------------------------------------------
    logger.info("Extracting feature set: '%s'", args.feature_set)
    X, y, feature_names = get_feature_matrix(
        adata,
        feature_set=args.feature_set,
        layer="log1p",
    )
    logger.info(
        "Feature matrix: %d cells x %d features.  Labels: %d cells x %d targets.",
        X.shape[0],
        X.shape[1],
        y.shape[0],
        y.shape[1],
    )

    if X.shape[1] == 0:
        logger.error(
            "No features selected for feature_set='%s'. "
            "Check that is_paper_hvg_50 flags are populated in the processed AnnData.",
            args.feature_set,
        )
        return 1

    animal_ids = adata.obs["animal_id"].values

    # -------------------------------------------------------------------
    # 3. Run Leave-One-Animal-Out cross-validation
    # -------------------------------------------------------------------
    logger.info("Running LOAO cross-validation with GaussianNB...")
    cv_result = run_loao_cross_validation(
        X=X,
        y=y,
        animal_ids=animal_ids,
        model_factory=MultiLabelGaussianNB,
        target_names=list(TARGET_NAMES),
        model_name="GaussianNB",
        feature_set=args.feature_set,
        threshold=args.threshold,
        model_kwargs={"var_smoothing": args.var_smoothing},
    )

    # -------------------------------------------------------------------
    # 4. Print results
    # -------------------------------------------------------------------
    print_comparison_table(
        mean_df=cv_result.mean_metrics_df,
        oof_metrics_df=cv_result.oof_metrics.to_dataframe()
        if cv_result.oof_metrics
        else pd.DataFrame(),
        reference=XU_ET_AL_REPORTED,
        target_names=TARGET_NAMES,
    )

    # Also print OOF summary
    if cv_result.oof_metrics:
        print("Out-of-Fold Aggregate Metrics:")
        print(cv_result.oof_metrics.summary_string())

    # -------------------------------------------------------------------
    # 5. Save results
    # -------------------------------------------------------------------
    if args.dry_run:
        logger.info("--dry-run: skipping file output.")
        return 0

    output_dir = args.output_dir or (Path("results") / "tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Per-fold mean ± SD table
    cv_stem = f"baseline_naive_bayes_{args.feature_set}"
    mean_path = output_dir / f"{cv_stem}_mean_metrics.csv"
    cv_result.mean_metrics_df.to_csv(mean_path, index=False)
    logger.info("Saved fold-averaged metrics: %s", mean_path)

    # OOF metrics table
    if cv_result.oof_metrics:
        oof_path = output_dir / f"{cv_stem}_oof_metrics.csv"
        cv_result.oof_metrics.to_dataframe().to_csv(oof_path, index=False)
        logger.info("Saved OOF metrics: %s", oof_path)

    # Per-fold detailed metrics
    fold_rows = []
    for fr in cv_result.folds:
        fold_df = fr.metrics.to_dataframe()
        fold_df.insert(0, "held_out_animal", fr.held_out_animal)
        fold_df.insert(0, "fold", fr.fold_index)
        fold_rows.append(fold_df)
    fold_all = pd.concat(fold_rows, ignore_index=True)
    per_fold_path = output_dir / f"{cv_stem}_per_fold_metrics.csv"
    fold_all.to_csv(per_fold_path, index=False)
    logger.info("Saved per-fold metrics: %s", per_fold_path)

    logger.info("Baseline training complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
