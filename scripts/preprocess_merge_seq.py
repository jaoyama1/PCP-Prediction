#!/usr/bin/env python3
"""CLI script to preprocess the MERGE-seq dataset for PCP-Prediction.

Executes quality control, metadata harmonization, multi-label target encoding,
animal-level batch tracking, and highly variable gene (HVG) selection.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from projpred.data.paths import get_processed_data_dir, get_raw_data_dir
from projpred.data.preprocessing import (
    TARGET_NAMES,
    load_raw_merge_seq,
    preprocess_merge_seq,
    save_processed_data,
)
from projpred.data.splits import get_leave_one_animal_out_splits

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("preprocess_merge_seq")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Preprocess MERGE-seq scRNA-seq and retrograde projection data."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Path to raw dataset directory containing pfc.projection.h5ad and metadata.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path where processed AnnData will be saved (.h5ad).",
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=3,
        help="Minimum number of cells expressing a gene for it to be retained (default: 3).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run preprocessing pipeline in memory without saving to disk.",
    )

    args = parser.parse_args()

    raw_dir = args.raw_dir or (get_raw_data_dir() / "merge_seq")
    output_path = args.output or (get_processed_data_dir() / "merge_seq_processed.h5ad")

    logger.info("==================================================")
    logger.info("PCP-Prediction: MERGE-seq Preprocessing Pipeline")
    logger.info("Raw directory: %s", raw_dir)
    logger.info("Target output: %s", output_path)
    logger.info("==================================================")

    try:
        adata_raw, meta_raw = load_raw_merge_seq(raw_dir)
    except FileNotFoundError as e:
        logger.error("Data loading failed: %s", e)
        return 1

    proc_adata = preprocess_merge_seq(adata_raw, meta_raw, min_cells=args.min_cells)

    # Log summary statistics
    logger.info("--------------------------------------------------")
    logger.info("Preprocessed AnnData Summary:")
    logger.info("Total cells: %d", proc_adata.n_obs)
    logger.info("Total genes: %d", proc_adata.n_vars)
    logger.info(
        "Animal cohorts (%d): %s", len(proc_adata.uns["animal_ids"]), proc_adata.uns["animal_ids"]
    )

    cell_counts = proc_adata.obs["animal_id"].value_counts()
    for animal, count in cell_counts.items():
        logger.info(
            "  Animal '%s': %d cells (%.1f%%)", animal, count, count / proc_adata.n_obs * 100
        )

    logger.info("--------------------------------------------------")
    logger.info("Multi-Label Target Distribution:")
    for target in TARGET_NAMES:
        col = f"target_{target}"
        pos = int(proc_adata.obs[col].sum())
        logger.info(
            "  Target '%s': %d positive cells (%.1f%%)", target, pos, pos / proc_adata.n_obs * 100
        )

    # Verify LOAO split compatibility
    logger.info("--------------------------------------------------")
    logger.info("Verifying Leave-One-Animal-Out Cross-Validation Splits:")
    splits = list(get_leave_one_animal_out_splits(proc_adata.obs["animal_id"]))
    logger.info("Generated %d cross-validation folds.", len(splits))
    for fold, (train_idx, test_idx) in enumerate(splits, 1):
        test_animal = proc_adata.obs["animal_id"].iloc[test_idx].unique()[0]
        logger.info(
            "  Fold %d: Train = %d cells, Test = %d cells (Held-out animal: %s)",
            fold,
            len(train_idx),
            len(test_idx),
            test_animal,
        )

    # Check top 10 HVGs
    if "is_paper_hvg_50" in proc_adata.var.columns:
        top_genes = list(
            proc_adata.var.sort_values(by="paper_vst_variance", ascending=False).index[:10]
        )
        logger.info("--------------------------------------------------")
        logger.info("Top 10 Paper HVGs: %s", ", ".join(top_genes))

    if args.dry_run:
        logger.info("[DRY RUN] Preprocessing succeeded. File was NOT saved to disk.")
        return 0

    save_processed_data(proc_adata, output_path)
    logger.info("MERGE-seq preprocessing completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
