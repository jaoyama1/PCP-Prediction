#!/usr/bin/env python3
"""Inspect SPIDER-Seq RDS objects (Adult.Ex.rds & sp.PFC.rds) and compare with MERGE-seq.

Extracts summary statistics without printing large matrices:
1. Cell counts, mouse cohorts (`sample` / `orig.ident`), excitatory subtypes.
2. Gene universe and overlap with MERGE-seq (`merge_seq_processed.h5ad`) and paper HVGs.
3. Per-mouse positive cell counts across all 24 projection barcodes.
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import pandas as pd
import rdata
import scanpy as sc

from projpred.data.paths import get_processed_data_dir, get_raw_data_dir, get_results_dir

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("inspect_spider_seq")

SPIDER_BARCODES_24 = [
    "VIS-I",
    "SSp-I",
    "CP-I",
    "AUD-I",
    "RSP-I",
    "BLA-I",
    "ACB-I",
    "ENTl-I",
    "AId-I",
    "ECT-I",
    "ACB-C",
    "PL-C",
    "ECT-C",
    "ENTl-C",
    "BLA-C",
    "CP-C",
    "AId-C",
    "RSP-C",
    "MD-I",
    "RE-I",
    "DR-I",
    "VTA-I",
    "LHA-I",
    "SC-I",
]


def _extract_gene_names_from_assay(rna_assay: object) -> list[str]:
    """Extract gene names from a Seurat RNA assay converted via rdata."""
    for slot_name in ["data", "counts"]:
        mat = getattr(rna_assay, slot_name, None)
        if mat is not None and hasattr(mat, "Dimnames"):
            dn = mat.Dimnames
            if dn is not None and len(dn) >= 1 and dn[0] is not None:
                return [str(g) for g in dn[0]]
    mf = getattr(rna_assay, "meta.features", None)
    if isinstance(mf, pd.DataFrame) and len(mf.index) > 0:
        return [str(g) for g in mf.index]
    return []


def inspect_rds(rds_path: Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Parse a Seurat .rds file and return (meta_data, gene_names, assay_names)."""
    logger.info("Parsing %s (%.1f MB)...", rds_path.name, rds_path.stat().st_size / (1024 * 1024))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = rdata.parser.parse_file(rds_path)
        obj = rdata.conversion.convert(parsed)

    meta = getattr(obj, "meta.data")
    assays = getattr(obj, "assays", {})
    assay_names = [str(k) for k in assays.keys()]
    rna_key = next((k for k in assays.keys() if str(k) == "RNA"), list(assays.keys())[0])
    genes = _extract_gene_names_from_assay(assays[rna_key])
    logger.info(
        "  %s: %d cells, %d metadata cols, %d genes (assays=%s)",
        rds_path.name,
        meta.shape[0],
        meta.shape[1],
        len(genes),
        assay_names,
    )
    return meta, genes, assay_names


def main() -> int:
    raw_spider = get_raw_data_dir() / "spider_seq"
    tables_dir = get_results_dir() / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    merge_path = get_processed_data_dir() / "merge_seq_processed.h5ad"
    merge_adata = sc.read_h5ad(merge_path, backed="r")
    merge_genes = set(map(str, merge_adata.var_names))
    merge_hvg50 = set(map(str, merge_adata.var_names[merge_adata.var["is_paper_hvg_50"].values]))
    merge_hvg500 = set(map(str, merge_adata.var_names[merge_adata.var["is_paper_hvg_500"].values]))
    merge_hvg2000 = set(
        map(str, merge_adata.var_names[merge_adata.var["is_paper_hvg_2000"].values])
    )

    overlap_rows: list[dict[str, object]] = []

    for fname in ["sp.PFC.rds", "Adult.Ex.rds"]:
        fpath = raw_spider / fname
        if not fpath.exists():
            logger.warning("Missing %s — skipping.", fpath)
            continue

        meta, genes, assays = inspect_rds(fpath)
        gset = set(genes)
        gset_lower = {g.lower() for g in gset}

        exact_overlap = len(merge_genes & gset)
        ci_overlap = sum(1 for g in merge_genes if g.lower() in gset_lower)
        overlap_rows.append(
            {
                "dataset_file": fname,
                "n_cells": int(meta.shape[0]),
                "n_genes": len(genes),
                "merge_seq_genes": len(merge_genes),
                "exact_shared_genes": exact_overlap,
                "case_insensitive_shared_genes": ci_overlap,
                "shared_paper_hvg_50": len(merge_hvg50 & gset),
                "shared_paper_hvg_500": len(merge_hvg500 & gset),
                "shared_paper_hvg_2000": len(merge_hvg2000 & gset),
                "assays": ",".join(assays),
            }
        )

        # Inspect metadata & per-mouse target positivity for Adult.Ex.rds
        if fname == "Adult.Ex.rds":
            sample_col = "sample" if "sample" in meta.columns else "orig.ident"
            subtype_col = "Ex_subtype" if "Ex_subtype" in meta.columns else "SubType_Layer"
            logger.info("  Adult.Ex.rds columns (%d): %s", len(meta.columns), list(meta.columns))
            logger.info("  Sample counts: %s", meta[sample_col].value_counts().to_dict())
            if subtype_col in meta.columns:
                logger.info("  Subtype counts: %s", meta[subtype_col].value_counts().to_dict())

            present_barcodes = [b for b in SPIDER_BARCODES_24 if b in meta.columns]
            logger.info(
                "  Present SPIDER barcodes (%d/24): %s", len(present_barcodes), present_barcodes
            )

            target_rows: list[dict[str, object]] = []
            samples = sorted(meta[sample_col].astype(str).unique())
            for bc in present_barcodes:
                vals = pd.to_numeric(meta[bc], errors="coerce").fillna(0)
                row: dict[str, object] = {
                    "target": bc,
                    "total_pos_gt0": int((vals > 0).sum()),
                    "total_cells": int(len(vals)),
                }
                for s in samples:
                    smask = meta[sample_col].astype(str) == s
                    svals = vals[smask]
                    row[f"{s}_pos_gt0"] = int((svals > 0).sum())
                    row[f"{s}_n"] = int(smask.sum())
                    if "Ex_subtype" in meta.columns:
                        it_mask = smask & (meta["Ex_subtype"].astype(str) == "IT")
                        pt_mask = smask & (meta["Ex_subtype"].astype(str) == "PT")
                        row[f"{s}_IT_pos"] = int((vals[it_mask] > 0).sum())
                        row[f"{s}_PT_pos"] = int((vals[pt_mask] > 0).sum())
                target_rows.append(row)

            target_df = pd.DataFrame(target_rows)
            target_out = tables_dir / "spider_seq_adult_ex_target_counts.csv"
            target_df.to_csv(target_out, index=False)
            logger.info("  Saved per-mouse target summary to %s", target_out)

    overlap_df = pd.DataFrame(overlap_rows)
    overlap_out = tables_dir / "spider_seq_gene_overlap.csv"
    overlap_df.to_csv(overlap_out, index=False)
    logger.info("Saved gene overlap summary to %s", overlap_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
