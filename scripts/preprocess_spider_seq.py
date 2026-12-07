#!/usr/bin/env python3
"""Convert SPIDER-Seq Adult.Ex.rds into a fast, harmonized AnnData (.h5ad).

Reads data/raw/spider_seq/Adult.Ex.rds via rdata, reconstructs sparse CSR
matrices for `counts` and `data` (Seurat log1p CP10k), maps overlapping targets
to MERGE-seq names (`AI` <- `AId-I`, `DMS` <- `CP-I`, `BLA` <- `BLA-I`,
`MD` <- `MD-I`, `LH` <- `LHA-I`), and records per-mouse injection validity masks.
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import rdata
from scipy import sparse

from projpred.data.paths import get_processed_data_dir, get_raw_data_dir

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("preprocess_spider_seq")

MERGE_TO_SPIDER_TARGET: dict[str, str] = {
    "AI": "AId-I",
    "DMS": "CP-I",
    "BLA": "BLA-I",
    "MD": "MD-I",
    "LH": "LHA-I",
}


def _dgc_to_csr_cells_by_genes(mat: object) -> tuple[sparse.csr_matrix, list[str], list[str]]:
    """Convert an R dgCMatrix (genes x cells) from rdata to scipy CSR (cells x genes)."""
    shape = tuple(int(v) for v in mat.Dim)  # (n_genes, n_cells)
    csc = sparse.csc_matrix(
        (
            np.asarray(mat.x, dtype=np.float32),
            np.asarray(mat.i, dtype=np.int32),
            np.asarray(mat.p, dtype=np.int32),
        ),
        shape=shape,
    )
    csr_cells_x_genes = csc.T.tocsr()
    gene_names = [str(g) for g in mat.Dimnames[0]]
    cell_names = [str(c) for c in mat.Dimnames[1]]
    return csr_cells_x_genes, gene_names, cell_names


def convert_adult_ex_rds(rds_path: Path, out_path: Path) -> ad.AnnData:
    """Parse Adult.Ex.rds and save a clean AnnData file."""
    logger.info("Parsing %s (%.1f MB)...", rds_path.name, rds_path.stat().st_size / (1024 * 1024))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj = rdata.conversion.convert(rdata.parser.parse_file(rds_path))

    meta: pd.DataFrame = getattr(obj, "meta.data").copy()
    rna = obj.assays["RNA"]

    X_data, genes, cells = _dgc_to_csr_cells_by_genes(rna.data)
    X_counts, genes_c, cells_c = _dgc_to_csr_cells_by_genes(rna.counts)
    if genes != genes_c or cells != cells_c:
        raise ValueError("Mismatch between RNA.data and RNA.counts dimensions/names.")

    # Align metadata rows cleanly to matrix cell order
    meta.index = meta.index.astype(str)
    meta = meta.loc[cells].copy()

    # Convert categorical/numpy string columns to standard Python strings for h5ad compatibility
    for col in meta.columns:
        if meta[col].dtype == object or str(meta[col].dtype) == "category":
            meta[col] = meta[col].astype(str)

    meta["animal_id"] = meta["sample"].astype(str)

    # Map broad cell class to match MERGE-seq CellType baseline: IT / ET_PT / CT / NP
    ex_map = {"IT": "IT", "PT": "ET_PT", "CT": "CT", "NP": "NP"}
    meta["broad_class"] = meta["Ex_subtype"].astype(str).map(ex_map).fillna("Other")

    # Binary target columns (>0) and per-mouse injection validity masks
    # A target is treated as injected in a mouse iff that mouse has >0 positive cells for it.
    for merge_t, spider_t in MERGE_TO_SPIDER_TARGET.items():
        raw_vals = pd.to_numeric(meta[spider_t], errors="coerce").fillna(0.0)
        meta[f"score_{merge_t}"] = raw_vals.astype(np.float32)
        meta[f"target_{merge_t}"] = (raw_vals > 0).astype(np.int8)

        injected_mice = (
            meta.groupby("animal_id")[f"target_{merge_t}"].sum().loc[lambda s: s > 0].index.tolist()
        )
        meta[f"injected_{merge_t}"] = meta["animal_id"].isin(injected_mice)
        logger.info(
            "  Target %s (%s): %d positives; injected mice=%s",
            merge_t,
            spider_t,
            int(meta[f"target_{merge_t}"].sum()),
            injected_mice,
        )

    # Author-curated filter from SPIDER-Seq Figure1.R / Figure2.R:
    # exclude Adult2/Adult3 barcoded PT cells and any barcoded CT/NP cells
    bc_num = pd.to_numeric(meta["BC_num"], errors="coerce").fillna(0)
    is_adult23_pt_bc = (
        meta["animal_id"].isin(["Adult2", "Adult3"])
        & (meta["Ex_subtype"].astype(str) == "PT")
        & (bc_num > 0)
    )
    is_ct_np_bc = meta["Ex_subtype"].astype(str).isin(["CT", "NP"]) & (bc_num > 0)
    meta["author_valid_cell"] = ~(is_adult23_pt_bc | is_ct_np_bc)

    adata = ad.AnnData(
        X=X_data,
        obs=meta,
        var=pd.DataFrame(index=pd.Index(genes, name="gene")),
    )
    adata.layers["log1p_10k"] = X_data.copy()
    adata.layers["counts"] = X_counts
    adata.uns["dataset_name"] = "spider_seq_adult_ex"
    adata.uns["target_mapping"] = MERGE_TO_SPIDER_TARGET

    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path)
    logger.info(
        "Saved processed SPIDER-Seq AnnData to %s (%d x %d)", out_path, adata.n_obs, adata.n_vars
    )
    return adata


def main() -> int:
    rds_path = get_raw_data_dir() / "spider_seq" / "Adult.Ex.rds"
    if not rds_path.exists():
        logger.error("Adult.Ex.rds not found at %s", rds_path)
        return 1
    out_path = get_processed_data_dir() / "spider_seq_adult_ex.h5ad"
    convert_adult_ex_rds(rds_path, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
