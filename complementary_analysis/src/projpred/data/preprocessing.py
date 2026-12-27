"""Data preprocessing pipeline for single-cell RNA-seq projection datasets.

Handles quality control, metadata harmonization, multi-label target encoding,
animal-level batch tracking, and highly variable gene (HVG) selection.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

from projpred.data.paths import get_processed_data_dir, get_raw_data_dir

logger = logging.getLogger(__name__)

# Standard 5 forebrain projection targets for PCP-Prediction
TARGET_NAMES: tuple[str, ...] = ("AI", "DMS", "BLA", "MD", "LH")

# Projection pattern category index mapping from Xu et al. (Fig 5/6)
CATEGORY_TO_PATTERN: dict[int, str] = {
    0: "DMS+AI+MD+LH",
    1: "DMS+AI+MD",
    2: "DMS+LH",
    3: "DMS+MD",
    4: "DMS+AI",
    5: "LH",
    6: "BLA",
    7: "MD",
    8: "DMS",
    9: "AI",
}


def load_raw_merge_seq(
    raw_dir: Path | None = None,
) -> tuple[sc.AnnData, pd.DataFrame]:
    """Load raw MERGE-seq AnnData and projection metadata tables.

    Parameters
    ----------
    raw_dir : Path | None, default=None
        Path to raw data directory. If None, defaults to '<data_dir>/raw/merge_seq'.

    Returns
    -------
    adata : sc.AnnData
        The primary AnnData object from Xu et al. containing scaled expression and raw log-counts.
    meta : pd.DataFrame
        Detailed cell metadata containing validated retrograde projection labels.
    """
    if raw_dir is None:
        raw_dir = get_raw_data_dir() / "merge_seq"

    h5ad_path = raw_dir / "pfc.projection.h5ad"
    meta_path = raw_dir / "exn_meta_with_valid_projection.csv"

    if not h5ad_path.exists():
        raise FileNotFoundError(
            f"MERGE-seq AnnData not found at {h5ad_path}. "
            "Please run 'python scripts/download_data.py --dataset merge_seq --confirm' first."
        )
    if not meta_path.exists():
        raise FileNotFoundError(
            f"MERGE-seq metadata not found at {meta_path}. "
            "Please run 'python scripts/download_data.py --dataset merge_seq --confirm' first."
        )

    logger.info("Loading MERGE-seq AnnData from %s", h5ad_path)
    adata = sc.read_h5ad(h5ad_path)

    logger.info("Loading MERGE-seq metadata from %s", meta_path)
    meta = pd.read_csv(meta_path, index_col=0)

    return adata, meta


def preprocess_merge_seq(
    adata: sc.AnnData,
    meta: pd.DataFrame | None = None,
    min_cells: int = 3,
    target_names: Sequence[str] = TARGET_NAMES,
) -> sc.AnnData:
    """Preprocess MERGE-seq dataset for multi-label projection prediction.

    Performs the following steps:
    1. Extracts full-transcriptome log-normalized counts from `adata.raw`.
    2. Harmonizes cell barcodes and aligns metadata from `exn_meta_with_valid_projection.csv`.
    3. Encodes multi-label target indicators (0/1) for all 5 targets in `obs` and `obsm['targets']`.
    4. Harmonizes animal identifiers (`animal_id`) for strict Leave-One-Animal-Out cross-validation.
    5. Filters unexpressed / rarely expressed genes (`min_cells`).
    6. Annotates paper-reported HVGs (from Seurat VST) and computes Scanpy HVGs.
    7. Stores scaled variable gene expression in `obsm['X_scaled_hvg']` for baseline reference.

    Parameters
    ----------
    adata : sc.AnnData
        Input MERGE-seq AnnData object.
    meta : pd.DataFrame | None, default=None
        Supplemental metadata table. If None, expects metadata fields to already be in `adata.obs`.
    min_cells : int, default=3
        Minimum number of cells expressing a gene for it to be retained.
    target_names : Sequence[str], default=TARGET_NAMES
        Names of projection targets to encode.

    Returns
    -------
    sc.AnnData
        Preprocessed, fully annotated AnnData ready for ML model training and evaluation.
    """
    logger.info("Starting MERGE-seq preprocessing pipeline...")

    # Step 1: Extract full log-normalized counts from adata.raw if present
    if adata.raw is not None:
        logger.info(
            "Extracting full transcriptome from adata.raw (shape: %s)...",
            adata.raw.shape,
        )
        proc_adata = adata.raw.to_adata()
        # Keep track of paper-scaled variable features
        scaled_features = list(adata.var_names)
        scaled_matrix = adata.X.copy()
    else:
        logger.info("adata.raw not found; using adata.X directly (shape: %s)...", adata.shape)
        proc_adata = adata.copy()
        scaled_features = list(adata.var_names)
        scaled_matrix = adata.X.copy()

    # Step 2: Harmonize metadata
    # Clean existing column names first to prevent duplicate columns
    proc_adata.obs.columns = [c.replace(".", "_") for c in proc_adata.obs.columns]
    proc_adata.obs = proc_adata.obs.loc[:, ~proc_adata.obs.columns.duplicated()].copy()

    if meta is not None:
        # Align metadata to cell barcodes in proc_adata
        common_cells = [c for c in proc_adata.obs_names if c in meta.index]
        if len(common_cells) < len(proc_adata):
            logger.warning(
                "Only %d of %d cells found in metadata table; subsetting.",
                len(common_cells),
                len(proc_adata),
            )
            proc_adata = proc_adata[common_cells].copy()
            if isinstance(scaled_matrix, np.ndarray):
                scaled_matrix = scaled_matrix[[adata.obs_names.get_loc(c) for c in common_cells]]

        sub_meta = meta.loc[proc_adata.obs_names]
        for col in sub_meta.columns:
            clean_col = col.replace(".", "_")
            proc_adata.obs[clean_col] = sub_meta[col].values

        # Ensure no duplicate columns
        proc_adata.obs = proc_adata.obs.loc[:, ~proc_adata.obs.columns.duplicated()].copy()

    # Step 3: Animal ID and experimental batch harmonization
    # In MERGE-seq: 'sample' contains 'pfc_1', 'pfc_2', 'pfc_3', 'pfc_4'
    if "sample" in proc_adata.obs.columns:
        proc_adata.obs["animal_id"] = proc_adata.obs["sample"].astype(str)
    elif "orig_ident" in proc_adata.obs.columns:
        proc_adata.obs["animal_id"] = proc_adata.obs["orig_ident"].astype(str)
    else:
        raise ValueError("Could not find 'sample' or 'orig_ident' column for animal IDs.")

    # Sorting condition: 'unsort' (mice 1-3) vs 'sort' (pooled mice 4-6)
    if "facs" in proc_adata.obs.columns:
        proc_adata.obs["sort_status"] = proc_adata.obs["facs"].astype(str)
    else:
        proc_adata.obs["sort_status"] = "unknown"

    # Step 4: Multi-label target encoding
    target_matrix = np.zeros((proc_adata.n_obs, len(target_names)), dtype=np.int32)

    # Derive projection pattern string
    if "binary" in proc_adata.obs.columns:
        # Check if binary contains integer codes (0-9) or strings
        sample_val = proc_adata.obs["binary"].iloc[0]
        try:
            int(sample_val)
            proc_adata.obs["projection_pattern"] = (
                proc_adata.obs["binary"].astype(int).map(CATEGORY_TO_PATTERN)
            )
        except (ValueError, TypeError):
            proc_adata.obs["projection_pattern"] = proc_adata.obs["binary"].astype(str)
    else:
        proc_adata.obs["projection_pattern"] = "unknown"

    for idx, target in enumerate(target_names):
        col_name = f"target_{target}"
        valid_col = f"{target}_valid"

        if valid_col in proc_adata.obs.columns:
            # Positive if matches '<target>_valid' or is non-zero
            is_pos = (proc_adata.obs[valid_col] == f"{target}_valid").astype(np.int32)
        elif "projection_pattern" in proc_adata.obs.columns:
            is_pos = (
                proc_adata.obs["projection_pattern"].str.contains(target, regex=False)
            ).astype(np.int32)
        else:
            raise ValueError(f"Unable to resolve projection target column for '{target}'.")

        proc_adata.obs[col_name] = is_pos.values
        target_matrix[:, idx] = is_pos.values

    proc_adata.obsm["targets"] = target_matrix
    proc_adata.uns["target_names"] = list(target_names)

    # Step 5: Filter genes with fewer than min_cells expressing
    logger.info("Filtering genes expressed in fewer than %d cells...", min_cells)
    if sparse.issparse(proc_adata.X):
        n_cells_per_gene = np.diff(proc_adata.X.tocsc().indptr)
    else:
        n_cells_per_gene = np.sum(proc_adata.X > 0, axis=0)

    gene_mask = n_cells_per_gene >= min_cells
    n_retained = int(np.sum(gene_mask))
    n_dropped = proc_adata.n_vars - n_retained
    logger.info("Retained %d genes (dropped %d rarely expressed genes).", n_retained, n_dropped)
    proc_adata = proc_adata[:, gene_mask].copy()

    # Step 6: Highly Variable Gene (HVG) annotations
    # A) Paper Seurat VST variable features
    if "vst.variance.standardized" in adata.var.columns:
        common_var = proc_adata.var_names.intersection(adata.var_names)
        paper_vst_series = pd.Series(index=proc_adata.var_names, dtype=float)
        paper_vst_series.loc[common_var] = adata.var.loc[
            common_var, "vst.variance.standardized"
        ].values
        proc_adata.var["paper_vst_variance"] = paper_vst_series.fillna(0.0).values

        # Rank only measured variable features (break ties deterministically with method='first')
        has_vst = paper_vst_series.notna() & (paper_vst_series > 0)
        rank_series = pd.Series(999999, index=proc_adata.var_names, dtype=int)
        if has_vst.any():
            rank_series.loc[has_vst] = (
                paper_vst_series.loc[has_vst].rank(ascending=False, method="first").astype(int)
            )

        proc_adata.var["paper_hvg_rank"] = rank_series.values
        proc_adata.var["is_paper_hvg_50"] = has_vst & (proc_adata.var["paper_hvg_rank"] <= 50)
        proc_adata.var["is_paper_hvg_100"] = has_vst & (proc_adata.var["paper_hvg_rank"] <= 100)
        proc_adata.var["is_paper_hvg_500"] = has_vst & (proc_adata.var["paper_hvg_rank"] <= 500)
        proc_adata.var["is_paper_hvg_2000"] = has_vst & (proc_adata.var["paper_hvg_rank"] <= 2000)
    else:
        proc_adata.var["paper_vst_variance"] = 0.0
        proc_adata.var["paper_hvg_rank"] = 0
        proc_adata.var["is_paper_hvg_50"] = False
        proc_adata.var["is_paper_hvg_100"] = False
        proc_adata.var["is_paper_hvg_500"] = False
        proc_adata.var["is_paper_hvg_2000"] = False

    # B) Standard Scanpy HVG detection on log-normalized data
    try:
        sc.pp.highly_variable_genes(
            proc_adata,
            flavor="seurat",
            n_top_genes=min(2000, proc_adata.n_vars),
            subset=False,
        )
    except Exception as e:
        logger.warning("Scanpy HVG calculation skipped due to: %s", e)
        proc_adata.var["highly_variable"] = proc_adata.var["is_paper_hvg_2000"]

    # Step 7: Store scaled variable features for baseline reference
    if isinstance(scaled_matrix, np.ndarray) and len(scaled_features) == scaled_matrix.shape[1]:
        proc_adata.uns["scaled_hvg_names"] = list(scaled_features)
        proc_adata.obsm["X_scaled_hvg"] = scaled_matrix

    # Unify layers: store exact log-counts in layer 'log1p'
    proc_adata.layers["log1p"] = proc_adata.X.copy()

    # Dataset metadata in uns
    proc_adata.uns["dataset_name"] = "merge_seq"
    proc_adata.uns["animal_ids"] = sorted(list(proc_adata.obs["animal_id"].unique()))

    logger.info(
        "Preprocessing complete. AnnData shape: %s cells x %s genes across %d animal cohorts.",
        proc_adata.n_obs,
        proc_adata.n_vars,
        len(proc_adata.uns["animal_ids"]),
    )
    return proc_adata


def get_feature_matrix(
    adata: sc.AnnData,
    feature_set: str | Sequence[str] = "paper_hvg_50",
    layer: str | None = None,
    return_sparse: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract feature matrix X, target matrix y, and gene names for model training.

    Parameters
    ----------
    adata : sc.AnnData
        Preprocessed AnnData object.
    feature_set : str | Sequence[str], default='paper_hvg_50'
        Feature selection method or explicit list of gene symbols.
        Options:
        - 'paper_hvg_50': Top 50 HVGs from Xu et al. (baseline reproduction).
        - 'paper_hvg_100': Top 100 HVGs from Xu et al.
        - 'paper_hvg_500': Top 500 HVGs from Xu et al.
        - 'paper_hvg_2000': Top 2000 HVGs from Xu et al.
        - 'scanpy_hvg': Genes flagged as highly_variable by Scanpy.
        - 'all': All genes in adata.
        - Sequence[str]: Explicit list of gene names.
    layer : str | None, default=None
        Layer to extract expression values from. If None, uses `adata.X`.
    return_sparse : bool, default=False
        If True, returns X as a scipy sparse matrix instead of a dense numpy array.

    Returns
    -------
    X : np.ndarray | sparse.spmatrix
        Feature matrix of shape (n_cells, n_features).
    y : np.ndarray
        Multi-label target matrix of shape (n_cells, 5).
    feature_names : list[str]
        List of gene names corresponding to columns of X.
    """
    if "targets" not in adata.obsm:
        raise ValueError("adata.obsm['targets'] not found. Run preprocess_merge_seq first.")
    y = np.asarray(adata.obsm["targets"])

    if isinstance(feature_set, str):
        if feature_set == "paper_hvg_50":
            if "is_paper_hvg_50" not in adata.var.columns:
                raise ValueError("is_paper_hvg_50 flag not found in adata.var.")
            gene_mask = adata.var["is_paper_hvg_50"].values
            feature_names = list(adata.var_names[gene_mask])
        elif feature_set == "paper_hvg_100":
            gene_mask = adata.var["is_paper_hvg_100"].values
            feature_names = list(adata.var_names[gene_mask])
        elif feature_set == "paper_hvg_500":
            gene_mask = adata.var["is_paper_hvg_500"].values
            feature_names = list(adata.var_names[gene_mask])
        elif feature_set == "paper_hvg_2000":
            gene_mask = adata.var["is_paper_hvg_2000"].values
            feature_names = list(adata.var_names[gene_mask])
        elif feature_set == "scanpy_hvg":
            if "highly_variable" not in adata.var.columns:
                raise ValueError("highly_variable flag not found in adata.var.")
            gene_mask = adata.var["highly_variable"].values
            feature_names = list(adata.var_names[gene_mask])
        elif feature_set == "all":
            gene_mask = np.ones(adata.n_vars, dtype=bool)
            feature_names = list(adata.var_names)
        else:
            raise ValueError(f"Unknown feature_set preset: '{feature_set}'.")
    else:
        # Explicit list of gene names
        requested_genes = list(feature_set)
        available_genes = set(adata.var_names)
        missing = [g for g in requested_genes if g not in available_genes]
        if missing:
            logger.warning("Genes not found in dataset: %s", missing[:5])
        valid_genes = [g for g in requested_genes if g in available_genes]
        if not valid_genes:
            raise ValueError("None of the requested genes are present in the dataset.")
        gene_mask = adata.var_names.isin(valid_genes)
        feature_names = list(adata.var_names[gene_mask])

    source_mat = adata.layers[layer] if layer is not None else adata.X
    X_sub = source_mat[:, gene_mask]

    if return_sparse:
        X = sparse.csr_matrix(X_sub)
    else:
        X = X_sub.toarray() if sparse.issparse(X_sub) else np.asarray(X_sub)

    return X, y, feature_names


def save_processed_data(
    adata: sc.AnnData,
    output_path: Path | None = None,
) -> Path:
    """Save preprocessed AnnData to disk.

    Parameters
    ----------
    adata : sc.AnnData
        Preprocessed AnnData object.
    output_path : Path | None, default=None
        Target output file path. Defaults to '<data_dir>/processed/merge_seq_processed.h5ad'.

    Returns
    -------
    Path
        Absolute path to the saved file.
    """
    if output_path is None:
        output_dir = get_processed_data_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "merge_seq_processed.h5ad"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Saving preprocessed AnnData to %s", output_path)
    adata.write_h5ad(output_path)
    logger.info(
        "Successfully wrote %d cells x %d genes to %s", adata.n_obs, adata.n_vars, output_path
    )
    return output_path


def filter_nonbiological_genes(
    gene_names: Sequence[str],
    exclude_mt: bool = True,
    exclude_hemoglobin: bool = True,
    exclude_viral_barcodes: bool = True,
    extra_prefixes: Sequence[str] = (),
) -> list[str]:
    """Filter nonbiological and technical genes from a gene list.

    Parameters
    ----------
    gene_names : Sequence[str]
        Input gene symbol list.
    exclude_mt : bool, default=True
        Exclude mitochondrial genes (case-insensitive ``mt-`` prefix).
    exclude_hemoglobin : bool, default=True
        Exclude hemoglobin genes (``Hba-``, ``Hbb-``, ``Hbq-``, ``Hbz-``, ``Hbg-``, ``Hbe-``).
    exclude_viral_barcodes : bool, default=True
        Exclude viral/reporter/barcode tokens (``egfp``, ``gfp``, ``cre``, ``wpre``,
        ``mcherry``, ``tdtomato``, ``barcode``, ``AAV``).
    extra_prefixes : Sequence[str], default=()
        Additional case-insensitive prefixes to exclude.

    Returns
    -------
    list[str]
        Retained gene symbols preserving original order.
    """
    hb_prefixes = ("hba-", "hbb-", "hbq-", "hbz-", "hbg-", "hbe-", "hba", "hbb")
    viral_tokens = ("egfp", "gfp", "mcherry", "tdtomato", "wpre", "barcode", "aav", "cre-")
    extra_lower = tuple(p.lower() for p in extra_prefixes)

    retained: list[str] = []
    for g in gene_names:
        g_str = str(g)
        g_low = g_str.lower()
        if exclude_mt and g_low.startswith("mt-"):
            continue
        if exclude_hemoglobin and (
            g_low.startswith(hb_prefixes[:6]) or g_low in {"hba1", "hba2", "hbb"}
        ):
            continue
        if exclude_viral_barcodes and (
            g_low in {"egfp", "gfp", "cre", "wpre", "mcherry", "tdtomato"}
            or any(tok in g_low for tok in viral_tokens)
        ):
            continue
        if extra_lower and g_low.startswith(extra_lower):
            continue
        retained.append(g_str)

    return retained
