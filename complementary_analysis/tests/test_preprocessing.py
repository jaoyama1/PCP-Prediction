"""Tests for MERGE-seq preprocessing pipeline and feature extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse

from projpred.data.paths import get_raw_data_dir
from projpred.data.preprocessing import (
    TARGET_NAMES,
    get_feature_matrix,
    load_raw_merge_seq,
    preprocess_merge_seq,
)
from projpred.data.splits import get_leave_one_animal_out_splits


@pytest.fixture
def mock_anndata_and_meta() -> tuple[sc.AnnData, pd.DataFrame]:
    """Create a small mock AnnData and metadata table mimicking MERGE-seq."""
    n_cells = 40
    n_genes = 60
    rng = np.random.default_rng(42)

    # 4 animals, 10 cells each
    animals = [f"pfc_{i}" for i in range(1, 5) for _ in range(10)]
    cell_names = [f"cell_{i:03d}" for i in range(n_cells)]
    gene_names = [f"Gene_{i:03d}" for i in range(n_genes)]

    # Mock count matrix
    counts = rng.poisson(lam=2.0, size=(n_cells, n_genes)).astype(np.float32)
    # Add a gene expressed in only 1 cell to test min_cells filtering
    counts[:, 0] = 0
    counts[0, 0] = 5.0

    raw_adata = sc.AnnData(
        X=sparse.csr_matrix(counts),
        obs=pd.DataFrame(index=cell_names),
        var=pd.DataFrame(index=gene_names),
    )

    # Scaled variable genes (mock 30 genes)
    var_subset = gene_names[:30]
    scaled_x = rng.standard_normal((n_cells, 30))
    adata = sc.AnnData(
        X=scaled_x,
        obs=pd.DataFrame(
            {
                "orig.ident": animals,
                "sample": animals,
                "facs": ["unsort"] * 30 + ["sort"] * 10,
                "binary": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 4,
            },
            index=cell_names,
        ),
        var=pd.DataFrame(
            {
                "vst.mean": rng.uniform(0.1, 5.0, 30),
                "vst.variance.standardized": np.linspace(15.0, 1.0, 30),
            },
            index=var_subset,
        ),
        raw=raw_adata,
    )

    # Supplemental metadata
    meta = pd.DataFrame(
        {
            "sample": animals,
            "orig_ident": animals,
            "facs": ["unsort"] * 30 + ["sort"] * 10,
            "AI_valid": ["AI_valid" if i % 3 == 0 else "Others" for i in range(n_cells)],
            "DMS_valid": ["DMS_valid" if i % 2 == 0 else "Others" for i in range(n_cells)],
            "BLA_valid": ["BLA_valid" if i % 10 == 0 else "Others" for i in range(n_cells)],
            "MD_valid": ["MD_valid" if i % 4 == 0 else "Others" for i in range(n_cells)],
            "LH_valid": ["LH_valid" if i % 5 == 0 else "Others" for i in range(n_cells)],
            "cluster": ["L2/3-Cux2"] * n_cells,
        },
        index=cell_names,
    )

    return adata, meta


def test_preprocess_merge_seq_mock(mock_anndata_and_meta):
    """Test full preprocessing pipeline logic on mock dataset."""
    adata, meta = mock_anndata_and_meta
    proc = preprocess_merge_seq(adata, meta, min_cells=3)

    # Verify cell count preserved
    assert proc.n_obs == 40

    # Verify min_cells filtering removed Gene_000 (only expressed in 1 cell)
    assert "Gene_000" not in proc.var_names
    assert proc.n_vars == 59  # 60 - 1

    # Verify animal_id extracted and clean
    assert "animal_id" in proc.obs.columns
    assert sorted(proc.obs["animal_id"].unique()) == ["pfc_1", "pfc_2", "pfc_3", "pfc_4"]
    assert len(proc.uns["animal_ids"]) == 4

    # Verify target columns
    for target in TARGET_NAMES:
        col = f"target_{target}"
        assert col in proc.obs.columns
        assert set(proc.obs[col].unique()).issubset({0, 1})

    # Verify multi-label target matrix obsm['targets']
    assert "targets" in proc.obsm
    assert proc.obsm["targets"].shape == (40, 5)
    assert proc.obsm["targets"].dtype == np.int32
    assert not np.isnan(proc.obsm["targets"]).any()

    # Verify paper HVG annotations
    assert "is_paper_hvg_50" in proc.var.columns
    assert "paper_hvg_rank" in proc.var.columns
    assert "paper_vst_variance" in proc.var.columns

    # Verify layers
    assert "log1p" in proc.layers


def test_get_feature_matrix_presets(mock_anndata_and_meta):
    """Test extracting feature matrices with various presets and options."""
    adata, meta = mock_anndata_and_meta
    proc = preprocess_merge_seq(adata, meta, min_cells=3)

    # Top 50 paper HVGs (or min with available genes)
    X, y, genes = get_feature_matrix(proc, feature_set="paper_hvg_50")
    assert X.shape[0] == 40
    assert y.shape == (40, 5)
    assert len(genes) == X.shape[1]
    assert len(genes) <= 50
    assert isinstance(X, np.ndarray)

    # All genes
    X_all, y_all, genes_all = get_feature_matrix(proc, feature_set="all")
    assert X_all.shape == (40, 59)
    assert np.array_equal(y, y_all)

    # Sparse matrix option
    X_sparse, _, _ = get_feature_matrix(proc, feature_set="all", return_sparse=True)
    assert sparse.issparse(X_sparse)

    # Custom gene list
    custom_genes = [genes_all[0], genes_all[1]]
    X_custom, _, genes_custom = get_feature_matrix(proc, feature_set=custom_genes)
    assert X_custom.shape == (40, 2)
    assert genes_custom == custom_genes


def test_get_feature_matrix_invalid():
    """Test error handling in feature matrix extraction."""
    dummy_adata = sc.AnnData(X=np.zeros((10, 5)))
    with pytest.raises(ValueError, match="adata.obsm.*targets.* not found"):
        get_feature_matrix(dummy_adata)


def test_leave_one_animal_out_on_preprocessed(mock_anndata_and_meta):
    """Verify that Leave-One-Animal-Out splitting integrates seamlessly with preprocessed adata."""
    adata, meta = mock_anndata_and_meta
    proc = preprocess_merge_seq(adata, meta)

    splits = list(get_leave_one_animal_out_splits(proc.obs["animal_id"]))
    assert len(splits) == 4

    for _fold, (train_idx, test_idx) in enumerate(splits):
        train_animals = set(proc.obs["animal_id"].iloc[train_idx])
        test_animals = set(proc.obs["animal_id"].iloc[test_idx])

        # Strict leakage guard
        assert len(train_animals.intersection(test_animals)) == 0
        assert len(test_animals) == 1
        assert len(train_idx) + len(test_idx) == 40


@pytest.mark.skipif(
    not (get_raw_data_dir() / "merge_seq" / "pfc.projection.h5ad").exists(),
    reason="Raw MERGE-seq dataset files not downloaded.",
)
def test_real_merge_seq_preprocessing():
    """Integration test: preprocess actual downloaded MERGE-seq data."""
    adata_raw, meta_raw = load_raw_merge_seq()
    proc = preprocess_merge_seq(adata_raw, meta_raw, min_cells=3)

    # Verify primary dataset dimensions
    assert proc.n_obs == 1853, f"Expected 1853 cells, got {proc.n_obs}"
    assert proc.n_vars > 15000, f"Expected >15,000 genes, got {proc.n_vars}"

    # Verify animal cohorts
    expected_animals = ["pfc_1", "pfc_2", "pfc_3", "pfc_4"]
    assert sorted(proc.uns["animal_ids"]) == expected_animals

    # Verify exact target positive cell counts match primary paper
    expected_positives = {
        "AI": 656,
        "DMS": 1117,
        "MD": 463,
        "BLA": 60,
        "LH": 246,
    }
    for target, expected_count in expected_positives.items():
        actual_count = int(proc.obs[f"target_{target}"].sum())
        assert actual_count == expected_count, (
            f"Target {target}: expected {expected_count} positives, got {actual_count}"
        )

    # Verify exactly 50 paper HVGs flagged
    assert int(proc.var["is_paper_hvg_50"].sum()) == 50

    # Verify LOAO yields 4 folds with zero animal leakage
    splits = list(get_leave_one_animal_out_splits(proc.obs["animal_id"]))
    assert len(splits) == 4
    for train_idx, test_idx in splits:
        train_animals = set(proc.obs["animal_id"].iloc[train_idx])
        test_animals = set(proc.obs["animal_id"].iloc[test_idx])
        assert len(train_animals.intersection(test_animals)) == 0
