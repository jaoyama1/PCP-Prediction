"""Unit tests for Elastic-Net, XGBoost, Cell-Type baseline, bootstrap CIs, and nested LOAO CV."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from projpred.data.preprocessing import filter_nonbiological_genes
from projpred.evaluation.cross_validation import run_loao_cross_validation
from projpred.evaluation.metrics import compute_bootstrap_ci, compute_multilabel_metrics
from projpred.evaluation.nested_cv import rank_hvgs_on_subset, run_nested_loao_cv
from projpred.models.classifiers import (
    MultiLabelCellTypeBaseline,
    MultiLabelElasticNet,
    MultiLabelFeaturePipeline,
    MultiLabelXGBoost,
)

RNG = np.random.default_rng(123)
TARGETS = ["AI", "DMS", "BLA"]


@pytest.fixture
def synthetic_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create synthetic multi-label data across 3 animals."""
    n_cells, n_genes = 90, 25
    animals = np.array(["m1"] * 30 + ["m2"] * 30 + ["m3"] * 30)
    X = RNG.normal(size=(n_cells, n_genes)).astype(np.float64)
    y = np.zeros((n_cells, 3), dtype=int)
    # Inject modest signal in first 3 features
    y[:, 0] = (X[:, 0] + RNG.normal(scale=0.5, size=n_cells) > 0).astype(int)
    y[:, 1] = (X[:, 1] + RNG.normal(scale=0.5, size=n_cells) > -0.2).astype(int)
    y[:, 2] = (X[:, 2] > 0.8).astype(int)
    return X, y, animals


def test_elastic_net_fit_predict(synthetic_dataset):
    X, y, _ = synthetic_dataset
    clf = MultiLabelElasticNet(C=0.5, l1_ratio=0.5, max_iter=1000, random_state=42)
    clf.fit(X, y, target_names=TARGETS)
    proba = clf.predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_xgboost_fit_predict(synthetic_dataset):
    X, y, _ = synthetic_dataset
    clf = MultiLabelXGBoost(n_estimators=20, max_depth=2, learning_rate=0.1, random_state=42)
    clf.fit(X, y, target_names=TARGETS)
    proba = clf.predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_celltype_baseline_in_loao_cv(synthetic_dataset):
    _, y, animals = synthetic_dataset
    cell_types = np.array(["IT", "ET_PT", "CT"] * 30).reshape(-1, 1)
    res = run_loao_cross_validation(
        X=cell_types,
        y=y,
        animal_ids=animals,
        model_factory=MultiLabelCellTypeBaseline,
        target_names=TARGETS,
        model_name="CellTypeBaseline",
    )
    assert res.n_animals == 3
    assert len(res.folds) == 3
    assert not np.isnan(res.oof_metrics.macro_auroc)


def test_bootstrap_ci_bounds(synthetic_dataset):
    X, y, _ = synthetic_dataset
    clf = MultiLabelElasticNet(C=0.5, max_iter=1000).fit(X, y, target_names=TARGETS)
    proba = clf.predict_proba(X)
    df = compute_bootstrap_ci(y, proba, TARGETS, n_bootstrap=100, random_state=42)
    assert list(df["target"]) == TARGETS + ["macro_avg"]
    assert np.all(df["auroc_ci_low"] <= df["auroc"] + 1e-12)
    assert np.all(df["auroc"] <= df["auroc_ci_high"] + 1e-12)
    assert np.all(df["pr_auc_ci_low"] <= df["pr_auc"] + 1e-12)
    assert np.all(df["pr_auc"] <= df["pr_auc_ci_high"] + 1e-12)


def test_nested_loao_cv_and_hvg_ranking(synthetic_dataset):
    X, y, animals = synthetic_dataset
    X_pos = np.log1p(np.exp(X))
    obs = pd.DataFrame({"animal_id": animals}, index=[f"cell_{i}" for i in range(len(X))])
    var = pd.DataFrame(index=[f"Gene_{j}" for j in range(X.shape[1])])
    adata = ad.AnnData(X=X_pos, obs=obs, var=var)
    adata.layers["log1p"] = X_pos.copy()

    ranked = rank_hvgs_on_subset(adata[:60], layer="log1p", max_genes=15)
    assert len(ranked) == 15

    # Also verify sparse-matrix path in rank_hvgs_on_subset filters zero-variance genes
    from scipy import sparse

    X_sp = X_pos[:60].copy()
    X_sp[:, -1] = 0.0  # make last gene zero-variance
    adata_sp = ad.AnnData(
        X=sparse.csr_matrix(X_sp),
        obs=obs.iloc[:60].copy(),
        var=var.copy(),
    )
    adata_sp.layers["log1p"] = sparse.csr_matrix(X_sp)
    ranked_sp = rank_hvgs_on_subset(adata_sp, layer="log1p", max_genes=15)
    assert len(ranked_sp) == 15
    assert "Gene_24" not in ranked_sp

    res = run_nested_loao_cv(
        adata=adata,
        y=y,
        animal_ids=animals,
        model_factory=MultiLabelElasticNet,
        target_names=TARGETS,
        model_name="ElasticNet-Nested",
        n_hvgs_grid=[10, 20],
        param_grid=[{"C": 0.1, "l1_ratio": 0.5, "max_iter": 1000}],
        n_bootstrap=50,
    )
    assert len(res.selections) == 3
    assert res.bootstrap_ci_df is not None
    assert len(res.cv_result.folds) == 3


def test_filter_nonbiological_genes():
    genes = ["Cux2", "mt-Co1", "MT-ND1", "Hba-a1", "Hbb-bs", "EGFP", "Fezf2", "Syt6"]
    filtered = filter_nonbiological_genes(genes)
    assert filtered == ["Cux2", "Fezf2", "Syt6"]


def test_feature_pipeline_pca_and_calibration(synthetic_dataset):
    X, y, animals = synthetic_dataset
    for method in ["sigmoid", "isotonic"]:
        pipe = MultiLabelFeaturePipeline(
            MultiLabelElasticNet,
            base_params={"C": 0.5, "max_iter": 500, "random_state": 42},
            n_pca_components=8,
            calibration_method=method,
            calibration_cv=3,
            random_state=42,
        )
        pipe.fit(X[:60], y[:60], target_names=TARGETS)
        assert pipe.pca_ is not None
        assert pipe.pca_.n_components_ == 8
        proba = pipe.predict_proba(X[60:])
        assert proba.shape == (30, 3)
        assert np.all((proba >= 0.0) & (proba <= 1.0))

    # Also verify joint and Brier metrics are populated
    m = compute_multilabel_metrics(y[60:], proba, target_names=TARGETS)
    assert 0.0 <= m.macro_brier_score <= 1.0
    assert m.mean_cardinality_error >= 0.0

    # Verify compatibility with LOAO runner
    cv_res = run_loao_cross_validation(
        X=X,
        y=y,
        animal_ids=animals,
        model_factory=lambda: MultiLabelFeaturePipeline(
            MultiLabelElasticNet,
            base_params={"C": 0.5, "max_iter": 500},
            n_pca_components=8,
            calibration_method="sigmoid",
        ),
        target_names=TARGETS,
        model_name="ElasticNet-PCA-Cal",
    )
    assert cv_res.oof_metrics is not None
    assert not np.isnan(cv_res.oof_metrics.macro_brier_score)
