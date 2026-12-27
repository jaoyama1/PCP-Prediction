"""Verify the trusted project download without fitting any models."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent / "data/model_artifacts"
CACHE = ROOT / "harmonized_cache"
FROZEN = ROOT / "frozen_transfer"
TARGETS = {
    "AI": ["AId-C", "AId-I"], "DMS": ["CP-C", "CP-I"],
    "BLA": ["BLA-C", "BLA-I"], "LH": ["LHA-I"], "MD": ["MD-I"],
}


def validate():
    """Check cohort sizes, row order, target coverage and all saved AP/AUC values."""
    genes = pd.Index(np.load(CACHE / "genes.npy", allow_pickle=True))
    if not genes.is_unique or len(genes) != 13090:
        raise ValueError("Expected 13,090 distinct genes")
    labels = pd.read_pickle(CACHE / "merge_labels.pkl")
    metadata = pd.read_pickle(CACHE / "spider_author_metadata.pkl")
    for name, frame, rows in [("merge", labels, 8210), ("spider", metadata, 15791)]:
        matrix = sparse.load_npz(CACHE / f"{name}_expression.npz")
        index = pd.read_pickle(CACHE / f"{name}_metadata.pkl").index
        pd.testing.assert_index_equal(index, frame.index, exact=False)
        if len(index) != rows or not index.is_unique or matrix.shape != (rows, len(genes)):
            raise ValueError(f"Unexpected {name} dimensions or duplicate cells")
        if not np.isfinite(matrix.data).all():
            raise ValueError(f"Nonfinite {name} expression")
    if not labels[list(TARGETS)].isin([0, 1]).all().all():
        raise ValueError("Expected binary MERGE labels")
    scores = pd.read_csv(FROZEN / "spider_scores.csv.gz", index_col=0)
    pd.testing.assert_index_equal(scores.index, metadata.index, exact=False)
    metrics = pd.read_csv(FROZEN / "spider_metrics.csv").set_index(
        ["target", "model"]
    )
    models = ["shared_ridge", "target_pca", "xgboost", "direct_elastic"]
    if not metrics.index.is_unique or set(metrics.index) != {(t, m) for t in TARGETS for m in models}:
        raise ValueError("Missing or unexpected target/model combinations")
    for (target, model), row in metrics.iterrows():
        # Exclude unmeasured targets before combining available hemispheres.
        values = metadata[TARGETS[target]].dropna(how="all")
        y = values.fillna(0).gt(0).any(axis=1)
        pred = scores.loc[y.index, f"{model}_{target}"]
        np.testing.assert_allclose(
            [len(y), y.sum(), y.mean(), average_precision_score(y, pred), roc_auc_score(y, pred)],
            row[["cells", "positives", "prevalence", "average_precision", "roc_auc"]],
            rtol=1e-6, err_msg=f"{target} {model}",
        )
    print("Validated both cohorts and all 20 transfer evaluations.")


if __name__ == "__main__":
    validate()
