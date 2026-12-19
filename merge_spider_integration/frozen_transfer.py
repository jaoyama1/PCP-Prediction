"""Fit the fixed MERGE models once and score harmonized sparse log-expression."""
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import ordered_transfer_benchmark as b

OUT = b.OUTPUT_DIR.parent / "frozen_transfer"
PRIMARY = (2000, 50, "pc_scaled")
SPEC = {
    "AI": PRIMARY,
    "DMS": (500, 50, "pc_scaled"),
    "BLA": (2000, 100, "standard"),
    "LH": (1000, 50, "standard"),
    "MD": PRIMARY,
}


def direct_features(X, state):
    values = X[:, state.positions].toarray().astype(np.float32)
    return (values - state.gene_means) / state.gene_scales


def fit(X, genes, labels):
    if not genes.is_unique or X.shape != (len(labels), len(genes)):
        raise ValueError("Check cell and gene alignment")
    spaces = {key: b.fit_representation(X, genes, *key) for key in dict.fromkeys(SPEC.values())}
    models = {}
    for target, key in SPEC.items():
        y = labels[target].to_numpy(dtype=int)
        state, pcs = spaces[key]
        kind = "elastic" if key[2] == "pc_scaled" else "ridge"
        models[target] = {
            "shared_ridge": b.fit_linear(spaces[PRIMARY][1], y, "ridge"),
            "target_pca": b.fit_linear(pcs, y, kind),
            "xgboost": b.fit_xgb(X[:, state.positions], y),
            "direct_elastic": b.fit_direct_elastic(direct_features(X, state), y),
        }
    return dict(genes=genes, spaces={k: v[0] for k, v in spaces.items()},
                primary=PRIMARY, spec=SPEC.copy(), models=models)


def predict(bundle, X, genes):
    """Return ranking scores in input cell order. Input must match harmony.ipynb."""
    if not bundle["genes"].equals(pd.Index(genes)) or X.shape[1] != len(genes):
        raise ValueError("Expected the frozen harmonized genes in training order")
    pcs = {k: b.transform_representation(X, s) for k, s in bundle["spaces"].items()}
    scores = {}
    for target, key in bundle["spec"].items():
        state = bundle["spaces"][key]
        models = bundle["models"][target]
        scores["shared_ridge", target] = models["shared_ridge"].decision_function(pcs[bundle["primary"]])
        scores["target_pca", target] = models["target_pca"].decision_function(pcs[key])
        scores["xgboost", target] = models["xgboost"].predict_proba(X[:, state.positions])[:, 1]
        scores["direct_elastic", target] = models["direct_elastic"].decision_function(direct_features(X, state))
    return pd.DataFrame(scores)


def run():
    c = b.load_harmonized_context()
    genes = c["diagnostic_genes"]
    meta = c["merge_harmonized_metadata"]
    labels = c["merge_labels_aligned"]
    spider = c["spider_metadata_aligned"]
    if not (labels.index.equals(meta.index) and spider.index.equals(c["spider_harmonized_metadata"].index)
            and labels.index.is_unique and spider.index.is_unique):
        raise ValueError("Metadata cell IDs are misaligned or duplicated")
    OUT.mkdir(exist_ok=True)
    path = OUT / "models.joblib"
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        bundle = fit(c["merge_diagnostic_expression"], genes, labels)
    joblib.dump(bundle, path)
    frozen = joblib.load(path)
    X = c["spider_diagnostic_expression"]
    scores = predict(frozen, X, genes)
    pd.testing.assert_frame_equal(scores.iloc[:32], predict(bundle, X[:32], genes),
                                  atol=1e-4, rtol=1e-4)
    scores.index = spider.index
    scores.columns = [f"{model}_{target}" for model, target in scores]
    scores.to_csv(OUT / "spider_scores.csv.gz")
    truth, observed = b.combined_spider_labels(spider)
    metrics, top, weights = [], [], []
    for target, models in frozen["models"].items():
        state = frozen["spaces"][frozen["spec"][target]]
        weights.append(pd.DataFrame(dict(target=target, gene=state.genes,
                                         coefficient=models["direct_elastic"].coef_[0])))
        for name in models:
            y, s = b.evaluate_spider(target, scores[f"{name}_{target}"], truth, observed)
            metrics.append(dict(target=target, model=name, **b.score_metrics(y, s)))
            top.extend(b.top_k_rows(target, name, y, s))
    pd.concat(weights).to_csv(OUT / "direct_coefficients.csv", index=False)
    pd.DataFrame(top).to_csv(OUT / "top_k.csv", index=False)
    results = pd.DataFrame(metrics)
    results.to_csv(OUT / "spider_metrics.csv", index=False)
    return results.pivot(index="target", columns="model", values="average_precision")


if __name__ == "__main__":
    print(run())
