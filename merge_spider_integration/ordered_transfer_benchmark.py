from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "merge_spider_integration"
OUTPUT_DIR = ROOT / "data/model_artifacts/ordered_transfer_benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = ("AI", "DMS", "BLA", "LH", "MD")
TARGET_CONFIGS = {
    "AI": {"n_genes": 2_000, "n_pcs": 50},
    "DMS": {"n_genes": 500, "n_pcs": 50},
    "BLA": {"n_genes": 2_000, "n_pcs": 100},
    "LH": {"n_genes": 1_000, "n_pcs": 50},
    "MD": {"n_genes": 2_000, "n_pcs": 50},
}
SPIDER_COMPONENTS = {
    "AI": ("AId-C", "AId-I"),
    "DMS": ("CP-C", "CP-I"),
    "BLA": ("BLA-C", "BLA-I"),
    "LH": ("LHA-I",),
    "MD": ("MD-I",),
}
RANDOM_STATE = 42
ELASTIC_C = 0.1
ELASTIC_L1_RATIO = 0.5


@dataclass
class Representation:
    positions: np.ndarray
    genes: pd.Index
    gene_means: np.ndarray
    gene_scales: np.ndarray
    pca: PCA
    pc_means: np.ndarray
    pc_scales: np.ndarray


def load_harmonized_context() -> dict:
    """Read the aligned project cache or build it from the source notebook before section 7."""
    cache = ROOT / "data/model_artifacts/harmonized_cache"
    required = [
        cache / "merge_expression.npz", cache / "spider_expression.npz",
        cache / "genes.npy", cache / "merge_metadata.pkl",
        cache / "spider_metadata.pkl", cache / "merge_labels.pkl",
        cache / "spider_author_metadata.pkl",
    ]
    if all(path.exists() for path in required):
        return {
            "merge_diagnostic_expression": sparse.load_npz(cache / "merge_expression.npz"),
            "spider_diagnostic_expression": sparse.load_npz(cache / "spider_expression.npz"),
            "diagnostic_genes": pd.Index(np.load(cache / "genes.npy", allow_pickle=True), name="gene"),
            "merge_harmonized_metadata": pd.read_pickle(cache / "merge_metadata.pkl"),
            "spider_harmonized_metadata": pd.read_pickle(cache / "spider_metadata.pkl"),
            "merge_labels_aligned": pd.read_pickle(cache / "merge_labels.pkl"),
            "spider_metadata_aligned": pd.read_pickle(cache / "spider_author_metadata.pkl"),
        }
    notebook = json.loads((NOTEBOOK_DIR / "harmony.ipynb").read_text())
    context = {"__name__": "harmonization_context"}
    for cell_number, cell in enumerate(notebook["cells"]):
        source = "".join(cell.get("source", []))
        if cell["cell_type"] == "markdown" and source.startswith("## 7."):
            break
        if cell["cell_type"] == "code":
            exec(compile(source, f"harmony.ipynb:cell_{cell_number}", "exec"), context)
    cache.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(cache / "merge_expression.npz", context["merge_diagnostic_expression"])
    sparse.save_npz(cache / "spider_expression.npz", context["spider_diagnostic_expression"])
    np.save(cache / "genes.npy", context["diagnostic_genes"].to_numpy(dtype=object), allow_pickle=True)
    context["merge_harmonized_metadata"].to_pickle(cache / "merge_metadata.pkl")
    context["spider_harmonized_metadata"].to_pickle(cache / "spider_metadata.pkl")
    context["merge_labels_aligned"].to_pickle(cache / "merge_labels.pkl")
    context["spider_metadata_aligned"].to_pickle(cache / "spider_author_metadata.pkl")
    return context


def mean_variance(matrix):
    means = np.asarray(matrix.mean(axis=0)).ravel().astype(np.float64)
    squared = matrix.copy().astype(np.float64)
    squared.data **= 2
    variances = np.asarray(squared.mean(axis=0)).ravel() - means**2
    return means, np.maximum(variances, 0)


def fit_representation(matrix, genes, n_genes, n_pcs, mode="standard"):
    all_means, all_variances = mean_variance(matrix)
    positions = np.argsort(-all_variances, kind="stable")[:n_genes]
    means = all_means[positions]
    scales = np.sqrt(np.maximum(all_variances[positions], 1e-8))
    dense = matrix[:, positions].toarray().astype(np.float32, copy=False)
    dense -= means.astype(np.float32)
    dense /= scales.astype(np.float32)
    pca = PCA(
        n_components=n_pcs,
        svd_solver="randomized",
        whiten=mode == "whitened",
        random_state=RANDOM_STATE,
    )
    features = pca.fit_transform(dense).astype(np.float32, copy=False)
    if mode == "pc_scaled":
        pc_means = features.mean(axis=0, dtype=np.float64)
        pc_scales = features.std(axis=0, dtype=np.float64)
        pc_scales = np.maximum(pc_scales, 1e-8)
        features = ((features - pc_means) / pc_scales).astype(np.float32)
    else:
        pc_means = np.zeros(n_pcs, dtype=np.float64)
        pc_scales = np.ones(n_pcs, dtype=np.float64)
    state = Representation(positions, genes[positions], means, scales, pca, pc_means, pc_scales)
    return state, features


def transform_representation(matrix, state):
    dense = matrix[:, state.positions].toarray().astype(np.float32, copy=False)
    dense -= state.gene_means.astype(np.float32)
    dense /= state.gene_scales.astype(np.float32)
    features = state.pca.transform(dense)
    return ((features - state.pc_means) / state.pc_scales).astype(np.float32)


def fit_linear(features, outcome, variant):
    if variant == "ridge":
        model = LogisticRegression(
            C=0.1, solver="lbfgs", class_weight="balanced", max_iter=3_000,
            random_state=RANDOM_STATE,
        )
    else:
        model = LogisticRegression(
            penalty="elasticnet", solver="saga", C=ELASTIC_C,
            l1_ratio=ELASTIC_L1_RATIO, class_weight="balanced",
            max_iter=1_000, tol=1e-2, random_state=RANDOM_STATE,
        )
    return model.fit(features, outcome)


def fit_direct_elastic(features, outcome):
    return SGDClassifier(
        loss="log_loss", penalty="elasticnet",
        alpha=1.0 / (ELASTIC_C * len(outcome)), l1_ratio=ELASTIC_L1_RATIO,
        class_weight="balanced", max_iter=2_000, tol=1e-3,
        early_stopping=True, validation_fraction=0.1, average=True,
        random_state=RANDOM_STATE,
    ).fit(features, outcome)


def fit_xgb(features, outcome):
    positives = outcome.sum()
    return XGBClassifier(
        n_estimators=300, learning_rate=0.03, max_depth=2,
        min_child_weight=10, subsample=0.8, colsample_bytree=0.6,
        reg_alpha=0.1, reg_lambda=5.0,
        scale_pos_weight=np.sqrt((len(outcome) - positives) / positives),
        objective="binary:logistic", eval_metric="aucpr", n_jobs=8,
        random_state=RANDOM_STATE,
    ).fit(features, outcome)


def combined_spider_labels(metadata):
    """Keep unavailable injections masked so missing targets never become negatives."""
    labels = pd.DataFrame(index=metadata.index)
    observed = pd.DataFrame(index=metadata.index)
    for target, columns in SPIDER_COMPONENTS.items():
        values = metadata.loc[:, columns]
        observed[target] = values.notna().any(axis=1)
        labels[target] = values.fillna(0).gt(0).any(axis=1).astype("Int8").mask(~observed[target])
    return labels, observed


def score_metrics(outcome, score):
    return {
        "cells": len(outcome),
        "positives": int(np.sum(outcome)),
        "prevalence": float(np.mean(outcome)),
        "average_precision": average_precision_score(outcome, score),
        "roc_auc": roc_auc_score(outcome, score),
    }


def evaluate_spider(target, scores, spider_labels, spider_observed):
    mask = spider_observed[target].to_numpy()
    outcome = spider_labels.loc[mask, target].astype(int).to_numpy()
    return outcome, np.asarray(scores)[mask]


def identity_frame(metadata):
    return metadata[["broad_projection_class", "broad_layer"]].astype(str)


def fit_group_means(features, identities):
    keys = identities.astype(str).agg("|".join, axis=1).to_numpy()
    global_mean = features.mean(axis=0)
    means = {key: features[keys == key].mean(axis=0) for key in np.unique(keys)}
    return keys, global_mean, means


def residualize_by_identity(features, identities, global_mean, group_means):
    keys = identities.astype(str).agg("|".join, axis=1).to_numpy()
    expected = np.vstack([group_means.get(key, global_mean) for key in keys])
    return features - expected


def top_k_rows(target, model_name, outcome, score):
    order = np.argsort(-score)
    positives = outcome.sum()
    rows = []
    for fraction in (0.01, 0.05, 0.10, 0.20):
        count = max(1, int(np.ceil(fraction * len(outcome))))
        selected = outcome[order[:count]]
        precision = selected.mean()
        rows.append({
            "target": target, "model": model_name, "top_fraction": fraction,
            "selected_cells": count, "precision": precision,
            "recall": selected.sum() / positives,
            "enrichment": precision / outcome.mean(),
        })
    return rows


def covariance_power(matrix, power, ridge=1e-3):
    covariance = np.cov(matrix, rowvar=False) + ridge * np.eye(matrix.shape[1])
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values, ridge)
    return (vectors * values**power) @ vectors.T


def coral_target_to_source(source, target):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    return (target - target_mean) @ covariance_power(target, -0.5) @ covariance_power(source, 0.5) + source_mean


def run():
    context = load_harmonized_context()
    merge_X = context["merge_diagnostic_expression"]
    spider_X = context["spider_diagnostic_expression"]
    genes = context["diagnostic_genes"]
    merge_meta = context["merge_harmonized_metadata"]
    spider_meta = context["spider_harmonized_metadata"]
    merge_y = context["merge_labels_aligned"].loc[:, TARGETS].astype(int)
    spider_labels, spider_observed = combined_spider_labels(context["spider_metadata_aligned"])
    groups = merge_meta["animal_sample"].astype(str).to_numpy()
    logo = LeaveOneGroupOut()

    # 1. Numerical stabilization.
    variants = {
        "current_elastic": ("standard", "elastic"),
        "pc_scaled_elastic": ("pc_scaled", "elastic"),
        "ridge": ("standard", "ridge"),
    }
    stabilization_rows = []
    for target in TARGETS:
        config = TARGET_CONFIGS[target]
        outcome = merge_y[target].to_numpy()
        for variant, (mode, model_kind) in variants.items():
            scores = np.full(len(outcome), np.nan)
            fold_convergence = []
            for train, test in logo.split(merge_X, groups=groups):
                state, X_train = fit_representation(merge_X[train], genes, **config, mode=mode)
                X_test = transform_representation(merge_X[test], state)
                model = fit_linear(X_train, outcome[train], model_kind)
                scores[test] = model.decision_function(X_test)
                fold_convergence.append(int(model.n_iter_[0]) < model.max_iter)
            stabilization_rows.append({
                "target": target, "variant": variant,
                "converged_folds": int(sum(fold_convergence)),
                **score_metrics(outcome, scores),
            })
    stabilization = pd.DataFrame(stabilization_rows)
    stabilization.to_csv(OUTPUT_DIR / "01_stabilization.csv", index=False)
    stable = stabilization.loc[stabilization["converged_folds"].eq(4)].copy()
    selected_variants = (
        stable.sort_values(["target", "average_precision"], ascending=[True, False])
        .drop_duplicates("target").set_index("target")["variant"].to_dict()
    )

    # Produce primary fixed-model OOF and transfer scores.
    primary_merge_scores = {}
    primary_spider_scores = {}
    full_representations = {}
    full_features = {}
    for target in TARGETS:
        mode, model_kind = variants[selected_variants[target]]
        config = TARGET_CONFIGS[target]
        outcome = merge_y[target].to_numpy()
        scores = np.full(len(outcome), np.nan)
        for train, test in logo.split(merge_X, groups=groups):
            state, X_train = fit_representation(merge_X[train], genes, **config, mode=mode)
            model = fit_linear(X_train, outcome[train], model_kind)
            scores[test] = model.decision_function(transform_representation(merge_X[test], state))
        state, X_merge = fit_representation(merge_X, genes, **config, mode=mode)
        X_spider = transform_representation(spider_X, state)
        model = fit_linear(X_merge, outcome, model_kind)
        primary_merge_scores[target] = scores
        primary_spider_scores[target] = model.decision_function(X_spider)
        full_representations[target] = (state, model, model_kind)
        full_features[target] = (X_merge, X_spider)

    # 2. Identity-only, combined, and identity-residualized comparisons.
    identity_rows = []
    transfer_identity_scores = {}
    for target in TARGETS:
        outcome = merge_y[target].to_numpy()
        mode, model_kind = variants[selected_variants[target]]
        config = TARGET_CONFIGS[target]
        method_scores = {name: np.full(len(outcome), np.nan) for name in ("identity_only", "expression_only", "combined", "identity_residualized")}
        for train, test in logo.split(merge_X, groups=groups):
            state, X_train = fit_representation(merge_X[train], genes, **config, mode=mode)
            X_test = transform_representation(merge_X[test], state)
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            I_train = encoder.fit_transform(identity_frame(merge_meta.iloc[train])).astype(np.float32)
            I_test = encoder.transform(identity_frame(merge_meta.iloc[test])).astype(np.float32)
            identity_model = fit_linear(I_train, outcome[train], "ridge")
            expression_model = fit_linear(X_train, outcome[train], model_kind)
            combined_model = fit_linear(np.hstack([X_train, I_train]), outcome[train], "ridge")
            _, global_mean, group_means = fit_group_means(X_train, identity_frame(merge_meta.iloc[train]))
            R_train = residualize_by_identity(X_train, identity_frame(merge_meta.iloc[train]), global_mean, group_means)
            R_test = residualize_by_identity(X_test, identity_frame(merge_meta.iloc[test]), global_mean, group_means)
            residual_model = fit_linear(R_train, outcome[train], "ridge")
            method_scores["identity_only"][test] = identity_model.decision_function(I_test)
            method_scores["expression_only"][test] = expression_model.decision_function(X_test)
            method_scores["combined"][test] = combined_model.decision_function(np.hstack([X_test, I_test]))
            method_scores["identity_residualized"][test] = residual_model.decision_function(R_test)
        for method, scores in method_scores.items():
            identity_rows.append({"target": target, "method": method, **score_metrics(outcome, scores)})

        state, X_merge = fit_representation(merge_X, genes, **config, mode=mode)
        X_spider = transform_representation(spider_X, state)
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        I_merge = encoder.fit_transform(identity_frame(merge_meta)).astype(np.float32)
        I_spider = encoder.transform(identity_frame(spider_meta)).astype(np.float32)
        _, global_mean, group_means = fit_group_means(X_merge, identity_frame(merge_meta))
        R_merge = residualize_by_identity(X_merge, identity_frame(merge_meta), global_mean, group_means)
        R_spider = residualize_by_identity(X_spider, identity_frame(spider_meta), global_mean, group_means)
        transfer_identity_scores[target] = {
            "identity_only": fit_linear(I_merge, outcome, "ridge").decision_function(I_spider),
            "expression_only": primary_spider_scores[target],
            "combined": fit_linear(np.hstack([X_merge, I_merge]), outcome, "ridge").decision_function(np.hstack([X_spider, I_spider])),
            "identity_residualized": fit_linear(R_merge, outcome, "ridge").decision_function(R_spider),
        }
        for method, scores in transfer_identity_scores[target].items():
            sy, ss = evaluate_spider(target, scores, spider_labels, spider_observed)
            identity_rows.append({"target": target, "method": f"spider_{method}", **score_metrics(sy, ss)})
    pd.DataFrame(identity_rows).to_csv(OUTPUT_DIR / "02_identity_comparison.csv", index=False)

    # 3. Mapping component sensitivity.
    mapping_rows = []
    for target, columns in SPIDER_COMPONENTS.items():
        definitions = [("combined", columns), *[(column, (column,)) for column in columns]]
        for definition, selected_columns in definitions:
            values = context["spider_metadata_aligned"].loc[:, selected_columns]
            observed = values.notna().any(axis=1).to_numpy()
            outcome = values.loc[observed].fillna(0).gt(0).any(axis=1).astype(int).to_numpy()
            scores = primary_spider_scores[target][observed]
            mapping_rows.append({"target": target, "definition": definition, **score_metrics(outcome, scores)})
    pd.DataFrame(mapping_rows).to_csv(OUTPUT_DIR / "03_mapping_sensitivity.csv", index=False)

    # 4. Direct-gene elastic net.
    direct_rows = []
    direct_spider_scores = {}
    for target in TARGETS:
        config = TARGET_CONFIGS[target]
        outcome = merge_y[target].to_numpy()
        scores = np.full(len(outcome), np.nan)
        for train, test in logo.split(merge_X, groups=groups):
            means, variances = mean_variance(merge_X[train])
            positions = np.argsort(-variances, kind="stable")[:config["n_genes"]]
            scales = np.sqrt(np.maximum(variances[positions], 1e-8))
            X_train = merge_X[train][:, positions].toarray().astype(np.float32)
            X_test = merge_X[test][:, positions].toarray().astype(np.float32)
            X_train = (X_train - means[positions]) / scales
            X_test = (X_test - means[positions]) / scales
            model = fit_direct_elastic(X_train, outcome[train])
            scores[test] = model.decision_function(X_test)
        direct_rows.append({"target": target, "dataset": "MERGE", **score_metrics(outcome, scores)})
        means, variances = mean_variance(merge_X)
        positions = np.argsort(-variances, kind="stable")[:config["n_genes"]]
        scales = np.sqrt(np.maximum(variances[positions], 1e-8))
        X_merge = (merge_X[:, positions].toarray().astype(np.float32) - means[positions]) / scales
        X_spider = (spider_X[:, positions].toarray().astype(np.float32) - means[positions]) / scales
        model = fit_direct_elastic(X_merge, outcome)
        direct_spider_scores[target] = model.decision_function(X_spider)
        sy, ss = evaluate_spider(target, direct_spider_scores[target], spider_labels, spider_observed)
        direct_rows.append({"target": target, "dataset": "SPIDER", **score_metrics(sy, ss)})
    pd.DataFrame(direct_rows).to_csv(OUTPUT_DIR / "04_direct_gene_elastic.csv", index=False)

    # 5. Shallow XGBoost on direct selected genes.
    xgb_rows = []
    xgb_spider_scores = {}
    for target in TARGETS:
        config = TARGET_CONFIGS[target]
        outcome = merge_y[target].to_numpy()
        scores = np.full(len(outcome), np.nan)
        for train, test in logo.split(merge_X, groups=groups):
            _, variances = mean_variance(merge_X[train])
            positions = np.argsort(-variances, kind="stable")[:config["n_genes"]]
            model = fit_xgb(merge_X[train][:, positions], outcome[train])
            scores[test] = model.predict_proba(merge_X[test][:, positions])[:, 1]
        xgb_rows.append({"target": target, "dataset": "MERGE", **score_metrics(outcome, scores)})
        _, variances = mean_variance(merge_X)
        positions = np.argsort(-variances, kind="stable")[:config["n_genes"]]
        model = fit_xgb(merge_X[:, positions], outcome)
        xgb_spider_scores[target] = model.predict_proba(spider_X[:, positions])[:, 1]
        sy, ss = evaluate_spider(target, xgb_spider_scores[target], spider_labels, spider_observed)
        xgb_rows.append({"target": target, "dataset": "SPIDER", **score_metrics(sy, ss)})
    pd.DataFrame(xgb_rows).to_csv(OUTPUT_DIR / "05_xgboost.csv", index=False)

    # 6. Within-subtype and top-k evaluation.
    subgroup_rows = []
    top_k = []
    model_scores = {
        "pca_linear": primary_spider_scores,
        "direct_elastic": direct_spider_scores,
        "xgboost": xgb_spider_scores,
    }
    for model_name, score_map in model_scores.items():
        for target in TARGETS:
            observed = spider_observed[target].to_numpy()
            outcome = spider_labels.loc[observed, target].astype(int).to_numpy()
            score = np.asarray(score_map[target])[observed]
            top_k.extend(top_k_rows(target, model_name, outcome, score))
            metadata = spider_meta.loc[observed]
            for grouping in ("animal_sample", "broad_projection_class", "broad_layer", "author_subtype"):
                for label, positions in metadata.groupby(grouping, observed=True).indices.items():
                    y_group = outcome[positions]
                    if y_group.sum() < 5 or (len(y_group) - y_group.sum()) < 5:
                        continue
                    subgroup_rows.append({
                        "target": target, "model": model_name, "grouping": grouping,
                        "group": label, **score_metrics(y_group, score[positions]),
                    })
    pd.DataFrame(subgroup_rows).to_csv(OUTPUT_DIR / "06_subgroup_metrics.csv", index=False)
    pd.DataFrame(top_k).to_csv(OUTPUT_DIR / "06_top_k_metrics.csv", index=False)

    # 7. Within-animal label permutation transfer controls.
    permutation_rows = []
    rng = np.random.default_rng(RANDOM_STATE)
    for target in TARGETS:
        X_merge, X_spider = full_features[target]
        _, _, model_kind = full_representations[target]
        outcome = merge_y[target].to_numpy()
        observed_outcome, _ = evaluate_spider(target, primary_spider_scores[target], spider_labels, spider_observed)
        observed_mask = spider_observed[target].to_numpy()
        for repeat in range(10):
            permuted = outcome.copy()
            for sample in np.unique(groups):
                positions = np.flatnonzero(groups == sample)
                permuted[positions] = rng.permutation(permuted[positions])
            model = fit_linear(X_merge, permuted, model_kind)
            score = model.decision_function(X_spider)[observed_mask]
            permutation_rows.append({
                "target": target, "repeat": repeat,
                **score_metrics(observed_outcome, score),
            })
    pd.DataFrame(permutation_rows).to_csv(OUTPUT_DIR / "07_permutation_controls.csv", index=False)

    # 8a. Target-specific CORAL in the frozen MERGE PC spaces.
    correction_rows = []
    for target in TARGETS:
        X_merge, X_spider = full_features[target]
        _, _, model_kind = full_representations[target]
        outcome = merge_y[target].to_numpy()
        model = fit_linear(X_merge, outcome, model_kind)
        aligned_spider = coral_target_to_source(X_merge, X_spider)
        score = model.decision_function(aligned_spider)
        sy, ss = evaluate_spider(target, score, spider_labels, spider_observed)
        correction_rows.append({"target": target, "method": "CORAL", **score_metrics(sy, ss)})

    # 8b. Joint Harmony embedding using MERGE-selected shared features.
    import harmonypy as hm

    shared_config = {"n_genes": 2_000, "n_pcs": 50}
    shared_oof = np.full(merge_y.shape, np.nan)
    for train, test in logo.split(merge_X, groups=groups):
        state, features = fit_representation(merge_X[train], genes, **shared_config, mode="pc_scaled")
        validation = transform_representation(merge_X[test], state)
        for j, target in enumerate(TARGETS):
            model = fit_linear(features, merge_y[target].to_numpy()[train], "ridge")
            if model.n_iter_[0] >= model.max_iter:
                raise RuntimeError(f"Shared ridge failed to converge for {target}")
            shared_oof[test, j] = model.decision_function(validation)
    pd.DataFrame([
        {"target": target, "representation": "shared_2000_pc50_ridge",
         **score_metrics(merge_y[target].to_numpy(), shared_oof[:, j])}
        for j, target in enumerate(TARGETS)
    ]).to_csv(OUTPUT_DIR / "08_shared_merge_oof.csv", index=False)
    shared_state, merge_shared = fit_representation(merge_X, genes, **shared_config, mode="pc_scaled")
    spider_shared = transform_representation(spider_X, shared_state)
    for target in TARGETS:
        outcome = merge_y[target].to_numpy()
        shared_model = fit_linear(merge_shared, outcome, "ridge")
        shared_score = shared_model.decision_function(spider_shared)
        sy, ss = evaluate_spider(target, shared_score, spider_labels, spider_observed)
        correction_rows.append({"target": target, "method": "uncorrected_shared", **score_metrics(sy, ss)})
    combined = np.vstack([merge_shared, spider_shared])
    harmony_metadata = pd.DataFrame({
        "dataset": np.repeat(["MERGE", "SPIDER"], [len(merge_meta), len(spider_meta)]),
    })
    harmony = hm.run_harmony(combined, harmony_metadata, ["dataset"], random_state=RANDOM_STATE)
    corrected = np.asarray(harmony.Z_corr)
    if corrected.shape[0] != len(harmony_metadata):
        corrected = corrected.T
    merge_corrected = corrected[: len(merge_meta)]
    spider_corrected = corrected[len(merge_meta) :]
    for target in TARGETS:
        outcome = merge_y[target].to_numpy()
        model = fit_linear(merge_corrected, outcome, "ridge")
        score = model.decision_function(spider_corrected)
        sy, ss = evaluate_spider(target, score, spider_labels, spider_observed)
        correction_rows.append({"target": target, "method": "Harmony", **score_metrics(sy, ss)})
        sy0, ss0 = evaluate_spider(target, primary_spider_scores[target], spider_labels, spider_observed)
        correction_rows.append({"target": target, "method": "uncorrected_primary", **score_metrics(sy0, ss0)})
    pd.DataFrame(correction_rows).to_csv(OUTPUT_DIR / "08_domain_adaptation.csv", index=False)

    summary = {
        "selected_variants": selected_variants,
        "output_directory": str(OUTPUT_DIR.relative_to(ROOT)),
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\..*")
    result = run()
    print(json.dumps(result, indent=2))
