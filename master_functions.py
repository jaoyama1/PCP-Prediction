"""Reusable data-audit and modeling helpers for the project notebooks."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


SPIDERSEQ_TARGETS = (
    "ACB-C",
    "ACB-I",
    "AId-C",
    "AId-I",
    "AUD-I",
    "BLA-C",
    "BLA-I",
    "CP-C",
    "CP-I",
    "DR-I",
    "ECT-C",
    "ECT-I",
    "ENTl-C",
    "ENTl-I",
    "LHA-I",
    "MD-I",
    "PL-C",
    "RE-I",
    "RSP-C",
    "RSP-I",
    "SC-I",
    "SSp-I",
    "VIS-I",
    "VTA-I",
)

SPIDERSEQ_QC_COLUMNS = ("nCount_RNA", "nFeature_RNA", "percent.mt")

SPIDERSEQ_PROJECTION_MODULES = ("PTi", "ITi-D", "ITi-V", "ITc")

SPIDERSEQ_FOCUS_TARGETS_BY_SAMPLE = {
    "Adult1": ("CP-I", "BLA-I", "MD-I", "LHA-I"),
    "Adult2": ("AId-I", "CP-I", "BLA-I"),
    "Adult3": ("AId-I", "CP-I", "BLA-I"),
}

SPIDERSEQ_PAPER_XGB_PARAMS = {
    "objective": "binary:logistic",
    "max_depth": 5,
    "eta": 0.5,
    "eval_metric": "logloss",
    "nthread": 5,
}

SPIDERSEQ_LEAKAGE_COLUMNS = {
    "BC_num": ("direct_outcome", "Number of detected projection targets"),
    "BC_label": ("direct_outcome", "Barcode-positive status"),
    "Proj_cluster_h1.5": ("direct_outcome", "Cluster derived from projectome"),
    "Proj_subtype": ("direct_outcome", "Subtype derived from projectome"),
    "Proj_module": ("direct_outcome", "Module derived from projectome"),
    "ITi_D_score": ("direct_outcome", "Projection-module score"),
    "ITi_V_score": ("direct_outcome", "Projection-module score"),
    "ITc_score": ("direct_outcome", "Projection-module score"),
    "PTi_score": ("direct_outcome", "Projection-module score"),
    "RNA_snn_res.0.5": ("expression_derived", "RNA clustering result"),
    "integrated_snn_res.0.5": ("expression_derived", "Integrated clustering result"),
    "seurat_clusters": ("expression_derived", "Expression clustering result"),
    "SubType_Cluster": ("expression_derived", "Expression-derived subtype cluster"),
    "SubType_Layer": ("expression_derived", "Expression-derived layer annotation"),
    "SubType": ("expression_derived", "Expression-derived subtype annotation"),
    "Ex_subtype": ("expression_derived", "Expression-derived IT/PT annotation"),
}

MERGESEQ_TARGETS = ("AI", "DMS", "BLA", "LH", "MD")

MERGESEQ_PAPER_HVG_COUNTS = (
    2,
    5,
    10,
    20,
    50,
    100,
    200,
    300,
    400,
    500,
    1000,
    2000,
    5000,
)

MERGESEQ_BARCODE_THRESHOLDS = {
    "AI": 28,
    "DMS": 101,
    "MD": 114,
    "BLA": 35,
    "LH": 103,
}

MERGESEQ_RAW_BARCODE_COLUMNS = {
    "Bar1": "AI",
    "Bar2": "DMS",
    "Bar3": "MD",
    "Bar4": "BLA",
    "Bar5": "LH",
}

MERGESEQ_BARCODE_BIN_WIDTHS = {
    "AI": 2,
    "DMS": 5,
    "MD": 5,
    "BLA": 2,
    "LH": 5,
}


@dataclass(frozen=True)
class SpiderSeqLayer:
    """A matrix with its cell and feature indexes."""

    matrix: Any
    cells: pd.Index
    features: pd.Index
    orientation: str


@dataclass(frozen=True)
class SpiderSeqTask:
    """An aligned binary prediction task."""

    features: pd.DataFrame
    labels: pd.Series
    metadata: pd.DataFrame
    outcome: str
    task_type: str


@dataclass(frozen=True)
class SpiderSeqExpressionData:
    """An expression matrix aligned to cohort metadata."""

    matrix: Any
    cells: pd.Index
    features: pd.Index
    metadata: pd.DataFrame


@dataclass(frozen=True)
class MergeSeqExpressionData:
    """MERGE-seq counts and labels aligned to the excitatory-cell cohort."""

    counts: sparse.csr_matrix
    cells: pd.Index
    features: pd.Index
    metadata: pd.DataFrame
    labels: pd.DataFrame


@dataclass(frozen=True)
class RawExpressionBlock:
    """One raw cells-by-features count matrix with its original identifiers."""

    counts: sparse.csr_matrix
    cells: pd.Index
    feature_ids: pd.Index
    feature_symbols: pd.Index
    sample: str
    source: str


def load_10x_expression_block(
    matrix_path: str | Path,
    genes_path: str | Path,
    barcodes_path: str | Path,
    *,
    sample: str,
    cell_prefix: str,
) -> RawExpressionBlock:
    """Load a raw 10x matrix as cells by features without cohort filtering."""

    matrix_path = Path(matrix_path)
    genes_path = Path(genes_path)
    barcodes_path = Path(barcodes_path)
    features = pd.read_csv(genes_path, sep="\t", header=None)
    if features.shape[1] < 2:
        raise ValueError(f"Expected feature IDs and symbols in {genes_path}")
    feature_ids = pd.Index(features.iloc[:, 0].astype(str), name="feature_id")
    feature_symbols = pd.Index(features.iloc[:, 1].astype(str), name="feature_symbol")

    barcodes = pd.read_csv(barcodes_path, sep="\t", header=None).iloc[:, 0].astype(str)
    barcodes = barcodes.str.replace(r"-1$", "", regex=True)
    cells = pd.Index(cell_prefix + barcodes, name="cell_id")
    with gzip.open(matrix_path, "rb") as handle:
        counts = mmread(handle).tocsr().T
    counts = counts.astype(np.int32, copy=False)

    if counts.shape != (len(cells), len(feature_ids)):
        raise ValueError(
            f"10x dimensions do not match identifiers for {sample}: "
            f"{counts.shape} versus {(len(cells), len(feature_ids))}"
        )
    if not cells.is_unique:
        raise ValueError(f"Raw cell IDs are duplicated for {sample}")
    return RawExpressionBlock(
        counts=counts,
        cells=cells,
        feature_ids=feature_ids,
        feature_symbols=feature_symbols,
        sample=sample,
        source=str(matrix_path),
    )


def load_spiderseq_wta_archive(
    archive_path: str | Path,
    *,
    chunksize: int = 256,
) -> dict[str, RawExpressionBlock]:
    """Stream the three raw SPIDER-seq WTA CSVs into sparse count blocks."""

    import re
    import tarfile

    archive_path = Path(archive_path)
    blocks: dict[str, RawExpressionBlock] = {}
    with tarfile.open(archive_path) as archive:
        members = [
            member
            for member in archive.getmembers()
            if member.isfile() and member.name.endswith("_expression_matrix.csv.gz")
        ]
        if len(members) != 3:
            raise ValueError("Expected exactly three SPIDER-seq WTA matrices")

        for member in sorted(members, key=lambda value: value.name):
            match = re.search(r"_(Adult[123])_expression_matrix", member.name)
            if match is None:
                raise ValueError(f"Cannot infer adult from {member.name}")
            sample = match.group(1)
            extracted = archive.extractfile(member)
            if extracted is None:
                raise FileNotFoundError(member.name)

            matrices: list[sparse.csr_matrix] = []
            cell_parts: list[pd.Index] = []
            feature_symbols: pd.Index | None = None
            with gzip.GzipFile(fileobj=extracted) as handle:
                reader = pd.read_csv(
                    handle,
                    comment="#",
                    chunksize=chunksize,
                    dtype={"Cell_Index": str},
                )
                for chunk in reader:
                    if "Cell_Index" not in chunk:
                        raise KeyError(f"Cell_Index is missing from {member.name}")
                    chunk_cells = chunk.pop("Cell_Index").astype(str)
                    chunk_features = pd.Index(chunk.columns.astype(str))
                    if feature_symbols is None:
                        feature_symbols = chunk_features
                    elif not chunk_features.equals(feature_symbols):
                        raise ValueError(f"Gene columns changed within {member.name}")
                    matrices.append(
                        sparse.csr_matrix(
                            chunk.to_numpy(dtype=np.int32, copy=False)
                        )
                    )
                    cell_parts.append(
                        pd.Index(sample + "_" + chunk_cells, name="cell_id")
                    )

            if feature_symbols is None or not matrices:
                raise ValueError(f"No expression rows found in {member.name}")
            cells = cell_parts[0].append(cell_parts[1:])
            counts = sparse.vstack(matrices, format="csr", dtype=np.int32)
            if counts.shape != (len(cells), len(feature_symbols)):
                raise ValueError(f"WTA dimensions do not match identifiers for {sample}")
            if not cells.is_unique:
                raise ValueError(f"Raw cell IDs are duplicated for {sample}")
            blocks[sample] = RawExpressionBlock(
                counts=counts,
                cells=cells,
                feature_ids=pd.Index(feature_symbols, name="feature_id"),
                feature_symbols=pd.Index(feature_symbols, name="feature_symbol"),
                sample=sample,
                source=f"{archive_path}:{member.name}",
            )
    return blocks


def _object_root(
    extracted_root: str | Path = "data/SPIDERseq/extracted",
    object_name: str = "Adult.Ex",
) -> Path:
    root = Path(extracted_root).expanduser()
    object_candidate = root / object_name
    if (object_candidate / "manifest.json").is_file():
        candidate = object_candidate
    else:
        candidate = root
    if not (candidate / "manifest.json").is_file():
        raise FileNotFoundError(f"SPIDER-seq manifest not found: {candidate / 'manifest.json'}")
    return candidate.resolve()


def load_spiderseq_manifest(
    extracted_root: str | Path = "data/SPIDERseq/extracted",
    object_name: str = "Adult.Ex",
) -> dict[str, Any]:
    """Load an extracted SPIDER-seq object manifest."""

    root = _object_root(extracted_root, object_name)
    return json.loads((root / "manifest.json").read_text())


def load_spiderseq_metadata(
    extracted_root: str | Path = "data/SPIDERseq/extracted",
    object_name: str = "Adult.Ex",
) -> pd.DataFrame:
    """Load cell metadata with cell IDs as the index."""

    root = _object_root(extracted_root, object_name)
    manifest = load_spiderseq_manifest(root, object_name)
    metadata = pd.read_csv(root / manifest["cell_metadata"], index_col="cell_id")
    metadata.index = metadata.index.astype(str)
    metadata.index.name = "cell_id"
    if not metadata.index.is_unique:
        raise ValueError("Cell IDs are not unique")
    if len(metadata) != manifest["cells"]:
        raise ValueError("Metadata row count does not match the manifest")
    return metadata


def load_spiderseq_layer(
    extracted_root: str | Path = "data/SPIDERseq/extracted",
    object_name: str = "Adult.Ex",
    assay: str = "RNA",
    layer: str = "counts",
    *,
    cells_by_features: bool = True,
    mmap_dense: bool = True,
) -> SpiderSeqLayer:
    """Load one assay layer and verify its feature and cell indexes."""

    root = _object_root(extracted_root, object_name)
    manifest = load_spiderseq_manifest(root, object_name)
    try:
        layer_info = manifest["assays"][assay]["layers"][layer]
    except (KeyError, TypeError) as exc:
        raise KeyError(f"Layer not found: {assay}/{layer}") from exc

    features = pd.read_csv(root / layer_info["features"], sep="\t", header=None)[0]
    cells = pd.read_csv(root / layer_info["cells"], sep="\t", header=None)[0]
    features = pd.Index(features.astype(str), name="feature_id")
    cells = pd.Index(cells.astype(str), name="cell_id")

    matrix_path = root / layer_info["matrix"]
    if layer_info["matrix_format"] == "matrix_market_gzip":
        with gzip.open(matrix_path, "rb") as handle:
            matrix = mmread(handle).tocsr()
    elif layer_info["matrix_format"].startswith("numpy_npy"):
        matrix = np.load(matrix_path, mmap_mode="r" if mmap_dense else None)
    else:
        raise ValueError(f"Unsupported matrix format: {layer_info['matrix_format']}")

    expected_shape = (len(features), len(cells))
    if matrix.shape != expected_shape:
        raise ValueError(f"Matrix shape {matrix.shape} does not match {expected_shape}")
    if cells_by_features:
        matrix = matrix.T.tocsr() if sparse.issparse(matrix) else matrix.T
        orientation = "cells_by_features"
    else:
        orientation = "features_by_cells"
    return SpiderSeqLayer(matrix, cells, features, orientation)


def load_spiderseq_reduction(
    extracted_root: str | Path = "data/SPIDERseq/extracted",
    object_name: str = "Adult.Ex",
    reduction: str = "pca",
) -> pd.DataFrame:
    """Load a Seurat reduction as a cell-indexed table."""

    root = _object_root(extracted_root, object_name)
    manifest = load_spiderseq_manifest(root, object_name)
    reductions = manifest.get("reductions", {})
    if not isinstance(reductions, dict) or reduction not in reductions:
        raise KeyError(f"Reduction not found: {reduction}")
    table = pd.read_csv(root / reductions[reduction]["embeddings"], index_col="cell_id")
    table.index = table.index.astype(str)
    return table


def get_projection_targets(
    metadata: pd.DataFrame,
    targets: Iterable[str] | None = None,
) -> list[str]:
    """Return available projection-target columns in a stable order."""

    requested = list(targets or SPIDERSEQ_TARGETS)
    available = [target for target in requested if target in metadata.columns]
    if not available:
        raise ValueError("No SPIDER-seq projection-target columns were found")
    return available


def build_excitatory_analysis_masks(metadata: pd.DataFrame) -> pd.DataFrame:
    """Create common cell-selection masks, including the paper's ML subset."""

    index = metadata.index
    main_type = metadata.get("MainType", pd.Series("", index=index)).astype(str)
    barcode_count = pd.to_numeric(metadata.get("BC_num", 0), errors="coerce").fillna(0)
    ex_subtype = metadata.get("Ex_subtype", pd.Series("", index=index)).astype(str)
    sample = metadata.get("sample", pd.Series("", index=index)).astype(str)
    masks = pd.DataFrame(index=index)
    masks["excitatory"] = main_type.str.casefold().eq("excitatory")
    masks["barcoded"] = barcode_count.gt(0)
    masks["paper_ml_subset"] = masks["barcoded"] & (
        ex_subtype.eq("IT") | (ex_subtype.eq("PT") & sample.eq("Adult1"))
    )
    return masks


def summarize_dataset_inventory(
    extracted_root: str | Path = "data/SPIDERseq/extracted",
    object_name: str = "Adult.Ex",
) -> pd.DataFrame:
    """Summarize assay layers without loading their matrices."""

    manifest = load_spiderseq_manifest(extracted_root, object_name)
    records = []
    for assay_name, assay in manifest["assays"].items():
        for layer_name, layer in assay["layers"].items():
            total = layer["rows"] * layer["columns"]
            records.append(
                {
                    "object": object_name,
                    "assay": assay_name,
                    "layer": layer_name,
                    "features": layer["rows"],
                    "cells": layer["columns"],
                    "nonzero": layer["nonzero"],
                    "density": layer["nonzero"] / total if total else np.nan,
                    "storage_class": layer["storage_class"],
                    "matrix_format": layer["matrix_format"],
                }
            )
    return pd.DataFrame.from_records(records)


def summarize_metadata_missingness(metadata: pd.DataFrame) -> pd.DataFrame:
    """Report missingness and cardinality for every metadata column."""

    rows = len(metadata)
    result = pd.DataFrame(
        {
            "dtype": metadata.dtypes.astype(str),
            "missing": metadata.isna().sum(),
            "missing_fraction": metadata.isna().mean(),
            "unique_nonmissing": metadata.nunique(dropna=True),
        }
    )
    result.index.name = "column"
    result["complete"] = result["missing"].eq(0)
    result["rows"] = rows
    return result.sort_values("missing_fraction", ascending=False, kind="stable")


def summarize_sample_composition(metadata: pd.DataFrame) -> pd.DataFrame:
    """Summarize cells, barcode detection, and QC by biological sample."""

    working = metadata.copy()
    working["_barcoded"] = pd.to_numeric(working["BC_num"], errors="coerce").gt(0)
    grouped = working.groupby("sample", dropna=False)
    result = grouped.agg(
        cells=("_barcoded", "size"),
        barcoded_cells=("_barcoded", "sum"),
        median_nCount_RNA=("nCount_RNA", "median"),
        median_nFeature_RNA=("nFeature_RNA", "median"),
        median_percent_mt=("percent.mt", "median"),
        subtypes=("SubType", "nunique"),
    )
    result["barcoded_fraction"] = result["barcoded_cells"] / result["cells"]
    return result.reset_index()


def summarize_qc_by_group(
    metadata: pd.DataFrame,
    group_by: Iterable[str] = ("sample", "BC_label"),
    qc_columns: Iterable[str] = SPIDERSEQ_QC_COLUMNS,
) -> pd.DataFrame:
    """Return count, median, and interquartile range for QC metrics."""

    groups = list(group_by)
    metrics = [column for column in qc_columns if column in metadata.columns]
    missing_groups = [column for column in groups if column not in metadata.columns]
    if missing_groups:
        raise KeyError(f"Grouping columns not found: {missing_groups}")
    records = []
    for keys, frame in metadata.groupby(groups, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(groups, keys, strict=True))
        for metric in metrics:
            values = pd.to_numeric(frame[metric], errors="coerce")
            records.append(
                {
                    **base,
                    "metric": metric,
                    "cells": len(frame),
                    "mean": values.mean(),
                    "q25": values.quantile(0.25),
                    "median": values.median(),
                    "q75": values.quantile(0.75),
                }
            )
    return pd.DataFrame.from_records(records)


def summarize_target_values(
    metadata: pd.DataFrame,
    targets: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Describe zero, positive, and missing values for each projection target."""

    targets = get_projection_targets(metadata, targets)
    records = []
    for target in targets:
        values = pd.to_numeric(metadata[target], errors="coerce")
        positive = values[values.gt(0)]
        records.append(
            {
                "target": target,
                "cells": len(values),
                "measured": values.notna().sum(),
                "missing": values.isna().sum(),
                "zero": values.eq(0).sum(),
                "positive": values.gt(0).sum(),
                "unique_nonmissing": values.nunique(dropna=True),
                "min_positive": positive.min(),
                "q25_positive": positive.quantile(0.25),
                "median_positive": positive.median(),
                "q75_positive": positive.quantile(0.75),
                "max_positive": positive.max(),
            }
        )
    return pd.DataFrame.from_records(records)


def summarize_target_coverage(
    metadata: pd.DataFrame,
    targets: Iterable[str] | None = None,
    sample_column: str = "sample",
) -> pd.DataFrame:
    """Summarize target measurement and prevalence within every sample."""

    targets = get_projection_targets(metadata, targets)
    if sample_column not in metadata.columns:
        raise KeyError(f"Sample column not found: {sample_column}")
    long = metadata[[sample_column, *targets]].melt(
        id_vars=sample_column,
        var_name="target",
        value_name="value",
    )
    long["measured"] = long["value"].notna()
    long["positive"] = long["value"].gt(0) & long["measured"]
    result = (
        long.groupby([sample_column, "target"], dropna=False, observed=True)
        .agg(
            cells=("value", "size"),
            measured=("measured", "sum"),
            positive=("positive", "sum"),
        )
        .reset_index()
    )
    result["missing"] = result["cells"] - result["measured"]
    result["negative"] = result["measured"] - result["positive"]
    result["measured_fraction"] = result["measured"] / result["cells"]
    result["positive_prevalence"] = np.where(
        result["measured"].gt(0),
        result["positive"] / result["measured"],
        np.nan,
    )
    return result.sort_values(["target", sample_column]).reset_index(drop=True)


def target_availability_matrix(
    coverage: pd.DataFrame,
    sample_column: str = "sample",
) -> pd.DataFrame:
    """Pivot measured fractions into a sample-by-target matrix."""

    return coverage.pivot(
        index=sample_column,
        columns="target",
        values="measured_fraction",
    ).sort_index()


def summarize_target_prevalence(
    metadata: pd.DataFrame,
    targets: Iterable[str] | None = None,
    sample_column: str = "sample",
) -> pd.DataFrame:
    """Aggregate target prevalence and animal support."""

    coverage = summarize_target_coverage(metadata, targets, sample_column)
    records = []
    for target, frame in coverage.groupby("target", observed=True):
        positive = int(frame["positive"].sum())
        measured = int(frame["measured"].sum())
        positive_shares = frame["positive"] / positive if positive else pd.Series(dtype=float)
        records.append(
            {
                "target": target,
                "measured": measured,
                "missing": int(frame["missing"].sum()),
                "positive": positive,
                "negative": int(frame["negative"].sum()),
                "positive_prevalence": positive / measured if measured else np.nan,
                "measured_samples": int(frame["measured"].gt(0).sum()),
                "positive_samples": int(frame["positive"].gt(0).sum()),
                "samples_with_both_classes": int(
                    (frame["positive"].gt(0) & frame["negative"].gt(0)).sum()
                ),
                "largest_positive_sample_share": (
                    float(positive_shares.max()) if positive else np.nan
                ),
            }
        )
    return pd.DataFrame.from_records(records).sort_values(
        "positive_prevalence", ascending=False
    )


def assess_target_modelability(
    metadata: pd.DataFrame,
    targets: Iterable[str] | None = None,
    *,
    min_positive: int = 50,
    min_negative: int = 50,
    min_measured_samples: int = 2,
    max_positive_sample_share: float = 0.8,
) -> pd.DataFrame:
    """Flag targets that cannot support meaningful animal-held-out evaluation."""

    result = summarize_target_prevalence(metadata, targets).copy()
    result["enough_positives"] = result["positive"].ge(min_positive)
    result["enough_negatives"] = result["negative"].ge(min_negative)
    result["enough_measured_samples"] = result["measured_samples"].ge(
        min_measured_samples
    )
    result["supports_grouped_validation"] = result["samples_with_both_classes"].ge(
        min_measured_samples
    )
    result["positive_sample_concentration_ok"] = (
        result["largest_positive_sample_share"].le(max_positive_sample_share)
    )

    def classify(row: pd.Series) -> str:
        essentials = (
            row["enough_positives"],
            row["enough_negatives"],
            row["enough_measured_samples"],
            row["supports_grouped_validation"],
        )
        if not all(essentials):
            return "not_ready"
        if not row["positive_sample_concentration_ok"]:
            return "caution"
        return "ready"

    def issues(row: pd.Series) -> str:
        found = []
        if not row["enough_positives"]:
            found.append("few_positives")
        if not row["enough_negatives"]:
            found.append("few_negatives")
        if not row["enough_measured_samples"]:
            found.append("limited_measurement_across_samples")
        if not row["supports_grouped_validation"]:
            found.append("insufficient_samples_with_both_classes")
        if not row["positive_sample_concentration_ok"]:
            found.append("positives_concentrated_in_one_sample")
        return ";".join(found)

    result["readiness"] = result.apply(classify, axis=1)
    result["issues"] = result.apply(issues, axis=1)
    return result.sort_values(["readiness", "positive"], ascending=[True, False])


def barcode_consistency_report(
    metadata: pd.DataFrame,
    targets: Iterable[str] | None = None,
    sample_column: str = "sample",
) -> dict[str, pd.DataFrame]:
    """Compare barcode metadata against positive projection-target counts."""

    targets = get_projection_targets(metadata, targets)
    values = metadata[targets].apply(pd.to_numeric, errors="coerce")
    check = pd.DataFrame(index=metadata.index)
    check[sample_column] = metadata[sample_column]
    check["measured_targets"] = values.notna().sum(axis=1)
    check["positive_targets"] = values.gt(0).sum(axis=1)
    check["BC_num"] = pd.to_numeric(metadata["BC_num"], errors="coerce")
    check["BC_label"] = metadata["BC_label"].astype("string")
    check["bc_num_matches"] = check["BC_num"].eq(check["positive_targets"])
    expected_label = np.where(check["positive_targets"].gt(0), "Barcoded", "Unbarcoded")
    check["bc_label_matches"] = check["BC_label"].eq(expected_label)

    summary_records = []
    groups = [("all", check), *list(check.groupby(sample_column, dropna=False))]
    for group, frame in groups:
        summary_records.append(
            {
                sample_column: group,
                "cells": len(frame),
                "barcoded_by_targets": int(frame["positive_targets"].gt(0).sum()),
                "barcoded_by_BC_num": int(frame["BC_num"].gt(0).sum()),
                "bc_num_matches": int(frame["bc_num_matches"].sum()),
                "bc_num_match_fraction": frame["bc_num_matches"].mean(),
                "bc_label_matches": int(frame["bc_label_matches"].sum()),
                "bc_label_match_fraction": frame["bc_label_matches"].mean(),
            }
        )
    mismatches = check.loc[~check["bc_num_matches"] | ~check["bc_label_matches"]].copy()
    return {
        "summary": pd.DataFrame.from_records(summary_records),
        "mismatches": mismatches,
        "cell_checks": check,
    }


def summarize_projection_multiplicity(
    metadata: pd.DataFrame,
    targets: Iterable[str] | None = None,
    sample_column: str = "sample",
) -> pd.DataFrame:
    """Count how many positive targets each cell has."""

    targets = get_projection_targets(metadata, targets)
    positive_count = metadata[targets].gt(0).sum(axis=1)
    frame = pd.DataFrame(
        {sample_column: metadata[sample_column], "positive_targets": positive_count}
    )
    records = []
    groups = [("all", frame), *list(frame.groupby(sample_column, dropna=False))]
    for group, group_frame in groups:
        counts = group_frame["positive_targets"].value_counts().sort_index()
        for n_targets, cells in counts.items():
            records.append(
                {
                    sample_column: group,
                    "positive_targets": int(n_targets),
                    "cells": int(cells),
                    "fraction": cells / len(group_frame),
                }
            )
    return pd.DataFrame.from_records(records)


def summarize_projection_pairs(
    metadata: pd.DataFrame,
    targets: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Calculate pairwise co-projection, Jaccard, and conditional probabilities."""

    targets = get_projection_targets(metadata, targets)
    values = metadata[targets].apply(pd.to_numeric, errors="coerce")
    records = []
    for index, target_a in enumerate(targets):
        for target_b in targets[index + 1 :]:
            valid = values[target_a].notna() & values[target_b].notna()
            a_positive = values[target_a].gt(0) & valid
            b_positive = values[target_b].gt(0) & valid
            co_positive = int((a_positive & b_positive).sum())
            union_positive = int((a_positive | b_positive).sum())
            a_count = int(a_positive.sum())
            b_count = int(b_positive.sum())
            records.append(
                {
                    "target_a": target_a,
                    "target_b": target_b,
                    "both_measured": int(valid.sum()),
                    "a_positive": a_count,
                    "b_positive": b_count,
                    "co_positive": co_positive,
                    "jaccard": co_positive / union_positive if union_positive else np.nan,
                    "p_b_given_a": co_positive / a_count if a_count else np.nan,
                    "p_a_given_b": co_positive / b_count if b_count else np.nan,
                }
            )
    return pd.DataFrame.from_records(records).sort_values(
        ["co_positive", "jaccard"], ascending=False
    )


def summarize_projection_by_group(
    metadata: pd.DataFrame,
    group_column: str,
    targets: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Calculate target prevalence within a subtype, layer, or other group."""

    if group_column not in metadata.columns:
        raise KeyError(f"Grouping column not found: {group_column}")
    targets = get_projection_targets(metadata, targets)
    long = metadata[[group_column, *targets]].melt(
        id_vars=group_column,
        var_name="target",
        value_name="value",
    )
    long["measured"] = long["value"].notna()
    long["positive"] = long["value"].gt(0) & long["measured"]
    result = (
        long.groupby([group_column, "target"], dropna=False, observed=True)
        .agg(measured=("measured", "sum"), positive=("positive", "sum"))
        .reset_index()
    )
    result["negative"] = result["measured"] - result["positive"]
    result["positive_prevalence"] = np.where(
        result["measured"].gt(0),
        result["positive"] / result["measured"],
        np.nan,
    )
    return result


def summarize_projection_modules(
    metadata: pd.DataFrame,
    group_columns: Iterable[str] = ("sample", "Ex_subtype", "SubType_Layer"),
    module_column: str = "Proj_module",
) -> pd.DataFrame:
    """Summarize projection-module composition across biological groups."""

    records = []
    for group_column in group_columns:
        if group_column not in metadata.columns or module_column not in metadata.columns:
            continue
        subset = metadata[[group_column, module_column]].dropna()
        counts = (
            subset.groupby([group_column, module_column], observed=True)
            .size()
            .rename("cells")
            .reset_index()
        )
        counts["fraction_within_group"] = counts["cells"] / counts.groupby(
            group_column, observed=True
        )["cells"].transform("sum")
        counts = counts.rename(
            columns={group_column: "group", module_column: "projection_module"}
        )
        counts.insert(0, "grouping", group_column)
        records.append(counts)
    if not records:
        return pd.DataFrame(
            columns=["grouping", "group", "projection_module", "cells", "fraction_within_group"]
        )
    return pd.concat(records, ignore_index=True)


def summarize_leave_one_sample_out_feasibility(
    metadata: pd.DataFrame,
    targets: Iterable[str] | None = None,
    sample_column: str = "sample",
) -> pd.DataFrame:
    """Report class support for every target and held-out sample."""

    targets = get_projection_targets(metadata, targets)
    records = []
    for target in targets:
        values = pd.to_numeric(metadata[target], errors="coerce")
        for held_out in metadata[sample_column].drop_duplicates():
            test_mask = metadata[sample_column].eq(held_out)
            train_values = values.loc[~test_mask].dropna()
            test_values = values.loc[test_mask].dropna()
            train_positive = int(train_values.gt(0).sum())
            test_positive = int(test_values.gt(0).sum())
            train_negative = int(train_values.eq(0).sum())
            test_negative = int(test_values.eq(0).sum())
            records.append(
                {
                    "target": target,
                    "held_out_sample": held_out,
                    "train_measured": len(train_values),
                    "train_positive": train_positive,
                    "train_negative": train_negative,
                    "test_measured": len(test_values),
                    "test_positive": test_positive,
                    "test_negative": test_negative,
                    "train_has_both_classes": train_positive > 0 and train_negative > 0,
                    "test_has_both_classes": test_positive > 0 and test_negative > 0,
                }
            )
    return pd.DataFrame.from_records(records)


def summarize_split_readiness(split_feasibility: pd.DataFrame) -> pd.DataFrame:
    """Collapse fold-level support into one row per target."""

    required = {"target", "train_has_both_classes", "test_has_both_classes"}
    missing = required.difference(split_feasibility.columns)
    if missing:
        raise KeyError(f"Split-feasibility columns not found: {sorted(missing)}")
    frame = split_feasibility.copy()
    frame["valid_fold"] = (
        frame["train_has_both_classes"] & frame["test_has_both_classes"]
    )
    result = (
        frame.groupby("target", observed=True)
        .agg(
            folds=("valid_fold", "size"),
            valid_folds=("valid_fold", "sum"),
            minimum_test_positives=("test_positive", "min"),
            minimum_test_negatives=("test_negative", "min"),
        )
        .reset_index()
    )
    result["all_folds_valid"] = result["valid_folds"].eq(result["folds"])
    return result.sort_values(["all_folds_valid", "valid_folds", "target"], ascending=[False, False, True])


def audit_leakage_columns(metadata: pd.DataFrame) -> pd.DataFrame:
    """Identify metadata that must not be used as expression-model features."""

    records = []
    target_set = set(get_projection_targets(metadata))
    for column in metadata.columns:
        if column in target_set:
            category, reason = "direct_outcome", "Individual projection target label"
        elif column in SPIDERSEQ_LEAKAGE_COLUMNS:
            category, reason = SPIDERSEQ_LEAKAGE_COLUMNS[column]
        else:
            continue
        records.append({"column": column, "category": category, "reason": reason})
    return pd.DataFrame.from_records(records).sort_values(["category", "column"])


def summarize_pca_group_association(
    metadata: pd.DataFrame,
    embeddings: pd.DataFrame,
    group_columns: Iterable[str] = ("sample", "SubType_Layer", "SubType", "BC_label"),
) -> pd.DataFrame:
    """Measure the fraction of each PC's variance explained by group means."""

    common = embeddings.index.intersection(metadata.index)
    pca = embeddings.loc[common].apply(pd.to_numeric, errors="coerce")
    records = []
    for group_column in group_columns:
        if group_column not in metadata.columns:
            continue
        groups = metadata.loc[common, group_column].astype("string").fillna("<missing>")
        for component in pca.columns:
            values = pca[component]
            valid = values.notna() & groups.notna()
            y = values.loc[valid]
            g = groups.loc[valid]
            total_ss = float(((y - y.mean()) ** 2).sum())
            means = y.groupby(g, observed=True).mean()
            counts = g.value_counts()
            between_ss = float((((means - y.mean()) ** 2) * counts.loc[means.index]).sum())
            records.append(
                {
                    "grouping": group_column,
                    "component": component,
                    "cells": len(y),
                    "groups": g.nunique(),
                    "eta_squared": between_ss / total_ss if total_ss else np.nan,
                }
            )
    return pd.DataFrame.from_records(records).sort_values(
        ["grouping", "eta_squared"], ascending=[True, False]
    )


def summarize_gene_detection(
    extracted_root: str | Path = "data/SPIDERseq/extracted",
    object_name: str = "Adult.Ex",
    assay: str = "RNA",
    layer: str = "counts",
) -> pd.DataFrame:
    """Load an expression layer and summarize detection for every feature."""

    loaded = load_spiderseq_layer(
        extracted_root,
        object_name,
        assay,
        layer,
        cells_by_features=True,
    )
    matrix = loaded.matrix
    if sparse.issparse(matrix):
        detected = np.asarray(matrix.getnnz(axis=0)).ravel()
        total = np.asarray(matrix.sum(axis=0)).ravel()
    else:
        detected = np.count_nonzero(matrix, axis=0)
        total = np.asarray(matrix.sum(axis=0)).ravel()
    return pd.DataFrame(
        {
            "detected_cells": detected,
            "detected_fraction": detected / len(loaded.cells),
            "total_expression": total,
        },
        index=loaded.features,
    ).sort_values("detected_cells", ascending=False)


def run_spiderseq_exploration(
    extracted_root: str | Path = "data/SPIDERseq/extracted",
    object_name: str = "Adult.Ex",
    *,
    include_pca: bool = True,
) -> dict[str, pd.DataFrame]:
    """Generate the standard metadata-first exploratory report tables."""

    metadata = load_spiderseq_metadata(extracted_root, object_name)
    targets = get_projection_targets(metadata)
    masks = build_excitatory_analysis_masks(metadata)
    barcoded_metadata = metadata.loc[masks["barcoded"]]
    coverage = summarize_target_coverage(metadata, targets)
    barcode = barcode_consistency_report(metadata, targets)
    reports = {
        "inventory": summarize_dataset_inventory(extracted_root, object_name),
        "metadata_missingness": summarize_metadata_missingness(metadata),
        "analysis_masks": masks,
        "sample_composition": summarize_sample_composition(metadata),
        "qc_by_sample_barcode": summarize_qc_by_group(metadata),
        "target_value_summary": summarize_target_values(metadata, targets),
        "target_coverage": coverage,
        "target_availability": target_availability_matrix(coverage),
        "target_prevalence": summarize_target_prevalence(metadata, targets),
        "target_prevalence_barcoded": summarize_target_prevalence(
            barcoded_metadata, targets
        ),
        "target_modelability": assess_target_modelability(metadata, targets),
        "target_modelability_barcoded": assess_target_modelability(
            barcoded_metadata, targets
        ),
        "barcode_consistency": barcode["summary"],
        "barcode_mismatches": barcode["mismatches"],
        "projection_multiplicity": summarize_projection_multiplicity(metadata, targets),
        "projection_pairs": summarize_projection_pairs(metadata, targets),
        "projection_modules": summarize_projection_modules(metadata),
        "projection_by_subtype": summarize_projection_by_group(metadata, "SubType", targets),
        "projection_by_layer": summarize_projection_by_group(
            metadata, "SubType_Layer", targets
        ),
        "split_feasibility": summarize_leave_one_sample_out_feasibility(
            metadata, targets
        ),
        "leakage_audit": audit_leakage_columns(metadata),
    }
    reports["split_readiness"] = summarize_split_readiness(
        reports["split_feasibility"]
    )
    if include_pca:
        pca = load_spiderseq_reduction(extracted_root, object_name, "pca")
        reports["pca_group_association"] = summarize_pca_group_association(
            metadata, pca
        )
    return reports


def select_spiderseq_paper_cohort(metadata: pd.DataFrame) -> pd.DataFrame:
    """Apply the IT/PT barcode-cell rule used in the released Figure 7 code."""

    required = {"BC_num", "Ex_subtype", "sample"}
    missing = required.difference(metadata.columns)
    if missing:
        raise KeyError(f"Missing cohort columns: {sorted(missing)}")
    barcoded = pd.to_numeric(metadata["BC_num"], errors="coerce").fillna(0).gt(0)
    include = metadata["Ex_subtype"].eq("IT") | (
        metadata["Ex_subtype"].eq("PT") & metadata["sample"].eq("Adult1")
    )
    return metadata.loc[barcoded & include].copy()


def prepare_spiderseq_transcriptome_features(
    extracted_root: str | Path = "data/SPIDERseq/extracted",
    object_name: str = "Adult.Ex",
    *,
    n_components: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and align the paper-style cohort with its leading integrated PCs."""

    if n_components < 1:
        raise ValueError("n_components must be positive")
    metadata = load_spiderseq_metadata(extracted_root, object_name)
    cohort = select_spiderseq_paper_cohort(metadata)
    pca = load_spiderseq_reduction(extracted_root, object_name, "pca")
    if pca.index.has_duplicates:
        raise ValueError("PCA cell IDs are not unique")
    missing_cells = cohort.index.difference(pca.index)
    if not missing_cells.empty:
        raise ValueError(f"PCA is missing {len(missing_cells)} cohort cells")
    if pca.shape[1] < n_components:
        raise ValueError(
            f"Requested {n_components} PCs, but only {pca.shape[1]} are available"
        )
    features = pca.loc[cohort.index].iloc[:, :n_components].astype("float32")
    if features.isna().any(axis=None):
        raise ValueError("PCA features contain missing values")
    return features, cohort


def prepare_spiderseq_binary_task(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    outcome: str,
    *,
    task_type: str,
) -> SpiderSeqTask:
    """Construct a module or projection-target one-vs-rest task."""

    if not features.index.is_unique or not metadata.index.is_unique:
        raise ValueError("Feature and metadata indexes must be unique")
    if not features.index.equals(metadata.index):
        raise ValueError("Features and metadata must have identical ordered indexes")

    if task_type == "module":
        if "Proj_module" not in metadata:
            raise KeyError("Proj_module is missing from metadata")
        valid = metadata["Proj_module"].notna()
        labels = metadata.loc[valid, "Proj_module"].eq(outcome).astype("int8")
    elif task_type == "target":
        if outcome not in metadata:
            raise KeyError(f"Projection target is missing: {outcome}")
        values = pd.to_numeric(metadata[outcome], errors="coerce")
        valid = values.notna()
        labels = values.loc[valid].gt(0).astype("int8")
    else:
        raise ValueError("task_type must be 'module' or 'target'")

    task_features = features.loc[valid]
    task_metadata = metadata.loc[valid]
    labels.name = "label"
    if labels.nunique() != 2:
        raise ValueError(f"{outcome} does not contain both outcome classes")
    return SpiderSeqTask(
        features=task_features,
        labels=labels,
        metadata=task_metadata,
        outcome=outcome,
        task_type=task_type,
    )


def make_stratified_folds(
    labels: pd.Series,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create reproducible stratified folds for a binary task."""

    from sklearn.model_selection import StratifiedKFold

    counts = labels.value_counts()
    if len(counts) != 2:
        raise ValueError("Exactly two classes are required")
    if counts.min() < n_splits:
        raise ValueError(
            f"The minority class has {counts.min()} cells, fewer than {n_splits} folds"
        )
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    placeholder = np.zeros(len(labels), dtype="int8")
    return list(splitter.split(placeholder, labels.to_numpy()))


def spiderseq_paper_xgb_params(
    *,
    random_state: int = 42,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the released paper parameters plus an explicit reproducibility seed."""

    params = {**SPIDERSEQ_PAPER_XGB_PARAMS, "seed": random_state}
    if overrides:
        params.update(overrides)
    return params


def summarize_binary_predictions(
    labels: Sequence[int] | np.ndarray | pd.Series,
    probabilities: Sequence[float] | np.ndarray | pd.Series,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Calculate discrimination and threshold-based binary metrics."""

    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    observed = np.asarray(labels, dtype="int8")
    probability = np.asarray(probabilities, dtype="float64")
    predicted = probability >= threshold
    return {
        "roc_auc": float(roc_auc_score(observed, probability)),
        "average_precision": float(average_precision_score(observed, probability)),
        "accuracy": float(accuracy_score(observed, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(observed, predicted)),
        "precision": float(precision_score(observed, predicted, zero_division=0)),
        "recall": float(recall_score(observed, predicted, zero_division=0)),
        "f1": float(f1_score(observed, predicted, zero_division=0)),
    }


def make_binary_roc_curve(
    labels: Sequence[int] | np.ndarray | pd.Series,
    probabilities: Sequence[float] | np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Return false-positive and true-positive coordinates for an ROC curve."""

    from sklearn.metrics import roc_curve

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        labels, probabilities
    )
    return pd.DataFrame(
        {
            "false_positive_rate": false_positive_rate,
            "true_positive_rate": true_positive_rate,
            "threshold": thresholds,
        }
    )


def run_spiderseq_xgb_benchmark(
    task: SpiderSeqTask,
    *,
    experiment: str = "transcriptome",
    labels: pd.Series | None = None,
    n_splits: int = 5,
    max_rounds: int = 1000,
    early_stopping_rounds: int = 5,
    random_state: int = 42,
    parameter_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select boosting rounds and produce out-of-fold XGBoost predictions."""

    import xgboost as xgb

    features = task.features
    observed = task.labels if labels is None else labels
    observed = observed.reindex(features.index)
    if observed.isna().any():
        raise ValueError("Labels are not aligned to the feature matrix")
    observed = observed.astype("int8")
    folds = make_stratified_folds(
        observed,
        n_splits=n_splits,
        random_state=random_state,
    )
    params = spiderseq_paper_xgb_params(
        random_state=random_state,
        overrides=parameter_overrides,
    )

    full_data = xgb.DMatrix(features, label=observed)
    cv_history = xgb.cv(
        params=params,
        dtrain=full_data,
        num_boost_round=max_rounds,
        folds=folds,
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=False,
    )
    validation_column = "test-logloss-mean"
    if validation_column not in cv_history:
        raise RuntimeError(f"XGBoost CV did not return {validation_column}")
    best_iteration = int(cv_history[validation_column].idxmin()) + 1
    cv_history = cv_history.copy()
    cv_history.insert(0, "iteration", np.arange(1, len(cv_history) + 1))

    probabilities = np.full(len(observed), np.nan, dtype="float64")
    fold_ids = np.full(len(observed), -1, dtype="int16")
    models = []
    importance_rows = []
    fold_metric_rows = []
    for fold_id, (train_index, test_index) in enumerate(folds, start=1):
        train_data = xgb.DMatrix(
            features.iloc[train_index],
            label=observed.iloc[train_index],
        )
        test_data = xgb.DMatrix(features.iloc[test_index])
        model = xgb.train(
            params=params,
            dtrain=train_data,
            num_boost_round=best_iteration,
            verbose_eval=False,
        )
        fold_probability = model.predict(test_data)
        probabilities[test_index] = fold_probability
        fold_ids[test_index] = fold_id
        models.append(model)

        fold_metrics = summarize_binary_predictions(
            observed.iloc[test_index], fold_probability
        )
        fold_metric_rows.append({"fold": fold_id, **fold_metrics})
        gains = model.get_score(importance_type="gain")
        importance_rows.extend(
            {
                "fold": fold_id,
                "feature": feature,
                "gain": float(gains.get(feature, 0.0)),
            }
            for feature in features.columns
        )

    if np.isnan(probabilities).any() or (fold_ids < 1).any():
        raise RuntimeError("Out-of-fold predictions are incomplete")

    metrics = summarize_binary_predictions(observed, probabilities)
    metrics.update(
        {
            "outcome": task.outcome,
            "task_type": task.task_type,
            "experiment": experiment,
            "cells": len(observed),
            "positive": int(observed.sum()),
            "negative": int((1 - observed).sum()),
            "prevalence": float(observed.mean()),
            "best_iteration": best_iteration,
        }
    )
    predictions = pd.DataFrame(
        {
            "observed": observed,
            "probability": probabilities,
            "predicted": (probabilities >= 0.5).astype("int8"),
            "fold": fold_ids,
            "outcome": task.outcome,
            "task_type": task.task_type,
            "experiment": experiment,
        },
        index=features.index,
    )
    for column in ("sample", "Ex_subtype", "Proj_module"):
        if column in task.metadata:
            predictions[column] = task.metadata[column]
    predictions.index.name = "cell_id"

    roc = make_binary_roc_curve(observed, probabilities)
    roc["outcome"] = task.outcome
    roc["task_type"] = task.task_type
    roc["experiment"] = experiment

    importance_by_fold = pd.DataFrame.from_records(importance_rows)
    importance = (
        importance_by_fold.groupby("feature", as_index=False, observed=True)["gain"]
        .agg(mean_gain="mean", sd_gain="std", nonzero_folds=lambda x: int(x.gt(0).sum()))
        .sort_values("mean_gain", ascending=False)
        .reset_index(drop=True)
    )
    importance["outcome"] = task.outcome
    importance["experiment"] = experiment

    return {
        "metrics": pd.DataFrame([metrics]),
        "predictions": predictions,
        "roc_curve": roc,
        "cv_history": cv_history,
        "fold_metrics": pd.DataFrame.from_records(fold_metric_rows),
        "feature_importance": importance,
        "models": models,
        "parameters": params,
    }


def prepare_spiderseq_expression_data(
    extracted_root: str | Path = "data/SPIDERseq/extracted",
    object_name: str = "Adult.Ex",
    *,
    assay: str = "integrated",
    layer: str = "data",
) -> SpiderSeqExpressionData:
    """Load an expression layer and align it to the paper-style cohort."""

    metadata = load_spiderseq_metadata(extracted_root, object_name)
    cohort = select_spiderseq_paper_cohort(metadata)
    loaded = load_spiderseq_layer(
        extracted_root,
        object_name,
        assay,
        layer,
        cells_by_features=True,
    )
    if loaded.cells.has_duplicates:
        raise ValueError("Expression-layer cell IDs are not unique")
    positions = loaded.cells.get_indexer(cohort.index)
    if (positions < 0).any():
        raise ValueError(f"Expression layer is missing {(positions < 0).sum()} cohort cells")
    matrix = loaded.matrix[positions]
    if sparse.issparse(matrix):
        matrix = matrix.astype("float32").tocsr()
    else:
        matrix = np.asarray(matrix, dtype="float32")
    return SpiderSeqExpressionData(
        matrix=matrix,
        cells=cohort.index.copy(),
        features=loaded.features.copy(),
        metadata=cohort,
    )


def run_spiderseq_fold_pca_sweep(
    expression: SpiderSeqExpressionData,
    outcome: str,
    component_counts: Sequence[int],
    *,
    n_splits: int = 5,
    validation_fraction: float = 0.2,
    max_rounds: int = 1000,
    early_stopping_rounds: int = 5,
    random_state: int = 42,
    pca_iterated_power: int = 2,
    parameter_overrides: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Evaluate training-fold PCA sizes with pooled-cell outer CV."""

    import xgboost as xgb
    from sklearn.decomposition import PCA
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.preprocessing import StandardScaler

    if outcome not in expression.metadata:
        raise KeyError(f"Projection target is missing: {outcome}")
    components = tuple(sorted({int(value) for value in component_counts}))
    if not components or components[0] < 1:
        raise ValueError("component_counts must contain positive integers")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")

    values = pd.to_numeric(expression.metadata[outcome], errors="coerce")
    measured = values.notna().to_numpy()
    labels = values.loc[measured].gt(0).astype("int8")
    task_metadata = expression.metadata.loc[measured]
    task_matrix = expression.matrix[measured]
    if sparse.issparse(task_matrix):
        task_matrix = task_matrix.toarray()
    task_matrix = np.asarray(task_matrix, dtype="float32")

    folds = make_stratified_folds(
        labels,
        n_splits=n_splits,
        random_state=random_state,
    )
    smallest_training_fold = min(len(train_index) for train_index, _ in folds)
    maximum_components = min(smallest_training_fold - 1, task_matrix.shape[1])
    if components[-1] > maximum_components:
        raise ValueError(
            f"{outcome} supports at most {maximum_components} components per fold, "
            f"but {components[-1]} was requested"
        )

    probabilities = {
        component_count: np.full(len(labels), np.nan, dtype="float64")
        for component_count in components
    }
    fold_ids = np.full(len(labels), -1, dtype="int16")
    fold_rows = []
    params = spiderseq_paper_xgb_params(
        random_state=random_state,
        overrides=parameter_overrides,
    )

    for fold_id, (train_index, test_index) in enumerate(folds, start=1):
        train_expression = task_matrix[train_index]
        test_expression = task_matrix[test_index]
        scaler = StandardScaler(copy=True)
        train_scaled = scaler.fit_transform(train_expression).astype("float32")
        test_scaled = scaler.transform(test_expression).astype("float32")

        pca = PCA(
            n_components=components[-1],
            svd_solver="randomized",
            iterated_power=pca_iterated_power,
            random_state=random_state + fold_id,
        )
        train_scores = pca.fit_transform(train_scaled).astype("float32")
        test_scores = pca.transform(test_scaled).astype("float32")
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

        inner_splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=validation_fraction,
            random_state=random_state + fold_id,
        )
        inner_train, inner_validation = next(
            inner_splitter.split(train_scores, labels.iloc[train_index])
        )
        fold_ids[test_index] = fold_id
        fold_params = {**params, "seed": random_state + fold_id}

        for component_count in components:
            fit_data = xgb.DMatrix(
                train_scores[inner_train, :component_count],
                label=labels.iloc[train_index].iloc[inner_train],
            )
            validation_data = xgb.DMatrix(
                train_scores[inner_validation, :component_count],
                label=labels.iloc[train_index].iloc[inner_validation],
            )
            stopping_model = xgb.train(
                params=fold_params,
                dtrain=fit_data,
                num_boost_round=max_rounds,
                evals=[(validation_data, "validation")],
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=False,
            )
            selected_rounds = int(stopping_model.best_iteration) + 1

            full_train = xgb.DMatrix(
                train_scores[:, :component_count],
                label=labels.iloc[train_index],
            )
            held_out = xgb.DMatrix(test_scores[:, :component_count])
            final_model = xgb.train(
                params=fold_params,
                dtrain=full_train,
                num_boost_round=selected_rounds,
                verbose_eval=False,
            )
            fold_probability = final_model.predict(held_out)
            probabilities[component_count][test_index] = fold_probability
            fold_rows.append(
                {
                    "outcome": outcome,
                    "n_components": component_count,
                    "fold": fold_id,
                    "train_cells": len(train_index),
                    "test_cells": len(test_index),
                    "selected_rounds": selected_rounds,
                    "explained_variance": float(
                        cumulative_variance[component_count - 1]
                    ),
                    **summarize_binary_predictions(
                        labels.iloc[test_index], fold_probability
                    ),
                }
            )

    if (fold_ids < 1).any():
        raise RuntimeError("Fold assignment is incomplete")
    fold_metrics = pd.DataFrame.from_records(fold_rows)
    metric_rows = []
    prediction_frames = []
    for component_count in components:
        probability = probabilities[component_count]
        if np.isnan(probability).any():
            raise RuntimeError(
                f"Out-of-fold predictions are incomplete for {component_count} PCs"
            )
        component_folds = fold_metrics.loc[
            fold_metrics["n_components"].eq(component_count)
        ]
        metric_rows.append(
            {
                "outcome": outcome,
                "n_components": component_count,
                "cells": len(labels),
                "positive": int(labels.sum()),
                "negative": int((1 - labels).sum()),
                "prevalence": float(labels.mean()),
                "mean_selected_rounds": float(
                    component_folds["selected_rounds"].mean()
                ),
                "mean_explained_variance": float(
                    component_folds["explained_variance"].mean()
                ),
                **summarize_binary_predictions(labels, probability),
            }
        )
        predictions = pd.DataFrame(
            {
                "observed": labels,
                "probability": probability,
                "predicted": (probability >= 0.5).astype("int8"),
                "fold": fold_ids,
                "outcome": outcome,
                "n_components": component_count,
            },
            index=labels.index,
        )
        predictions["sample"] = task_metadata["sample"]
        predictions.index.name = "cell_id"
        prediction_frames.append(predictions.reset_index())

    return {
        "metrics": pd.DataFrame.from_records(metric_rows),
        "fold_metrics": fold_metrics,
        "predictions": pd.concat(prediction_frames, ignore_index=True),
    }


def make_multilabel_stratified_folds(
    labels: pd.DataFrame,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create shared folds that preserve multiple binary-label prevalences."""

    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

    if labels.empty or labels.shape[1] < 2:
        raise ValueError("At least two label columns are required")
    if labels.isna().any(axis=None):
        raise ValueError("Multilabel folds require complete labels")
    if not labels.isin((0, 1)).all(axis=None):
        raise ValueError("Multilabel folds require binary labels")
    positive_counts = labels.sum(axis=0)
    if (positive_counts < n_splits).any():
        insufficient = positive_counts[positive_counts < n_splits].to_dict()
        raise ValueError(f"Targets have too few positives for {n_splits} folds: {insufficient}")

    splitter = MultilabelStratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    placeholder = np.zeros((len(labels), 1), dtype="int8")
    return list(splitter.split(placeholder, labels.to_numpy(dtype="int8")))


def summarize_binary_decisions(
    labels: Sequence[int] | np.ndarray | pd.Series,
    probabilities: Sequence[float] | np.ndarray | pd.Series,
    predictions: Sequence[int] | np.ndarray | pd.Series,
) -> dict[str, float]:
    """Calculate binary probability and supplied-decision metrics."""

    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    observed = np.asarray(labels, dtype="int8")
    probability = np.asarray(probabilities, dtype="float64")
    predicted = np.asarray(predictions, dtype="int8")
    return {
        "roc_auc": float(roc_auc_score(observed, probability)),
        "average_precision": float(average_precision_score(observed, probability)),
        "accuracy": float(accuracy_score(observed, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(observed, predicted)),
        "precision": float(precision_score(observed, predicted, zero_division=0)),
        "recall": float(recall_score(observed, predicted, zero_division=0)),
        "f1": float(f1_score(observed, predicted, zero_division=0)),
    }


def summarize_projection_sets(
    observed: pd.DataFrame,
    predicted: pd.DataFrame,
) -> pd.DataFrame:
    """Describe exact, captured, missed, and extra targets for every cell."""

    if not observed.index.equals(predicted.index) or not observed.columns.equals(
        predicted.columns
    ):
        raise ValueError("Observed and predicted label matrices must be aligned")
    targets = list(observed.columns)
    rows = []
    for cell_id, truth_values, prediction_values in zip(
        observed.index,
        observed.to_numpy(dtype="int8"),
        predicted.to_numpy(dtype="int8"),
    ):
        truth = {target for target, value in zip(targets, truth_values) if value}
        prediction = {
            target for target, value in zip(targets, prediction_values) if value
        }
        captured = truth & prediction
        missed = truth - prediction
        extra = prediction - truth
        union = truth | prediction
        if not truth and not prediction:
            category = "correct_none"
        elif truth == prediction:
            category = "exact_pattern"
        elif not truth:
            category = "false_positive_only"
        elif not captured:
            category = "missed_all"
        elif not missed:
            category = "all_true_plus_extra"
        else:
            category = "partial_capture"
        n_true = len(truth)
        n_predicted = len(prediction)
        n_captured = len(captured)
        rows.append(
            {
                "cell_id": cell_id,
                "true_targets": "|".join(target for target in targets if target in truth),
                "predicted_targets": "|".join(
                    target for target in targets if target in prediction
                ),
                "captured_targets": "|".join(
                    target for target in targets if target in captured
                ),
                "missed_targets": "|".join(
                    target for target in targets if target in missed
                ),
                "extra_targets": "|".join(
                    target for target in targets if target in extra
                ),
                "n_true": n_true,
                "n_predicted": n_predicted,
                "n_captured": n_captured,
                "n_missed": len(missed),
                "n_extra": len(extra),
                "exact_match": truth == prediction,
                "set_recall": n_captured / n_true if n_true else float(not prediction),
                "set_precision": (
                    n_captured / n_predicted if n_predicted else float(not truth)
                ),
                "jaccard": n_captured / len(union) if union else 1.0,
                "set_f1": (
                    2 * n_captured / (n_true + n_predicted)
                    if n_true + n_predicted
                    else 1.0
                ),
                "cardinality_error": abs(n_predicted - n_true),
                "capture_category": category,
            }
        )
    return pd.DataFrame.from_records(rows).set_index("cell_id")


def run_spiderseq_per_adult_independent_benchmark(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    target_panels: dict[str, Sequence[str]] | None = None,
    n_splits: int = 5,
    max_rounds: int = 1000,
    early_stopping_rounds: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Repeat the baseline independently per adult using shared target folds."""

    import xgboost as xgb

    panels = target_panels or SPIDERSEQ_FOCUS_TARGETS_BY_SAMPLE
    if not features.index.equals(metadata.index):
        raise ValueError("Features and metadata must have identical ordered indexes")

    fold_assignment_frames = []
    per_cell_frames = []
    target_metric_rows = []
    target_fold_rows = []
    adult_summary_rows = []
    cardinality_frames = []
    pattern_frames = []
    models = {}

    for adult_position, (adult, targets_value) in enumerate(panels.items()):
        targets = list(targets_value)
        adult_mask = metadata["sample"].eq(adult)
        adult_features = features.loc[adult_mask]
        adult_metadata = metadata.loc[adult_mask]
        values = adult_metadata[targets].apply(pd.to_numeric, errors="coerce")
        if values.isna().any(axis=None):
            missing = values.isna().sum()
            raise ValueError(
                f"{adult} contains unmeasured target values: "
                f"{missing[missing.gt(0)].to_dict()}"
            )
        observed = values.gt(0).astype("int8")
        folds = make_multilabel_stratified_folds(
            observed,
            n_splits=n_splits,
            random_state=random_state + adult_position,
        )
        fold_ids = np.full(len(observed), -1, dtype="int16")
        probabilities = pd.DataFrame(
            np.nan,
            index=observed.index,
            columns=targets,
            dtype="float64",
        )
        predictions = pd.DataFrame(
            0,
            index=observed.index,
            columns=targets,
            dtype="int8",
        )

        for fold_id, (_, test_index) in enumerate(folds, start=1):
            fold_ids[test_index] = fold_id

        for target_position, target in enumerate(targets):
            target_seed = random_state + adult_position * 1000 + target_position * 100
            params = spiderseq_paper_xgb_params(random_state=target_seed)
            full_data = xgb.DMatrix(adult_features, label=observed[target])
            cv_history = xgb.cv(
                params=params,
                dtrain=full_data,
                num_boost_round=max_rounds,
                folds=folds,
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=False,
            )
            validation_column = "test-logloss-mean"
            if validation_column not in cv_history:
                raise RuntimeError(f"XGBoost CV did not return {validation_column}")
            selected_rounds = int(cv_history[validation_column].idxmin()) + 1

            for fold_id, (train_index, test_index) in enumerate(folds, start=1):
                train_data = xgb.DMatrix(
                    adult_features.iloc[train_index],
                    label=observed[target].iloc[train_index],
                )
                held_out = xgb.DMatrix(adult_features.iloc[test_index])
                model = xgb.train(
                    params=params,
                    dtrain=train_data,
                    num_boost_round=selected_rounds,
                    verbose_eval=False,
                )
                fold_probability = model.predict(held_out)
                fold_prediction = (fold_probability >= 0.5).astype("int8")
                probabilities.iloc[test_index, target_position] = fold_probability
                predictions.iloc[test_index, target_position] = fold_prediction
                models[(adult, target, fold_id)] = model
                target_fold_rows.append(
                    {
                        "adult": adult,
                        "target": target,
                        "fold": fold_id,
                        "train_cells": len(train_index),
                        "test_cells": len(test_index),
                        "threshold": 0.5,
                        "selected_rounds": selected_rounds,
                        **summarize_binary_decisions(
                            observed[target].iloc[test_index],
                            fold_probability,
                            fold_prediction,
                        ),
                    }
                )

        if (fold_ids < 1).any() or probabilities.isna().any(axis=None):
            raise RuntimeError(f"Incomplete outer-fold predictions for {adult}")
        folds_frame = pd.DataFrame(
            {
                "cell_id": observed.index,
                "adult": adult,
                "fold": fold_ids,
                "available_targets": "|".join(targets),
            }
        )
        fold_assignment_frames.append(folds_frame)

        audit = summarize_projection_sets(observed, predictions)
        audit.insert(0, "adult", adult)
        audit.insert(1, "fold", fold_ids)
        for target in targets:
            audit[f"true__{target}"] = observed[target]
            audit[f"probability__{target}"] = probabilities[target]
            audit[f"predicted__{target}"] = predictions[target]
        per_cell_frames.append(audit.reset_index())

        target_folds = pd.DataFrame.from_records(target_fold_rows)
        for target in targets:
            folds_for_target = target_folds[
                target_folds["adult"].eq(adult)
                & target_folds["target"].eq(target)
            ]
            target_metric_rows.append(
                {
                    "adult": adult,
                    "target": target,
                    "cells": len(observed),
                    "positive": int(observed[target].sum()),
                    "negative": int((1 - observed[target]).sum()),
                    "prevalence": float(observed[target].mean()),
                    "mean_threshold": float(folds_for_target["threshold"].mean()),
                    "mean_selected_rounds": float(
                        folds_for_target["selected_rounds"].mean()
                    ),
                    **summarize_binary_decisions(
                        observed[target],
                        probabilities[target],
                        predictions[target],
                    ),
                }
            )

        positive_cells = audit["n_true"].gt(0)
        adult_summary_rows.append(
            {
                "adult": adult,
                "targets": "|".join(targets),
                "cells": len(audit),
                "true_none_cells": int(audit["n_true"].eq(0).sum()),
                "exact_set_accuracy": float(audit["exact_match"].mean()),
                "mean_jaccard": float(audit["jaccard"].mean()),
                "mean_set_precision": float(audit["set_precision"].mean()),
                "mean_set_recall": float(audit["set_recall"].mean()),
                "mean_set_f1": float(audit["set_f1"].mean()),
                "mean_cardinality_error": float(audit["cardinality_error"].mean()),
                "at_least_one_true_captured": float(
                    audit.loc[positive_cells, "n_captured"].gt(0).mean()
                ),
                "all_true_captured": float(
                    audit.loc[positive_cells, "n_missed"].eq(0).mean()
                ),
            }
        )
        cardinality = (
            audit.groupby("n_true", observed=True)
            .agg(
                cells=("exact_match", "size"),
                exact_set_accuracy=("exact_match", "mean"),
                mean_jaccard=("jaccard", "mean"),
                mean_set_f1=("set_f1", "mean"),
                mean_cardinality_error=("cardinality_error", "mean"),
            )
            .reset_index()
        )
        cardinality.insert(0, "adult", adult)
        cardinality_frames.append(cardinality)
        patterns = (
            audit.groupby("true_targets", observed=True)
            .agg(
                cells=("exact_match", "size"),
                exact_set_accuracy=("exact_match", "mean"),
                mean_jaccard=("jaccard", "mean"),
                mean_set_f1=("set_f1", "mean"),
            )
            .reset_index()
            .sort_values("cells", ascending=False)
        )
        patterns.insert(0, "adult", adult)
        pattern_frames.append(patterns)

    return {
        "fold_assignments": pd.concat(fold_assignment_frames, ignore_index=True),
        "per_cell": pd.concat(per_cell_frames, ignore_index=True),
        "target_metrics": pd.DataFrame.from_records(target_metric_rows),
        "target_fold_metrics": pd.DataFrame.from_records(target_fold_rows),
        "adult_summary": pd.DataFrame.from_records(adult_summary_rows),
        "cardinality_summary": pd.concat(cardinality_frames, ignore_index=True),
        "pattern_summary": pd.concat(pattern_frames, ignore_index=True),
        "models": models,
    }


def _make_unique_feature_names(names: Sequence[str]) -> pd.Index:
    """Match R's ``make.unique`` naming convention for duplicate symbols."""

    occurrences: dict[str, int] = {}
    unique = []
    for value in map(str, names):
        count = occurrences.get(value, 0)
        unique.append(value if count == 0 else f"{value}.{count}")
        occurrences[value] = count + 1
    return pd.Index(unique, name="feature_id")


def _resolve_mergeseq_file(path: str | Path) -> Path:
    """Resolve a MERGE-seq input after notebook or data-directory moves."""

    requested = Path(path).expanduser()
    module_root = Path(__file__).resolve().parent
    direct_candidates = [requested]
    if not requested.is_absolute():
        direct_candidates.extend([Path.cwd() / requested, module_root / requested])
    existing = {candidate.resolve() for candidate in direct_candidates if candidate.is_file()}
    if len(existing) == 1:
        return existing.pop()
    if len(existing) > 1:
        raise FileExistsError(
            f"Conflicting MERGE-seq files for {requested}: {sorted(map(str, existing))}"
        )

    search_roots = [module_root / "data" / "MERGEseq", Path.cwd() / "data" / "MERGEseq"]
    found = {
        candidate.resolve()
        for root in search_roots
        if root.is_dir()
        for candidate in root.rglob(requested.name)
        if candidate.is_file()
    }
    if len(found) == 1:
        return found.pop()
    if not found:
        raise FileNotFoundError(f"MERGE-seq file not found: {requested}")
    raise FileExistsError(
        f"Conflicting MERGE-seq files named {requested.name}: {sorted(map(str, found))}"
    )


def _resolve_mergeseq_directory(
    path: str | Path,
    *,
    anchor_filename: str,
) -> Path:
    """Resolve a MERGE-seq directory by a uniquely named required file."""

    requested = Path(path).expanduser()
    module_root = Path(__file__).resolve().parent
    direct_candidates = [requested]
    if not requested.is_absolute():
        direct_candidates.extend([Path.cwd() / requested, module_root / requested])
    existing = {
        candidate.resolve()
        for candidate in direct_candidates
        if (candidate / anchor_filename).is_file()
    }
    if len(existing) == 1:
        return existing.pop()
    if len(existing) > 1:
        raise FileExistsError(
            f"Conflicting MERGE-seq directories for {requested}: "
            f"{sorted(map(str, existing))}"
        )
    anchor = _resolve_mergeseq_file(anchor_filename)
    return anchor.parent


def mergeseq_project_root() -> Path:
    """Return the repository directory containing the MERGE-seq notebooks."""

    return Path(__file__).resolve().parent


def load_mergeseq_expression_data(
    transcriptome_root: str | Path = "data/MERGEseq/raw/GSE210172_transcriptome/files",
    metadata_path: str | Path = (
        "data/MERGEseq/raw/GSE210173_projectome/files/"
        "GSE210173_exn_meta_valid.csv.gz"
    ),
    feature_metadata_path: str | Path = (
        "data/MERGEseq/extracted/pfc.bar/assays/RNA/feature_metadata.csv"
    ),
) -> MergeSeqExpressionData:
    """Rebuild the paper's 8,210-cell excitatory cohort from deposited matrices."""

    transcriptome_root = _resolve_mergeseq_directory(
        transcriptome_root,
        anchor_filename="GSM6422992_mouse_1_matrix.mtx.gz",
    )
    metadata_path = _resolve_mergeseq_file(metadata_path)
    feature_metadata_path = _resolve_mergeseq_file(feature_metadata_path)
    metadata = pd.read_csv(metadata_path, index_col=0)
    metadata.index = metadata.index.astype(str)
    metadata.index.name = "cell_id"
    if len(metadata) != 8210 or not metadata.index.is_unique:
        raise ValueError("Expected 8,210 uniquely identified excitatory neurons")

    feature_universe = pd.read_csv(feature_metadata_path, index_col=0).index.astype(str)
    feature_universe = feature_universe[
        ~feature_universe.str.fullmatch(r"barcode[0-4]")
    ]
    matrix_paths = sorted(transcriptome_root.glob("*_matrix.mtx.gz"))
    if len(matrix_paths) != 4:
        raise FileNotFoundError("Expected four MERGE-seq transcriptome matrices")

    blocks = []
    cell_ids: list[str] = []
    reference_features: pd.Index | None = None
    feature_positions: np.ndarray | None = None
    for sample_number, matrix_path in enumerate(matrix_paths, start=1):
        stem = matrix_path.name.removesuffix("_matrix.mtx.gz")
        genes_path = transcriptome_root / f"{stem}_genes.tsv.gz"
        barcodes_path = transcriptome_root / f"{stem}_barcodes.tsv.gz"
        genes = pd.read_csv(genes_path, sep="\t", header=None)[1].astype(str)
        features = _make_unique_feature_names(genes)
        if reference_features is None:
            reference_features = features
            feature_positions = features.get_indexer(feature_universe)
            if np.any(feature_positions < 0):
                missing = feature_universe[feature_positions < 0].tolist()
                raise ValueError(f"Features missing from raw matrices: {missing[:10]}")
        elif not features.equals(reference_features):
            raise ValueError(f"Gene order differs in {genes_path.name}")

        barcodes = pd.read_csv(barcodes_path, sep="\t", header=None)[0].astype(str)
        barcodes = barcodes.str.replace(r"-1$", "", regex=True)
        sample = f"pfc_{sample_number}"
        raw_cell_ids = pd.Index(sample + "_" + barcodes)
        requested = metadata.index[metadata["sample"].eq(sample)]
        cell_positions = raw_cell_ids.get_indexer(requested)
        if np.any(cell_positions < 0):
            raise ValueError(f"Metadata cells missing from {matrix_path.name}")

        with gzip.open(matrix_path, "rb") as handle:
            matrix = mmread(handle).tocsr()
        block = matrix[feature_positions][:, cell_positions].T.tocsr()
        blocks.append(block)
        cell_ids.extend(requested)

    counts = sparse.vstack(blocks, format="csr")
    cells = pd.Index(cell_ids, name="cell_id")
    metadata = metadata.loc[cells].copy()
    labels = pd.DataFrame(
        {
            target: metadata[f"{target}_valid"].eq(f"{target}_valid").astype("int8")
            for target in MERGESEQ_TARGETS
        },
        index=cells,
    )
    if counts.shape != (len(cells), len(feature_universe)):
        raise ValueError("MERGE-seq count matrix and indexes are not aligned")
    return MergeSeqExpressionData(
        counts=counts,
        cells=cells,
        features=pd.Index(feature_universe, name="feature_id"),
        metadata=metadata,
        labels=labels,
    )


def log_normalize_sparse(
    counts: sparse.spmatrix,
    scale_factor: float = 50_000,
) -> sparse.csr_matrix:
    """Apply Seurat-style LogNormalize to a cells-by-genes sparse matrix."""

    matrix = counts.tocsr().astype(np.float64, copy=True)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("Every cell must have a positive transcript count")
    matrix = matrix.multiply(scale_factor / totals[:, None]).tocsr()
    matrix.data = np.log1p(matrix.data)
    return matrix


def rank_seurat_v3_hvgs(
    counts: sparse.spmatrix,
    *,
    span: float = 0.3,
) -> np.ndarray:
    """Rank genes using Seurat v3's variance-stabilizing transformation."""

    from skmisc.loess import loess

    matrix = counts.tocsr().astype(np.float64, copy=False)
    n_cells, n_features = matrix.shape
    if n_cells < 2:
        raise ValueError("At least two cells are required for HVG ranking")

    sums = np.asarray(matrix.sum(axis=0)).ravel()
    squared_sums = np.asarray(matrix.power(2).sum(axis=0)).ravel()
    means = sums / n_cells
    variances = (squared_sums - n_cells * means**2) / (n_cells - 1)
    variances = np.maximum(variances, 0)
    variable = variances > 0

    fitted_log_variance = np.zeros(n_features, dtype=np.float64)
    model = loess(
        np.log10(means[variable]),
        np.log10(variances[variable]),
        span=span,
        degree=2,
    )
    model.fit()
    fitted_log_variance[variable] = model.outputs.fitted_values
    regularized_sd = np.sqrt(10**fitted_log_variance)
    clip_values = means + regularized_sd * np.sqrt(n_cells)

    clipped = matrix.copy()
    clipped.data = np.minimum(clipped.data, clip_values[clipped.indices])
    clipped_sums = np.bincount(
        clipped.indices, weights=clipped.data, minlength=n_features
    )
    clipped_squared_sums = np.bincount(
        clipped.indices, weights=clipped.data**2, minlength=n_features
    )
    normalized_variance = (
        n_cells * means**2
        + clipped_squared_sums
        - 2 * clipped_sums * means
    ) / ((n_cells - 1) * regularized_sd**2)
    normalized_variance[~np.isfinite(normalized_variance)] = -np.inf
    return np.argsort(-normalized_variance, kind="stable")


def swap_binary_labels_balanced(
    labels: Sequence[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Swap as many positive/negative labels as the smaller class permits."""

    swapped = np.asarray(labels, dtype=np.int8).copy()
    positive = np.flatnonzero(swapped == 1)
    negative = np.flatnonzero(swapped == 0)
    n_swap = min(len(positive), len(negative))
    positive_swap = rng.choice(positive, size=n_swap, replace=False)
    negative_swap = rng.choice(negative, size=n_swap, replace=False)
    swapped[positive_swap] = 0
    swapped[negative_swap] = 1
    return swapped


def evaluate_gaussian_nb_split(
    features: np.ndarray,
    labels: Sequence[int],
    train_indices: Sequence[int],
    test_indices: Sequence[int],
) -> dict[str, float]:
    """Fit paper-equivalent Gaussian NB and score one held-out split."""

    from sklearn.metrics import (
        accuracy_score,
        cohen_kappa_score,
        f1_score,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.naive_bayes import GaussianNB

    labels = np.asarray(labels, dtype=np.int8)
    train_indices = np.asarray(train_indices)
    test_indices = np.asarray(test_indices)
    model = GaussianNB()
    model.fit(features[train_indices], labels[train_indices])
    predictions = model.predict(features[test_indices])
    probabilities = model.predict_proba(features[test_indices])[:, 1]
    observed = labels[test_indices]
    auc = roc_auc_score(observed, probabilities) if np.unique(observed).size == 2 else np.nan
    return {
        "accuracy": float(accuracy_score(observed, predictions)),
        "roc_auc": float(auc),
        "recall": float(recall_score(observed, predictions, zero_division=0)),
        "precision": float(precision_score(observed, predictions, zero_division=0)),
        "f1": float(f1_score(observed, predictions, zero_division=0)),
        "kappa": float(cohen_kappa_score(observed, predictions)),
        "mcc": float(matthews_corrcoef(observed, predictions)),
        "test_positive": int(observed.sum()),
        "test_negative": int((1 - observed).sum()),
    }


def run_mergeseq_paper_trial(
    data: MergeSeqExpressionData,
    normalized_expression: sparse.spmatrix,
    *,
    trial: int,
    sample_size: int = 1000,
    train_fraction: float = 0.7,
    hvg_counts: Sequence[int] = MERGESEQ_PAPER_HVG_COUNTS,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Run one paper-style sampled trial, including both reported controls."""

    rng = np.random.default_rng(random_state)
    sampled = rng.choice(len(data.cells), size=sample_size, replace=False)
    sampled_counts = data.counts[sampled]
    ranking = rank_seurat_v3_hvgs(sampled_counts)
    hvg_counts = tuple(sorted(set(map(int, hvg_counts))))
    if hvg_counts[-1] > data.counts.shape[1]:
        raise ValueError("Requested more HVGs than available genes")

    max_hvgs = hvg_counts[-1]
    hvg_expression = normalized_expression[sampled][:, ranking[:max_hvgs]].toarray()
    random_features = rng.choice(data.counts.shape[1], size=50, replace=False)
    random_expression = normalized_expression[sampled][:, random_features].toarray()
    labels = data.labels.iloc[sampled]

    sweep_rows = []
    gene_control_rows = []
    label_control_rows = []
    n_train = int(sample_size * train_fraction)
    for target in MERGESEQ_TARGETS:
        target_labels = labels[target].to_numpy(dtype=np.int8)
        order = rng.permutation(sample_size)
        train_indices, test_indices = order[:n_train], order[n_train:]
        hvg_50_metrics: dict[str, float] | None = None
        for n_hvgs in hvg_counts:
            metrics = evaluate_gaussian_nb_split(
                hvg_expression[:, :n_hvgs],
                target_labels,
                train_indices,
                test_indices,
            )
            sweep_rows.append(
                {"trial": trial, "target": target, "n_hvgs": n_hvgs, **metrics}
            )
            if n_hvgs == 50:
                hvg_50_metrics = metrics
        if hvg_50_metrics is None:
            raise ValueError("The paper controls require 50 in hvg_counts")

        random_metrics = evaluate_gaussian_nb_split(
            random_expression,
            target_labels,
            train_indices,
            test_indices,
        )
        gene_control_rows.extend(
            [
                {
                    "trial": trial,
                    "target": target,
                    "feature_set": "top_50_hvgs",
                    **hvg_50_metrics,
                },
                {
                    "trial": trial,
                    "target": target,
                    "feature_set": "random_50_genes",
                    **random_metrics,
                },
            ]
        )

        swapped_labels = swap_binary_labels_balanced(target_labels, rng)
        swapped_metrics = evaluate_gaussian_nb_split(
            hvg_expression[:, :50],
            swapped_labels,
            train_indices,
            test_indices,
        )
        label_control_rows.extend(
            [
                {
                    "trial": trial,
                    "target": target,
                    "label_set": "original",
                    **hvg_50_metrics,
                },
                {
                    "trial": trial,
                    "target": target,
                    "label_set": "swapped",
                    **swapped_metrics,
                },
            ]
        )

    return {
        "hvg_sweep": pd.DataFrame.from_records(sweep_rows),
        "gene_control": pd.DataFrame.from_records(gene_control_rows),
        "label_control": pd.DataFrame.from_records(label_control_rows),
    }


def run_mergeseq_paper_benchmark(
    data: MergeSeqExpressionData,
    *,
    n_trials: int = 100,
    sample_size: int = 1000,
    train_fraction: float = 0.7,
    hvg_counts: Sequence[int] = MERGESEQ_PAPER_HVG_COUNTS,
    scale_factor: float = 50_000,
    random_state: int = 42,
    progress: bool = True,
) -> dict[str, pd.DataFrame]:
    """Repeat the MERGE-seq paper benchmark and concatenate trial outputs."""

    normalized = log_normalize_sparse(data.counts, scale_factor=scale_factor)
    seeds = np.random.SeedSequence(random_state).spawn(n_trials)
    iterator: Iterable[int] = range(n_trials)
    if progress:
        from tqdm.auto import tqdm

        iterator = tqdm(iterator, desc="MERGE-seq trials")

    outputs: dict[str, list[pd.DataFrame]] = {
        "hvg_sweep": [],
        "gene_control": [],
        "label_control": [],
    }
    for trial in iterator:
        result = run_mergeseq_paper_trial(
            data,
            normalized,
            trial=trial,
            sample_size=sample_size,
            train_fraction=train_fraction,
            hvg_counts=hvg_counts,
            random_state=int(seeds[trial].generate_state(1)[0]),
        )
        for name in outputs:
            outputs[name].append(result[name])
    return {
        name: pd.concat(frames, ignore_index=True)
        for name, frames in outputs.items()
    }


def encode_mergeseq_patterns(values: Any) -> np.ndarray:
    """Encode five binary projection calls as integers from 0 through 31."""

    matrix = np.asarray(values, dtype=np.int8)
    if matrix.ndim != 2 or matrix.shape[1] != len(MERGESEQ_TARGETS):
        raise ValueError(f"Expected a matrix with {len(MERGESEQ_TARGETS)} targets")
    return matrix @ (1 << np.arange(matrix.shape[1], dtype=np.int64))


def mergeseq_pattern_labels() -> list[str]:
    """Return labels for all 32 projection combinations in integer-code order."""

    labels = []
    for code in range(1 << len(MERGESEQ_TARGETS)):
        members = [
            target
            for index, target in enumerate(MERGESEQ_TARGETS)
            if code & (1 << index)
        ]
        labels.append("+".join(members) if members else "none")
    return labels


def summarize_multilabel_decisions(
    observed: Any,
    predicted: Any,
) -> dict[str, float]:
    """Calculate target-level and projection-set metrics for binary matrices."""

    from scipy.spatial.distance import jensenshannon
    from sklearn.metrics import f1_score, precision_score, recall_score

    observed = np.asarray(observed, dtype=np.int8)
    predicted = np.asarray(predicted, dtype=np.int8)
    if observed.shape != predicted.shape or observed.ndim != 2:
        raise ValueError("Observed and predicted matrices must have equal 2D shapes")

    intersection = (observed & predicted).sum(axis=1)
    n_true = observed.sum(axis=1)
    n_predicted = predicted.sum(axis=1)
    union = n_true + n_predicted - intersection
    true_positive_cells = n_true > 0
    exact = np.all(observed == predicted, axis=1)
    samples_precision = np.divide(
        intersection,
        n_predicted,
        out=np.where(n_true == 0, 1.0, 0.0),
        where=n_predicted > 0,
    )
    samples_recall = np.divide(
        intersection,
        n_true,
        out=np.where(n_predicted == 0, 1.0, 0.0),
        where=n_true > 0,
    )
    samples_f1 = np.divide(
        2 * intersection,
        n_true + n_predicted,
        out=np.ones(len(observed), dtype=float),
        where=(n_true + n_predicted) > 0,
    )
    samples_jaccard = np.divide(
        intersection,
        union,
        out=np.ones(len(observed), dtype=float),
        where=union > 0,
    )
    extras = (predicted & (1 - observed)).sum(axis=1)

    observed_codes = encode_mergeseq_patterns(observed)
    predicted_codes = encode_mergeseq_patterns(predicted)
    observed_distribution = np.bincount(observed_codes, minlength=32) / len(observed)
    predicted_distribution = np.bincount(predicted_codes, minlength=32) / len(predicted)
    positive_exact = exact[true_positive_cells]
    return {
        "cells": int(len(observed)),
        "true_positive_cells": int(true_positive_cells.sum()),
        "exact_set_accuracy": float(exact.mean()),
        "exact_set_accuracy_positive": (
            float(positive_exact.mean()) if positive_exact.size else np.nan
        ),
        "hamming_accuracy": float((observed == predicted).mean()),
        "samples_precision": float(samples_precision.mean()),
        "samples_recall": float(samples_recall.mean()),
        "samples_f1": float(samples_f1.mean()),
        "samples_jaccard": float(samples_jaccard.mean()),
        "micro_precision": float(
            precision_score(observed, predicted, average="micro", zero_division=0)
        ),
        "micro_recall": float(
            recall_score(observed, predicted, average="micro", zero_division=0)
        ),
        "micro_f1": float(f1_score(observed, predicted, average="micro", zero_division=0)),
        "macro_precision": float(
            precision_score(observed, predicted, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(observed, predicted, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(observed, predicted, average="macro", zero_division=0)),
        "mean_cardinality_error": float(np.abs(n_predicted - n_true).mean()),
        "mean_cardinality_bias": float((n_predicted - n_true).mean()),
        "at_least_one_true_captured": (
            float((intersection[true_positive_cells] > 0).mean())
            if true_positive_cells.any()
            else np.nan
        ),
        "all_true_captured": (
            float((intersection[true_positive_cells] == n_true[true_positive_cells]).mean())
            if true_positive_cells.any()
            else np.nan
        ),
        "false_extra_target_rate": float((extras > 0).mean()),
        "pattern_total_variation": float(
            0.5 * np.abs(observed_distribution - predicted_distribution).sum()
        ),
        "pattern_js_distance": float(
            jensenshannon(observed_distribution, predicted_distribution, base=2)
        ),
    }


def summarize_multilabel_targets(
    observed: Any,
    probabilities: Any,
    predicted: Any,
) -> pd.DataFrame:
    """Calculate discrimination and decision metrics for each projection target."""

    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    observed = np.asarray(observed, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = np.asarray(predicted, dtype=np.int8)
    rows = []
    for index, target in enumerate(MERGESEQ_TARGETS):
        y_true = observed[:, index]
        y_probability = probabilities[:, index]
        y_predicted = predicted[:, index]
        has_both = np.unique(y_true).size == 2
        rows.append(
            {
                "target": target,
                "cells": len(y_true),
                "positive": int(y_true.sum()),
                "prevalence": float(y_true.mean()),
                "accuracy": float(accuracy_score(y_true, y_predicted)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y_true, y_predicted)
                ),
                "precision": float(
                    precision_score(y_true, y_predicted, zero_division=0)
                ),
                "recall": float(recall_score(y_true, y_predicted, zero_division=0)),
                "f1": float(f1_score(y_true, y_predicted, zero_division=0)),
                "roc_auc": (
                    float(roc_auc_score(y_true, y_probability)) if has_both else np.nan
                ),
                "average_precision": (
                    float(average_precision_score(y_true, y_probability))
                    if has_both
                    else np.nan
                ),
                "brier_score": float(brier_score_loss(y_true, y_probability)),
            }
        )
    return pd.DataFrame.from_records(rows)


def _predict_gaussian_nb(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.naive_bayes import GaussianNB

    model = GaussianNB().fit(train_features, train_labels)
    class_positions = {value: index for index, value in enumerate(model.classes_)}
    if 1 in class_positions:
        probabilities = model.predict_proba(test_features)[:, class_positions[1]]
    else:
        probabilities = np.zeros(len(test_features), dtype=float)
    predictions = (probabilities >= 0.5).astype(np.int8)
    return probabilities, predictions


def _permute_labels_within_groups(
    labels: np.ndarray,
    groups: Sequence[str],
    rng: np.random.Generator,
) -> np.ndarray:
    permuted = np.asarray(labels, dtype=np.int8).copy()
    groups = np.asarray(groups)
    for group in pd.unique(groups):
        positions = np.flatnonzero(groups == group)
        permuted[positions] = rng.permutation(permuted[positions])
    return permuted


def _annotate_projectome_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    true_columns = [f"true_{target}" for target in MERGESEQ_TARGETS]
    predicted_columns = [f"pred_{target}" for target in MERGESEQ_TARGETS]
    true_values = result[true_columns].to_numpy(dtype=np.int8)
    predicted_values = result[predicted_columns].to_numpy(dtype=np.int8)
    labels = mergeseq_pattern_labels()
    true_codes = encode_mergeseq_patterns(true_values)
    predicted_codes = encode_mergeseq_patterns(predicted_values)
    result["true_pattern_code"] = true_codes
    result["predicted_pattern_code"] = predicted_codes
    result["true_combination"] = [labels[code] for code in true_codes]
    result["predicted_combination"] = [labels[code] for code in predicted_codes]
    result["n_true"] = true_values.sum(axis=1)
    result["n_predicted"] = predicted_values.sum(axis=1)
    result["n_captured"] = (true_values & predicted_values).sum(axis=1)
    result["n_missed"] = (true_values & (1 - predicted_values)).sum(axis=1)
    result["n_extra"] = ((1 - true_values) & predicted_values).sum(axis=1)
    result["exact_match"] = np.all(true_values == predicted_values, axis=1)
    return result


def run_mergeseq_projectome_trial(
    data: MergeSeqExpressionData,
    normalized_expression: sparse.spmatrix,
    *,
    trial: int,
    sample_size: int = 1000,
    train_fraction: float = 0.7,
    n_hvgs: int = 50,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Evaluate all five independent models on one shared held-out cell set."""

    rng = np.random.default_rng(random_state)
    sampled = rng.choice(len(data.cells), size=sample_size, replace=False)
    ranking = rank_seurat_v3_hvgs(data.counts[sampled])[:n_hvgs]
    expression = normalized_expression[sampled][:, ranking].toarray()
    order = rng.permutation(sample_size)
    n_train = int(sample_size * train_fraction)
    train_positions, test_positions = order[:n_train], order[n_train:]
    train_samples = data.metadata.iloc[sampled[train_positions]]["sample"].astype(str)
    labels = data.labels.iloc[sampled].to_numpy(dtype=np.int8)

    probabilities = np.zeros((len(test_positions), len(MERGESEQ_TARGETS)))
    predictions = np.zeros_like(probabilities, dtype=np.int8)
    control_probabilities = np.zeros_like(probabilities)
    control_predictions = np.zeros_like(predictions)
    for target_index in range(len(MERGESEQ_TARGETS)):
        y_train = labels[train_positions, target_index]
        probabilities[:, target_index], predictions[:, target_index] = (
            _predict_gaussian_nb(
                expression[train_positions],
                y_train,
                expression[test_positions],
            )
        )
        permuted_train = _permute_labels_within_groups(
            y_train, train_samples, rng
        )
        (
            control_probabilities[:, target_index],
            control_predictions[:, target_index],
        ) = _predict_gaussian_nb(
            expression[train_positions],
            permuted_train,
            expression[test_positions],
        )

    observed = labels[test_positions]
    held_out = sampled[test_positions]
    prediction_frame = pd.DataFrame(
        {
            "cell_id": data.cells[held_out],
            "sample": data.metadata.iloc[held_out]["sample"].astype(str).to_numpy(),
            "trial": trial,
        }
    )
    for target_index, target in enumerate(MERGESEQ_TARGETS):
        prediction_frame[f"true_{target}"] = observed[:, target_index]
        prediction_frame[f"prob_{target}"] = probabilities[:, target_index]
        prediction_frame[f"pred_{target}"] = predictions[:, target_index]
        prediction_frame[f"control_prob_{target}"] = control_probabilities[:, target_index]
        prediction_frame[f"control_pred_{target}"] = control_predictions[:, target_index]
    prediction_frame = _annotate_projectome_predictions(prediction_frame)

    metric_rows = []
    target_frames = []
    for experiment, experiment_probabilities, experiment_predictions in (
        ("model", probabilities, predictions),
        ("permuted_train_labels", control_probabilities, control_predictions),
    ):
        metric_rows.append(
            {
                "trial": trial,
                "experiment": experiment,
                **summarize_multilabel_decisions(observed, experiment_predictions),
            }
        )
        target_metrics = summarize_multilabel_targets(
            observed, experiment_probabilities, experiment_predictions
        )
        target_metrics.insert(0, "experiment", experiment)
        target_metrics.insert(0, "trial", trial)
        target_frames.append(target_metrics)
    return {
        "predictions": prediction_frame,
        "trial_metrics": pd.DataFrame.from_records(metric_rows),
        "target_metrics": pd.concat(target_frames, ignore_index=True),
    }


def build_mergeseq_consensus_predictions(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Average repeated held-out probabilities to obtain one call per covered cell."""

    grouped = predictions.groupby("cell_id", sort=False, observed=True)
    consensus = grouped[["sample", *[f"true_{t}" for t in MERGESEQ_TARGETS]]].first()
    consensus["test_appearances"] = grouped.size()
    for target in MERGESEQ_TARGETS:
        consensus[f"prob_{target}"] = grouped[f"prob_{target}"].mean()
        consensus[f"pred_{target}"] = consensus[f"prob_{target}"].ge(0.5).astype("int8")
        consensus[f"control_prob_{target}"] = grouped[f"control_prob_{target}"].mean()
        consensus[f"control_pred_{target}"] = (
            consensus[f"control_prob_{target}"].ge(0.5).astype("int8")
        )
    consensus = consensus.reset_index()
    return _annotate_projectome_predictions(consensus)


def summarize_mergeseq_patterns(
    consensus: pd.DataFrame,
    full_labels: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize all 32 combinations and both pattern/cardinality confusion."""

    labels = mergeseq_pattern_labels()
    true_codes = consensus["true_pattern_code"].to_numpy(dtype=int)
    predicted_codes = consensus["predicted_pattern_code"].to_numpy(dtype=int)
    cohort_codes = encode_mergeseq_patterns(full_labels.loc[:, MERGESEQ_TARGETS])
    rows = []
    for code, label in enumerate(labels):
        row = {
            "pattern_code": code,
            "combination": label,
            "cardinality": int(code.bit_count()),
            "cohort_true_count": int((cohort_codes == code).sum()),
            "cohort_true_proportion": float((cohort_codes == code).mean()),
            "evaluated_true_count": int((true_codes == code).sum()),
            "evaluated_true_proportion": float((true_codes == code).mean()),
            "predicted_count": int((predicted_codes == code).sum()),
            "predicted_proportion": float((predicted_codes == code).mean()),
        }
        for target_index, target in enumerate(MERGESEQ_TARGETS):
            row[target] = int(bool(code & (1 << target_index)))
        rows.append(row)
    pattern_summary = pd.DataFrame.from_records(rows)
    pattern_summary["count_difference"] = (
        pattern_summary["predicted_count"] - pattern_summary["evaluated_true_count"]
    )
    pattern_summary["proportion_difference"] = (
        pattern_summary["predicted_proportion"]
        - pattern_summary["evaluated_true_proportion"]
    )

    pattern_confusion = pd.crosstab(
        pd.Categorical(consensus["true_combination"], categories=labels),
        pd.Categorical(consensus["predicted_combination"], categories=labels),
        dropna=False,
    ).reindex(index=labels, columns=labels, fill_value=0)
    pattern_confusion.index.name = "true_combination"
    pattern_confusion.columns.name = "predicted_combination"
    cardinality_confusion = pd.crosstab(
        pd.Categorical(consensus["n_true"], categories=range(6)),
        pd.Categorical(consensus["n_predicted"], categories=range(6)),
        dropna=False,
    ).reindex(index=range(6), columns=range(6), fill_value=0)
    cardinality_confusion.index.name = "true_target_count"
    cardinality_confusion.columns.name = "predicted_target_count"
    return pattern_summary, pattern_confusion, cardinality_confusion


def bootstrap_mergeseq_projectome_metrics(
    consensus: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Stratified cell-bootstrap confidence intervals for consensus metrics."""

    true_columns = [f"true_{target}" for target in MERGESEQ_TARGETS]
    predicted_columns = [f"pred_{target}" for target in MERGESEQ_TARGETS]
    observed = consensus[true_columns].to_numpy(dtype=np.int8)
    predicted = consensus[predicted_columns].to_numpy(dtype=np.int8)
    groups = consensus["sample"].astype(str).to_numpy()
    group_positions = [np.flatnonzero(groups == group) for group in pd.unique(groups)]
    rng = np.random.default_rng(random_state)
    estimates = summarize_multilabel_decisions(observed, predicted)
    metric_names = [
        key
        for key, value in estimates.items()
        if key not in {"cells", "true_positive_cells"} and np.isfinite(value)
    ]
    bootstrapped = {metric: np.empty(n_bootstrap) for metric in metric_names}
    for iteration in range(n_bootstrap):
        positions = np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in group_positions]
        )
        metrics = summarize_multilabel_decisions(
            observed[positions], predicted[positions]
        )
        for metric in metric_names:
            bootstrapped[metric][iteration] = metrics[metric]
    return pd.DataFrame.from_records(
        [
            {
                "metric": metric,
                "estimate": estimates[metric],
                "ci_lower": float(np.nanquantile(values, 0.025)),
                "ci_upper": float(np.nanquantile(values, 0.975)),
                "bootstrap_iterations": n_bootstrap,
            }
            for metric, values in bootstrapped.items()
        ]
    )


def paired_mergeseq_projectome_tests(
    trial_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Paired repeated-split comparisons against within-sample label permutation."""

    from scipy.stats import wilcoxon

    lower_is_better = {
        "mean_cardinality_error",
        "false_extra_target_rate",
        "pattern_total_variation",
        "pattern_js_distance",
    }
    excluded = {"trial", "experiment", "cells", "true_positive_cells"}
    metrics = [
        column
        for column in trial_metrics.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(trial_metrics[column])
    ]
    rows = []
    for metric in metrics:
        pivoted = trial_metrics.pivot(index="trial", columns="experiment", values=metric)
        paired = pivoted[["model", "permuted_train_labels"]].dropna()
        difference = paired["model"] - paired["permuted_train_labels"]
        alternative = "less" if metric in lower_is_better else "greater"
        statistic, p_value = wilcoxon(
            paired["model"],
            paired["permuted_train_labels"],
            alternative=alternative,
            zero_method="wilcox",
        )
        rows.append(
            {
                "metric": metric,
                "model_mean": float(paired["model"].mean()),
                "control_mean": float(paired["permuted_train_labels"].mean()),
                "mean_difference": float(difference.mean()),
                "preferred_direction": "lower" if metric in lower_is_better else "higher",
                "wilcoxon_statistic": float(statistic),
                "p_value": float(p_value),
                "paired_trials": len(paired),
            }
        )
    result = pd.DataFrame.from_records(rows).sort_values("p_value").reset_index(drop=True)
    count = len(result)
    order = np.argsort(result["p_value"].to_numpy())
    adjusted = np.empty(count, dtype=float)
    running = 0.0
    for rank, position in enumerate(order):
        running = max(running, (count - rank) * result.loc[position, "p_value"])
        adjusted[position] = min(running, 1.0)
    result["p_value_holm"] = adjusted
    return result


def run_mergeseq_projectome_benchmark(
    data: MergeSeqExpressionData,
    *,
    n_trials: int = 100,
    sample_size: int = 1000,
    train_fraction: float = 0.7,
    n_hvgs: int = 50,
    scale_factor: float = 50_000,
    n_bootstrap: int = 1000,
    random_state: int = 42,
    progress: bool = True,
) -> dict[str, pd.DataFrame]:
    """Run common-split projectome evaluation and build cell-level summaries."""

    normalized = log_normalize_sparse(data.counts, scale_factor=scale_factor)
    seeds = np.random.SeedSequence(random_state).spawn(n_trials)
    iterator: Iterable[int] = range(n_trials)
    if progress:
        from tqdm.auto import tqdm

        iterator = tqdm(iterator, desc="Projectome trials")
    collected = {"predictions": [], "trial_metrics": [], "target_metrics": []}
    for trial in iterator:
        trial_result = run_mergeseq_projectome_trial(
            data,
            normalized,
            trial=trial,
            sample_size=sample_size,
            train_fraction=train_fraction,
            n_hvgs=n_hvgs,
            random_state=int(seeds[trial].generate_state(1)[0]),
        )
        for name in collected:
            collected[name].append(trial_result[name])
    predictions = pd.concat(collected["predictions"], ignore_index=True)
    trial_metrics = pd.concat(collected["trial_metrics"], ignore_index=True)
    target_metrics = pd.concat(collected["target_metrics"], ignore_index=True)
    consensus = build_mergeseq_consensus_predictions(predictions)

    true_columns = [f"true_{target}" for target in MERGESEQ_TARGETS]
    consensus_rows = []
    consensus_target_frames = []
    for experiment, probability_prefix, prediction_prefix in (
        ("consensus_model", "prob_", "pred_"),
        ("consensus_control", "control_prob_", "control_pred_"),
    ):
        probabilities = consensus[
            [f"{probability_prefix}{target}" for target in MERGESEQ_TARGETS]
        ].to_numpy()
        decisions = consensus[
            [f"{prediction_prefix}{target}" for target in MERGESEQ_TARGETS]
        ].to_numpy(dtype=np.int8)
        observed = consensus[true_columns].to_numpy(dtype=np.int8)
        consensus_rows.append(
            {"experiment": experiment, **summarize_multilabel_decisions(observed, decisions)}
        )
        target_frame = summarize_multilabel_targets(observed, probabilities, decisions)
        target_frame.insert(0, "experiment", experiment)
        consensus_target_frames.append(target_frame)
    pattern_summary, pattern_confusion, cardinality_confusion = (
        summarize_mergeseq_patterns(consensus, data.labels)
    )
    bootstrap_cis = bootstrap_mergeseq_projectome_metrics(
        consensus, n_bootstrap=n_bootstrap, random_state=random_state
    )
    paired_tests = paired_mergeseq_projectome_tests(trial_metrics)
    return {
        "predictions": predictions,
        "trial_metrics": trial_metrics,
        "target_metrics": target_metrics,
        "consensus_predictions": consensus,
        "consensus_metrics": pd.DataFrame.from_records(consensus_rows),
        "consensus_target_metrics": pd.concat(
            consensus_target_frames, ignore_index=True
        ),
        "pattern_summary": pattern_summary,
        "pattern_confusion": pattern_confusion.reset_index(),
        "cardinality_confusion": cardinality_confusion.reset_index(),
        "bootstrap_cis": bootstrap_cis,
        "paired_tests": paired_tests,
    }


def plot_mergeseq_projectome_overview(
    pattern_summary: pd.DataFrame,
    pattern_confusion: pd.DataFrame,
    cardinality_confusion: pd.DataFrame,
) -> tuple[Any, Any]:
    """Plot all combinations, exact-pattern confusion, and cardinality confusion."""

    import matplotlib.pyplot as plt
    import seaborn as sns

    ordered = pattern_summary.sort_values(
        ["evaluated_true_count", "predicted_count", "pattern_code"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    y_positions = np.arange(len(ordered))
    figure = plt.figure(figsize=(15, 12), layout="constrained")
    grid = figure.add_gridspec(1, 2, width_ratios=[1.15, 1.85], wspace=0.05)
    matrix_axis = figure.add_subplot(grid[0, 0])
    bar_axis = figure.add_subplot(grid[0, 1], sharey=matrix_axis)
    for row_position, row in ordered.iterrows():
        active = [i for i, target in enumerate(MERGESEQ_TARGETS) if row[target] == 1]
        matrix_axis.scatter(
            range(len(MERGESEQ_TARGETS)),
            [row_position] * len(MERGESEQ_TARGETS),
            s=28,
            color="0.85",
            zorder=1,
        )
        if active:
            if len(active) > 1:
                matrix_axis.plot(
                    [min(active), max(active)],
                    [row_position, row_position],
                    color="0.2",
                    linewidth=1.5,
                    zorder=2,
                )
            matrix_axis.scatter(
                active,
                [row_position] * len(active),
                s=42,
                color="0.15",
                zorder=3,
            )
    matrix_axis.set(
        xticks=range(len(MERGESEQ_TARGETS)),
        xticklabels=MERGESEQ_TARGETS,
        yticks=y_positions,
        yticklabels=ordered["combination"],
        xlabel="Projection targets",
        ylabel="Combination",
        title="All 32 combinations",
    )
    matrix_axis.invert_yaxis()
    matrix_axis.grid(False)
    matrix_axis.tick_params(axis="x", rotation=45)
    bar_axis.barh(
        y_positions - 0.18,
        ordered["evaluated_true_count"],
        height=0.34,
        label="Observed",
        color="#4C78A8",
    )
    bar_axis.barh(
        y_positions + 0.18,
        ordered["predicted_count"],
        height=0.34,
        label="Predicted",
        color="#F58518",
    )
    bar_axis.set(xlabel="Covered cells", title="Observed and consensus-predicted counts")
    bar_axis.tick_params(axis="y", labelleft=False)
    bar_axis.legend(frameon=False)
    labels = mergeseq_pattern_labels()
    confusion = pattern_confusion.set_index("true_combination").reindex(
        index=labels, columns=labels, fill_value=0
    )
    supported = [
        label
        for label in ordered["combination"]
        if confusion.loc[label].sum() > 0 or confusion[label].sum() > 0
    ]
    confusion = confusion.loc[supported, supported]
    row_totals = confusion.sum(axis=1).replace(0, np.nan)
    normalized_confusion = confusion.div(row_totals, axis=0).fillna(0)
    cardinality = cardinality_confusion.set_index("true_target_count").reindex(
        index=range(6), columns=range(6), fill_value=0
    )
    cardinality_normalized = cardinality.div(
        cardinality.sum(axis=1).replace(0, np.nan), axis=0
    ).fillna(0)
    confusion_figure, axes = plt.subplots(
        1,
        2,
        figsize=(17, 7),
        layout="constrained",
        gridspec_kw={"width_ratios": [2.2, 1]},
    )
    sns.heatmap(
        normalized_confusion,
        cmap="Blues",
        vmin=0,
        vmax=1,
        ax=axes[0],
        cbar_kws={"label": "Fraction within true combination"},
    )
    axes[0].set(
        title="Exact projection-combination confusion",
        xlabel="Predicted combination",
        ylabel="True combination",
    )
    sns.heatmap(
        cardinality_normalized,
        annot=True,
        fmt=".2f",
        cmap="Purples",
        vmin=0,
        vmax=1,
        ax=axes[1],
        cbar=False,
    )
    axes[1].set(
        title="Projection-count confusion",
        xlabel="Predicted number of targets",
        ylabel="True number of targets",
    )
    return figure, confusion_figure


def load_mergeseq_barcode_qc_data(
    projectome_archive: str | Path = (
        "data/MERGEseq/raw/GSE210173_projectome/archive/GSE210173_RAW.tar"
    ),
    all_metadata_path: str | Path = (
        "data/MERGEseq/raw/GSE210173_projectome/files/"
        "GSE210173_pfc_all_meta_barcoded.csv.gz"
    ),
    transcriptome_root: str | Path = (
        "data/MERGEseq/raw/GSE210172_transcriptome/files"
    ),
) -> pd.DataFrame:
    """Load pre-threshold barcode UMIs and reproduce the paper's control sets."""

    import re
    import tarfile

    projectome_archive = _resolve_mergeseq_file(projectome_archive)
    all_metadata_path = _resolve_mergeseq_file(all_metadata_path)
    transcriptome_root = _resolve_mergeseq_directory(
        transcriptome_root,
        anchor_filename="GSM6422995_mouse_4-6_matrix.mtx.gz",
    )

    barcode_tables = []
    with tarfile.open(projectome_archive) as archive:
        table_names = sorted(
            name for name in archive.getnames() if "bar.table" in name
        )
        if len(table_names) != 4:
            raise ValueError("Expected four pre-threshold MERGE-seq barcode tables")
        for table_name in table_names:
            match = re.search(r"pfc_(\d+)", table_name)
            if match is None:
                raise ValueError(f"Cannot identify sample from {table_name}")
            sample_number = int(match.group(1))
            member = archive.extractfile(table_name)
            if member is None:
                raise FileNotFoundError(table_name)
            with gzip.GzipFile(fileobj=member) as handle:
                table = pd.read_csv(handle, index_col=0)
            missing = set(MERGESEQ_RAW_BARCODE_COLUMNS).difference(table.columns)
            if missing:
                raise KeyError(f"Barcode columns missing from {table_name}: {missing}")
            table = table.rename(columns=MERGESEQ_RAW_BARCODE_COLUMNS)
            table.index = pd.Index(
                [f"pfc_{sample_number}_{barcode}" for barcode in table.index],
                name="cell_id",
            )
            barcode_tables.append(table)
    raw_counts = pd.concat(barcode_tables)
    if not raw_counts.index.is_unique:
        raise ValueError("Raw MERGE-seq barcode cell IDs are not unique")

    metadata = pd.read_csv(all_metadata_path, index_col=0)
    metadata.index = metadata.index.astype(str)
    metadata.index.name = "cell_id"
    missing_cells = metadata.index.difference(raw_counts.index)
    if len(missing_cells):
        raise ValueError(f"Annotated cells missing raw barcode counts: {len(missing_cells)}")
    result = raw_counts.loc[metadata.index].join(metadata, validate="one_to_one")

    matrix_path = transcriptome_root / "GSM6422995_mouse_4-6_matrix.mtx.gz"
    genes_path = transcriptome_root / "GSM6422995_mouse_4-6_genes.tsv.gz"
    barcodes_path = transcriptome_root / "GSM6422995_mouse_4-6_barcodes.tsv.gz"
    genes = pd.read_csv(genes_path, sep="\t", header=None)
    barcode_rows = np.flatnonzero(genes[1].astype(str).eq("barcode"))
    if len(barcode_rows) != 1:
        raise ValueError("Expected one EGFP barcode feature in the sorted transcriptome")
    with gzip.open(matrix_path, "rb") as handle:
        transcriptome = mmread(handle).tocsr()
    sorted_barcodes = pd.read_csv(barcodes_path, sep="\t", header=None)[0].astype(str)
    sorted_barcodes = sorted_barcodes.str.replace(r"-1$", "", regex=True)
    sorted_ids = pd.Index("pfc_4_" + sorted_barcodes)
    egfp_counts = pd.Series(
        np.asarray(transcriptome[barcode_rows[0], :].todense()).ravel(),
        index=sorted_ids,
        name="egfp_rna_count",
    )
    result["egfp_rna_count"] = egfp_counts.reindex(result.index)
    result["non_neuronal_control"] = ~result["leiden_coarse"].isin(
        ["Excitatory", "Inhibitory"]
    )
    result["egfp_negative_control"] = (
        result["facs"].eq("sort") & result["egfp_rna_count"].eq(0)
    )
    result["negative_control"] = (
        result["non_neuronal_control"] | result["egfp_negative_control"]
    )
    result["control_group"] = np.select(
        [result["non_neuronal_control"], result["egfp_negative_control"]],
        ["Non-neuronal", "EGFP-negative"],
        default="Other",
    )
    for target, threshold in MERGESEQ_BARCODE_THRESHOLDS.items():
        result[f"called_{target}"] = result[target].gt(threshold)
    return result.reset_index()


def validate_mergeseq_barcode_thresholds(
    barcode_data: pd.DataFrame,
    excitatory_metadata_path: str | Path = (
        "data/MERGEseq/raw/GSE210173_projectome/files/"
        "GSE210173_exn_meta_valid.csv.gz"
    ),
) -> pd.DataFrame:
    """Check raw-count threshold calls against all deposited excitatory labels."""

    excitatory_metadata_path = _resolve_mergeseq_file(excitatory_metadata_path)
    metadata = pd.read_csv(excitatory_metadata_path, index_col=0)
    counts = barcode_data.set_index("cell_id")
    missing = metadata.index.difference(counts.index)
    if len(missing):
        raise ValueError(f"Excitatory cells missing from raw barcode table: {len(missing)}")
    rows = []
    for target, threshold in MERGESEQ_BARCODE_THRESHOLDS.items():
        observed = counts.loc[metadata.index, target].gt(threshold)
        deposited = metadata[f"{target}_valid"].eq(f"{target}_valid")
        rows.append(
            {
                "target": target,
                "threshold": threshold,
                "minimum_valid_count": threshold + 1,
                "raw_positive": int(observed.sum()),
                "deposited_positive": int(deposited.sum()),
                "matching_cells": int(observed.eq(deposited).sum()),
                "mismatching_cells": int(observed.ne(deposited).sum()),
                "agreement": float(observed.eq(deposited).mean()),
            }
        )
    return pd.DataFrame.from_records(rows)


def summarize_mergeseq_barcode_thresholds(
    barcode_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize pooled and sample-specific calls in the paper's negative controls."""

    from statsmodels.stats.proportion import proportion_confint

    pooled_rows = []
    sample_rows = []
    for target, threshold in MERGESEQ_BARCODE_THRESHOLDS.items():
        called = barcode_data[target].gt(threshold)
        negative = barcode_data["negative_control"].astype(bool)
        false_positive = called & negative
        false_count = int(false_positive.sum())
        negative_count = int(negative.sum())
        called_count = int(called.sum())
        ci_lower, ci_upper = proportion_confint(
            false_count, negative_count, alpha=0.05, method="wilson"
        )
        pooled_rows.append(
            {
                "target": target,
                "threshold": threshold,
                "minimum_valid_count": threshold + 1,
                "cells": len(barcode_data),
                "negative_controls": negative_count,
                "called_cells": called_count,
                "negative_control_calls": false_count,
                "non_neuronal_calls": int(
                    (called & barcode_data["non_neuronal_control"]).sum()
                ),
                "egfp_negative_calls": int(
                    (called & barcode_data["egfp_negative_control"]).sum()
                ),
                "empirical_false_positive_rate": false_count / negative_count,
                "fpr_ci_lower": float(ci_lower),
                "fpr_ci_upper": float(ci_upper),
                "control_contamination_fraction": (
                    false_count / called_count if called_count else np.nan
                ),
            }
        )
        for sample, frame in barcode_data.groupby("sample", observed=True):
            sample_called = frame[target].gt(threshold)
            sample_negative = frame["negative_control"].astype(bool)
            sample_false = sample_called & sample_negative
            sample_rows.append(
                {
                    "sample": sample,
                    "target": target,
                    "cells": len(frame),
                    "negative_controls": int(sample_negative.sum()),
                    "called_cells": int(sample_called.sum()),
                    "called_fraction": float(sample_called.mean()),
                    "negative_control_calls": int(sample_false.sum()),
                    "empirical_false_positive_rate": (
                        float(sample_false.sum() / sample_negative.sum())
                        if sample_negative.any()
                        else np.nan
                    ),
                }
            )
    return (
        pd.DataFrame.from_records(pooled_rows),
        pd.DataFrame.from_records(sample_rows),
    )


def bin_mergeseq_barcode_counts(
    barcode_data: pd.DataFrame,
) -> pd.DataFrame:
    """Bin raw UMIs with target-specific widths and a visible overflow bin."""

    groups = ["Non-neuronal", "EGFP-negative", "Other"]
    frames = []
    for target, threshold in MERGESEQ_BARCODE_THRESHOLDS.items():
        width = MERGESEQ_BARCODE_BIN_WIDTHS[target]
        x_max = int(np.ceil((3 * threshold) / width) * width)
        overflow_left = x_max + width
        values = barcode_data[target].to_numpy(dtype=int)
        bin_left = (values // width) * width
        bin_left = np.where(values > x_max, overflow_left, bin_left)
        working = pd.DataFrame(
            {"bin_left": bin_left, "control_group": barcode_data["control_group"]}
        )
        counts = (
            working.groupby(["bin_left", "control_group"], observed=False)
            .size()
            .rename("cells")
            .reset_index()
        )
        all_bins = np.arange(0, overflow_left + width, width)
        complete = pd.MultiIndex.from_product(
            [all_bins, groups], names=["bin_left", "control_group"]
        ).to_frame(index=False)
        counts = complete.merge(counts, how="left").fillna({"cells": 0})
        counts["cells"] = counts["cells"].astype(int)
        counts["target"] = target
        counts["threshold"] = threshold
        counts["minimum_valid_count"] = threshold + 1
        counts["bin_width"] = width
        counts["x_max"] = x_max
        counts["is_overflow"] = counts["bin_left"].eq(overflow_left)
        totals = counts.groupby("bin_left", observed=True)["cells"].transform("sum")
        controls = counts["control_group"].ne("Other") * counts["cells"]
        control_totals = controls.groupby(counts["bin_left"]).transform("sum")
        counts["all_cells_in_bin"] = totals
        counts["control_cells_in_bin"] = control_totals
        counts["control_fraction"] = np.divide(
            control_totals,
            totals,
            out=np.zeros(len(counts), dtype=float),
            where=totals.gt(0),
        )
        frames.append(counts)
    return pd.concat(frames, ignore_index=True)


def plot_mergeseq_barcode_histograms(
    histogram_bins: pd.DataFrame,
    threshold_summary: pd.DataFrame,
) -> Any:
    """Plot pooled raw barcode histograms with negative-control composition."""

    import matplotlib.pyplot as plt

    targets = list(MERGESEQ_BARCODE_THRESHOLDS)
    colors = {
        "Non-neuronal": "#D1495B",
        "EGFP-negative": "#F2B134",
        "Other": "#9DB4C0",
    }
    stack_order = ["Non-neuronal", "EGFP-negative", "Other"]
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for target, axis in zip(targets, axes.flat, strict=False):
        frame = histogram_bins.loc[histogram_bins["target"].eq(target)].copy()
        width = int(frame["bin_width"].iloc[0])
        x_max = int(frame["x_max"].iloc[0])
        overflow_left = x_max + width
        bin_positions = np.sort(frame["bin_left"].unique())
        bottom = np.zeros(len(bin_positions), dtype=float)
        for group in stack_order:
            values = (
                frame.loc[frame["control_group"].eq(group)]
                .set_index("bin_left")["cells"]
                .reindex(bin_positions, fill_value=0)
                .to_numpy()
            )
            axis.bar(
                bin_positions,
                values,
                width=width * 0.92,
                bottom=bottom,
                align="edge",
                color=colors[group],
                label=group,
                linewidth=0,
            )
            bottom += values
        unique_bins = frame.drop_duplicates("bin_left").set_index("bin_left")
        fraction = unique_bins["control_fraction"].reindex(bin_positions).to_numpy()
        bin_totals = unique_bins["all_cells_in_bin"].reindex(bin_positions).to_numpy()
        fraction_axis = axis.twinx()
        fraction_axis.plot(
            bin_positions + width / 2,
            np.where(bin_totals >= 5, fraction, np.nan),
            color="black",
            linewidth=1,
            alpha=0.75,
        )
        fraction_axis.set_ylim(0, 1)
        fraction_axis.set_ylabel("Control fraction")
        fraction_axis.grid(False)
        threshold = MERGESEQ_BARCODE_THRESHOLDS[target]
        axis.axvline(threshold, color="#4B0082", linestyle="--", linewidth=1.5)
        axis.axvspan(threshold, overflow_left + width, color="#4B0082", alpha=0.05)
        axis.set_yscale("log")
        axis.set_xlim(0, overflow_left + width)
        ticks = [0, threshold, overflow_left + width / 2]
        axis.set_xticks(ticks, ["0", str(threshold), f">{x_max}"])
        row = threshold_summary.set_index("target").loc[target]
        axis.set_title(
            f"{target}: valid ≥ {threshold + 1}; control calls = "
            f"{int(row['negative_control_calls'])}"
        )
        axis.set_xlabel("Raw barcode UMI count")
        axis.set_ylabel("Cells (log scale)")
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower right", frameon=False)
    figure.suptitle(
        "Pooled MERGE-seq barcode counts and operational false-positive controls",
        fontsize=15,
    )
    return figure


def summarize_mergeseq_coprojections(
    labels: pd.DataFrame,
    samples: pd.Series | Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compare observed target pairs with expectations under label independence."""

    from itertools import combinations

    from scipy.stats import fisher_exact
    from statsmodels.stats.contingency_tables import StratifiedTable
    from statsmodels.stats.multitest import multipletests

    label_frame = labels.loc[:, MERGESEQ_TARGETS].astype("int8")
    if samples is None:
        sample_series = pd.Series("pooled", index=label_frame.index)
    elif isinstance(samples, pd.Series):
        sample_series = samples.reindex(label_frame.index)
    else:
        sample_series = pd.Series(samples, index=label_frame.index)
    if sample_series.isna().any() or len(sample_series) != len(label_frame):
        raise ValueError("Every MERGE-seq label row must have a sample identifier")

    rows = []
    n_cells = len(label_frame)
    for target_a, target_b in combinations(MERGESEQ_TARGETS, 2):
        first = label_frame[target_a].to_numpy(dtype=bool)
        second = label_frame[target_b].to_numpy(dtype=bool)
        both = int((first & second).sum())
        first_only = int((first & ~second).sum())
        second_only = int((~first & second).sum())
        neither = int((~first & ~second).sum())
        contingency = np.array(
            [[both, first_only], [second_only, neither]], dtype=int
        )
        pooled_odds_ratio, fisher_p = fisher_exact(contingency)
        expected = float(first.mean() * second.mean() * n_cells)

        stratum_tables = []
        sample_expected = 0.0
        sample_values = sample_series.to_numpy()
        for sample in pd.unique(sample_values):
            positions = sample_values == sample
            first_sample = first[positions]
            second_sample = second[positions]
            sample_expected += (
                positions.sum() * first_sample.mean() * second_sample.mean()
            )
            stratum_tables.append(
                np.array(
                    [
                        [
                            (first_sample & second_sample).sum(),
                            (first_sample & ~second_sample).sum(),
                        ],
                        [
                            (~first_sample & second_sample).sum(),
                            (~first_sample & ~second_sample).sum(),
                        ],
                    ],
                    dtype=int,
                )
            )
        stratified = StratifiedTable(np.stack(stratum_tables, axis=2))
        cmh_test = stratified.test_null_odds()
        rows.append(
            {
                "target_a": target_a,
                "target_b": target_b,
                "cells": n_cells,
                "observed_count": both,
                "observed_rate": both / n_cells,
                "expected_count": expected,
                "expected_rate": expected / n_cells,
                "observed_expected_ratio": both / expected,
                "log2_observed_expected": float(np.log2(both / expected)),
                "sample_adjusted_expected_count": sample_expected,
                "sample_adjusted_expected_rate": sample_expected / n_cells,
                "sample_adjusted_observed_expected_ratio": both / sample_expected,
                "sample_adjusted_log2_observed_expected": float(
                    np.log2(both / sample_expected)
                ),
                "pooled_odds_ratio": float(pooled_odds_ratio),
                "fisher_p_value": float(fisher_p),
                "common_odds_ratio": float(stratified.oddsratio_pooled),
                "cmh_p_value": float(cmh_test.pvalue),
            }
        )
    result = pd.DataFrame.from_records(rows)
    result["fisher_p_value_holm"] = multipletests(
        result["fisher_p_value"], method="holm"
    )[1]
    result["cmh_p_value_holm"] = multipletests(
        result["cmh_p_value"], method="holm"
    )[1]
    return result


def build_mergeseq_oof_residuals(consensus: pd.DataFrame) -> pd.DataFrame:
    """Calculate observed-minus-probability residuals from OOF predictions."""

    required = {"cell_id", "sample"}
    required.update(f"true_{target}" for target in MERGESEQ_TARGETS)
    required.update(f"prob_{target}" for target in MERGESEQ_TARGETS)
    missing = required.difference(consensus.columns)
    if missing:
        raise KeyError(f"Consensus predictions are missing columns: {sorted(missing)}")
    if consensus["cell_id"].duplicated().any():
        raise ValueError("Consensus predictions must have one row per cell")

    residuals = consensus[["cell_id", "sample"]].copy()
    for target in MERGESEQ_TARGETS:
        observed = consensus[f"true_{target}"].to_numpy(dtype=float)
        probability = consensus[f"prob_{target}"].to_numpy(dtype=float)
        if np.any((probability < 0) | (probability > 1)):
            raise ValueError(f"Invalid out-of-fold probabilities for {target}")
        column = f"residual_{target}"
        residuals[column] = observed - probability
        residuals[f"sample_adjusted_{column}"] = (
            residuals[column]
            - residuals.groupby("sample", observed=True)[column].transform("mean")
        )
    return residuals


def summarize_mergeseq_residual_correlations(
    residuals: pd.DataFrame,
    *,
    n_permutations: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Test pairwise OOF residual correlations by within-sample permutation."""

    from itertools import combinations

    from statsmodels.stats.multitest import multipletests

    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    raw_columns = [f"residual_{target}" for target in MERGESEQ_TARGETS]
    adjusted_columns = [f"sample_adjusted_{column}" for column in raw_columns]
    missing = {"sample", *raw_columns, *adjusted_columns}.difference(
        residuals.columns
    )
    if missing:
        raise KeyError(f"Residual table is missing columns: {sorted(missing)}")

    raw = residuals[raw_columns].to_numpy(dtype=float)
    adjusted = residuals[adjusted_columns].to_numpy(dtype=float)
    raw_correlation = np.corrcoef(raw, rowvar=False)
    adjusted_correlation = np.corrcoef(adjusted, rowvar=False)
    standardized = (adjusted - adjusted.mean(axis=0)) / adjusted.std(
        axis=0, ddof=1
    )
    sample_values = residuals["sample"].astype(str).to_numpy()
    sample_positions = [
        np.flatnonzero(sample_values == sample) for sample in pd.unique(sample_values)
    ]
    rng = np.random.default_rng(random_state)
    exceedances = np.zeros_like(adjusted_correlation, dtype=int)
    permuted = np.empty_like(standardized)
    for _ in range(n_permutations):
        for target_index in range(len(MERGESEQ_TARGETS)):
            for positions in sample_positions:
                permuted[positions, target_index] = rng.permutation(
                    standardized[positions, target_index]
                )
        null_correlation = np.corrcoef(permuted, rowvar=False)
        exceedances += np.abs(null_correlation) >= np.abs(adjusted_correlation)

    rows = []
    for first, second in combinations(range(len(MERGESEQ_TARGETS)), 2):
        rows.append(
            {
                "target_a": MERGESEQ_TARGETS[first],
                "target_b": MERGESEQ_TARGETS[second],
                "cells": len(residuals),
                "residual_correlation": raw_correlation[first, second],
                "sample_adjusted_residual_correlation": adjusted_correlation[
                    first, second
                ],
                "permutation_p_value": (
                    exceedances[first, second] + 1
                ) / (n_permutations + 1),
                "permutations": n_permutations,
            }
        )
    result = pd.DataFrame.from_records(rows)
    result["permutation_p_value_holm"] = multipletests(
        result["permutation_p_value"], method="holm"
    )[1]
    return result


def plot_mergeseq_dependency_diagnostics(
    coprojections: pd.DataFrame,
    residual_correlations: pd.DataFrame,
) -> Any:
    """Plot marginal co-projection enrichment and conditional residual dependence."""

    import matplotlib.pyplot as plt
    import seaborn as sns

    targets = list(MERGESEQ_TARGETS)
    enrichment = pd.DataFrame(np.nan, index=targets, columns=targets)
    enrichment_annotations = pd.DataFrame("", index=targets, columns=targets)
    residual_matrix = pd.DataFrame(np.nan, index=targets, columns=targets)
    residual_annotations = pd.DataFrame("", index=targets, columns=targets)
    for row in coprojections.itertuples(index=False):
        value = row.sample_adjusted_log2_observed_expected
        annotation = (
            f"{100 * row.observed_rate:.1f}% / "
            f"{100 * row.sample_adjusted_expected_rate:.1f}%"
        )
        enrichment.loc[row.target_a, row.target_b] = value
        enrichment.loc[row.target_b, row.target_a] = value
        enrichment_annotations.loc[row.target_a, row.target_b] = annotation
        enrichment_annotations.loc[row.target_b, row.target_a] = annotation
    for row in residual_correlations.itertuples(index=False):
        value = row.sample_adjusted_residual_correlation
        marker = "*" if row.permutation_p_value_holm < 0.05 else ""
        annotation = f"{value:.2f}{marker}"
        residual_matrix.loc[row.target_a, row.target_b] = value
        residual_matrix.loc[row.target_b, row.target_a] = value
        residual_annotations.loc[row.target_a, row.target_b] = annotation
        residual_annotations.loc[row.target_b, row.target_a] = annotation

    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    enrichment_limit = np.nanmax(np.abs(enrichment.to_numpy()))
    sns.heatmap(
        enrichment,
        mask=enrichment.isna(),
        annot=enrichment_annotations,
        fmt="",
        cmap="vlag",
        center=0,
        vmin=-enrichment_limit,
        vmax=enrichment_limit,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "log2(observed / expected)"},
        ax=axes[0],
    )
    axes[0].set_title(
        "Observed versus expected co-projection\nannotation: observed % / expected %"
    )
    residual_limit = max(
        0.1, np.nanmax(np.abs(residual_matrix.to_numpy()))
    )
    sns.heatmap(
        residual_matrix,
        mask=residual_matrix.isna(),
        annot=residual_annotations,
        fmt="",
        cmap="vlag",
        center=0,
        vmin=-residual_limit,
        vmax=residual_limit,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "OOF residual correlation"},
        ax=axes[1],
    )
    axes[1].set_title(
        "Residual dependence after transcriptomic prediction\n"
        "sample-adjusted; * Holm p < 0.05"
    )
    for axis in axes:
        axis.set_xlabel("Projection target")
        axis.set_ylabel("Projection target")
    return figure


def run_mergeseq_leave_one_sample_out(
    data: MergeSeqExpressionData,
    *,
    n_hvgs: int = 50,
    scale_factor: float = 50_000,
) -> dict[str, pd.DataFrame]:
    """Fit independent GaussianNB models with each sample held out once."""

    if n_hvgs < 1 or n_hvgs > data.counts.shape[1]:
        raise ValueError("n_hvgs must be within the available gene count")
    normalized = log_normalize_sparse(data.counts, scale_factor=scale_factor)
    sample_values = data.metadata["sample"].astype(str).to_numpy()
    label_values = data.labels.loc[:, MERGESEQ_TARGETS].to_numpy(dtype=np.int8)
    prediction_frames = []
    target_frames = []
    projectome_rows = []
    feature_frames = []

    for fold, held_out_sample in enumerate(sorted(pd.unique(sample_values))):
        train_indices = np.flatnonzero(sample_values != held_out_sample)
        test_indices = np.flatnonzero(sample_values == held_out_sample)
        ranking = rank_seurat_v3_hvgs(data.counts[train_indices])[:n_hvgs]
        train_features = normalized[train_indices][:, ranking].toarray()
        test_features = normalized[test_indices][:, ranking].toarray()
        observed = label_values[test_indices]
        probabilities = np.zeros_like(observed, dtype=float)
        predictions = np.zeros_like(observed, dtype=np.int8)

        for target_index in range(len(MERGESEQ_TARGETS)):
            probabilities[:, target_index], predictions[:, target_index] = (
                _predict_gaussian_nb(
                    train_features,
                    label_values[train_indices, target_index],
                    test_features,
                )
            )

        prediction_frame = pd.DataFrame(
            {
                "cell_id": data.cells[test_indices],
                "sample": sample_values[test_indices],
                "held_out_sample": held_out_sample,
                "fold": fold,
            }
        )
        for target_index, target in enumerate(MERGESEQ_TARGETS):
            prediction_frame[f"true_{target}"] = observed[:, target_index]
            prediction_frame[f"prob_{target}"] = probabilities[:, target_index]
            prediction_frame[f"pred_{target}"] = predictions[:, target_index]
        prediction_frames.append(_annotate_projectome_predictions(prediction_frame))

        target_metrics = summarize_multilabel_targets(
            observed, probabilities, predictions
        )
        target_metrics["average_precision_lift"] = (
            target_metrics["average_precision"] / target_metrics["prevalence"]
        )
        target_metrics.insert(0, "n_hvgs", n_hvgs)
        target_metrics.insert(0, "fold", fold)
        target_metrics.insert(0, "held_out_sample", held_out_sample)
        target_frames.append(target_metrics)
        projectome_rows.append(
            {
                "held_out_sample": held_out_sample,
                "fold": fold,
                "n_hvgs": n_hvgs,
                **summarize_multilabel_decisions(observed, predictions),
            }
        )
        feature_frames.append(
            pd.DataFrame(
                {
                    "held_out_sample": held_out_sample,
                    "fold": fold,
                    "hvg_rank": np.arange(1, n_hvgs + 1),
                    "feature": data.features[ranking].to_numpy(),
                }
            )
        )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    if len(predictions) != len(data.cells) or predictions["cell_id"].duplicated().any():
        raise ValueError("Leave-one-sample-out must predict every cell exactly once")
    return {
        "predictions": predictions,
        "target_metrics": pd.concat(target_frames, ignore_index=True),
        "projectome_metrics": pd.DataFrame.from_records(projectome_rows),
        "selected_hvgs": pd.concat(feature_frames, ignore_index=True),
    }


def plot_mergeseq_loso_overview(
    target_metrics: pd.DataFrame,
    projectome_metrics: pd.DataFrame,
) -> Any:
    """Plot per-sample discrimination and complete-projectome performance."""

    import matplotlib.pyplot as plt
    import seaborn as sns

    sample_order = sorted(target_metrics["held_out_sample"].unique())
    sample_labels = [
        "pfc_4 (FACS)" if sample == "pfc_4" else sample
        for sample in sample_order
    ]
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    for axis, metric, title, limits in (
        (axes[0], "average_precision", "Average precision", (0, 1)),
        (axes[1], "roc_auc", "ROC-AUC", (0.5, 1)),
    ):
        matrix = (
            target_metrics.pivot(
                index="held_out_sample", columns="target", values=metric
            )
            .reindex(index=sample_order, columns=MERGESEQ_TARGETS)
        )
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            vmin=limits[0],
            vmax=limits[1],
            linewidths=0.5,
            cbar=False,
            ax=axis,
        )
        axis.set_yticklabels(sample_labels, rotation=0)
        axis.set_xlabel("Projection target")
        axis.set_ylabel("Held-out sample")
        axis.set_title(title)

    projectome_long = projectome_metrics.melt(
        id_vars="held_out_sample",
        value_vars=["exact_set_accuracy", "samples_jaccard", "micro_f1"],
        var_name="metric",
        value_name="value",
    )
    projectome_long["held_out_sample"] = projectome_long[
        "held_out_sample"
    ].replace({"pfc_4": "pfc_4 (FACS)"})
    sns.barplot(
        data=projectome_long,
        x="held_out_sample",
        y="value",
        hue="metric",
        order=sample_labels,
        ax=axes[2],
    )
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel("Held-out sample")
    axes[2].set_ylabel("Score")
    axes[2].set_title("Complete-projectome performance")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].legend(title=None, frameon=False)
    return figure


def make_mergeseq_stratified_fold_manifest(
    data: MergeSeqExpressionData,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create pooled folds balanced across targets, samples, and interactions."""

    from itertools import combinations

    sample_indicators = pd.get_dummies(
        data.metadata["sample"].astype(str), prefix="sample", dtype="int8"
    )
    labels = data.labels.loc[:, MERGESEQ_TARGETS].astype("int8")
    sample_target_indicators = pd.DataFrame(index=labels.index)
    for sample_column in sample_indicators:
        for target in MERGESEQ_TARGETS:
            sample_target_indicators[f"{sample_column}__{target}"] = (
                sample_indicators[sample_column] * labels[target]
            )
    target_pair_indicators = pd.DataFrame(index=labels.index)
    for target_a, target_b in combinations(MERGESEQ_TARGETS, 2):
        target_pair_indicators[f"{target_a}__{target_b}"] = (
            labels[target_a] * labels[target_b]
        )
    stratification_labels = pd.concat(
        [
            labels,
            sample_indicators,
            sample_target_indicators,
            target_pair_indicators,
        ],
        axis=1,
    )
    folds = make_multilabel_stratified_folds(
        stratification_labels,
        n_splits=n_splits,
        random_state=random_state,
    )
    assignments = np.full(len(data.cells), -1, dtype=int)
    for fold, (_, test_indices) in enumerate(folds):
        assignments[test_indices] = fold
    if np.any(assignments < 0):
        raise ValueError("Every MERGE-seq cell must receive a fold assignment")

    manifest = pd.DataFrame(
        {
            "cell_id": data.cells,
            "sample": data.metadata["sample"].astype(str).to_numpy(),
            "fold": assignments,
            "n_splits": n_splits,
            "random_state": random_state,
            "stratification_design": "target_sample_sample-target_target-pair_v1",
            "stratification_columns": stratification_labels.shape[1],
        }
    )
    for target in MERGESEQ_TARGETS:
        manifest[target] = data.labels[target].to_numpy(dtype="int8")
    return manifest


def _align_mergeseq_fold_manifest(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
) -> pd.DataFrame:
    required = {"cell_id", "sample", "fold"}
    missing = required.difference(fold_manifest.columns)
    if missing:
        raise KeyError(f"Fold manifest is missing columns: {sorted(missing)}")
    if fold_manifest["cell_id"].duplicated().any():
        raise ValueError("Fold manifest cell IDs must be unique")
    aligned = fold_manifest.set_index("cell_id").reindex(data.cells)
    if aligned["fold"].isna().any() or len(aligned) != len(data.cells):
        raise ValueError("Fold manifest does not cover the MERGE-seq cohort")
    expected_samples = data.metadata["sample"].astype(str)
    if not aligned["sample"].astype(str).equals(expected_samples):
        raise ValueError("Fold manifest sample labels do not match the cohort")
    aligned["fold"] = aligned["fold"].astype(int)
    folds = sorted(aligned["fold"].unique())
    if folds != list(range(len(folds))):
        raise ValueError("Fold identifiers must be consecutive and start at zero")
    return aligned


def summarize_mergeseq_fold_balance(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Audit pooled folds by target, sample, interactions, and combination."""

    from itertools import combinations

    manifest = _align_mergeseq_fold_manifest(data, fold_manifest)
    labels = data.labels.loc[:, MERGESEQ_TARGETS]
    frame = manifest[["sample", "fold"]].join(labels)
    frame["cardinality"] = labels.sum(axis=1).to_numpy(dtype=int)
    pattern_codes = encode_mergeseq_patterns(labels)
    pattern_labels = mergeseq_pattern_labels()
    frame["combination"] = [pattern_labels[code] for code in pattern_codes]

    fold_summary = (
        frame.groupby("fold", observed=True)
        .agg(cells=("sample", "size"), samples=("sample", "nunique"))
        .reset_index()
    )
    target_rows = []
    for fold, subset in frame.groupby("fold", observed=True):
        for target in MERGESEQ_TARGETS:
            target_rows.append(
                {
                    "fold": fold,
                    "target": target,
                    "cells": len(subset),
                    "positive": int(subset[target].sum()),
                    "prevalence": float(subset[target].mean()),
                    "cohort_prevalence": float(labels[target].mean()),
                }
            )
    target_balance = pd.DataFrame.from_records(target_rows)
    target_balance["prevalence_difference"] = (
        target_balance["prevalence"] - target_balance["cohort_prevalence"]
    )

    sample_balance = (
        frame.groupby(["fold", "sample"], observed=True)
        .size()
        .rename("cells")
        .reset_index()
    )
    fold_sizes = sample_balance.groupby("fold", observed=True)["cells"].transform(
        "sum"
    )
    sample_balance["fraction"] = sample_balance["cells"] / fold_sizes
    cohort_sample_fraction = frame["sample"].value_counts(normalize=True)
    sample_balance["cohort_fraction"] = sample_balance["sample"].map(
        cohort_sample_fraction
    )
    sample_balance["fraction_difference"] = (
        sample_balance["fraction"] - sample_balance["cohort_fraction"]
    )

    sample_target_rows = []
    for sample, sample_frame in frame.groupby("sample", observed=True):
        for target in MERGESEQ_TARGETS:
            sample_prevalence = float(sample_frame[target].mean())
            for fold, fold_frame in sample_frame.groupby("fold", observed=True):
                sample_target_rows.append(
                    {
                        "sample": sample,
                        "target": target,
                        "fold": fold,
                        "cells": len(fold_frame),
                        "positive": int(fold_frame[target].sum()),
                        "prevalence": float(fold_frame[target].mean()),
                        "sample_prevalence": sample_prevalence,
                    }
                )
    sample_target_balance = pd.DataFrame.from_records(sample_target_rows)
    sample_target_balance["prevalence_difference"] = (
        sample_target_balance["prevalence"]
        - sample_target_balance["sample_prevalence"]
    )

    pair_rows = []
    for target_a, target_b in combinations(MERGESEQ_TARGETS, 2):
        pair_values = labels[target_a].astype(bool) & labels[target_b].astype(bool)
        pair_prevalence = float(pair_values.mean())
        for fold in sorted(frame["fold"].unique()):
            positions = frame["fold"].eq(fold)
            fold_values = pair_values[positions]
            pair_rows.append(
                {
                    "target_a": target_a,
                    "target_b": target_b,
                    "fold": fold,
                    "cells": int(positions.sum()),
                    "positive": int(fold_values.sum()),
                    "prevalence": float(fold_values.mean()),
                    "cohort_prevalence": pair_prevalence,
                }
            )
    pair_balance = pd.DataFrame.from_records(pair_rows)
    pair_balance["prevalence_difference"] = (
        pair_balance["prevalence"] - pair_balance["cohort_prevalence"]
    )

    cardinality_balance = (
        frame.groupby(["fold", "cardinality"], observed=True)
        .size()
        .rename("cells")
        .reset_index()
    )
    cardinality_totals = cardinality_balance.groupby("fold", observed=True)[
        "cells"
    ].transform("sum")
    cardinality_balance["fraction"] = (
        cardinality_balance["cells"] / cardinality_totals
    )
    pattern_balance = (
        frame.groupby(["fold", "combination"], observed=True)
        .size()
        .rename("cells")
        .reset_index()
    )
    return {
        "fold_summary": fold_summary,
        "target_balance": target_balance,
        "sample_balance": sample_balance,
        "sample_target_balance": sample_target_balance,
        "pair_balance": pair_balance,
        "cardinality_balance": cardinality_balance,
        "pattern_balance": pattern_balance,
    }


def run_mergeseq_stratified_gaussian_cv(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
    *,
    n_hvgs: int = 50,
    scale_factor: float = 50_000,
) -> dict[str, pd.DataFrame]:
    """Run pooled stratified OOF GaussianNB evaluation using fold-local HVGs."""

    if n_hvgs < 1 or n_hvgs > data.counts.shape[1]:
        raise ValueError("n_hvgs must be within the available gene count")
    manifest = _align_mergeseq_fold_manifest(data, fold_manifest)
    fold_values = manifest["fold"].to_numpy(dtype=int)
    normalized = log_normalize_sparse(data.counts, scale_factor=scale_factor)
    labels = data.labels.loc[:, MERGESEQ_TARGETS].to_numpy(dtype="int8")
    prediction_frames = []
    target_frames = []
    projectome_rows = []
    feature_frames = []

    for fold in sorted(np.unique(fold_values)):
        train_indices = np.flatnonzero(fold_values != fold)
        test_indices = np.flatnonzero(fold_values == fold)
        ranking = rank_seurat_v3_hvgs(data.counts[train_indices])[:n_hvgs]
        train_features = normalized[train_indices][:, ranking].toarray()
        test_features = normalized[test_indices][:, ranking].toarray()
        observed = labels[test_indices]
        probabilities = np.zeros_like(observed, dtype=float)
        predictions = np.zeros_like(observed, dtype="int8")

        for target_index in range(len(MERGESEQ_TARGETS)):
            probabilities[:, target_index], predictions[:, target_index] = (
                _predict_gaussian_nb(
                    train_features,
                    labels[train_indices, target_index],
                    test_features,
                )
            )

        prediction_frame = pd.DataFrame(
            {
                "cell_id": data.cells[test_indices],
                "sample": data.metadata.iloc[test_indices]["sample"]
                .astype(str)
                .to_numpy(),
                "fold": fold,
            }
        )
        for target_index, target in enumerate(MERGESEQ_TARGETS):
            prediction_frame[f"true_{target}"] = observed[:, target_index]
            prediction_frame[f"prob_{target}"] = probabilities[:, target_index]
            prediction_frame[f"pred_{target}"] = predictions[:, target_index]
        prediction_frames.append(_annotate_projectome_predictions(prediction_frame))

        target_metrics = summarize_multilabel_targets(
            observed, probabilities, predictions
        )
        target_metrics["average_precision_lift"] = (
            target_metrics["average_precision"] / target_metrics["prevalence"]
        )
        target_metrics.insert(0, "n_hvgs", n_hvgs)
        target_metrics.insert(0, "fold", fold)
        target_frames.append(target_metrics)
        projectome_rows.append(
            {
                "fold": fold,
                "n_hvgs": n_hvgs,
                **summarize_multilabel_decisions(observed, predictions),
            }
        )
        feature_frames.append(
            pd.DataFrame(
                {
                    "fold": fold,
                    "hvg_rank": np.arange(1, n_hvgs + 1),
                    "feature": data.features[ranking].to_numpy(),
                }
            )
        )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    if len(predictions) != len(data.cells) or predictions["cell_id"].duplicated().any():
        raise ValueError("Stratified CV must predict every cell exactly once")
    predictions = predictions.set_index("cell_id").loc[data.cells].reset_index()
    observed = predictions[
        [f"true_{target}" for target in MERGESEQ_TARGETS]
    ].to_numpy(dtype="int8")
    probabilities = predictions[
        [f"prob_{target}" for target in MERGESEQ_TARGETS]
    ].to_numpy(dtype=float)
    decisions = predictions[
        [f"pred_{target}" for target in MERGESEQ_TARGETS]
    ].to_numpy(dtype="int8")
    oof_target_metrics = summarize_multilabel_targets(
        observed, probabilities, decisions
    )
    oof_target_metrics["average_precision_lift"] = (
        oof_target_metrics["average_precision"]
        / oof_target_metrics["prevalence"]
    )
    oof_projectome_metrics = pd.DataFrame.from_records(
        [{"n_hvgs": n_hvgs, **summarize_multilabel_decisions(observed, decisions)}]
    )
    return {
        "predictions": predictions,
        "fold_target_metrics": pd.concat(target_frames, ignore_index=True),
        "oof_target_metrics": oof_target_metrics,
        "fold_projectome_metrics": pd.DataFrame.from_records(projectome_rows),
        "oof_projectome_metrics": oof_projectome_metrics,
        "selected_hvgs": pd.concat(feature_frames, ignore_index=True),
    }


def plot_mergeseq_fold_balance(
    target_balance: pd.DataFrame,
    sample_balance: pd.DataFrame,
) -> Any:
    """Plot target prevalence and sample composition for pooled folds."""

    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    target_matrix = target_balance.pivot(
        index="fold", columns="target", values="prevalence"
    ).reindex(columns=MERGESEQ_TARGETS)
    sns.heatmap(
        target_matrix,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        linewidths=0.5,
        cbar_kws={"label": "Positive fraction"},
        ax=axes[0],
    )
    axes[0].set_title("Projection prevalence by fold")
    axes[0].set_xlabel("Projection target")
    axes[0].set_ylabel("Fold")

    sample_matrix = sample_balance.pivot(
        index="fold", columns="sample", values="fraction"
    )
    sns.heatmap(
        sample_matrix,
        annot=True,
        fmt=".3f",
        cmap="Greens",
        linewidths=0.5,
        cbar_kws={"label": "Fold fraction"},
        ax=axes[1],
    )
    axes[1].set_title("Sample composition by fold")
    axes[1].set_xlabel("Sample")
    axes[1].set_ylabel("Fold")
    return figure


def plot_mergeseq_interaction_balance(
    sample_target_balance: pd.DataFrame,
    pair_balance: pd.DataFrame,
) -> Any:
    """Plot within-sample target and target-pair prevalence deviations."""

    import matplotlib.pyplot as plt
    import seaborn as sns

    sample_target_maximum = (
        sample_target_balance.assign(
            absolute_difference=lambda frame: frame["prevalence_difference"].abs()
        )
        .groupby(["sample", "target"], observed=True)["absolute_difference"]
        .max()
        .unstack("target")
        .reindex(columns=MERGESEQ_TARGETS)
    )
    pair_working = pair_balance.assign(
        pair=pair_balance["target_a"] + "+" + pair_balance["target_b"]
    )
    pair_matrix = pair_working.pivot(
        index="pair", columns="fold", values="prevalence_difference"
    )
    pair_limit = np.abs(pair_matrix.to_numpy()).max()

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    sns.heatmap(
        sample_target_maximum,
        annot=True,
        fmt=".4f",
        cmap="Reds",
        linewidths=0.5,
        cbar_kws={"label": "Maximum absolute prevalence deviation"},
        ax=axes[0],
    )
    axes[0].set_title("Within-sample target balance")
    axes[0].set_xlabel("Projection target")
    axes[0].set_ylabel("Sample")
    sns.heatmap(
        pair_matrix,
        annot=True,
        fmt=".4f",
        cmap="vlag",
        center=0,
        vmin=-pair_limit,
        vmax=pair_limit,
        linewidths=0.5,
        cbar_kws={"label": "Fold minus cohort prevalence"},
        ax=axes[1],
    )
    axes[1].set_title("Target-pair balance")
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("Projection pair")
    return figure


def plot_mergeseq_stratified_cv_overview(
    fold_target_metrics: pd.DataFrame,
    fold_projectome_metrics: pd.DataFrame,
) -> Any:
    """Plot fold-level target and complete-projectome performance."""

    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    for axis, metric, title, limits in (
        (axes[0], "average_precision", "Average precision", (0, 1)),
        (axes[1], "roc_auc", "ROC-AUC", (0.5, 1)),
    ):
        matrix = fold_target_metrics.pivot(
            index="fold", columns="target", values=metric
        ).reindex(columns=MERGESEQ_TARGETS)
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            vmin=limits[0],
            vmax=limits[1],
            linewidths=0.5,
            cbar=False,
            ax=axis,
        )
        axis.set_title(title)
        axis.set_xlabel("Projection target")
        axis.set_ylabel("Held-out fold")

    projectome_long = fold_projectome_metrics.melt(
        id_vars="fold",
        value_vars=["exact_set_accuracy", "samples_jaccard", "micro_f1"],
        var_name="metric",
        value_name="value",
    )
    sns.barplot(
        data=projectome_long,
        x="fold",
        y="value",
        hue="metric",
        ax=axes[2],
    )
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel("Held-out fold")
    axes[2].set_ylabel("Score")
    axes[2].set_title("Complete-projectome performance")
    axes[2].legend(title=None, frameon=False)
    return figure


def _score_mergeseq_feature_fold(
    data: MergeSeqExpressionData,
    labels: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    train_features: np.ndarray,
    test_features: np.ndarray,
    *,
    fold: int,
    candidate_id: str,
    family: str,
    source_gene_count: int,
    feature_count: int,
) -> dict[str, Any]:
    """Fit five GaussianNB models for one feature candidate and fold."""

    observed = labels[test_indices]
    probabilities = np.zeros_like(observed, dtype=float)
    predictions = np.zeros_like(observed, dtype="int8")
    for target_index in range(len(MERGESEQ_TARGETS)):
        probabilities[:, target_index], predictions[:, target_index] = (
            _predict_gaussian_nb(
                train_features,
                labels[train_indices, target_index],
                test_features,
            )
        )

    prediction_frame = pd.DataFrame(
        {
            "cell_id": data.cells[test_indices],
            "sample": data.metadata.iloc[test_indices]["sample"]
            .astype(str)
            .to_numpy(),
            "fold": fold,
            "candidate_id": candidate_id,
            "family": family,
            "source_gene_count": source_gene_count,
            "feature_count": feature_count,
        }
    )
    for target_index, target in enumerate(MERGESEQ_TARGETS):
        prediction_frame[f"true_{target}"] = observed[:, target_index]
        prediction_frame[f"prob_{target}"] = probabilities[:, target_index]
        prediction_frame[f"pred_{target}"] = predictions[:, target_index]
    prediction_frame = _annotate_projectome_predictions(prediction_frame)

    target_metrics = summarize_multilabel_targets(
        observed, probabilities, predictions
    )
    target_metrics["average_precision_lift"] = (
        target_metrics["average_precision"] / target_metrics["prevalence"]
    )
    for column, value in (
        ("feature_count", feature_count),
        ("source_gene_count", source_gene_count),
        ("family", family),
        ("candidate_id", candidate_id),
        ("fold", fold),
    ):
        target_metrics.insert(0, column, value)
    projectome_metrics = {
        "fold": fold,
        "candidate_id": candidate_id,
        "family": family,
        "source_gene_count": source_gene_count,
        "feature_count": feature_count,
        **summarize_multilabel_decisions(observed, predictions),
    }
    return {
        "predictions": prediction_frame,
        "target_metrics": target_metrics,
        "projectome_metrics": projectome_metrics,
    }


def run_mergeseq_feature_representation_sweep(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
    *,
    direct_hvg_counts: Sequence[int] = (50, 100, 200, 500, 1000, 2000, 5000),
    pca_components: Sequence[int] = (10, 25, 50, 100, 200, 500),
    ica_components: Sequence[int] = (10, 25, 50, 100, 200),
    nmf_components: Sequence[int] = (10, 25, 50, 100, 200),
    latent_input_hvgs: int = 2000,
    scale_factor: float = 50_000,
    random_state: int = 42,
    progress: bool = True,
) -> dict[str, pd.DataFrame]:
    """Benchmark direct HVGs, PCA, ICA, and NMF on locked pooled folds."""

    import warnings

    from sklearn.decomposition import FastICA, MiniBatchNMF, PCA
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.preprocessing import StandardScaler

    direct_hvg_counts = tuple(sorted(set(map(int, direct_hvg_counts))))
    pca_components = tuple(sorted(set(map(int, pca_components))))
    ica_components = tuple(sorted(set(map(int, ica_components))))
    nmf_components = tuple(sorted(set(map(int, nmf_components))))
    requested = (*direct_hvg_counts, latent_input_hvgs)
    if min(requested) < 1 or max(requested) > data.counts.shape[1]:
        raise ValueError("Requested HVG counts exceed the available gene count")
    if min((*pca_components, *ica_components, *nmf_components)) < 1:
        raise ValueError("Component counts must be positive")
    if max((*pca_components, *ica_components, *nmf_components)) > latent_input_hvgs:
        raise ValueError("Components cannot exceed latent_input_hvgs")

    manifest = _align_mergeseq_fold_manifest(data, fold_manifest)
    fold_values = manifest["fold"].to_numpy(dtype=int)
    labels = data.labels.loc[:, MERGESEQ_TARGETS].to_numpy(dtype="int8")
    normalized = log_normalize_sparse(data.counts, scale_factor=scale_factor)
    max_direct_hvgs = max(direct_hvg_counts)
    max_pca_components = max(pca_components)
    max_ranked_genes = max(max_direct_hvgs, latent_input_hvgs)

    candidate_specs = []
    for count in direct_hvg_counts:
        candidate_specs.append(
            {
                "candidate_id": f"direct_hvg{count}",
                "family": "direct_hvg",
                "source_gene_count": count,
                "feature_count": count,
            }
        )
    for count in pca_components:
        candidate_specs.append(
            {
                "candidate_id": f"pca_hvg{latent_input_hvgs}_pc{count}",
                "family": "pca",
                "source_gene_count": latent_input_hvgs,
                "feature_count": count,
            }
        )
    for count in ica_components:
        candidate_specs.append(
            {
                "candidate_id": f"ica_hvg{latent_input_hvgs}_ic{count}",
                "family": "ica",
                "source_gene_count": latent_input_hvgs,
                "feature_count": count,
            }
        )
    for count in nmf_components:
        candidate_specs.append(
            {
                "candidate_id": f"nmf_hvg{latent_input_hvgs}_nmf{count}",
                "family": "nmf",
                "source_gene_count": latent_input_hvgs,
                "feature_count": count,
            }
        )
    candidate_specs_frame = pd.DataFrame.from_records(candidate_specs)

    prediction_frames = []
    target_frames = []
    projectome_rows = []
    hvg_ranking_frames = []
    pca_rows = []
    ica_rows = []
    nmf_rows = []
    folds: Iterable[int] = sorted(np.unique(fold_values))
    if progress:
        from tqdm.auto import tqdm

        folds = tqdm(folds, desc="Feature sweep folds")

    for fold in folds:
        train_indices = np.flatnonzero(fold_values != fold)
        test_indices = np.flatnonzero(fold_values == fold)
        ranking = rank_seurat_v3_hvgs(data.counts[train_indices])[
            :max_ranked_genes
        ]
        hvg_ranking_frames.append(
            pd.DataFrame(
                {
                    "fold": fold,
                    "hvg_rank": np.arange(1, len(ranking) + 1),
                    "feature": data.features[ranking].to_numpy(),
                }
            )
        )
        direct_train = normalized[train_indices][:, ranking[:max_direct_hvgs]].toarray()
        direct_test = normalized[test_indices][:, ranking[:max_direct_hvgs]].toarray()

        for count in direct_hvg_counts:
            result = _score_mergeseq_feature_fold(
                data,
                labels,
                train_indices,
                test_indices,
                direct_train[:, :count],
                direct_test[:, :count],
                fold=fold,
                candidate_id=f"direct_hvg{count}",
                family="direct_hvg",
                source_gene_count=count,
                feature_count=count,
            )
            prediction_frames.append(result["predictions"])
            target_frames.append(result["target_metrics"])
            projectome_rows.append(result["projectome_metrics"])

        scaler = StandardScaler()
        latent_train = scaler.fit_transform(direct_train[:, :latent_input_hvgs])
        latent_test = scaler.transform(direct_test[:, :latent_input_hvgs])
        pca = PCA(
            n_components=max_pca_components,
            svd_solver="randomized",
            random_state=random_state + fold,
        )
        train_pca = pca.fit_transform(latent_train)
        test_pca = pca.transform(latent_test)
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        pca_rows.extend(
            {
                "fold": fold,
                "component": component + 1,
                "explained_variance_ratio": pca.explained_variance_ratio_[component],
                "cumulative_explained_variance": cumulative_variance[component],
            }
            for component in range(max_pca_components)
        )

        for count in pca_components:
            result = _score_mergeseq_feature_fold(
                data,
                labels,
                train_indices,
                test_indices,
                train_pca[:, :count],
                test_pca[:, :count],
                fold=fold,
                candidate_id=f"pca_hvg{latent_input_hvgs}_pc{count}",
                family="pca",
                source_gene_count=latent_input_hvgs,
                feature_count=count,
            )
            prediction_frames.append(result["predictions"])
            target_frames.append(result["target_metrics"])
            projectome_rows.append(result["projectome_metrics"])

        for count in ica_components:
            ica = FastICA(
                n_components=count,
                whiten="unit-variance",
                algorithm="parallel",
                fun="logcosh",
                max_iter=1000,
                tol=1e-4,
                random_state=random_state + fold * 1000 + count,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                train_ica = ica.fit_transform(train_pca[:, :count])
            test_ica = ica.transform(test_pca[:, :count])
            converged = not any(
                issubclass(warning.category, ConvergenceWarning)
                for warning in caught
            )
            ica_rows.append(
                {
                    "fold": fold,
                    "candidate_id": f"ica_hvg{latent_input_hvgs}_ic{count}",
                    "source_gene_count": latent_input_hvgs,
                    "feature_count": count,
                    "converged": converged,
                    "iterations": int(ica.n_iter_),
                    "max_iterations": 1000,
                }
            )
            result = _score_mergeseq_feature_fold(
                data,
                labels,
                train_indices,
                test_indices,
                train_ica,
                test_ica,
                fold=fold,
                candidate_id=f"ica_hvg{latent_input_hvgs}_ic{count}",
                family="ica",
                source_gene_count=latent_input_hvgs,
                feature_count=count,
            )
            prediction_frames.append(result["predictions"])
            target_frames.append(result["target_metrics"])
            projectome_rows.append(result["projectome_metrics"])

        nonnegative_train = direct_train[:, :latent_input_hvgs].astype(
            np.float32, copy=False
        )
        nonnegative_test = direct_test[:, :latent_input_hvgs].astype(
            np.float32, copy=False
        )
        for count in nmf_components:
            nmf = MiniBatchNMF(
                n_components=count,
                init="nndsvda",
                beta_loss="frobenius",
                max_iter=100,
                tol=0.0,
                batch_size=2048,
                max_no_improvement=None,
                random_state=random_state + fold * 1000 + count,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                train_nmf = nmf.fit_transform(nonnegative_train)
                test_nmf = nmf.transform(nonnegative_test)
            convergence_warning = any(
                issubclass(warning.category, ConvergenceWarning)
                for warning in caught
            )
            nmf_rows.append(
                {
                    "fold": fold,
                    "candidate_id": f"nmf_hvg{latent_input_hvgs}_nmf{count}",
                    "source_gene_count": latent_input_hvgs,
                    "feature_count": count,
                    "algorithm": "MiniBatchNMF",
                    "completed_iteration_budget": bool(nmf.n_iter_ == 100),
                    "convergence_warning": convergence_warning,
                    "iterations": int(nmf.n_iter_),
                    "max_iterations": 100,
                    "reconstruction_error": float(nmf.reconstruction_err_),
                }
            )
            result = _score_mergeseq_feature_fold(
                data,
                labels,
                train_indices,
                test_indices,
                train_nmf,
                test_nmf,
                fold=fold,
                candidate_id=f"nmf_hvg{latent_input_hvgs}_nmf{count}",
                family="nmf",
                source_gene_count=latent_input_hvgs,
                feature_count=count,
            )
            prediction_frames.append(result["predictions"])
            target_frames.append(result["target_metrics"])
            projectome_rows.append(result["projectome_metrics"])

    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_target_metrics = pd.concat(target_frames, ignore_index=True)
    fold_projectome_metrics = pd.DataFrame.from_records(projectome_rows)
    oof_target_frames = []
    oof_projectome_rows = []
    leaderboard_rows = []
    for spec in candidate_specs:
        candidate_id = spec["candidate_id"]
        frame = predictions.loc[predictions["candidate_id"].eq(candidate_id)]
        if len(frame) != len(data.cells) or frame["cell_id"].duplicated().any():
            raise ValueError(f"Incomplete OOF predictions for {candidate_id}")
        observed = frame[
            [f"true_{target}" for target in MERGESEQ_TARGETS]
        ].to_numpy(dtype="int8")
        probability = frame[
            [f"prob_{target}" for target in MERGESEQ_TARGETS]
        ].to_numpy(dtype=float)
        decisions = frame[
            [f"pred_{target}" for target in MERGESEQ_TARGETS]
        ].to_numpy(dtype="int8")
        target_metrics = summarize_multilabel_targets(
            observed, probability, decisions
        )
        target_metrics["average_precision_lift"] = (
            target_metrics["average_precision"] / target_metrics["prevalence"]
        )
        for column in ("feature_count", "source_gene_count", "family", "candidate_id"):
            target_metrics.insert(0, column, spec[column])
        oof_target_frames.append(target_metrics)
        projectome_metrics = summarize_multilabel_decisions(observed, decisions)
        oof_projectome_rows.append({**spec, **projectome_metrics})

        residuals = observed - probability
        samples = frame["sample"].astype(str).to_numpy()
        for sample in pd.unique(samples):
            positions = samples == sample
            residuals[positions] -= residuals[positions].mean(axis=0)
        correlation = np.corrcoef(residuals, rowvar=False)
        upper = correlation[np.triu_indices_from(correlation, k=1)]
        leaderboard_rows.append(
            {
                **spec,
                "macro_average_precision": target_metrics[
                    "average_precision"
                ].mean(),
                "macro_roc_auc": target_metrics["roc_auc"].mean(),
                "macro_brier_score": target_metrics["brier_score"].mean(),
                "mean_abs_residual_correlation": np.abs(upper).mean(),
                "exact_set_accuracy": projectome_metrics["exact_set_accuracy"],
                "exact_set_accuracy_positive": projectome_metrics[
                    "exact_set_accuracy_positive"
                ],
                "samples_jaccard": projectome_metrics["samples_jaccard"],
                "micro_f1": projectome_metrics["micro_f1"],
                "mean_cardinality_error": projectome_metrics[
                    "mean_cardinality_error"
                ],
            }
        )

    oof_target_metrics = pd.concat(oof_target_frames, ignore_index=True)
    oof_projectome_metrics = pd.DataFrame.from_records(oof_projectome_rows)
    leaderboard = pd.DataFrame.from_records(leaderboard_rows).sort_values(
        "macro_average_precision", ascending=False
    ).reset_index(drop=True)
    best_by_family = (
        leaderboard.sort_values("macro_average_precision", ascending=False)
        .groupby("family", as_index=False, sort=False)
        .first()
        .sort_values("macro_average_precision", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "candidate_specs": candidate_specs_frame,
        "predictions": predictions,
        "fold_target_metrics": fold_target_metrics,
        "fold_projectome_metrics": fold_projectome_metrics,
        "oof_target_metrics": oof_target_metrics,
        "oof_projectome_metrics": oof_projectome_metrics,
        "leaderboard": leaderboard,
        "best_by_family": best_by_family,
        "fold_hvg_rankings": pd.concat(hvg_ranking_frames, ignore_index=True),
        "pca_diagnostics": pd.DataFrame.from_records(pca_rows),
        "ica_diagnostics": pd.DataFrame.from_records(ica_rows),
        "nmf_diagnostics": pd.DataFrame.from_records(nmf_rows),
    }


def load_mergeseq_hallmark_gene_sets(
    resource_path: str | Path = (
        "data/MERGEseq/resources/msigdb_mouse_hallmark_2026.1.Mm.csv"
    ),
) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Load the native mouse MSigDB Hallmark collection and its metadata."""

    resource_path = _resolve_mergeseq_file(resource_path)
    catalog = pd.read_csv(resource_path)
    required = {"gene_set", "gene_symbol", "database_version", "collection"}
    missing = required.difference(catalog.columns)
    if missing:
        raise ValueError(f"Hallmark resource is missing columns: {sorted(missing)}")
    catalog = catalog.drop_duplicates(["gene_set", "gene_symbol"]).copy()
    signatures = (
        catalog.groupby("gene_set", sort=True)["gene_symbol"]
        .apply(lambda values: sorted(set(map(str, values))))
        .to_dict()
    )
    if len(signatures) != 50 or set(catalog["collection"]) != {"MH"}:
        raise ValueError("Expected exactly 50 mouse Hallmark (MH) gene sets")
    return signatures, catalog


def load_mergeseq_reactome_gene_sets(
    resource_path: str | Path = (
        "data/MERGEseq/resources/msigdb_mouse_reactome_2026.1.Mm.csv"
    ),
) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Load the native mouse MSigDB Reactome collection and its metadata."""

    resource_path = _resolve_mergeseq_file(resource_path)
    catalog = pd.read_csv(resource_path)
    required = {
        "gene_set", "gene_symbol", "database_version", "collection", "subcollection"
    }
    missing = required.difference(catalog.columns)
    if missing:
        raise ValueError(f"Reactome resource is missing columns: {sorted(missing)}")
    catalog = catalog.drop_duplicates(["gene_set", "gene_symbol"]).copy()
    signatures = (
        catalog.groupby("gene_set", sort=True)["gene_symbol"]
        .apply(lambda values: sorted(set(map(str, values))))
        .to_dict()
    )
    if (
        len(signatures) != 1333
        or set(catalog["collection"]) != {"M2"}
        or set(catalog["subcollection"]) != {"CP:REACTOME"}
    ):
        raise ValueError("Expected 1,333 mouse Reactome gene sets from M2:CP:REACTOME")
    return signatures, catalog


def filter_mergeseq_gene_signatures(
    data: MergeSeqExpressionData,
    signatures: dict[str, Sequence[str]],
    *,
    min_matched_genes: int,
    max_matched_genes: int,
    min_coverage_fraction: float,
) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Filter gene sets by measured membership while retaining an audit table."""

    if min_matched_genes < 1 or max_matched_genes < min_matched_genes:
        raise ValueError("Matched-gene limits must define a positive ordered range")
    if not 0 <= min_coverage_fraction <= 1:
        raise ValueError("min_coverage_fraction must be between zero and one")
    feature_set = set(map(str, data.features))
    filtered: dict[str, list[str]] = {}
    rows = []
    for name, genes in sorted(signatures.items()):
        requested = sorted(set(map(str, genes)))
        matched = [gene for gene in requested if gene in feature_set]
        coverage = len(matched) / len(requested)
        reasons = []
        if len(matched) < min_matched_genes:
            reasons.append("below_min_matched_genes")
        if len(matched) > max_matched_genes:
            reasons.append("above_max_matched_genes")
        if coverage < min_coverage_fraction:
            reasons.append("below_min_coverage")
        included = not reasons
        if included:
            filtered[str(name)] = matched
        rows.append(
            {
                "pathway": str(name),
                "total_genes": len(requested),
                "matched_genes": len(matched),
                "missing_genes": len(requested) - len(matched),
                "coverage_fraction": coverage,
                "included": included,
                "exclusion_reason": ";".join(reasons),
            }
        )
    if not filtered:
        raise ValueError("No gene sets passed the requested coverage filters")
    return filtered, pd.DataFrame.from_records(rows)


def score_mergeseq_ucell_signatures(
    data: MergeSeqExpressionData,
    signatures: dict[str, Sequence[str]],
    *,
    max_rank: int = 1500,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score fixed gene signatures independently in every MERGE-seq cell."""

    import os

    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba-mergeseq")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-mergeseq")
    from anndata import AnnData
    import pyucell as uc

    if max_rank < 1 or max_rank > data.counts.shape[1]:
        raise ValueError("max_rank must be between 1 and the measured gene count")
    feature_set = set(map(str, data.features))
    matched_signatures: dict[str, list[str]] = {}
    coverage_rows = []
    for name, genes in sorted(signatures.items()):
        requested = sorted(set(map(str, genes)))
        matched = [gene for gene in requested if gene in feature_set]
        if not matched:
            raise ValueError(f"No measured genes overlap signature {name}")
        matched_signatures[str(name)] = matched
        coverage_rows.append(
            {
                "pathway": str(name),
                "total_genes": len(requested),
                "matched_genes": len(matched),
                "missing_genes": len(requested) - len(matched),
                "coverage_fraction": len(matched) / len(requested),
            }
        )

    adata = AnnData(
        X=data.counts,
        obs=pd.DataFrame(index=data.cells.copy()),
        var=pd.DataFrame(index=data.features.copy()),
    )
    uc.compute_ucell_scores(
        adata,
        signatures=matched_signatures,
        max_rank=max_rank,
        missing_genes="skip",
        suffix="",
        n_jobs=n_jobs,
        device="cpu",
    )
    scores = adata.obs.loc[:, list(matched_signatures)].astype("float32")
    scores.index = data.cells
    scores.index.name = "cell_id"
    coverage = pd.DataFrame.from_records(coverage_rows).sort_values("pathway")
    return scores, coverage.reset_index(drop=True)


def _summarize_mergeseq_oof_candidate(
    data: MergeSeqExpressionData,
    predictions: pd.DataFrame,
    spec: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Summarize one complete set of out-of-fold multilabel predictions."""

    if len(predictions) != len(data.cells) or predictions["cell_id"].duplicated().any():
        raise ValueError(f"Incomplete OOF predictions for {spec['candidate_id']}")
    observed = predictions[
        [f"true_{target}" for target in MERGESEQ_TARGETS]
    ].to_numpy(dtype="int8")
    probability = predictions[
        [f"prob_{target}" for target in MERGESEQ_TARGETS]
    ].to_numpy(dtype=float)
    decisions = predictions[
        [f"pred_{target}" for target in MERGESEQ_TARGETS]
    ].to_numpy(dtype="int8")
    target_metrics = summarize_multilabel_targets(observed, probability, decisions)
    target_metrics["average_precision_lift"] = (
        target_metrics["average_precision"] / target_metrics["prevalence"]
    )
    for column in ("feature_count", "source_gene_count", "family", "candidate_id"):
        target_metrics.insert(0, column, spec[column])

    projectome = summarize_multilabel_decisions(observed, decisions)
    residuals = observed - probability
    samples = predictions["sample"].astype(str).to_numpy()
    for sample in pd.unique(samples):
        positions = samples == sample
        residuals[positions] -= residuals[positions].mean(axis=0)
    correlation = np.corrcoef(residuals, rowvar=False)
    upper = correlation[np.triu_indices_from(correlation, k=1)]
    leaderboard = pd.DataFrame.from_records(
        [
            {
                **spec,
                "macro_average_precision": target_metrics["average_precision"].mean(),
                "macro_roc_auc": target_metrics["roc_auc"].mean(),
                "macro_brier_score": target_metrics["brier_score"].mean(),
                "mean_abs_residual_correlation": np.abs(upper).mean(),
                "exact_set_accuracy": projectome["exact_set_accuracy"],
                "exact_set_accuracy_positive": projectome[
                    "exact_set_accuracy_positive"
                ],
                "samples_jaccard": projectome["samples_jaccard"],
                "micro_f1": projectome["micro_f1"],
                "mean_cardinality_error": projectome["mean_cardinality_error"],
                "mean_cardinality_bias": projectome["mean_cardinality_bias"],
                "false_extra_target_rate": projectome[
                    "false_extra_target_rate"
                ],
            }
        ]
    )
    return {
        "oof_target_metrics": target_metrics,
        "oof_projectome_metrics": pd.DataFrame.from_records([{**spec, **projectome}]),
        "leaderboard": leaderboard,
        "best_by_family": leaderboard.copy(),
    }


def run_mergeseq_fixed_feature_benchmark(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
    features: pd.DataFrame,
    *,
    candidate_id: str,
    family: str,
    source_gene_count: int,
) -> dict[str, pd.DataFrame]:
    """Evaluate a fixed cell-level representation on the locked MERGE-seq folds."""

    if not features.index.is_unique:
        raise ValueError("Feature-score index must be unique")
    features = features.reindex(data.cells)
    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Feature scores must be finite and aligned to every cell")
    manifest = _align_mergeseq_fold_manifest(data, fold_manifest)
    fold_values = manifest["fold"].to_numpy(dtype=int)
    labels = data.labels.loc[:, MERGESEQ_TARGETS].to_numpy(dtype="int8")
    spec = {
        "candidate_id": candidate_id,
        "family": family,
        "source_gene_count": int(source_gene_count),
        "feature_count": features.shape[1],
    }

    prediction_frames = []
    target_frames = []
    projectome_rows = []
    for fold in sorted(np.unique(fold_values)):
        train_indices = np.flatnonzero(fold_values != fold)
        test_indices = np.flatnonzero(fold_values == fold)
        result = _score_mergeseq_feature_fold(
            data,
            labels,
            train_indices,
            test_indices,
            values[train_indices],
            values[test_indices],
            fold=int(fold),
            **spec,
        )
        prediction_frames.append(result["predictions"])
        target_frames.append(result["target_metrics"])
        projectome_rows.append(result["projectome_metrics"])

    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = _summarize_mergeseq_oof_candidate(data, predictions, spec)
    return {
        "candidate_specs": pd.DataFrame.from_records([spec]),
        "predictions": predictions,
        "fold_target_metrics": pd.concat(target_frames, ignore_index=True),
        "fold_projectome_metrics": pd.DataFrame.from_records(projectome_rows),
        **summary,
    }


def run_mergeseq_hallmark_ucell_benchmark(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
    *,
    resource_path: str | Path = (
        "data/MERGEseq/resources/msigdb_mouse_hallmark_2026.1.Mm.csv"
    ),
    max_rank: int = 1500,
    n_jobs: int = 1,
) -> dict[str, pd.DataFrame]:
    """Benchmark 50 native mouse Hallmark UCell scores with GaussianNB."""

    from importlib.metadata import version

    signatures, catalog = load_mergeseq_hallmark_gene_sets(resource_path)
    scores, coverage = score_mergeseq_ucell_signatures(
        data, signatures, max_rank=max_rank, n_jobs=n_jobs
    )
    measured_universe = set(data.features)
    measured_genes = {
        gene
        for genes in signatures.values()
        for gene in genes
        if gene in measured_universe
    }
    benchmark = run_mergeseq_fixed_feature_benchmark(
        data,
        fold_manifest,
        scores,
        candidate_id="hallmark_ucell50",
        family="hallmark_ucell",
        source_gene_count=len(measured_genes),
    )
    benchmark["feature_scores"] = scores.reset_index()
    benchmark["pathway_coverage"] = coverage
    benchmark["resource_metadata"] = pd.DataFrame.from_records(
        [
            {
                "collection": catalog["collection"].iloc[0],
                "database_version": catalog["database_version"].iloc[0],
                "pathway_count": len(signatures),
                "max_rank": max_rank,
                "missing_gene_policy": "skip",
                "score_method": "pyUCell",
                "pyucell_version": version("pyucell"),
            }
        ]
    )
    return benchmark


def run_mergeseq_reactome_ucell_benchmark(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
    *,
    resource_path: str | Path = (
        "data/MERGEseq/resources/msigdb_mouse_reactome_2026.1.Mm.csv"
    ),
    min_matched_genes: int = 15,
    max_matched_genes: int = 200,
    min_coverage_fraction: float = 0.5,
    max_rank: int = 1500,
    n_jobs: int = 1,
) -> dict[str, pd.DataFrame]:
    """Benchmark filtered mouse Reactome UCell scores with GaussianNB."""

    from importlib.metadata import version

    signatures, catalog = load_mergeseq_reactome_gene_sets(resource_path)
    filtered, coverage = filter_mergeseq_gene_signatures(
        data,
        signatures,
        min_matched_genes=min_matched_genes,
        max_matched_genes=max_matched_genes,
        min_coverage_fraction=min_coverage_fraction,
    )
    scores, _ = score_mergeseq_ucell_signatures(
        data, filtered, max_rank=max_rank, n_jobs=n_jobs
    )
    measured_genes = {gene for genes in filtered.values() for gene in genes}
    coverage_code = int(round(100 * min_coverage_fraction))
    benchmark = run_mergeseq_fixed_feature_benchmark(
        data,
        fold_manifest,
        scores,
        candidate_id=(
            f"reactome_ucell_m{min_matched_genes}_m{max_matched_genes}_"
            f"cov{coverage_code}"
        ),
        family="reactome_ucell",
        source_gene_count=len(measured_genes),
    )
    benchmark["feature_scores"] = scores.reset_index()
    benchmark["pathway_coverage"] = coverage
    benchmark["resource_metadata"] = pd.DataFrame.from_records(
        [
            {
                "collection": catalog["collection"].iloc[0],
                "subcollection": catalog["subcollection"].iloc[0],
                "database_version": catalog["database_version"].iloc[0],
                "total_pathway_count": len(signatures),
                "included_pathway_count": len(filtered),
                "min_matched_genes": min_matched_genes,
                "max_matched_genes": max_matched_genes,
                "min_coverage_fraction": min_coverage_fraction,
                "max_rank": max_rank,
                "missing_gene_policy": "skip",
                "score_method": "pyUCell",
                "pyucell_version": version("pyucell"),
            }
        ]
    )
    return benchmark


def mergeseq_conservative_xgb_params(*, nthread: int = 5) -> dict[str, Any]:
    """Return the fixed conservative XGBoost configuration."""

    return {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 5,
        "reg_alpha": 0,
        "eval_metric": "logloss",
        "nthread": int(nthread),
        "verbosity": 0,
    }


def _fit_mergeseq_xgb_target(
    inner_train_features: np.ndarray,
    inner_train_labels: np.ndarray,
    inner_validation_features: np.ndarray,
    inner_validation_labels: np.ndarray,
    outer_train_features: np.ndarray,
    outer_train_labels: np.ndarray,
    outer_test_features: np.ndarray,
    *,
    inner_feature_names: Sequence[str],
    outer_feature_names: Sequence[str],
    parameters: dict[str, Any],
    max_rounds: int,
    early_stopping_rounds: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, float]]:
    """Choose a tree count internally, refit, and predict one outer fold."""

    from time import perf_counter

    import xgboost as xgb

    for split_name, values in (
        ("inner training", inner_train_labels),
        ("inner validation", inner_validation_labels),
        ("outer training", outer_train_labels),
    ):
        if np.unique(values).size != 2:
            raise ValueError(f"{split_name} labels must contain both classes")

    fold_parameters = {**parameters, "seed": int(seed)}
    inner_train = xgb.DMatrix(
        inner_train_features,
        label=inner_train_labels,
        feature_names=list(map(str, inner_feature_names)),
    )
    inner_validation = xgb.DMatrix(
        inner_validation_features,
        label=inner_validation_labels,
        feature_names=list(map(str, inner_feature_names)),
    )
    start = perf_counter()
    stopping_model = xgb.train(
        params=fold_parameters,
        dtrain=inner_train,
        num_boost_round=max_rounds,
        evals=[(inner_validation, "inner_validation")],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=False,
    )
    stopping_seconds = perf_counter() - start
    selected_rounds = int(stopping_model.best_iteration) + 1

    outer_train = xgb.DMatrix(
        outer_train_features,
        label=outer_train_labels,
        feature_names=list(map(str, outer_feature_names)),
    )
    outer_test = xgb.DMatrix(
        outer_test_features,
        feature_names=list(map(str, outer_feature_names)),
    )
    start = perf_counter()
    final_model = xgb.train(
        params=fold_parameters,
        dtrain=outer_train,
        num_boost_round=selected_rounds,
        verbose_eval=False,
    )
    probabilities = final_model.predict(outer_test)
    refit_seconds = perf_counter() - start
    diagnostics = {
        "selected_rounds": selected_rounds,
        "inner_best_logloss": float(stopping_model.best_score),
        "inner_stopping_seconds": stopping_seconds,
        "outer_refit_seconds": refit_seconds,
        "seed": int(seed),
        "inner_train_positive": int(inner_train_labels.sum()),
        "inner_train_negative": int(len(inner_train_labels) - inner_train_labels.sum()),
        "inner_validation_positive": int(inner_validation_labels.sum()),
        "inner_validation_negative": int(
            len(inner_validation_labels) - inner_validation_labels.sum()
        ),
        "outer_train_positive": int(outer_train_labels.sum()),
        "outer_train_negative": int(len(outer_train_labels) - outer_train_labels.sum()),
    }
    gains = {
        str(feature): float(value)
        for feature, value in final_model.get_score(importance_type="gain").items()
    }
    return probabilities, diagnostics, gains


def _evaluate_mergeseq_xgb_candidate_fold(
    data: MergeSeqExpressionData,
    labels: np.ndarray,
    inner_train_indices: np.ndarray,
    inner_validation_indices: np.ndarray,
    outer_train_indices: np.ndarray,
    outer_test_indices: np.ndarray,
    inner_train_features: np.ndarray,
    inner_validation_features: np.ndarray,
    outer_train_features: np.ndarray,
    outer_test_features: np.ndarray,
    *,
    inner_feature_names: Sequence[str],
    outer_feature_names: Sequence[str],
    spec: dict[str, Any],
    outer_fold: int,
    inner_validation_fold: int,
    parameters: dict[str, Any],
    max_rounds: int,
    early_stopping_rounds: int,
    random_state: int,
) -> dict[str, Any]:
    """Fit the five independent XGBoost targets for one candidate and fold."""

    observed = labels[outer_test_indices]
    probabilities = np.zeros_like(observed, dtype=float)
    diagnostic_rows = []
    importance_rows = []
    for target_index, target in enumerate(MERGESEQ_TARGETS):
        seed = random_state + outer_fold * 100 + target_index
        target_probabilities, diagnostics, gains = _fit_mergeseq_xgb_target(
            inner_train_features,
            labels[inner_train_indices, target_index],
            inner_validation_features,
            labels[inner_validation_indices, target_index],
            outer_train_features,
            labels[outer_train_indices, target_index],
            outer_test_features,
            inner_feature_names=inner_feature_names,
            outer_feature_names=outer_feature_names,
            parameters=parameters,
            max_rounds=max_rounds,
            early_stopping_rounds=early_stopping_rounds,
            seed=seed,
        )
        probabilities[:, target_index] = target_probabilities
        diagnostic_rows.append(
            {
                **spec,
                "outer_fold": outer_fold,
                "inner_validation_fold": inner_validation_fold,
                "target": target,
                **diagnostics,
            }
        )
        importance_rows.extend(
            {
                **spec,
                "outer_fold": outer_fold,
                "target": target,
                "feature": feature,
                "gain": gain,
            }
            for feature, gain in gains.items()
        )

    decisions = (probabilities >= 0.5).astype("int8")
    prediction_frame = pd.DataFrame(
        {
            "cell_id": data.cells[outer_test_indices],
            "sample": data.metadata.iloc[outer_test_indices]["sample"]
            .astype(str)
            .to_numpy(),
            "fold": outer_fold,
            **spec,
        }
    )
    for target_index, target in enumerate(MERGESEQ_TARGETS):
        prediction_frame[f"true_{target}"] = observed[:, target_index]
        prediction_frame[f"prob_{target}"] = probabilities[:, target_index]
        prediction_frame[f"pred_{target}"] = decisions[:, target_index]
    prediction_frame = _annotate_projectome_predictions(prediction_frame)

    target_metrics = summarize_multilabel_targets(
        observed, probabilities, decisions
    )
    target_metrics["average_precision_lift"] = (
        target_metrics["average_precision"] / target_metrics["prevalence"]
    )
    for column, value in (
        ("feature_count", spec["feature_count"]),
        ("source_gene_count", spec["source_gene_count"]),
        ("family", spec["family"]),
        ("candidate_id", spec["candidate_id"]),
        ("fold", outer_fold),
    ):
        target_metrics.insert(0, column, value)
    projectome_metrics = {
        "fold": outer_fold,
        **spec,
        **summarize_multilabel_decisions(observed, decisions),
    }
    return {
        "predictions": prediction_frame,
        "target_metrics": target_metrics,
        "projectome_metrics": projectome_metrics,
        "training_diagnostics": pd.DataFrame.from_records(diagnostic_rows),
        "feature_importance": pd.DataFrame.from_records(importance_rows),
    }


def _load_mergeseq_xgb_fold_checkpoint(fold_root: Path) -> dict[str, pd.DataFrame] | None:
    """Load a complete outer-fold checkpoint, or return None."""

    paths = {
        "predictions": fold_root / "predictions.csv.gz",
        "fold_target_metrics": fold_root / "fold_target_metrics.csv",
        "fold_projectome_metrics": fold_root / "fold_projectome_metrics.csv",
        "training_diagnostics": fold_root / "training_diagnostics.csv",
        "feature_importance": fold_root / "feature_importance.csv.gz",
        "hvg_rankings": fold_root / "hvg_rankings.csv.gz",
        "pca_diagnostics": fold_root / "pca_diagnostics.csv",
    }
    if not all(path.is_file() for path in paths.values()):
        return None
    return {name: pd.read_csv(path) for name, path in paths.items()}


def _save_mergeseq_xgb_fold_checkpoint(
    fold_root: Path,
    tables: dict[str, pd.DataFrame],
) -> None:
    """Write one completed outer-fold checkpoint."""

    fold_root.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        compressed = name in {"predictions", "feature_importance", "hvg_rankings"}
        suffix = ".csv.gz" if compressed else ".csv"
        table.to_csv(
            fold_root / f"{name}{suffix}",
            index=False,
            compression="gzip" if compressed else None,
        )


def run_mergeseq_conservative_xgb_sweep(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
    hallmark_scores: pd.DataFrame,
    *,
    direct_hvg_counts: Sequence[int] = (50, 100, 200, 500, 1000, 2000, 5000),
    pca_components: Sequence[int] = (10, 25, 50, 100, 200, 500),
    pca_input_hvgs: int = 2000,
    scale_factor: float = 50_000,
    max_rounds: int = 2000,
    early_stopping_rounds: int = 50,
    random_state: int = 42,
    nthread: int = 5,
    checkpoint_dir: str | Path | None = None,
    progress: bool = True,
) -> dict[str, pd.DataFrame]:
    """Compare conservative XGBoost across HVG, PCA, and Hallmark features."""

    import gc
    from importlib.metadata import version

    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    direct_hvg_counts = tuple(sorted(set(map(int, direct_hvg_counts))))
    pca_components = tuple(sorted(set(map(int, pca_components))))
    if not direct_hvg_counts or direct_hvg_counts[0] < 1:
        raise ValueError("direct_hvg_counts must contain positive integers")
    if not pca_components or pca_components[0] < 1:
        raise ValueError("pca_components must contain positive integers")
    max_ranked_genes = max(max(direct_hvg_counts), pca_input_hvgs)
    if max_ranked_genes > data.counts.shape[1]:
        raise ValueError("Requested HVG count exceeds the measured gene count")
    if max(pca_components) > pca_input_hvgs:
        raise ValueError("PCA component count cannot exceed pca_input_hvgs")

    if "cell_id" in hallmark_scores.columns:
        hallmark_scores = hallmark_scores.set_index("cell_id")
    hallmark_scores = hallmark_scores.reindex(data.cells)
    hallmark_values = hallmark_scores.to_numpy(dtype=np.float32)
    if hallmark_values.shape[1] != 50 or not np.isfinite(hallmark_values).all():
        raise ValueError("Expected 50 finite Hallmark scores aligned to every cell")

    manifest = _align_mergeseq_fold_manifest(data, fold_manifest)
    fold_values = manifest["fold"].to_numpy(dtype=int)
    folds = sorted(np.unique(fold_values))
    if len(folds) != 5:
        raise ValueError("Expected exactly five locked outer folds")
    labels = data.labels.loc[:, MERGESEQ_TARGETS].to_numpy(dtype="int8")
    normalized = log_normalize_sparse(data.counts, scale_factor=scale_factor).astype(
        np.float32
    )
    parameters = mergeseq_conservative_xgb_params(nthread=nthread)

    candidate_specs = []
    for count in direct_hvg_counts:
        candidate_specs.append(
            {
                "candidate_id": f"direct_hvg{count}",
                "family": "direct_hvg",
                "source_gene_count": count,
                "feature_count": count,
            }
        )
    for count in pca_components:
        candidate_specs.append(
            {
                "candidate_id": f"pca_hvg{pca_input_hvgs}_pc{count}",
                "family": "pca",
                "source_gene_count": pca_input_hvgs,
                "feature_count": count,
            }
        )
    hallmark_source_genes = 3882
    candidate_specs.append(
        {
            "candidate_id": "hallmark_ucell50",
            "family": "hallmark_ucell",
            "source_gene_count": hallmark_source_genes,
            "feature_count": hallmark_values.shape[1],
        }
    )
    candidate_specs_frame = pd.DataFrame.from_records(candidate_specs)
    spec_by_id = {
        spec["candidate_id"]: spec for spec in candidate_specs
    }

    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    run_config = {
        "direct_hvg_counts": list(direct_hvg_counts),
        "pca_components": list(pca_components),
        "pca_input_hvgs": pca_input_hvgs,
        "scale_factor": scale_factor,
        "max_rounds": max_rounds,
        "early_stopping_rounds": early_stopping_rounds,
        "random_state": random_state,
        "nthread": nthread,
        "xgboost_version": version("xgboost"),
        "parameters": parameters,
    }
    if checkpoint_root is not None:
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        config_path = checkpoint_root / "run_config.json"
        if config_path.is_file():
            saved_config = json.loads(config_path.read_text())
            if saved_config != run_config:
                raise ValueError("Existing XGBoost checkpoints use a different configuration")
        else:
            config_path.write_text(json.dumps(run_config, indent=2, sort_keys=True))

    prediction_frames = []
    target_frames = []
    projectome_frames = []
    diagnostic_frames = []
    importance_frames = []
    hvg_frames = []
    pca_frames = []
    fold_iterator: Iterable[int] = folds
    if progress:
        from tqdm.auto import tqdm

        fold_iterator = tqdm(folds, desc="Conservative XGBoost outer folds")

    for fold_position, outer_fold in enumerate(fold_iterator):
        fold_root = (
            checkpoint_root / f"outer_fold_{outer_fold}"
            if checkpoint_root is not None
            else None
        )
        cached = (
            _load_mergeseq_xgb_fold_checkpoint(fold_root)
            if fold_root is not None
            else None
        )
        if cached is not None:
            prediction_frames.append(cached["predictions"])
            target_frames.append(cached["fold_target_metrics"])
            projectome_frames.append(cached["fold_projectome_metrics"])
            diagnostic_frames.append(cached["training_diagnostics"])
            importance_frames.append(cached["feature_importance"])
            hvg_frames.append(cached["hvg_rankings"])
            pca_frames.append(cached["pca_diagnostics"])
            continue

        inner_validation_fold = folds[(fold_position + 1) % len(folds)]
        outer_test_indices = np.flatnonzero(fold_values == outer_fold)
        outer_train_indices = np.flatnonzero(fold_values != outer_fold)
        inner_validation_indices = np.flatnonzero(
            fold_values == inner_validation_fold
        )
        inner_train_indices = np.flatnonzero(
            (fold_values != outer_fold) & (fold_values != inner_validation_fold)
        )
        if np.intersect1d(outer_test_indices, outer_train_indices).size:
            raise RuntimeError("Outer train and test cells overlap")
        if np.intersect1d(outer_test_indices, inner_validation_indices).size:
            raise RuntimeError("Outer test cells leaked into inner validation")

        inner_ranking = rank_seurat_v3_hvgs(data.counts[inner_train_indices])[
            :max_ranked_genes
        ]
        outer_ranking = rank_seurat_v3_hvgs(data.counts[outer_train_indices])[
            :max_ranked_genes
        ]
        fold_hvg = pd.concat(
            [
                pd.DataFrame(
                    {
                        "outer_fold": outer_fold,
                        "inner_validation_fold": inner_validation_fold,
                        "fit_scope": scope,
                        "hvg_rank": np.arange(1, len(ranking) + 1),
                        "feature": data.features[ranking].to_numpy(),
                    }
                )
                for scope, ranking in (
                    ("inner_training", inner_ranking),
                    ("outer_training", outer_ranking),
                )
            ],
            ignore_index=True,
        )

        inner_train_direct = normalized[inner_train_indices][
            :, inner_ranking
        ].toarray()
        inner_validation_direct = normalized[inner_validation_indices][
            :, inner_ranking
        ].toarray()
        outer_train_direct = normalized[outer_train_indices][
            :, outer_ranking
        ].toarray()
        outer_test_direct = normalized[outer_test_indices][
            :, outer_ranking
        ].toarray()

        fold_results = []
        for count in direct_hvg_counts:
            spec = spec_by_id[f"direct_hvg{count}"]
            fold_results.append(
                _evaluate_mergeseq_xgb_candidate_fold(
                    data,
                    labels,
                    inner_train_indices,
                    inner_validation_indices,
                    outer_train_indices,
                    outer_test_indices,
                    inner_train_direct[:, :count],
                    inner_validation_direct[:, :count],
                    outer_train_direct[:, :count],
                    outer_test_direct[:, :count],
                    inner_feature_names=data.features[inner_ranking[:count]],
                    outer_feature_names=data.features[outer_ranking[:count]],
                    spec=spec,
                    outer_fold=outer_fold,
                    inner_validation_fold=inner_validation_fold,
                    parameters=parameters,
                    max_rounds=max_rounds,
                    early_stopping_rounds=early_stopping_rounds,
                    random_state=random_state,
                )
            )

        inner_scaler = StandardScaler()
        outer_scaler = StandardScaler()
        inner_train_scaled = inner_scaler.fit_transform(
            inner_train_direct[:, :pca_input_hvgs]
        ).astype(np.float32, copy=False)
        inner_validation_scaled = inner_scaler.transform(
            inner_validation_direct[:, :pca_input_hvgs]
        ).astype(np.float32, copy=False)
        outer_train_scaled = outer_scaler.fit_transform(
            outer_train_direct[:, :pca_input_hvgs]
        ).astype(np.float32, copy=False)
        outer_test_scaled = outer_scaler.transform(
            outer_test_direct[:, :pca_input_hvgs]
        ).astype(np.float32, copy=False)
        inner_pca = PCA(
            n_components=max(pca_components),
            svd_solver="randomized",
            random_state=random_state + outer_fold * 2,
        )
        outer_pca = PCA(
            n_components=max(pca_components),
            svd_solver="randomized",
            random_state=random_state + outer_fold * 2 + 1,
        )
        inner_train_pca = inner_pca.fit_transform(inner_train_scaled).astype(
            np.float32, copy=False
        )
        inner_validation_pca = inner_pca.transform(
            inner_validation_scaled
        ).astype(np.float32, copy=False)
        outer_train_pca = outer_pca.fit_transform(outer_train_scaled).astype(
            np.float32, copy=False
        )
        outer_test_pca = outer_pca.transform(outer_test_scaled).astype(
            np.float32, copy=False
        )
        fold_pca_rows = []
        for scope, fitted_pca in (
            ("inner_training", inner_pca),
            ("outer_training", outer_pca),
        ):
            cumulative = np.cumsum(fitted_pca.explained_variance_ratio_)
            fold_pca_rows.extend(
                {
                    "outer_fold": outer_fold,
                    "inner_validation_fold": inner_validation_fold,
                    "fit_scope": scope,
                    "component": index + 1,
                    "explained_variance_ratio": fitted_pca.explained_variance_ratio_[
                        index
                    ],
                    "cumulative_explained_variance": cumulative[index],
                }
                for index in range(max(pca_components))
            )
        pca_names = [f"PC{index}" for index in range(1, max(pca_components) + 1)]
        for count in pca_components:
            spec = spec_by_id[f"pca_hvg{pca_input_hvgs}_pc{count}"]
            fold_results.append(
                _evaluate_mergeseq_xgb_candidate_fold(
                    data,
                    labels,
                    inner_train_indices,
                    inner_validation_indices,
                    outer_train_indices,
                    outer_test_indices,
                    inner_train_pca[:, :count],
                    inner_validation_pca[:, :count],
                    outer_train_pca[:, :count],
                    outer_test_pca[:, :count],
                    inner_feature_names=pca_names[:count],
                    outer_feature_names=pca_names[:count],
                    spec=spec,
                    outer_fold=outer_fold,
                    inner_validation_fold=inner_validation_fold,
                    parameters=parameters,
                    max_rounds=max_rounds,
                    early_stopping_rounds=early_stopping_rounds,
                    random_state=random_state,
                )
            )

        hallmark_names = hallmark_scores.columns.astype(str).tolist()
        hallmark_spec = spec_by_id["hallmark_ucell50"]
        fold_results.append(
            _evaluate_mergeseq_xgb_candidate_fold(
                data,
                labels,
                inner_train_indices,
                inner_validation_indices,
                outer_train_indices,
                outer_test_indices,
                hallmark_values[inner_train_indices],
                hallmark_values[inner_validation_indices],
                hallmark_values[outer_train_indices],
                hallmark_values[outer_test_indices],
                inner_feature_names=hallmark_names,
                outer_feature_names=hallmark_names,
                spec=hallmark_spec,
                outer_fold=outer_fold,
                inner_validation_fold=inner_validation_fold,
                parameters=parameters,
                max_rounds=max_rounds,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
        )

        fold_tables = {
            "predictions": pd.concat(
                [result["predictions"] for result in fold_results],
                ignore_index=True,
            ),
            "fold_target_metrics": pd.concat(
                [result["target_metrics"] for result in fold_results],
                ignore_index=True,
            ),
            "fold_projectome_metrics": pd.DataFrame.from_records(
                [result["projectome_metrics"] for result in fold_results]
            ),
            "training_diagnostics": pd.concat(
                [result["training_diagnostics"] for result in fold_results],
                ignore_index=True,
            ),
            "feature_importance": pd.concat(
                [result["feature_importance"] for result in fold_results],
                ignore_index=True,
            ),
            "hvg_rankings": fold_hvg,
            "pca_diagnostics": pd.DataFrame.from_records(fold_pca_rows),
        }
        if fold_root is not None:
            _save_mergeseq_xgb_fold_checkpoint(fold_root, fold_tables)
        prediction_frames.append(fold_tables["predictions"])
        target_frames.append(fold_tables["fold_target_metrics"])
        projectome_frames.append(fold_tables["fold_projectome_metrics"])
        diagnostic_frames.append(fold_tables["training_diagnostics"])
        importance_frames.append(fold_tables["feature_importance"])
        hvg_frames.append(fold_tables["hvg_rankings"])
        pca_frames.append(fold_tables["pca_diagnostics"])
        del (
            inner_train_direct,
            inner_validation_direct,
            outer_train_direct,
            outer_test_direct,
            inner_train_scaled,
            inner_validation_scaled,
            outer_train_scaled,
            outer_test_scaled,
            inner_train_pca,
            inner_validation_pca,
            outer_train_pca,
            outer_test_pca,
        )
        gc.collect()

    predictions = pd.concat(prediction_frames, ignore_index=True)
    oof_target_frames = []
    oof_projectome_frames = []
    leaderboard_frames = []
    for spec in candidate_specs:
        candidate_predictions = predictions.loc[
            predictions["candidate_id"].eq(spec["candidate_id"])
        ]
        summary = _summarize_mergeseq_oof_candidate(
            data, candidate_predictions, spec
        )
        oof_target_frames.append(summary["oof_target_metrics"])
        oof_projectome_frames.append(summary["oof_projectome_metrics"])
        leaderboard_frames.append(summary["leaderboard"])
    leaderboard = (
        pd.concat(leaderboard_frames, ignore_index=True)
        .sort_values("macro_average_precision", ascending=False)
        .reset_index(drop=True)
    )
    best_by_family = (
        leaderboard.groupby("family", as_index=False, sort=False)
        .first()
        .sort_values("macro_average_precision", ascending=False)
        .reset_index(drop=True)
    )
    parameter_rows = [
        {"parameter": name, "value": value} for name, value in parameters.items()
    ]
    parameter_rows.extend(
        [
            {"parameter": "max_rounds", "value": max_rounds},
            {
                "parameter": "early_stopping_rounds",
                "value": early_stopping_rounds,
            },
            {"parameter": "random_state", "value": random_state},
            {"parameter": "xgboost_version", "value": version("xgboost")},
        ]
    )
    return {
        "candidate_specs": candidate_specs_frame,
        "predictions": predictions,
        "fold_target_metrics": pd.concat(target_frames, ignore_index=True),
        "fold_projectome_metrics": pd.concat(projectome_frames, ignore_index=True),
        "oof_target_metrics": pd.concat(oof_target_frames, ignore_index=True),
        "oof_projectome_metrics": pd.concat(
            oof_projectome_frames, ignore_index=True
        ),
        "leaderboard": leaderboard,
        "best_by_family": best_by_family,
        "training_diagnostics": pd.concat(diagnostic_frames, ignore_index=True),
        "feature_importance": pd.concat(importance_frames, ignore_index=True),
        "hvg_rankings": pd.concat(hvg_frames, ignore_index=True),
        "pca_diagnostics": pd.concat(pca_frames, ignore_index=True),
        "parameters": pd.DataFrame.from_records(parameter_rows),
    }


def mergeseq_elastic_net_grid(
    *,
    c_values: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    l1_ratios: Sequence[float] = (0.1, 0.5, 0.9),
) -> pd.DataFrame:
    """Return the ordered elastic-net tuning grid."""

    c_values = tuple(sorted(set(map(float, c_values))))
    l1_ratios = tuple(sorted(set(map(float, l1_ratios))))
    if not c_values or min(c_values) <= 0:
        raise ValueError("c_values must contain positive values")
    if not l1_ratios or min(l1_ratios) <= 0 or max(l1_ratios) >= 1:
        raise ValueError("l1_ratios must lie strictly between zero and one")
    return pd.DataFrame.from_records(
        {"C": c_value, "l1_ratio": l1_ratio}
        for l1_ratio in l1_ratios
        for c_value in c_values
    )


def _score_mergeseq_elastic_grid(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    *,
    spec: dict[str, Any],
    outer_fold: int,
    inner_validation_fold: int,
    c_values: Sequence[float],
    l1_ratios: Sequence[float],
    max_iter: int,
    max_epochs: int,
    tolerance: float,
    random_state: int,
    n_jobs: int,
) -> pd.DataFrame:
    """Score one candidate's elastic-net grid on one inner split."""

    from time import perf_counter

    from joblib import Parallel, delayed
    from sklearn.metrics import average_precision_score
    from skglm import SparseLogisticRegression

    def fit_target_ratio(
        target_index: int,
        target: str,
        l1_ratio: float,
    ) -> list[dict[str, Any]]:
        y_train = train_labels[:, target_index]
        y_validation = validation_labels[:, target_index]
        if np.unique(y_train).size != 2 or np.unique(y_validation).size != 2:
            raise ValueError(
                f"Both classes are required for {target} in every inner split"
            )
        rows = []
        for c_value in c_values:
            model = SparseLogisticRegression(
                alpha=1.0 / (len(y_train) * float(c_value)),
                l1_ratio=float(l1_ratio),
                fit_intercept=True,
                max_iter=int(max_iter),
                max_epochs=int(max_epochs),
                tol=float(tolerance),
                warm_start=False,
                verbose=0,
            )
            start = perf_counter()
            model.fit(train_features, y_train)
            elapsed = perf_counter() - start
            probability = model.predict_proba(validation_features)[:, 1]
            rows.append(
                {
                    **spec,
                    "outer_fold": int(outer_fold),
                    "inner_validation_fold": int(inner_validation_fold),
                    "target": target,
                    "C": float(c_value),
                    "alpha": float(model.alpha),
                    "l1_ratio": float(l1_ratio),
                    "average_precision": float(
                        average_precision_score(y_validation, probability)
                    ),
                    "converged": bool(model.stop_crit_ <= tolerance),
                    "iterations": int(model.n_iter_),
                    "stop_criterion": float(model.stop_crit_),
                    "nonzero_coefficients": int(
                        np.count_nonzero(model.coef_[0])
                    ),
                    "fit_seconds": float(elapsed),
                }
            )
        return rows

    tasks = (
        delayed(fit_target_ratio)(target_index, target, float(l1_ratio))
        for target_index, target in enumerate(MERGESEQ_TARGETS)
        for l1_ratio in l1_ratios
    )
    nested_rows = Parallel(n_jobs=n_jobs, prefer="threads")(tasks)
    return pd.DataFrame.from_records(
        [row for target_rows in nested_rows for row in target_rows]
    )


def _select_mergeseq_elastic_parameters(
    inner_scores: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate inner scores and select one setting per outer fold and target."""

    group_columns = [
        "candidate_id",
        "family",
        "source_gene_count",
        "feature_count",
        "outer_fold",
        "target",
        "C",
        "l1_ratio",
    ]
    summary = (
        inner_scores.groupby(group_columns, as_index=False, observed=True)
        .agg(
            inner_mean_average_precision=("average_precision", "mean"),
            inner_sd_average_precision=("average_precision", "std"),
            inner_min_average_precision=("average_precision", "min"),
            inner_splits=("inner_validation_fold", "nunique"),
            all_inner_fits_converged=("converged", "all"),
            median_inner_iterations=("iterations", "median"),
            total_inner_fit_seconds=("fit_seconds", "sum"),
        )
    )
    if not summary["inner_splits"].eq(4).all():
        raise ValueError("Every elastic-net setting must have four inner-fold scores")
    selection_order = summary.sort_values(
        [
            "candidate_id",
            "outer_fold",
            "target",
            "inner_mean_average_precision",
            "C",
            "l1_ratio",
        ],
        ascending=[True, True, True, False, True, False],
    )
    selected = (
        selection_order.groupby(
            ["candidate_id", "outer_fold", "target"],
            as_index=False,
            sort=False,
        )
        .first()
        .reset_index(drop=True)
    )
    selected_keys = selected[
        ["candidate_id", "outer_fold", "target", "C", "l1_ratio"]
    ].assign(selected=True)
    summary = summary.merge(
        selected_keys,
        on=["candidate_id", "outer_fold", "target", "C", "l1_ratio"],
        how="left",
    )
    summary["selected"] = summary["selected"].fillna(False).astype(bool)
    return summary, selected


def _evaluate_mergeseq_elastic_candidate_fold(
    data: MergeSeqExpressionData,
    labels: np.ndarray,
    outer_train_indices: np.ndarray,
    outer_test_indices: np.ndarray,
    outer_train_features: np.ndarray,
    outer_test_features: np.ndarray,
    *,
    feature_names: Sequence[str],
    selected_parameters: pd.DataFrame,
    spec: dict[str, Any],
    outer_fold: int,
    max_iter: int,
    max_epochs: int,
    tolerance: float,
    random_state: int,
) -> dict[str, Any]:
    """Refit selected elastic-net models and predict one untouched outer fold."""

    from time import perf_counter

    from sklearn.metrics import log_loss
    from skglm import SparseLogisticRegression

    observed = labels[outer_test_indices]
    probabilities = np.zeros_like(observed, dtype=float)
    diagnostic_rows = []
    coefficient_rows = []
    feature_names = list(map(str, feature_names))
    for target_index, target in enumerate(MERGESEQ_TARGETS):
        parameter_row = selected_parameters.loc[
            selected_parameters["target"].eq(target)
        ]
        if len(parameter_row) != 1:
            raise ValueError(f"Expected one selected setting for {spec['candidate_id']} {target}")
        parameter_row = parameter_row.iloc[0]
        model = SparseLogisticRegression(
            alpha=(
                1.0
                / (
                    len(outer_train_indices)
                    * float(parameter_row["C"])
                )
            ),
            l1_ratio=float(parameter_row["l1_ratio"]),
            fit_intercept=True,
            max_iter=int(max_iter),
            max_epochs=int(max_epochs),
            tol=float(tolerance),
            warm_start=False,
            verbose=0,
        )
        start = perf_counter()
        model.fit(
            outer_train_features,
            labels[outer_train_indices, target_index],
        )
        elapsed = perf_counter() - start
        converged = model.stop_crit_ <= tolerance
        target_probability = model.predict_proba(outer_test_features)[:, 1]
        probabilities[:, target_index] = target_probability
        coefficients = model.coef_[0]
        diagnostic_rows.append(
            {
                **spec,
                "outer_fold": int(outer_fold),
                "target": target,
                "selected_C": float(parameter_row["C"]),
                "selected_alpha": float(model.alpha),
                "selected_l1_ratio": float(parameter_row["l1_ratio"]),
                "inner_mean_average_precision": float(
                    parameter_row["inner_mean_average_precision"]
                ),
                "inner_sd_average_precision": float(
                    parameter_row["inner_sd_average_precision"]
                ),
                "all_inner_fits_converged": bool(
                    parameter_row["all_inner_fits_converged"]
                ),
                "outer_fit_converged": bool(converged),
                "outer_iterations": int(model.n_iter_),
                "outer_stop_criterion": float(model.stop_crit_),
                "outer_fit_seconds": float(elapsed),
                "nonzero_coefficients": int(np.count_nonzero(coefficients)),
                "coefficient_fraction_nonzero": float(
                    np.count_nonzero(coefficients) / len(coefficients)
                ),
                "intercept": float(model.intercept_),
                "outer_train_positive": int(
                    labels[outer_train_indices, target_index].sum()
                ),
                "outer_test_log_loss": float(
                    log_loss(
                        observed[:, target_index],
                        target_probability,
                        labels=[0, 1],
                    )
                ),
            }
        )
        coefficient_rows.extend(
            {
                **spec,
                "outer_fold": int(outer_fold),
                "target": target,
                "feature": feature,
                "coefficient": float(coefficient),
                "nonzero": bool(coefficient != 0),
            }
            for feature, coefficient in zip(
                feature_names, coefficients, strict=True
            )
        )

    decisions = (probabilities >= 0.5).astype("int8")
    prediction_frame = pd.DataFrame(
        {
            "cell_id": data.cells[outer_test_indices],
            "sample": data.metadata.iloc[outer_test_indices]["sample"]
            .astype(str)
            .to_numpy(),
            "fold": int(outer_fold),
            **spec,
        }
    )
    for target_index, target in enumerate(MERGESEQ_TARGETS):
        prediction_frame[f"true_{target}"] = observed[:, target_index]
        prediction_frame[f"prob_{target}"] = probabilities[:, target_index]
        prediction_frame[f"pred_{target}"] = decisions[:, target_index]
    prediction_frame = _annotate_projectome_predictions(prediction_frame)

    target_metrics = summarize_multilabel_targets(
        observed, probabilities, decisions
    )
    target_metrics["log_loss"] = [
        log_loss(observed[:, index], probabilities[:, index], labels=[0, 1])
        for index in range(len(MERGESEQ_TARGETS))
    ]
    target_metrics["average_precision_lift"] = (
        target_metrics["average_precision"] / target_metrics["prevalence"]
    )
    for column, value in (
        ("feature_count", spec["feature_count"]),
        ("source_gene_count", spec["source_gene_count"]),
        ("family", spec["family"]),
        ("candidate_id", spec["candidate_id"]),
        ("fold", outer_fold),
    ):
        target_metrics.insert(0, column, value)
    return {
        "predictions": prediction_frame,
        "target_metrics": target_metrics,
        "projectome_metrics": {
            "fold": int(outer_fold),
            **spec,
            **summarize_multilabel_decisions(observed, decisions),
        },
        "training_diagnostics": pd.DataFrame.from_records(diagnostic_rows),
        "coefficients": pd.DataFrame.from_records(coefficient_rows),
    }


def _load_mergeseq_elastic_fold_checkpoint(
    fold_root: Path,
) -> dict[str, pd.DataFrame] | None:
    """Load one complete nested elastic-net outer-fold checkpoint."""

    compressed = {
        "predictions",
        "coefficients",
        "inner_validation_scores",
        "hvg_rankings",
    }
    names = (
        "predictions",
        "fold_target_metrics",
        "fold_projectome_metrics",
        "training_diagnostics",
        "coefficients",
        "inner_validation_scores",
        "hyperparameter_scores",
        "hvg_rankings",
        "pca_diagnostics",
    )
    paths = {
        name: fold_root / f"{name}.csv{'.gz' if name in compressed else ''}"
        for name in names
    }
    if not all(path.is_file() for path in paths.values()):
        return None
    return {name: pd.read_csv(path) for name, path in paths.items()}


def _save_mergeseq_elastic_fold_checkpoint(
    fold_root: Path,
    tables: dict[str, pd.DataFrame],
) -> None:
    """Write one complete nested elastic-net outer-fold checkpoint."""

    compressed = {
        "predictions",
        "coefficients",
        "inner_validation_scores",
        "hvg_rankings",
    }
    fold_root.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        is_compressed = name in compressed
        table.to_csv(
            fold_root / f"{name}.csv{'.gz' if is_compressed else ''}",
            index=False,
            compression="gzip" if is_compressed else None,
        )


def run_mergeseq_elastic_net_sweep(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
    hallmark_scores: pd.DataFrame,
    *,
    direct_hvg_counts: Sequence[int] = (50, 100, 200, 500, 1000, 2000, 5000),
    pca_components: Sequence[int] = (10, 25, 50, 100, 200, 500),
    pca_input_hvgs: int = 2000,
    c_values: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    l1_ratios: Sequence[float] = (0.1, 0.5, 0.9),
    scale_factor: float = 50_000,
    max_iter: int = 100,
    max_epochs: int = 1000,
    tolerance: float = 1e-4,
    random_state: int = 42,
    n_jobs: int = 5,
    checkpoint_dir: str | Path | None = None,
    fallback_checkpoint_dir: str | Path | None = None,
    progress: bool = True,
    include_hallmark: bool = True,
) -> dict[str, pd.DataFrame]:
    """Run nested elastic-net tuning for selected feature candidates."""

    import gc
    from importlib.metadata import version

    from sklearn.decomposition import PCA
    from sklearn.metrics import log_loss
    from sklearn.preprocessing import StandardScaler

    direct_hvg_counts = tuple(sorted(set(map(int, direct_hvg_counts))))
    pca_components = tuple(sorted(set(map(int, pca_components))))
    grid = mergeseq_elastic_net_grid(
        c_values=c_values, l1_ratios=l1_ratios
    )
    c_values = tuple(grid["C"].drop_duplicates())
    l1_ratios = tuple(grid["l1_ratio"].drop_duplicates())
    if direct_hvg_counts and min(direct_hvg_counts) < 1:
        raise ValueError("direct_hvg_counts must contain positive integers")
    if pca_components and min(pca_components) < 1:
        raise ValueError("pca_components must contain positive integers")
    if not direct_hvg_counts and not pca_components:
        raise ValueError("At least one HVG or PCA candidate must be enabled")
    ranked_gene_counts = [*direct_hvg_counts]
    if pca_components:
        ranked_gene_counts.append(pca_input_hvgs)
    max_ranked_genes = max(ranked_gene_counts, default=0)
    if max_ranked_genes > data.counts.shape[1]:
        raise ValueError("Requested HVG count exceeds the measured gene count")
    if pca_components and max(pca_components) > pca_input_hvgs:
        raise ValueError("PCA component count cannot exceed pca_input_hvgs")

    if "cell_id" in hallmark_scores.columns:
        hallmark_scores = hallmark_scores.set_index("cell_id")
    hallmark_scores = hallmark_scores.reindex(data.cells)
    hallmark_values = hallmark_scores.to_numpy(dtype=np.float32)
    if hallmark_values.shape[1] != 50 or not np.isfinite(hallmark_values).all():
        raise ValueError("Expected 50 finite Hallmark scores aligned to every cell")

    manifest = _align_mergeseq_fold_manifest(data, fold_manifest)
    fold_values = manifest["fold"].to_numpy(dtype=int)
    folds = sorted(np.unique(fold_values))
    if len(folds) != 5:
        raise ValueError("Expected exactly five locked outer folds")
    labels = data.labels.loc[:, MERGESEQ_TARGETS].to_numpy(dtype="int8")
    normalized = log_normalize_sparse(data.counts, scale_factor=scale_factor).astype(
        np.float32
    )

    candidate_specs = [
        {
            "candidate_id": f"direct_hvg{count}",
            "family": "direct_hvg",
            "source_gene_count": count,
            "feature_count": count,
        }
        for count in direct_hvg_counts
    ]
    candidate_specs.extend(
        {
            "candidate_id": f"pca_hvg{pca_input_hvgs}_pc{count}",
            "family": "pca",
            "source_gene_count": pca_input_hvgs,
            "feature_count": count,
        }
        for count in pca_components
    )
    if include_hallmark:
        candidate_specs.append(
            {
                "candidate_id": "hallmark_ucell50",
                "family": "hallmark_ucell",
                "source_gene_count": 3882,
                "feature_count": hallmark_values.shape[1],
            }
        )
    candidate_specs_frame = pd.DataFrame.from_records(candidate_specs)
    spec_by_id = {spec["candidate_id"]: spec for spec in candidate_specs}

    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    fallback_checkpoint_root = (
        Path(fallback_checkpoint_dir)
        if fallback_checkpoint_dir is not None
        else None
    )
    run_config = {
        "direct_hvg_counts": list(direct_hvg_counts),
        "pca_components": list(pca_components),
        "include_hallmark": bool(include_hallmark),
        "pca_input_hvgs": int(pca_input_hvgs),
        "c_values": list(c_values),
        "l1_ratios": list(l1_ratios),
        "scale_factor": float(scale_factor),
        "max_iter": int(max_iter),
        "max_epochs": int(max_epochs),
        "tolerance": float(tolerance),
        "random_state": int(random_state),
        "n_jobs": int(n_jobs),
        "sklearn_version": version("scikit-learn"),
        "skglm_version": version("skglm"),
    }
    if fallback_checkpoint_root is not None:
        fallback_config_path = fallback_checkpoint_root / "run_config.json"
        if fallback_config_path.is_file():
            fallback_config = json.loads(fallback_config_path.read_text())
            shared_keys = set(run_config) - {
                "direct_hvg_counts",
                "pca_components",
                "include_hallmark",
            }
            fallback_is_compatible = all(
                fallback_config.get(key) == run_config[key]
                for key in shared_keys
            )
            fallback_is_compatible &= set(direct_hvg_counts).issubset(
                fallback_config.get("direct_hvg_counts", ())
            )
            fallback_is_compatible &= set(pca_components).issubset(
                fallback_config.get("pca_components", ())
            )
            if not fallback_is_compatible:
                fallback_checkpoint_root = None
        else:
            fallback_checkpoint_root = None
    if checkpoint_root is not None:
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        config_path = checkpoint_root / "run_config.json"
        if config_path.is_file():
            if json.loads(config_path.read_text()) != run_config:
                raise ValueError("Existing elastic-net checkpoints use another configuration")
        else:
            config_path.write_text(json.dumps(run_config, indent=2, sort_keys=True))

    collected: dict[str, list[pd.DataFrame]] = {
        name: []
        for name in (
            "predictions",
            "fold_target_metrics",
            "fold_projectome_metrics",
            "training_diagnostics",
            "coefficients",
            "inner_validation_scores",
            "hyperparameter_scores",
            "hvg_rankings",
            "pca_diagnostics",
        )
    }
    fold_iterator: Iterable[int] = folds
    if progress:
        from tqdm.auto import tqdm

        active_families = [
            name
            for enabled, name in (
                (bool(direct_hvg_counts), "direct HVG"),
                (bool(pca_components), "PCA"),
                (include_hallmark, "Hallmark"),
            )
            if enabled
        ]
        fold_iterator = tqdm(
            folds,
            desc=f"Elastic net ({' + '.join(active_families)}) outer folds",
        )

    for outer_fold in fold_iterator:
        fold_root = (
            checkpoint_root / f"outer_fold_{outer_fold}"
            if checkpoint_root is not None
            else None
        )
        cached = (
            _load_mergeseq_elastic_fold_checkpoint(fold_root)
            if fold_root is not None
            else None
        )
        if cached is None and fallback_checkpoint_root is not None:
            fallback = _load_mergeseq_elastic_fold_checkpoint(
                fallback_checkpoint_root / f"outer_fold_{outer_fold}"
            )
            if fallback is not None:
                candidate_ids = set(spec_by_id)
                cached = {
                    name: (
                        table.loc[table["candidate_id"].isin(candidate_ids)]
                        .copy()
                        .reset_index(drop=True)
                        if "candidate_id" in table.columns
                        else table.copy()
                    )
                    for name, table in fallback.items()
                }
                if not pca_components:
                    cached["pca_diagnostics"] = cached[
                        "pca_diagnostics"
                    ].iloc[0:0].copy()
                if fold_root is not None:
                    _save_mergeseq_elastic_fold_checkpoint(fold_root, cached)
        if cached is not None:
            for name, table in cached.items():
                collected[name].append(table)
            continue

        outer_test_indices = np.flatnonzero(fold_values == outer_fold)
        outer_train_indices = np.flatnonzero(fold_values != outer_fold)
        inner_score_frames = []
        hvg_frames = []
        pca_rows = []
        for inner_validation_fold in [fold for fold in folds if fold != outer_fold]:
            inner_validation_indices = np.flatnonzero(
                fold_values == inner_validation_fold
            )
            inner_train_indices = np.flatnonzero(
                (fold_values != outer_fold)
                & (fold_values != inner_validation_fold)
            )
            ranking = rank_seurat_v3_hvgs(data.counts[inner_train_indices])[
                :max_ranked_genes
            ]
            hvg_frames.append(
                pd.DataFrame(
                    {
                        "outer_fold": outer_fold,
                        "inner_validation_fold": inner_validation_fold,
                        "fit_scope": "inner_training",
                        "hvg_rank": np.arange(1, len(ranking) + 1),
                        "feature": data.features[ranking].to_numpy(),
                    }
                )
            )
            train_direct = normalized[inner_train_indices][:, ranking].toarray()
            validation_direct = normalized[inner_validation_indices][
                :, ranking
            ].toarray()
            direct_scaler = StandardScaler(copy=False)
            train_direct = direct_scaler.fit_transform(train_direct).astype(
                np.float32, copy=False
            )
            validation_direct = direct_scaler.transform(
                validation_direct
            ).astype(np.float32, copy=False)
            for count in direct_hvg_counts:
                spec = spec_by_id[f"direct_hvg{count}"]
                inner_score_frames.append(
                    _score_mergeseq_elastic_grid(
                        train_direct[:, :count],
                        labels[inner_train_indices],
                        validation_direct[:, :count],
                        labels[inner_validation_indices],
                        spec=spec,
                        outer_fold=outer_fold,
                        inner_validation_fold=inner_validation_fold,
                        c_values=c_values,
                        l1_ratios=l1_ratios,
                        max_iter=max_iter,
                        max_epochs=max_epochs,
                        tolerance=tolerance,
                        random_state=random_state,
                        n_jobs=n_jobs,
                    )
                )

            if pca_components:
                pca = PCA(
                    n_components=max(pca_components),
                    svd_solver="randomized",
                    random_state=(
                        random_state + outer_fold * 100 + inner_validation_fold
                    ),
                )
                train_pca = pca.fit_transform(
                    train_direct[:, :pca_input_hvgs]
                ).astype(np.float32, copy=False)
                validation_pca = pca.transform(
                    validation_direct[:, :pca_input_hvgs]
                ).astype(np.float32, copy=False)
                pca_scaler = StandardScaler(copy=False)
                train_pca = pca_scaler.fit_transform(train_pca).astype(
                    np.float32, copy=False
                )
                validation_pca = pca_scaler.transform(validation_pca).astype(
                    np.float32, copy=False
                )
                cumulative = np.cumsum(pca.explained_variance_ratio_)
                pca_rows.extend(
                    {
                        "outer_fold": outer_fold,
                        "inner_validation_fold": inner_validation_fold,
                        "fit_scope": "inner_training",
                        "component": index + 1,
                        "explained_variance_ratio": pca.explained_variance_ratio_[index],
                        "cumulative_explained_variance": cumulative[index],
                    }
                    for index in range(max(pca_components))
                )
                for count in pca_components:
                    spec = spec_by_id[f"pca_hvg{pca_input_hvgs}_pc{count}"]
                    inner_score_frames.append(
                        _score_mergeseq_elastic_grid(
                            train_pca[:, :count],
                            labels[inner_train_indices],
                            validation_pca[:, :count],
                            labels[inner_validation_indices],
                            spec=spec,
                            outer_fold=outer_fold,
                            inner_validation_fold=inner_validation_fold,
                            c_values=c_values,
                            l1_ratios=l1_ratios,
                            max_iter=max_iter,
                            max_epochs=max_epochs,
                            tolerance=tolerance,
                            random_state=random_state,
                            n_jobs=n_jobs,
                        )
                    )
                del train_pca, validation_pca

            if include_hallmark:
                hallmark_scaler = StandardScaler(copy=False)
                train_hallmark = hallmark_scaler.fit_transform(
                    hallmark_values[inner_train_indices].copy()
                ).astype(np.float32, copy=False)
                validation_hallmark = hallmark_scaler.transform(
                    hallmark_values[inner_validation_indices].copy()
                ).astype(np.float32, copy=False)
                inner_score_frames.append(
                    _score_mergeseq_elastic_grid(
                        train_hallmark,
                        labels[inner_train_indices],
                        validation_hallmark,
                        labels[inner_validation_indices],
                        spec=spec_by_id["hallmark_ucell50"],
                        outer_fold=outer_fold,
                        inner_validation_fold=inner_validation_fold,
                        c_values=c_values,
                        l1_ratios=l1_ratios,
                        max_iter=max_iter,
                        max_epochs=max_epochs,
                        tolerance=tolerance,
                        random_state=random_state,
                        n_jobs=n_jobs,
                    )
                )
                del train_hallmark, validation_hallmark
            del train_direct, validation_direct
            gc.collect()

        inner_scores = pd.concat(inner_score_frames, ignore_index=True)
        hyperparameter_scores, selected = _select_mergeseq_elastic_parameters(
            inner_scores
        )

        outer_ranking = rank_seurat_v3_hvgs(data.counts[outer_train_indices])[
            :max_ranked_genes
        ]
        hvg_frames.append(
            pd.DataFrame(
                {
                    "outer_fold": outer_fold,
                    "inner_validation_fold": pd.NA,
                    "fit_scope": "outer_training",
                    "hvg_rank": np.arange(1, len(outer_ranking) + 1),
                    "feature": data.features[outer_ranking].to_numpy(),
                }
            )
        )
        outer_train_direct = normalized[outer_train_indices][
            :, outer_ranking
        ].toarray()
        outer_test_direct = normalized[outer_test_indices][
            :, outer_ranking
        ].toarray()
        outer_direct_scaler = StandardScaler(copy=False)
        outer_train_direct = outer_direct_scaler.fit_transform(
            outer_train_direct
        ).astype(np.float32, copy=False)
        outer_test_direct = outer_direct_scaler.transform(
            outer_test_direct
        ).astype(np.float32, copy=False)

        fold_results = []
        for count in direct_hvg_counts:
            spec = spec_by_id[f"direct_hvg{count}"]
            fold_results.append(
                _evaluate_mergeseq_elastic_candidate_fold(
                    data,
                    labels,
                    outer_train_indices,
                    outer_test_indices,
                    outer_train_direct[:, :count],
                    outer_test_direct[:, :count],
                    feature_names=data.features[outer_ranking[:count]],
                    selected_parameters=selected.loc[
                        selected["candidate_id"].eq(spec["candidate_id"])
                    ],
                    spec=spec,
                    outer_fold=outer_fold,
                    max_iter=max_iter,
                    max_epochs=max_epochs,
                    tolerance=tolerance,
                    random_state=random_state,
                )
            )

        if pca_components:
            outer_pca = PCA(
                n_components=max(pca_components),
                svd_solver="randomized",
                random_state=random_state + outer_fold * 100 + 99,
            )
            outer_train_pca = outer_pca.fit_transform(
                outer_train_direct[:, :pca_input_hvgs]
            ).astype(np.float32, copy=False)
            outer_test_pca = outer_pca.transform(
                outer_test_direct[:, :pca_input_hvgs]
            ).astype(np.float32, copy=False)
            outer_pca_scaler = StandardScaler(copy=False)
            outer_train_pca = outer_pca_scaler.fit_transform(
                outer_train_pca
            ).astype(np.float32, copy=False)
            outer_test_pca = outer_pca_scaler.transform(outer_test_pca).astype(
                np.float32, copy=False
            )
            cumulative = np.cumsum(outer_pca.explained_variance_ratio_)
            pca_rows.extend(
                {
                    "outer_fold": outer_fold,
                    "inner_validation_fold": pd.NA,
                    "fit_scope": "outer_training",
                    "component": index + 1,
                    "explained_variance_ratio": outer_pca.explained_variance_ratio_[
                        index
                    ],
                    "cumulative_explained_variance": cumulative[index],
                }
                for index in range(max(pca_components))
            )
            pca_names = [
                f"PC{index}" for index in range(1, max(pca_components) + 1)
            ]
            for count in pca_components:
                spec = spec_by_id[f"pca_hvg{pca_input_hvgs}_pc{count}"]
                fold_results.append(
                    _evaluate_mergeseq_elastic_candidate_fold(
                        data,
                        labels,
                        outer_train_indices,
                        outer_test_indices,
                        outer_train_pca[:, :count],
                        outer_test_pca[:, :count],
                        feature_names=pca_names[:count],
                        selected_parameters=selected.loc[
                            selected["candidate_id"].eq(spec["candidate_id"])
                        ],
                        spec=spec,
                        outer_fold=outer_fold,
                        max_iter=max_iter,
                        max_epochs=max_epochs,
                        tolerance=tolerance,
                        random_state=random_state,
                    )
                )
            del outer_train_pca, outer_test_pca

        if include_hallmark:
            outer_hallmark_scaler = StandardScaler(copy=False)
            outer_train_hallmark = outer_hallmark_scaler.fit_transform(
                hallmark_values[outer_train_indices].copy()
            ).astype(np.float32, copy=False)
            outer_test_hallmark = outer_hallmark_scaler.transform(
                hallmark_values[outer_test_indices].copy()
            ).astype(np.float32, copy=False)
            hallmark_spec = spec_by_id["hallmark_ucell50"]
            fold_results.append(
                _evaluate_mergeseq_elastic_candidate_fold(
                    data,
                    labels,
                    outer_train_indices,
                    outer_test_indices,
                    outer_train_hallmark,
                    outer_test_hallmark,
                    feature_names=hallmark_scores.columns,
                    selected_parameters=selected.loc[
                        selected["candidate_id"].eq(hallmark_spec["candidate_id"])
                    ],
                    spec=hallmark_spec,
                    outer_fold=outer_fold,
                    max_iter=max_iter,
                    max_epochs=max_epochs,
                    tolerance=tolerance,
                    random_state=random_state,
                )
            )
            del outer_train_hallmark, outer_test_hallmark

        fold_target_metrics = pd.concat(
            [result["target_metrics"] for result in fold_results],
            ignore_index=True,
        )
        fold_tables = {
            "predictions": pd.concat(
                [result["predictions"] for result in fold_results],
                ignore_index=True,
            ),
            "fold_target_metrics": fold_target_metrics,
            "fold_projectome_metrics": pd.DataFrame.from_records(
                [result["projectome_metrics"] for result in fold_results]
            ),
            "training_diagnostics": pd.concat(
                [result["training_diagnostics"] for result in fold_results],
                ignore_index=True,
            ),
            "coefficients": pd.concat(
                [result["coefficients"] for result in fold_results],
                ignore_index=True,
            ),
            "inner_validation_scores": inner_scores,
            "hyperparameter_scores": hyperparameter_scores,
            "hvg_rankings": pd.concat(hvg_frames, ignore_index=True),
            "pca_diagnostics": pd.DataFrame.from_records(
                pca_rows,
                columns=(
                    "outer_fold",
                    "inner_validation_fold",
                    "fit_scope",
                    "component",
                    "explained_variance_ratio",
                    "cumulative_explained_variance",
                ),
            ),
        }
        if fold_root is not None:
            _save_mergeseq_elastic_fold_checkpoint(fold_root, fold_tables)
        for name, table in fold_tables.items():
            collected[name].append(table)
        del outer_train_direct, outer_test_direct
        gc.collect()

    predictions = pd.concat(collected["predictions"], ignore_index=True)
    oof_target_frames = []
    oof_projectome_frames = []
    leaderboard_frames = []
    for spec in candidate_specs:
        candidate_predictions = predictions.loc[
            predictions["candidate_id"].eq(spec["candidate_id"])
        ]
        summary = _summarize_mergeseq_oof_candidate(
            data, candidate_predictions, spec
        )
        observed = candidate_predictions[
            [f"true_{target}" for target in MERGESEQ_TARGETS]
        ].to_numpy(dtype="int8")
        probability = candidate_predictions[
            [f"prob_{target}" for target in MERGESEQ_TARGETS]
        ].to_numpy(dtype=float)
        target_metrics = summary["oof_target_metrics"].copy()
        target_metrics["log_loss"] = [
            log_loss(observed[:, index], probability[:, index], labels=[0, 1])
            for index in range(len(MERGESEQ_TARGETS))
        ]
        oof_target_frames.append(target_metrics)
        oof_projectome_frames.append(summary["oof_projectome_metrics"])
        leaderboard = summary["leaderboard"].copy()
        leaderboard["macro_log_loss"] = target_metrics["log_loss"].mean()
        leaderboard_frames.append(leaderboard)

    leaderboard = (
        pd.concat(leaderboard_frames, ignore_index=True)
        .sort_values("macro_average_precision", ascending=False)
        .reset_index(drop=True)
    )
    best_by_family = (
        leaderboard.groupby("family", as_index=False, sort=False)
        .first()
        .sort_values("macro_average_precision", ascending=False)
        .reset_index(drop=True)
    )
    parameters = pd.DataFrame.from_records(
        [
            {"parameter": "penalty", "value": "elasticnet"},
            {"parameter": "solver", "value": "skglm SparseLogisticRegression"},
            {"parameter": "class_weight", "value": "none"},
            {"parameter": "decision_threshold", "value": 0.5},
            {"parameter": "C_grid", "value": "|".join(map(str, c_values))},
            {
                "parameter": "l1_ratio_grid",
                "value": "|".join(map(str, l1_ratios)),
            },
            {"parameter": "max_iter", "value": max_iter},
            {"parameter": "max_epochs", "value": max_epochs},
            {"parameter": "tolerance", "value": tolerance},
            {"parameter": "random_state", "value": random_state},
            {"parameter": "n_jobs", "value": n_jobs},
            {"parameter": "sklearn_version", "value": version("scikit-learn")},
            {"parameter": "skglm_version", "value": version("skglm")},
        ]
    )
    return {
        "candidate_specs": candidate_specs_frame,
        **{
            name: pd.concat(tables, ignore_index=True)
            for name, tables in collected.items()
        },
        "oof_target_metrics": pd.concat(oof_target_frames, ignore_index=True),
        "oof_projectome_metrics": pd.concat(
            oof_projectome_frames, ignore_index=True
        ),
        "leaderboard": leaderboard,
        "best_by_family": best_by_family,
        "parameters": parameters,
    }


def run_mergeseq_structured_model_comparison(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
    *,
    n_hvgs: int = 2000,
    n_pcs: int = 50,
    elastic_c: float = 0.1,
    elastic_l1_ratio: float = 0.5,
    elastic_max_iter: int = 5000,
    chain_count: int = 10,
    chain_cv: int | None = None,
    threshold_beta: float = 1.0,
    scale_factor: float = 50_000,
    xgb_max_rounds: int = 2000,
    xgb_early_stopping_rounds: int = 50,
    xgb_nthread: int = 5,
    random_state: int = 42,
    checkpoint_dir: str | Path | None = None,
    progress: bool = True,
) -> dict[str, pd.DataFrame]:
    """Compare calibrated independent, chained, gated-chain, and XGBoost models."""

    from importlib.metadata import version
    from time import perf_counter

    import xgboost as xgb
    from sklearn.base import clone
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.multioutput import ClassifierChain
    from sklearn.preprocessing import StandardScaler

    if n_hvgs < n_pcs or n_pcs < 1:
        raise ValueError("Require n_hvgs >= n_pcs >= 1")
    if n_hvgs > data.counts.shape[1]:
        raise ValueError("n_hvgs exceeds the measured gene count")
    if elastic_c <= 0 or not 0 < elastic_l1_ratio < 1:
        raise ValueError("Invalid elastic-net regularization parameters")
    if chain_count < 1:
        raise ValueError("chain_count must be positive")
    if threshold_beta <= 0:
        raise ValueError("threshold_beta must be positive")

    manifest = _align_mergeseq_fold_manifest(data, fold_manifest)
    fold_values = manifest["fold"].to_numpy(dtype=int)
    folds = sorted(np.unique(fold_values))
    if len(folds) != 5:
        raise ValueError("Expected exactly five locked outer folds")
    labels = data.labels.loc[:, MERGESEQ_TARGETS].to_numpy(dtype=np.int8)
    normalized = log_normalize_sparse(data.counts, scale_factor=scale_factor).astype(
        np.float32
    )

    model_specs = (
        ("independent_calibrated_elastic", "independent_elastic"),
        ("ensemble_classifier_chain", "classifier_chain"),
        ("gated_classifier_chain", "gated_classifier_chain"),
        ("calibrated_xgboost", "xgboost"),
    )
    chain_orders = [
        np.random.default_rng(random_state + index).permutation(
            len(MERGESEQ_TARGETS)
        )
        for index in range(chain_count)
    ]

    def make_elastic(seed: int) -> LogisticRegression:
        return LogisticRegression(
            solver="saga",
            C=float(elastic_c),
            l1_ratio=float(elastic_l1_ratio),
            max_iter=int(elastic_max_iter),
            tol=1e-4,
            fit_intercept=True,
            class_weight=None,
            random_state=int(seed),
        )

    def fit_binary_calibrator(
        observed: np.ndarray, probability: np.ndarray
    ) -> LogisticRegression | None:
        observed = np.asarray(observed, dtype=np.int8)
        if np.unique(observed).size < 2:
            return None
        clipped = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        calibrator = LogisticRegression(
            C=1e6, solver="lbfgs", max_iter=1000, tol=1e-8
        )
        calibrator.fit(logits, observed)
        return calibrator

    def apply_binary_calibrator(
        calibrator: LogisticRegression | None, probability: np.ndarray
    ) -> np.ndarray:
        probability = np.asarray(probability, dtype=float)
        if calibrator is None:
            return probability
        clipped = np.clip(probability, 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        return calibrator.predict_proba(logits)[:, 1]

    def calibrate_targets(
        validation_labels: np.ndarray,
        validation_probability: np.ndarray,
        test_probability: np.ndarray,
        *,
        calibration_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[LogisticRegression | None]]:
        calibrated_validation = np.zeros_like(validation_probability, dtype=float)
        calibrated_test = np.zeros_like(test_probability, dtype=float)
        calibrators = []
        for target_index in range(len(MERGESEQ_TARGETS)):
            positions = (
                np.ones(len(validation_labels), dtype=bool)
                if calibration_mask is None
                else calibration_mask
            )
            calibrator = fit_binary_calibrator(
                validation_labels[positions, target_index],
                validation_probability[positions, target_index],
            )
            calibrators.append(calibrator)
            calibrated_validation[:, target_index] = apply_binary_calibrator(
                calibrator, validation_probability[:, target_index]
            )
            calibrated_test[:, target_index] = apply_binary_calibrator(
                calibrator, test_probability[:, target_index]
            )
        return calibrated_validation, calibrated_test, calibrators

    def choose_threshold(observed: np.ndarray, probability: np.ndarray) -> float:
        from sklearn.metrics import precision_recall_curve

        precision, recall, thresholds = precision_recall_curve(observed, probability)
        if not len(thresholds):
            return 0.5
        beta_squared = threshold_beta**2
        numerator = (1 + beta_squared) * precision[:-1] * recall[:-1]
        denominator = beta_squared * precision[:-1] + recall[:-1]
        scores = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0,
        )
        best_score = np.nanmax(scores)
        best = np.flatnonzero(np.isclose(scores, best_score))
        return float(thresholds[best[-1]])

    def thresholds_for(
        observed: np.ndarray, probability: np.ndarray
    ) -> np.ndarray:
        return np.asarray(
            [
                choose_threshold(observed[:, index], probability[:, index])
                for index in range(len(MERGESEQ_TARGETS))
            ]
        )

    def fit_independent(
        features: np.ndarray, outcomes: np.ndarray, *, seed: int
    ) -> list[LogisticRegression]:
        models = []
        for target_index in range(len(MERGESEQ_TARGETS)):
            model = make_elastic(seed + target_index)
            model.fit(features, outcomes[:, target_index])
            models.append(model)
        return models

    def predict_independent(
        models: Sequence[LogisticRegression], features: np.ndarray
    ) -> np.ndarray:
        return np.column_stack(
            [model.predict_proba(features)[:, 1] for model in models]
        )

    def fit_chains(
        features: np.ndarray, outcomes: np.ndarray, *, seed: int
    ) -> list[ClassifierChain]:
        chains = []
        for chain_index, order in enumerate(chain_orders):
            chain = ClassifierChain(
                clone(make_elastic(seed + chain_index)),
                order=order,
                cv=chain_cv,
                chain_method="predict_proba",
                random_state=seed + chain_index,
            )
            chain.fit(features, outcomes)
            chains.append(chain)
        return chains

    def predict_chains(
        chains: Sequence[ClassifierChain], features: np.ndarray
    ) -> np.ndarray:
        return np.mean(
            [np.asarray(chain.predict_proba(features)) for chain in chains],
            axis=0,
        )

    def calibrator_metadata(
        calibrators: Sequence[LogisticRegression | None],
    ) -> tuple[np.ndarray, np.ndarray]:
        slopes = []
        intercepts = []
        for calibrator in calibrators:
            if calibrator is None:
                slopes.append(1.0)
                intercepts.append(0.0)
            else:
                slopes.append(float(calibrator.coef_[0, 0]))
                intercepts.append(float(calibrator.intercept_[0]))
        return np.asarray(slopes), np.asarray(intercepts)

    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    xgb_parameters = mergeseq_conservative_xgb_params(nthread=xgb_nthread)
    run_config = {
        "n_hvgs": int(n_hvgs),
        "n_pcs": int(n_pcs),
        "elastic_c": float(elastic_c),
        "elastic_l1_ratio": float(elastic_l1_ratio),
        "elastic_max_iter": int(elastic_max_iter),
        "chain_count": int(chain_count),
        "chain_cv": chain_cv,
        "threshold_beta": float(threshold_beta),
        "scale_factor": float(scale_factor),
        "xgb_max_rounds": int(xgb_max_rounds),
        "xgb_early_stopping_rounds": int(xgb_early_stopping_rounds),
        "xgb_nthread": int(xgb_nthread),
        "random_state": int(random_state),
        "sklearn_version": version("scikit-learn"),
        "xgboost_version": version("xgboost"),
    }
    if checkpoint_root is not None:
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        config_path = checkpoint_root / "run_config.json"
        if config_path.is_file():
            if json.loads(config_path.read_text()) != run_config:
                raise ValueError("Existing structured-model checkpoints use another configuration")
        else:
            config_path.write_text(json.dumps(run_config, indent=2, sort_keys=True))

    prediction_frames = []
    diagnostic_frames = []
    hvg_frames = []
    pca_frames = []
    fold_iterator: Iterable[int] = folds
    if progress:
        from tqdm.auto import tqdm

        fold_iterator = tqdm(folds, desc="Structured model comparison outer folds")

    for fold_position, outer_fold in enumerate(fold_iterator):
        fold_root = (
            checkpoint_root / f"outer_fold_{outer_fold}"
            if checkpoint_root is not None
            else None
        )
        checkpoint_paths = (
            {
                "predictions": fold_root / "predictions.csv.gz",
                "training_diagnostics": fold_root / "training_diagnostics.csv",
                "hvg_rankings": fold_root / "hvg_rankings.csv.gz",
                "pca_diagnostics": fold_root / "pca_diagnostics.csv",
            }
            if fold_root is not None
            else {}
        )
        if checkpoint_paths and all(path.is_file() for path in checkpoint_paths.values()):
            prediction_frames.append(pd.read_csv(checkpoint_paths["predictions"]))
            diagnostic_frames.append(
                pd.read_csv(checkpoint_paths["training_diagnostics"])
            )
            hvg_frames.append(pd.read_csv(checkpoint_paths["hvg_rankings"]))
            pca_frames.append(pd.read_csv(checkpoint_paths["pca_diagnostics"]))
            continue

        inner_validation_fold = folds[(fold_position + 1) % len(folds)]
        outer_test_indices = np.flatnonzero(fold_values == outer_fold)
        outer_train_indices = np.flatnonzero(fold_values != outer_fold)
        inner_validation_indices = np.flatnonzero(
            fold_values == inner_validation_fold
        )
        inner_train_indices = np.flatnonzero(
            (fold_values != outer_fold) & (fold_values != inner_validation_fold)
        )

        inner_ranking = rank_seurat_v3_hvgs(data.counts[inner_train_indices])[
            :n_hvgs
        ]
        inner_scaler = StandardScaler(copy=False)
        inner_train = inner_scaler.fit_transform(
            normalized[inner_train_indices][:, inner_ranking].toarray()
        ).astype(np.float32, copy=False)
        inner_validation = inner_scaler.transform(
            normalized[inner_validation_indices][:, inner_ranking].toarray()
        ).astype(np.float32, copy=False)
        inner_pca = PCA(
            n_components=n_pcs,
            svd_solver="randomized",
            random_state=random_state + int(outer_fold) * 100,
        )
        inner_train_pcs = inner_pca.fit_transform(inner_train).astype(
            np.float32, copy=False
        )
        inner_validation_pcs = inner_pca.transform(inner_validation).astype(
            np.float32, copy=False
        )

        outer_ranking = rank_seurat_v3_hvgs(data.counts[outer_train_indices])[
            :n_hvgs
        ]
        outer_scaler = StandardScaler(copy=False)
        outer_train = outer_scaler.fit_transform(
            normalized[outer_train_indices][:, outer_ranking].toarray()
        ).astype(np.float32, copy=False)
        outer_test = outer_scaler.transform(
            normalized[outer_test_indices][:, outer_ranking].toarray()
        ).astype(np.float32, copy=False)
        outer_pca = PCA(
            n_components=n_pcs,
            svd_solver="randomized",
            random_state=random_state + int(outer_fold) * 100 + 1,
        )
        outer_train_pcs = outer_pca.fit_transform(outer_train).astype(
            np.float32, copy=False
        )
        outer_test_pcs = outer_pca.transform(outer_test).astype(
            np.float32, copy=False
        )

        fold_model_outputs = []
        fold_diagnostics = []
        observed_validation = labels[inner_validation_indices]
        observed_test = labels[outer_test_indices]
        seed = int(random_state + int(outer_fold) * 1000)

        start = perf_counter()
        inner_models = fit_independent(
            inner_train_pcs, labels[inner_train_indices], seed=seed
        )
        validation_raw = predict_independent(inner_models, inner_validation_pcs)
        outer_models = fit_independent(
            outer_train_pcs, labels[outer_train_indices], seed=seed + 100
        )
        test_raw = predict_independent(outer_models, outer_test_pcs)
        validation_probability, test_probability, calibrators = calibrate_targets(
            observed_validation, validation_raw, test_raw
        )
        thresholds = thresholds_for(observed_validation, validation_probability)
        slopes, intercepts = calibrator_metadata(calibrators)
        fold_model_outputs.append(
            ("independent_calibrated_elastic", test_probability, thresholds)
        )
        elapsed = perf_counter() - start
        for index, target in enumerate(MERGESEQ_TARGETS):
            fold_diagnostics.append(
                {
                    "candidate_id": "independent_calibrated_elastic",
                    "outer_fold": outer_fold,
                    "inner_validation_fold": inner_validation_fold,
                    "target": target,
                    "threshold": thresholds[index],
                    "calibration_slope": slopes[index],
                    "calibration_intercept": intercepts[index],
                    "fit_seconds": elapsed,
                }
            )

        start = perf_counter()
        inner_chains = fit_chains(
            inner_train_pcs, labels[inner_train_indices], seed=seed + 200
        )
        validation_raw = predict_chains(inner_chains, inner_validation_pcs)
        outer_chains = fit_chains(
            outer_train_pcs, labels[outer_train_indices], seed=seed + 300
        )
        test_raw = predict_chains(outer_chains, outer_test_pcs)
        validation_probability, test_probability, calibrators = calibrate_targets(
            observed_validation, validation_raw, test_raw
        )
        thresholds = thresholds_for(observed_validation, validation_probability)
        slopes, intercepts = calibrator_metadata(calibrators)
        fold_model_outputs.append(
            ("ensemble_classifier_chain", test_probability, thresholds)
        )
        elapsed = perf_counter() - start
        for index, target in enumerate(MERGESEQ_TARGETS):
            fold_diagnostics.append(
                {
                    "candidate_id": "ensemble_classifier_chain",
                    "outer_fold": outer_fold,
                    "inner_validation_fold": inner_validation_fold,
                    "target": target,
                    "threshold": thresholds[index],
                    "calibration_slope": slopes[index],
                    "calibration_intercept": intercepts[index],
                    "fit_seconds": elapsed,
                }
            )

        start = perf_counter()
        inner_any = labels[inner_train_indices].any(axis=1).astype(np.int8)
        validation_any = observed_validation.any(axis=1).astype(np.int8)
        outer_any = labels[outer_train_indices].any(axis=1).astype(np.int8)
        gate_inner = make_elastic(seed + 400)
        gate_inner.fit(inner_train_pcs, inner_any)
        gate_validation_raw = gate_inner.predict_proba(inner_validation_pcs)[:, 1]
        gate_outer = make_elastic(seed + 500)
        gate_outer.fit(outer_train_pcs, outer_any)
        gate_test_raw = gate_outer.predict_proba(outer_test_pcs)[:, 1]
        gate_calibrator = fit_binary_calibrator(
            validation_any, gate_validation_raw
        )
        gate_validation = apply_binary_calibrator(
            gate_calibrator, gate_validation_raw
        )
        gate_test = apply_binary_calibrator(gate_calibrator, gate_test_raw)

        conditional_inner_chains = fit_chains(
            inner_train_pcs[inner_any.astype(bool)],
            labels[inner_train_indices][inner_any.astype(bool)],
            seed=seed + 600,
        )
        conditional_validation_raw = predict_chains(
            conditional_inner_chains, inner_validation_pcs
        )
        conditional_outer_chains = fit_chains(
            outer_train_pcs[outer_any.astype(bool)],
            labels[outer_train_indices][outer_any.astype(bool)],
            seed=seed + 700,
        )
        conditional_test_raw = predict_chains(
            conditional_outer_chains, outer_test_pcs
        )
        (
            conditional_validation,
            conditional_test,
            conditional_calibrators,
        ) = calibrate_targets(
            observed_validation,
            conditional_validation_raw,
            conditional_test_raw,
            calibration_mask=validation_any.astype(bool),
        )
        validation_probability = gate_validation[:, None] * conditional_validation
        test_probability = gate_test[:, None] * conditional_test
        thresholds = thresholds_for(observed_validation, validation_probability)
        slopes, intercepts = calibrator_metadata(conditional_calibrators)
        gate_slope, gate_intercept = calibrator_metadata([gate_calibrator])
        fold_model_outputs.append(
            ("gated_classifier_chain", test_probability, thresholds)
        )
        elapsed = perf_counter() - start
        for index, target in enumerate(MERGESEQ_TARGETS):
            fold_diagnostics.append(
                {
                    "candidate_id": "gated_classifier_chain",
                    "outer_fold": outer_fold,
                    "inner_validation_fold": inner_validation_fold,
                    "target": target,
                    "threshold": thresholds[index],
                    "calibration_slope": slopes[index],
                    "calibration_intercept": intercepts[index],
                    "gate_calibration_slope": gate_slope[0],
                    "gate_calibration_intercept": gate_intercept[0],
                    "fit_seconds": elapsed,
                }
            )

        start = perf_counter()
        xgb_validation = np.zeros_like(observed_validation, dtype=float)
        xgb_test = np.zeros_like(observed_test, dtype=float)
        xgb_rounds = np.zeros(len(MERGESEQ_TARGETS), dtype=int)
        xgb_calibrators = []
        for target_index, target in enumerate(MERGESEQ_TARGETS):
            inner_matrix = xgb.DMatrix(
                inner_train_pcs,
                label=labels[inner_train_indices, target_index],
            )
            validation_matrix = xgb.DMatrix(
                inner_validation_pcs,
                label=observed_validation[:, target_index],
            )
            stopping_model = xgb.train(
                xgb_parameters,
                inner_matrix,
                num_boost_round=xgb_max_rounds,
                evals=[(validation_matrix, "validation")],
                early_stopping_rounds=xgb_early_stopping_rounds,
                verbose_eval=False,
            )
            rounds = int(stopping_model.best_iteration) + 1
            xgb_rounds[target_index] = rounds
            validation_raw = stopping_model.predict(
                validation_matrix, iteration_range=(0, rounds)
            )
            calibrator = fit_binary_calibrator(
                observed_validation[:, target_index], validation_raw
            )
            xgb_calibrators.append(calibrator)
            xgb_validation[:, target_index] = apply_binary_calibrator(
                calibrator, validation_raw
            )
            outer_matrix = xgb.DMatrix(
                outer_train_pcs,
                label=labels[outer_train_indices, target_index],
            )
            final_model = xgb.train(
                xgb_parameters,
                outer_matrix,
                num_boost_round=rounds,
                verbose_eval=False,
            )
            test_raw = final_model.predict(xgb.DMatrix(outer_test_pcs))
            xgb_test[:, target_index] = apply_binary_calibrator(
                calibrator, test_raw
            )
        thresholds = thresholds_for(observed_validation, xgb_validation)
        slopes, intercepts = calibrator_metadata(xgb_calibrators)
        fold_model_outputs.append(("calibrated_xgboost", xgb_test, thresholds))
        elapsed = perf_counter() - start
        for index, target in enumerate(MERGESEQ_TARGETS):
            fold_diagnostics.append(
                {
                    "candidate_id": "calibrated_xgboost",
                    "outer_fold": outer_fold,
                    "inner_validation_fold": inner_validation_fold,
                    "target": target,
                    "threshold": thresholds[index],
                    "calibration_slope": slopes[index],
                    "calibration_intercept": intercepts[index],
                    "selected_rounds": xgb_rounds[index],
                    "fit_seconds": elapsed,
                }
            )

        base = pd.DataFrame(
            {
                "cell_id": data.cells[outer_test_indices],
                "sample": data.metadata.iloc[outer_test_indices]["sample"]
                .astype(str)
                .to_numpy(),
                "fold": int(outer_fold),
            }
        )
        fold_predictions = []
        for candidate_id, probability, thresholds in fold_model_outputs:
            decisions = probability >= thresholds[None, :]
            frame = base.copy()
            frame["candidate_id"] = candidate_id
            for target_index, target in enumerate(MERGESEQ_TARGETS):
                frame[f"true_{target}"] = observed_test[:, target_index]
                frame[f"prob_{target}"] = probability[:, target_index]
                frame[f"pred_{target}"] = decisions[:, target_index].astype(np.int8)
            fold_predictions.append(_annotate_projectome_predictions(frame))
        fold_prediction_frame = pd.concat(fold_predictions, ignore_index=True)
        diagnostics = pd.DataFrame.from_records(fold_diagnostics)
        hvg_rankings = pd.concat(
            [
                pd.DataFrame(
                    {
                        "outer_fold": outer_fold,
                        "fit_scope": scope,
                        "hvg_rank": np.arange(1, len(ranking) + 1),
                        "feature": data.features[ranking].to_numpy(),
                    }
                )
                for scope, ranking in (
                    ("inner_training", inner_ranking),
                    ("outer_training", outer_ranking),
                )
            ],
            ignore_index=True,
        )
        pca_diagnostics = pd.DataFrame(
            {
                "outer_fold": outer_fold,
                "component": np.arange(1, n_pcs + 1),
                "explained_variance_ratio": outer_pca.explained_variance_ratio_,
                "cumulative_explained_variance": np.cumsum(
                    outer_pca.explained_variance_ratio_
                ),
            }
        )
        if fold_root is not None:
            fold_root.mkdir(parents=True, exist_ok=True)
            fold_prediction_frame.to_csv(
                checkpoint_paths["predictions"], index=False, compression="gzip"
            )
            diagnostics.to_csv(checkpoint_paths["training_diagnostics"], index=False)
            hvg_rankings.to_csv(
                checkpoint_paths["hvg_rankings"], index=False, compression="gzip"
            )
            pca_diagnostics.to_csv(checkpoint_paths["pca_diagnostics"], index=False)
        prediction_frames.append(fold_prediction_frame)
        diagnostic_frames.append(diagnostics)
        hvg_frames.append(hvg_rankings)
        pca_frames.append(pca_diagnostics)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    specs = [
        {
            "candidate_id": candidate_id,
            "family": family,
            "source_gene_count": int(n_hvgs),
            "feature_count": int(n_pcs),
        }
        for candidate_id, family in model_specs
    ]
    target_frames = []
    projectome_frames = []
    leaderboard_frames = []
    output_predictions = []
    for spec in specs:
        candidate_predictions = predictions.loc[
            predictions["candidate_id"].eq(spec["candidate_id"])
        ].copy()
        for name in ("family", "source_gene_count", "feature_count"):
            candidate_predictions[name] = spec[name]
        summary = _summarize_mergeseq_oof_candidate(
            data, candidate_predictions, spec
        )
        target_frames.append(summary["oof_target_metrics"])
        projectome_frames.append(summary["oof_projectome_metrics"])
        leaderboard_frames.append(summary["leaderboard"])
        output_predictions.append(candidate_predictions)

    parameters = pd.DataFrame.from_records(
        {"parameter": key, "value": value}
        for key, value in run_config.items()
    )
    leaderboard = pd.concat(leaderboard_frames, ignore_index=True).sort_values(
        "macro_average_precision", ascending=False
    )
    return {
        "candidate_specs": pd.DataFrame.from_records(specs),
        "predictions": pd.concat(output_predictions, ignore_index=True),
        "oof_target_metrics": pd.concat(target_frames, ignore_index=True),
        "oof_projectome_metrics": pd.concat(projectome_frames, ignore_index=True),
        "leaderboard": leaderboard.reset_index(drop=True),
        "training_diagnostics": pd.concat(diagnostic_frames, ignore_index=True),
        "hvg_rankings": pd.concat(hvg_frames, ignore_index=True),
        "pca_diagnostics": pd.concat(pca_frames, ignore_index=True),
        "parameters": parameters,
    }


def run_mergeseq_targeted_xgb_investigation(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
    *,
    max_rounds: int = 2000,
    early_stopping_rounds: int = 50,
    learning_rate: float = 0.05,
    max_depths: Sequence[int] = (1, 2, 3),
    min_child_weights: Sequence[float] = (5, 20),
    weight_modes: Sequence[str] = ("unweighted", "sqrt_imbalance"),
    threshold_beta: float = 0.5,
    scale_factor: float = 50_000,
    nthread: int = 5,
    random_state: int = 42,
    checkpoint_dir: str | Path | None = None,
    progress: bool = True,
) -> dict[str, pd.DataFrame]:
    """Run nested, target-specific LH/BLA XGBoost experiments."""

    from importlib.metadata import version
    from time import perf_counter

    import xgboost as xgb
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        f1_score,
        log_loss,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.preprocessing import StandardScaler

    representation_specs = {
        "LH": (
            ("pc100", "pca", 100),
            ("pc200", "pca", 200),
            ("direct_hvg200", "direct_hvg", 200),
            ("direct_hvg500", "direct_hvg", 500),
        ),
        "BLA": (
            ("pc50", "pca", 50),
            ("direct_hvg500", "direct_hvg", 500),
            ("direct_hvg1000", "direct_hvg", 1000),
        ),
    }
    if any(target not in data.labels for target in representation_specs):
        raise KeyError("The MERGE-seq labels must contain LH and BLA")
    if max_rounds < 1 or early_stopping_rounds < 1:
        raise ValueError("Boosting round limits must be positive")
    if learning_rate <= 0 or threshold_beta <= 0:
        raise ValueError("learning_rate and threshold_beta must be positive")
    if not max_depths or any(int(value) < 1 for value in max_depths):
        raise ValueError("max_depths must contain positive integers")
    if not min_child_weights or any(float(value) <= 0 for value in min_child_weights):
        raise ValueError("min_child_weights must be positive")
    allowed_weights = {"unweighted", "sqrt_imbalance"}
    if not weight_modes or not set(weight_modes).issubset(allowed_weights):
        raise ValueError(f"weight_modes must be drawn from {sorted(allowed_weights)}")

    manifest = _align_mergeseq_fold_manifest(data, fold_manifest)
    fold_values = manifest["fold"].to_numpy(dtype=int)
    folds = sorted(np.unique(fold_values))
    if len(folds) != 5:
        raise ValueError("Expected exactly five locked outer folds")
    sample_values = data.metadata["sample"].astype(str).to_numpy()
    samples = sorted(pd.unique(sample_values))
    if len(samples) < 3:
        raise ValueError("Leave-one-sample-out requires at least three samples")
    label_values = data.labels.loc[:, ["LH", "BLA"]].to_numpy(dtype=np.int8)
    target_index = {"LH": 0, "BLA": 1}
    normalized = log_normalize_sparse(data.counts, scale_factor=scale_factor).astype(
        np.float32
    )

    covariates = pd.get_dummies(
        data.metadata[["sample", "cluster"]].astype(str),
        prefix=["sample", "cluster"],
        dtype=np.float32,
    )
    covariate_values = covariates.to_numpy(dtype=np.float32)
    covariate_names = [f"meta_{column}" for column in covariates.columns]

    split_specs = []
    for position, outer_fold in enumerate(folds):
        inner_validation_fold = folds[(position + 1) % len(folds)]
        split_specs.append(
            {
                "evaluation_scheme": "pooled_cv",
                "outer_split": f"fold_{outer_fold}",
                "outer_test": np.flatnonzero(fold_values == outer_fold),
                "outer_train": np.flatnonzero(fold_values != outer_fold),
                "inner_validation": np.flatnonzero(
                    fold_values == inner_validation_fold
                ),
                "inner_train": np.flatnonzero(
                    (fold_values != outer_fold)
                    & (fold_values != inner_validation_fold)
                ),
                "outer_fold": int(outer_fold),
                "inner_validation_id": f"fold_{inner_validation_fold}",
                "held_out_sample": None,
            }
        )
    for position, held_out_sample in enumerate(samples):
        inner_validation_sample = samples[(position + 1) % len(samples)]
        split_specs.append(
            {
                "evaluation_scheme": "leave_one_sample_out",
                "outer_split": held_out_sample,
                "outer_test": np.flatnonzero(sample_values == held_out_sample),
                "outer_train": np.flatnonzero(sample_values != held_out_sample),
                "inner_validation": np.flatnonzero(
                    sample_values == inner_validation_sample
                ),
                "inner_train": np.flatnonzero(
                    (sample_values != held_out_sample)
                    & (sample_values != inner_validation_sample)
                ),
                "outer_fold": None,
                "inner_validation_id": inner_validation_sample,
                "held_out_sample": held_out_sample,
            }
        )

    run_config = {
        "representations": {
            target: [list(spec) for spec in specs]
            for target, specs in representation_specs.items()
        },
        "max_rounds": int(max_rounds),
        "early_stopping_rounds": int(early_stopping_rounds),
        "learning_rate": float(learning_rate),
        "max_depths": list(map(int, max_depths)),
        "min_child_weights": list(map(float, min_child_weights)),
        "weight_modes": list(weight_modes),
        "threshold_beta": float(threshold_beta),
        "scale_factor": float(scale_factor),
        "nthread": int(nthread),
        "random_state": int(random_state),
        "covariates": list(covariates.columns),
        "loso_inner_validation": "next_sample_cyclically",
        "xgboost_version": version("xgboost"),
    }
    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if checkpoint_root is not None:
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        config_path = checkpoint_root / "run_config.json"
        if config_path.is_file():
            if json.loads(config_path.read_text()) != run_config:
                raise ValueError("Existing targeted-XGBoost checkpoints use another configuration")
        else:
            config_path.write_text(json.dumps(run_config, indent=2, sort_keys=True))

    def scale_positive_weight(outcome: np.ndarray, mode: str) -> float:
        positive = int(np.sum(outcome))
        negative = int(len(outcome) - positive)
        if positive == 0 or negative == 0:
            raise ValueError("Every training split must contain both outcome classes")
        return 1.0 if mode == "unweighted" else float(np.sqrt(negative / positive))

    def fit_calibrator(
        observed: np.ndarray, probability: np.ndarray
    ) -> LogisticRegression:
        clipped = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, tol=1e-8)
        model.fit(logits, observed)
        return model

    def calibrated_probability(
        calibrator: LogisticRegression, probability: np.ndarray
    ) -> np.ndarray:
        clipped = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        return calibrator.predict_proba(logits)[:, 1]

    def choose_threshold(observed: np.ndarray, probability: np.ndarray) -> float:
        precision, recall, thresholds = precision_recall_curve(observed, probability)
        if not len(thresholds):
            return 0.5
        beta_squared = threshold_beta**2
        numerator = (1 + beta_squared) * precision[:-1] * recall[:-1]
        denominator = beta_squared * precision[:-1] + recall[:-1]
        scores = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0,
        )
        best = np.flatnonzero(np.isclose(scores, np.nanmax(scores)))
        return float(thresholds[best[-1]])

    prediction_frames = []
    score_frames = []
    selected_frames = []
    importance_frames = []
    hvg_frames = []
    split_iterator: Iterable[dict[str, Any]] = split_specs
    if progress:
        from tqdm.auto import tqdm

        split_iterator = tqdm(split_specs, desc="Targeted LH/BLA XGBoost splits")

    for split_number, split in enumerate(split_iterator):
        split_root = (
            checkpoint_root
            / split["evaluation_scheme"]
            / split["outer_split"]
            if checkpoint_root is not None
            else None
        )
        target_paths = {
            target: (
                {
                    "predictions": split_root / target / "predictions.csv",
                    "selection_scores": split_root / target / "selection_scores.csv",
                    "selected_model": split_root / target / "selected_model.csv",
                    "feature_importance": split_root / target / "feature_importance.csv",
                    "hvg_rankings": split_root / target / "hvg_rankings.csv.gz",
                }
                if split_root is not None
                else {}
            )
            for target in representation_specs
        }
        if target_paths and all(
            paths and all(path.is_file() for path in paths.values())
            for paths in target_paths.values()
        ):
            for paths in target_paths.values():
                prediction_frames.append(pd.read_csv(paths["predictions"]))
                score_frames.append(pd.read_csv(paths["selection_scores"]))
                selected_frames.append(pd.read_csv(paths["selected_model"]))
                importance_frames.append(pd.read_csv(paths["feature_importance"]))
                hvg_frames.append(pd.read_csv(paths["hvg_rankings"]))
            continue

        inner_train_indices = split["inner_train"]
        inner_validation_indices = split["inner_validation"]
        outer_train_indices = split["outer_train"]
        outer_test_indices = split["outer_test"]
        for name, indices in (
            ("inner training", inner_train_indices),
            ("inner validation", inner_validation_indices),
            ("outer training", outer_train_indices),
            ("outer test", outer_test_indices),
        ):
            if not len(indices):
                raise ValueError(f"{name} is empty for {split['outer_split']}")

        inner_ranking = rank_seurat_v3_hvgs(data.counts[inner_train_indices])[:2000]
        outer_ranking = rank_seurat_v3_hvgs(data.counts[outer_train_indices])[:2000]

        inner_scaler = StandardScaler(copy=False)
        inner_train_scaled = inner_scaler.fit_transform(
            normalized[inner_train_indices][:, inner_ranking].toarray()
        ).astype(np.float32, copy=False)
        inner_validation_scaled = inner_scaler.transform(
            normalized[inner_validation_indices][:, inner_ranking].toarray()
        ).astype(np.float32, copy=False)
        inner_pca = PCA(
            n_components=200,
            svd_solver="randomized",
            random_state=random_state + split_number * 10,
        )
        inner_train_pcs = inner_pca.fit_transform(inner_train_scaled).astype(
            np.float32, copy=False
        )
        inner_validation_pcs = inner_pca.transform(inner_validation_scaled).astype(
            np.float32, copy=False
        )
        del inner_train_scaled, inner_validation_scaled

        outer_scaler = StandardScaler(copy=False)
        outer_train_scaled = outer_scaler.fit_transform(
            normalized[outer_train_indices][:, outer_ranking].toarray()
        ).astype(np.float32, copy=False)
        outer_test_scaled = outer_scaler.transform(
            normalized[outer_test_indices][:, outer_ranking].toarray()
        ).astype(np.float32, copy=False)
        outer_pca = PCA(
            n_components=200,
            svd_solver="randomized",
            random_state=random_state + split_number * 10 + 1,
        )
        outer_train_pcs = outer_pca.fit_transform(outer_train_scaled).astype(
            np.float32, copy=False
        )
        outer_test_pcs = outer_pca.transform(outer_test_scaled).astype(
            np.float32, copy=False
        )
        del outer_train_scaled, outer_test_scaled

        def representation_arrays(
            scope: str, family: str, feature_count: int
        ) -> tuple[np.ndarray, np.ndarray, list[str]]:
            if scope == "inner":
                train_indices = inner_train_indices
                test_indices = inner_validation_indices
                ranking = inner_ranking
                train_pcs = inner_train_pcs
                test_pcs = inner_validation_pcs
            else:
                train_indices = outer_train_indices
                test_indices = outer_test_indices
                ranking = outer_ranking
                train_pcs = outer_train_pcs
                test_pcs = outer_test_pcs
            if family == "pca":
                train_expression = train_pcs[:, :feature_count]
                test_expression = test_pcs[:, :feature_count]
                names = [f"PC{index}" for index in range(1, feature_count + 1)]
            else:
                selected = ranking[:feature_count]
                train_expression = normalized[train_indices][:, selected].toarray().astype(
                    np.float32, copy=False
                )
                test_expression = normalized[test_indices][:, selected].toarray().astype(
                    np.float32, copy=False
                )
                names = data.features[selected].astype(str).tolist()
            train = np.column_stack(
                [train_expression, covariate_values[train_indices]]
            ).astype(np.float32, copy=False)
            test = np.column_stack(
                [test_expression, covariate_values[test_indices]]
            ).astype(np.float32, copy=False)
            return train, test, names + covariate_names

        split_hvgs = pd.concat(
            [
                pd.DataFrame(
                    {
                        "evaluation_scheme": split["evaluation_scheme"],
                        "outer_split": split["outer_split"],
                        "fit_scope": scope,
                        "hvg_rank": np.arange(1, len(ranking) + 1),
                        "feature": data.features[ranking].to_numpy(),
                    }
                )
                for scope, ranking in (
                    ("inner_training", inner_ranking),
                    ("outer_training", outer_ranking),
                )
            ],
            ignore_index=True,
        )

        for target, target_representations in representation_specs.items():
            paths = target_paths[target]
            if paths and all(path.is_file() for path in paths.values()):
                prediction_frames.append(pd.read_csv(paths["predictions"]))
                score_frames.append(pd.read_csv(paths["selection_scores"]))
                selected_frames.append(pd.read_csv(paths["selected_model"]))
                importance_frames.append(pd.read_csv(paths["feature_importance"]))
                hvg_frames.append(pd.read_csv(paths["hvg_rankings"]))
                continue

            target_position = target_index[target]
            inner_outcome = label_values[inner_train_indices, target_position]
            validation_outcome = label_values[
                inner_validation_indices, target_position
            ]
            outer_outcome = label_values[outer_train_indices, target_position]
            test_outcome = label_values[outer_test_indices, target_position]
            selection_rows = []
            validation_predictions: dict[str, np.ndarray] = {}
            start = perf_counter()

            for representation, family, feature_count in target_representations:
                train_features, validation_features, feature_names = (
                    representation_arrays("inner", family, feature_count)
                )
                for depth in max_depths:
                    for min_child_weight in min_child_weights:
                        for weight_mode in weight_modes:
                            weight = scale_positive_weight(
                                inner_outcome, weight_mode
                            )
                            candidate_id = (
                                f"{representation}_depth{int(depth)}_"
                                f"child{float(min_child_weight):g}_{weight_mode}"
                            )
                            parameters = {
                                "objective": "binary:logistic",
                                "tree_method": "hist",
                                "max_depth": int(depth),
                                "learning_rate": float(learning_rate),
                                "min_child_weight": float(min_child_weight),
                                "subsample": 0.8,
                                "colsample_bytree": 0.8,
                                "reg_lambda": 5.0,
                                "reg_alpha": 0.0,
                                "scale_pos_weight": weight,
                                "eval_metric": "aucpr",
                                "nthread": int(nthread),
                                "verbosity": 0,
                                "seed": int(
                                    random_state
                                    + split_number * 1000
                                    + target_position * 100
                                ),
                            }
                            training_matrix = xgb.DMatrix(
                                train_features,
                                label=inner_outcome,
                                feature_names=feature_names,
                            )
                            validation_matrix = xgb.DMatrix(
                                validation_features,
                                label=validation_outcome,
                                feature_names=feature_names,
                            )
                            model = xgb.train(
                                parameters,
                                training_matrix,
                                num_boost_round=max_rounds,
                                evals=[(validation_matrix, "validation")],
                                early_stopping_rounds=early_stopping_rounds,
                                maximize=True,
                                verbose_eval=False,
                            )
                            rounds = int(model.best_iteration) + 1
                            probability = model.predict(
                                validation_matrix, iteration_range=(0, rounds)
                            )
                            validation_predictions[candidate_id] = probability
                            selection_rows.append(
                                {
                                    "evaluation_scheme": split[
                                        "evaluation_scheme"
                                    ],
                                    "outer_split": split["outer_split"],
                                    "inner_validation_id": split[
                                        "inner_validation_id"
                                    ],
                                    "target": target,
                                    "candidate_id": candidate_id,
                                    "representation": representation,
                                    "family": family,
                                    "expression_feature_count": feature_count,
                                    "metadata_feature_count": len(
                                        covariate_names
                                    ),
                                    "max_depth": int(depth),
                                    "min_child_weight": float(
                                        min_child_weight
                                    ),
                                    "weight_mode": weight_mode,
                                    "scale_pos_weight": weight,
                                    "selected_rounds": rounds,
                                    "inner_average_precision": average_precision_score(
                                        validation_outcome, probability
                                    ),
                                    "inner_roc_auc": roc_auc_score(
                                        validation_outcome, probability
                                    ),
                                    "inner_log_loss": log_loss(
                                        validation_outcome,
                                        np.clip(probability, 1e-6, 1 - 1e-6),
                                    ),
                                }
                            )
                del train_features, validation_features

            selection_scores = pd.DataFrame.from_records(selection_rows)
            best = selection_scores.sort_values(
                [
                    "inner_average_precision",
                    "inner_log_loss",
                    "expression_feature_count",
                    "max_depth",
                    "min_child_weight",
                ],
                ascending=[False, True, True, True, False],
            ).iloc[0]
            validation_raw = validation_predictions[best["candidate_id"]]
            calibrator = fit_calibrator(validation_outcome, validation_raw)
            validation_probability = calibrated_probability(
                calibrator, validation_raw
            )
            threshold = choose_threshold(
                validation_outcome, validation_probability
            )

            outer_train_features, test_features, outer_feature_names = (
                representation_arrays(
                    "outer",
                    str(best["family"]),
                    int(best["expression_feature_count"]),
                )
            )
            final_weight = scale_positive_weight(
                outer_outcome, str(best["weight_mode"])
            )
            final_parameters = {
                "objective": "binary:logistic",
                "tree_method": "hist",
                "max_depth": int(best["max_depth"]),
                "learning_rate": float(learning_rate),
                "min_child_weight": float(best["min_child_weight"]),
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 5.0,
                "reg_alpha": 0.0,
                "scale_pos_weight": final_weight,
                "eval_metric": "aucpr",
                "nthread": int(nthread),
                "verbosity": 0,
                "seed": int(
                    random_state + split_number * 1000 + target_position * 100
                ),
            }
            final_model = xgb.train(
                final_parameters,
                xgb.DMatrix(
                    outer_train_features,
                    label=outer_outcome,
                    feature_names=outer_feature_names,
                ),
                num_boost_round=int(best["selected_rounds"]),
                verbose_eval=False,
            )
            test_raw = final_model.predict(
                xgb.DMatrix(test_features, feature_names=outer_feature_names)
            )
            test_probability = calibrated_probability(calibrator, test_raw)
            test_decision = test_probability >= threshold
            elapsed = perf_counter() - start

            predictions = pd.DataFrame(
                {
                    "cell_id": data.cells[outer_test_indices],
                    "sample": sample_values[outer_test_indices],
                    "evaluation_scheme": split["evaluation_scheme"],
                    "outer_split": split["outer_split"],
                    "target": target,
                    "true": test_outcome,
                    "probability": test_probability,
                    "predicted": test_decision.astype(np.int8),
                }
            )
            selected_model = pd.DataFrame.from_records(
                [
                    {
                        **best.to_dict(),
                        "outer_scale_pos_weight": final_weight,
                        "threshold": threshold,
                        "calibration_slope": float(calibrator.coef_[0, 0]),
                        "calibration_intercept": float(
                            calibrator.intercept_[0]
                        ),
                        "fit_seconds": elapsed,
                    }
                ]
            )
            gains = final_model.get_score(importance_type="gain")
            importance = pd.DataFrame.from_records(
                [
                    {
                        "evaluation_scheme": split["evaluation_scheme"],
                        "outer_split": split["outer_split"],
                        "target": target,
                        "candidate_id": best["candidate_id"],
                        "feature": feature,
                        "gain": value,
                    }
                    for feature, value in gains.items()
                ]
            )
            target_hvgs = split_hvgs.copy()
            target_hvgs.insert(2, "target", target)

            if paths:
                paths["predictions"].parent.mkdir(parents=True, exist_ok=True)
                predictions.to_csv(paths["predictions"], index=False)
                selection_scores.to_csv(paths["selection_scores"], index=False)
                selected_model.to_csv(paths["selected_model"], index=False)
                importance.to_csv(paths["feature_importance"], index=False)
                target_hvgs.to_csv(
                    paths["hvg_rankings"], index=False, compression="gzip"
                )
            prediction_frames.append(predictions)
            score_frames.append(selection_scores)
            selected_frames.append(selected_model)
            importance_frames.append(importance)
            hvg_frames.append(target_hvgs)

    predictions = pd.concat(prediction_frames, ignore_index=True)

    def metric_row(frame: pd.DataFrame, scope: str) -> dict[str, Any]:
        observed = frame["true"].to_numpy(dtype=np.int8)
        probability = frame["probability"].to_numpy(dtype=float)
        predicted = frame["predicted"].to_numpy(dtype=np.int8)
        return {
            "evaluation_scheme": frame["evaluation_scheme"].iloc[0],
            "scope": scope,
            "target": frame["target"].iloc[0],
            "cells": len(frame),
            "positive": int(observed.sum()),
            "prevalence": float(observed.mean()),
            "average_precision": average_precision_score(observed, probability),
            "average_precision_lift": average_precision_score(
                observed, probability
            )
            / observed.mean(),
            "roc_auc": roc_auc_score(observed, probability),
            "brier_score": brier_score_loss(observed, probability),
            "precision": precision_score(observed, predicted, zero_division=0),
            "recall": recall_score(observed, predicted, zero_division=0),
            "f1": f1_score(observed, predicted, zero_division=0),
            "predicted_positive": int(predicted.sum()),
        }

    metric_rows = []
    for (scheme, target), frame in predictions.groupby(
        ["evaluation_scheme", "target"], observed=True
    ):
        metric_rows.append(metric_row(frame, "all_outer_predictions"))
        for outer_split, split_frame in frame.groupby("outer_split", observed=True):
            metric_rows.append(metric_row(split_frame, str(outer_split)))

    return {
        "predictions": predictions,
        "metrics": pd.DataFrame.from_records(metric_rows),
        "selection_scores": pd.concat(score_frames, ignore_index=True),
        "selected_models": pd.concat(selected_frames, ignore_index=True),
        "feature_importance": pd.concat(importance_frames, ignore_index=True),
        "hvg_rankings": pd.concat(hvg_frames, ignore_index=True),
        "parameters": pd.DataFrame.from_records(
            {"parameter": key, "value": json.dumps(value) if isinstance(value, (dict, list)) else value}
            for key, value in run_config.items()
        ),
    }


def run_mergeseq_multitask_mlp(
    data: MergeSeqExpressionData,
    fold_manifest: pd.DataFrame,
    *,
    n_hvgs: int = 2000,
    n_pcs: int = 200,
    hidden_sizes: Sequence[int] = (64, 32),
    dropout: float = 0.2,
    weight_decay: float = 1e-3,
    learning_rate: float = 1e-3,
    batch_size: int = 128,
    max_epochs: int = 200,
    early_stopping_patience: int = 15,
    minimum_delta: float = 1e-4,
    cardinality_loss_weight: float = 0.5,
    scale_factor: float = 50_000,
    random_state: int = 42,
    checkpoint_dir: str | Path | None = None,
    progress: bool = True,
) -> dict[str, pd.DataFrame]:
    """Evaluate a shared-trunk hurdle and cardinality neural network."""

    import copy
    import random
    from importlib.metadata import version
    from time import perf_counter

    import torch
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from torch import nn

    hidden_sizes = tuple(map(int, hidden_sizes))
    if not hidden_sizes or min(hidden_sizes) < 1:
        raise ValueError("hidden_sizes must contain positive integers")
    if n_hvgs < n_pcs or n_pcs < 1:
        raise ValueError("Require n_hvgs >= n_pcs >= 1")
    if n_hvgs > data.counts.shape[1]:
        raise ValueError("n_hvgs exceeds the measured gene count")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must lie in [0, 1)")

    manifest = _align_mergeseq_fold_manifest(data, fold_manifest)
    fold_values = manifest["fold"].to_numpy(dtype=int)
    folds = sorted(np.unique(fold_values))
    if len(folds) != 5:
        raise ValueError("Expected exactly five locked outer folds")
    labels = data.labels.loc[:, MERGESEQ_TARGETS].to_numpy(dtype=np.float32)
    normalized = log_normalize_sparse(data.counts, scale_factor=scale_factor).astype(
        np.float32
    )

    class MultiHeadProjectionNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[nn.Module] = []
            input_size = n_pcs
            for output_size in hidden_sizes:
                layers.extend(
                    [
                        nn.Linear(input_size, output_size),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                    ]
                )
                input_size = output_size
            self.trunk = nn.Sequential(*layers)
            self.any_head = nn.Linear(input_size, 1)
            self.target_head = nn.Linear(input_size, len(MERGESEQ_TARGETS))
            self.cardinality_head = nn.Linear(input_size, len(MERGESEQ_TARGETS) + 1)

        def forward(
            self, features: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            shared = self.trunk(features)
            return (
                self.any_head(shared).squeeze(1),
                self.target_head(shared),
                self.cardinality_head(shared),
            )

    def seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    any_loss_function = nn.BCEWithLogitsLoss()
    target_loss_function = nn.BCEWithLogitsLoss()
    cardinality_loss_function = nn.CrossEntropyLoss()

    def compute_loss(
        outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        outcomes: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[float, float, float]]:
        any_logits, target_logits, cardinality_logits = outputs
        cardinality = outcomes.sum(dim=1).long()
        any_outcome = cardinality.gt(0).float()
        any_loss = any_loss_function(any_logits, any_outcome)
        positive_cells = cardinality.gt(0)
        if positive_cells.any():
            target_loss = target_loss_function(
                target_logits[positive_cells], outcomes[positive_cells]
            )
        else:
            target_loss = target_logits.sum() * 0
        cardinality_loss = cardinality_loss_function(
            cardinality_logits, cardinality
        )
        total = any_loss + target_loss + cardinality_loss_weight * cardinality_loss
        components = (
            float(any_loss.detach()),
            float(target_loss.detach()),
            float(cardinality_loss.detach()),
        )
        return total, components

    def fit_epochs(
        features: np.ndarray,
        outcomes: np.ndarray,
        *,
        epochs: int,
        seed: int,
    ) -> tuple[MultiHeadProjectionNet, float]:
        seed_everything(seed)
        model = MultiHeadProjectionNet()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        feature_tensor = torch.from_numpy(features.astype(np.float32, copy=False))
        outcome_tensor = torch.from_numpy(outcomes.astype(np.float32, copy=False))
        model.train()
        final_loss = np.nan
        for _ in range(epochs):
            order = torch.randperm(len(feature_tensor))
            epoch_loss = 0.0
            for start in range(0, len(order), batch_size):
                positions = order[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss, _ = compute_loss(
                    model(feature_tensor[positions]), outcome_tensor[positions]
                )
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach()) * len(positions)
            final_loss = epoch_loss / len(feature_tensor)
        return model, float(final_loss)

    def select_epoch_count(
        train_features: np.ndarray,
        train_outcomes: np.ndarray,
        validation_features: np.ndarray,
        validation_outcomes: np.ndarray,
        *,
        seed: int,
    ) -> tuple[int, float, tuple[float, float, float]]:
        seed_everything(seed)
        model = MultiHeadProjectionNet()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        train_x = torch.from_numpy(train_features.astype(np.float32, copy=False))
        train_y = torch.from_numpy(train_outcomes.astype(np.float32, copy=False))
        validation_x = torch.from_numpy(
            validation_features.astype(np.float32, copy=False)
        )
        validation_y = torch.from_numpy(
            validation_outcomes.astype(np.float32, copy=False)
        )
        best_epoch = 1
        best_loss = np.inf
        best_components = (np.nan, np.nan, np.nan)
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            order = torch.randperm(len(train_x))
            for start in range(0, len(order), batch_size):
                positions = order[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss, _ = compute_loss(model(train_x[positions]), train_y[positions])
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                validation_loss, components = compute_loss(
                    model(validation_x), validation_y
                )
            validation_value = float(validation_loss)
            if validation_value < best_loss - minimum_delta:
                best_loss = validation_value
                best_epoch = epoch
                best_components = components
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= early_stopping_patience:
                    break
        model.load_state_dict(best_state)
        return best_epoch, float(best_loss), best_components

    def predict(
        model: MultiHeadProjectionNet, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        model.eval()
        with torch.no_grad():
            any_logits, target_logits, cardinality_logits = model(
                torch.from_numpy(features.astype(np.float32, copy=False))
            )
            any_probability = torch.sigmoid(any_logits).numpy()
            conditional_probability = torch.sigmoid(target_logits).numpy()
            cardinality_probability = torch.softmax(
                cardinality_logits, dim=1
            ).numpy()
        target_probability = any_probability[:, None] * conditional_probability
        predicted_cardinality = cardinality_probability.argmax(axis=1)
        return target_probability, any_probability, predicted_cardinality

    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    run_config = {
        "n_hvgs": int(n_hvgs),
        "n_pcs": int(n_pcs),
        "hidden_sizes": list(hidden_sizes),
        "dropout": float(dropout),
        "weight_decay": float(weight_decay),
        "learning_rate": float(learning_rate),
        "batch_size": int(batch_size),
        "max_epochs": int(max_epochs),
        "early_stopping_patience": int(early_stopping_patience),
        "minimum_delta": float(minimum_delta),
        "cardinality_loss_weight": float(cardinality_loss_weight),
        "scale_factor": float(scale_factor),
        "random_state": int(random_state),
        "torch_version": version("torch"),
    }
    if checkpoint_root is not None:
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        config_path = checkpoint_root / "run_config.json"
        if config_path.is_file():
            if json.loads(config_path.read_text()) != run_config:
                raise ValueError("Existing neural-network checkpoints use another configuration")
        else:
            config_path.write_text(json.dumps(run_config, indent=2, sort_keys=True))

    prediction_frames = []
    diagnostic_frames = []
    hvg_frames = []
    pca_frames = []
    fold_iterator: Iterable[int] = folds
    if progress:
        from tqdm.auto import tqdm

        fold_iterator = tqdm(folds, desc="Multi-head neural network outer folds")

    for fold_position, outer_fold in enumerate(fold_iterator):
        fold_root = (
            checkpoint_root / f"outer_fold_{outer_fold}"
            if checkpoint_root is not None
            else None
        )
        checkpoint_paths = (
            {
                "predictions": fold_root / "predictions.csv.gz",
                "training_diagnostics": fold_root / "training_diagnostics.csv",
                "hvg_rankings": fold_root / "hvg_rankings.csv.gz",
                "pca_diagnostics": fold_root / "pca_diagnostics.csv",
            }
            if fold_root is not None
            else {}
        )
        if checkpoint_paths and all(path.is_file() for path in checkpoint_paths.values()):
            prediction_frames.append(pd.read_csv(checkpoint_paths["predictions"]))
            diagnostic_frames.append(
                pd.read_csv(checkpoint_paths["training_diagnostics"])
            )
            hvg_frames.append(pd.read_csv(checkpoint_paths["hvg_rankings"]))
            pca_frames.append(pd.read_csv(checkpoint_paths["pca_diagnostics"]))
            continue

        inner_validation_fold = folds[(fold_position + 1) % len(folds)]
        outer_test_indices = np.flatnonzero(fold_values == outer_fold)
        outer_train_indices = np.flatnonzero(fold_values != outer_fold)
        inner_validation_indices = np.flatnonzero(
            fold_values == inner_validation_fold
        )
        inner_train_indices = np.flatnonzero(
            (fold_values != outer_fold) & (fold_values != inner_validation_fold)
        )

        inner_ranking = rank_seurat_v3_hvgs(data.counts[inner_train_indices])[
            :n_hvgs
        ]
        inner_scaler = StandardScaler(copy=False)
        inner_train = inner_scaler.fit_transform(
            normalized[inner_train_indices][:, inner_ranking].toarray()
        ).astype(np.float32, copy=False)
        inner_validation = inner_scaler.transform(
            normalized[inner_validation_indices][:, inner_ranking].toarray()
        ).astype(np.float32, copy=False)
        inner_pca = PCA(
            n_components=n_pcs,
            svd_solver="randomized",
            random_state=random_state + outer_fold * 100,
        )
        inner_train_pcs = inner_pca.fit_transform(inner_train).astype(
            np.float32, copy=False
        )
        inner_validation_pcs = inner_pca.transform(inner_validation).astype(
            np.float32, copy=False
        )
        seed = int(random_state + int(outer_fold))
        start = perf_counter()
        best_epoch, validation_loss, validation_components = select_epoch_count(
            inner_train_pcs,
            labels[inner_train_indices],
            inner_validation_pcs,
            labels[inner_validation_indices],
            seed=seed,
        )
        selection_seconds = perf_counter() - start

        outer_ranking = rank_seurat_v3_hvgs(data.counts[outer_train_indices])[
            :n_hvgs
        ]
        outer_scaler = StandardScaler(copy=False)
        outer_train = outer_scaler.fit_transform(
            normalized[outer_train_indices][:, outer_ranking].toarray()
        ).astype(np.float32, copy=False)
        outer_test = outer_scaler.transform(
            normalized[outer_test_indices][:, outer_ranking].toarray()
        ).astype(np.float32, copy=False)
        outer_pca = PCA(
            n_components=n_pcs,
            svd_solver="randomized",
            random_state=random_state + outer_fold * 100 + 1,
        )
        outer_train_pcs = outer_pca.fit_transform(outer_train).astype(
            np.float32, copy=False
        )
        outer_test_pcs = outer_pca.transform(outer_test).astype(
            np.float32, copy=False
        )
        start = perf_counter()
        model, final_train_loss = fit_epochs(
            outer_train_pcs,
            labels[outer_train_indices],
            epochs=best_epoch,
            seed=seed,
        )
        fit_seconds = perf_counter() - start
        probabilities, any_probability, predicted_cardinality = predict(
            model, outer_test_pcs
        )
        threshold_decisions = probabilities >= 0.5
        cardinality_decisions = np.zeros_like(threshold_decisions)
        order = np.argsort(-probabilities, axis=1)
        for row, count in enumerate(predicted_cardinality):
            cardinality_decisions[row, order[row, :count]] = True

        base = pd.DataFrame(
            {
                "cell_id": data.cells[outer_test_indices],
                "sample": data.metadata.iloc[outer_test_indices]["sample"]
                .astype(str)
                .to_numpy(),
                "fold": int(outer_fold),
                "any_probability": any_probability,
                "predicted_cardinality": predicted_cardinality,
            }
        )
        observed = labels[outer_test_indices].astype(np.int8)
        fold_predictions = []
        for rule, decisions in (
            ("threshold", threshold_decisions),
            ("cardinality", cardinality_decisions),
        ):
            frame = base.copy()
            frame["decision_rule"] = rule
            for target_index, target in enumerate(MERGESEQ_TARGETS):
                frame[f"true_{target}"] = observed[:, target_index]
                frame[f"prob_{target}"] = probabilities[:, target_index]
                frame[f"pred_{target}"] = decisions[:, target_index].astype(np.int8)
            fold_predictions.append(_annotate_projectome_predictions(frame))
        fold_prediction_frame = pd.concat(fold_predictions, ignore_index=True)

        diagnostics = pd.DataFrame.from_records(
            [
                {
                    "outer_fold": int(outer_fold),
                    "inner_validation_fold": int(inner_validation_fold),
                    "best_epoch": int(best_epoch),
                    "validation_loss": validation_loss,
                    "validation_any_loss": validation_components[0],
                    "validation_target_loss": validation_components[1],
                    "validation_cardinality_loss": validation_components[2],
                    "final_train_loss": final_train_loss,
                    "selection_seconds": selection_seconds,
                    "final_fit_seconds": fit_seconds,
                }
            ]
        )
        hvg_rankings = pd.concat(
            [
                pd.DataFrame(
                    {
                        "outer_fold": outer_fold,
                        "fit_scope": scope,
                        "hvg_rank": np.arange(1, len(ranking) + 1),
                        "feature": data.features[ranking].to_numpy(),
                    }
                )
                for scope, ranking in (
                    ("inner_training", inner_ranking),
                    ("outer_training", outer_ranking),
                )
            ],
            ignore_index=True,
        )
        pca_diagnostics = pd.DataFrame(
            {
                "outer_fold": outer_fold,
                "component": np.arange(1, n_pcs + 1),
                "explained_variance_ratio": outer_pca.explained_variance_ratio_,
                "cumulative_explained_variance": np.cumsum(
                    outer_pca.explained_variance_ratio_
                ),
            }
        )
        if fold_root is not None:
            fold_root.mkdir(parents=True, exist_ok=True)
            fold_prediction_frame.to_csv(
                checkpoint_paths["predictions"], index=False, compression="gzip"
            )
            diagnostics.to_csv(checkpoint_paths["training_diagnostics"], index=False)
            hvg_rankings.to_csv(
                checkpoint_paths["hvg_rankings"], index=False, compression="gzip"
            )
            pca_diagnostics.to_csv(checkpoint_paths["pca_diagnostics"], index=False)
        prediction_frames.append(fold_prediction_frame)
        diagnostic_frames.append(diagnostics)
        hvg_frames.append(hvg_rankings)
        pca_frames.append(pca_diagnostics)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    specs = [
        {
            "candidate_id": f"multitask_mlp_{rule}",
            "family": "multitask_mlp",
            "source_gene_count": int(n_hvgs),
            "feature_count": int(n_pcs),
            "decision_rule": rule,
        }
        for rule in ("threshold", "cardinality")
    ]
    target_frames = []
    projectome_frames = []
    leaderboard_frames = []
    output_predictions = []
    for spec in specs:
        rule_predictions = predictions.loc[
            predictions["decision_rule"].eq(spec["decision_rule"])
        ].copy()
        rule_predictions["candidate_id"] = spec["candidate_id"]
        rule_predictions["family"] = spec["family"]
        rule_predictions["source_gene_count"] = spec["source_gene_count"]
        rule_predictions["feature_count"] = spec["feature_count"]
        summary = _summarize_mergeseq_oof_candidate(
            data, rule_predictions, spec
        )
        target_frames.append(summary["oof_target_metrics"])
        projectome_frames.append(summary["oof_projectome_metrics"])
        leaderboard_frames.append(summary["leaderboard"])
        output_predictions.append(rule_predictions)

    parameters = pd.DataFrame.from_records(
        {"parameter": key, "value": value}
        for key, value in run_config.items()
    )
    leaderboard = pd.concat(leaderboard_frames, ignore_index=True).sort_values(
        "macro_average_precision", ascending=False
    )
    return {
        "candidate_specs": pd.DataFrame.from_records(specs),
        "predictions": pd.concat(output_predictions, ignore_index=True),
        "oof_target_metrics": pd.concat(target_frames, ignore_index=True),
        "oof_projectome_metrics": pd.concat(projectome_frames, ignore_index=True),
        "leaderboard": leaderboard.reset_index(drop=True),
        "training_diagnostics": pd.concat(diagnostic_frames, ignore_index=True),
        "hvg_rankings": pd.concat(hvg_frames, ignore_index=True),
        "pca_diagnostics": pd.concat(pca_frames, ignore_index=True),
        "parameters": parameters,
    }


def plot_mergeseq_feature_sweep(
    leaderboard: pd.DataFrame,
    oof_target_metrics: pd.DataFrame,
) -> Any:
    """Plot feature-family sweeps and target AP for each candidate."""

    import matplotlib.pyplot as plt
    import seaborn as sns

    preferred_order = [
        "direct_hvg", "pca", "ica", "nmf", "hallmark_ucell", "reactome_ucell"
    ]
    observed_families = leaderboard["family"].drop_duplicates().tolist()
    family_order = [family for family in preferred_order if family in observed_families]
    family_order.extend(
        family for family in observed_families if family not in family_order
    )
    colors = dict(
        zip(family_order, sns.color_palette("Set2", len(family_order)), strict=True)
    )
    figure = plt.figure(figsize=(15, 11), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=[1, 2.2])
    ap_axis = figure.add_subplot(grid[0, 0])
    brier_axis = figure.add_subplot(grid[0, 1])
    heatmap_axis = figure.add_subplot(grid[1, :])

    for family in family_order:
        frame = leaderboard.loc[leaderboard["family"].eq(family)].sort_values(
            "feature_count"
        )
        ap_axis.plot(
            frame["feature_count"],
            frame["macro_average_precision"],
            marker="o",
            label=family,
            color=colors[family],
        )
        brier_axis.plot(
            frame["feature_count"],
            frame["macro_brier_score"],
            marker="o",
            label=family,
            color=colors[family],
        )
    for axis in (ap_axis, brier_axis):
        axis.set_xscale("log", base=2)
        axis.set_xlabel("Output feature count")
        axis.legend(title="Feature family", frameon=False)
    ap_axis.set_ylabel("Macro average precision")
    ap_axis.set_title("Primary development score")
    brier_axis.set_ylabel("Macro Brier score")
    brier_axis.set_title("Probability error (lower is better)")

    ordered_candidates = leaderboard["candidate_id"].tolist()
    target_matrix = (
        oof_target_metrics.pivot(
            index="candidate_id", columns="target", values="average_precision"
        )
        .reindex(index=ordered_candidates, columns=MERGESEQ_TARGETS)
    )
    sns.heatmap(
        target_matrix,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        linewidths=0.4,
        cbar_kws={"label": "Average precision"},
        ax=heatmap_axis,
    )
    heatmap_axis.set_xlabel("Projection target")
    heatmap_axis.set_ylabel("Candidate")
    heatmap_axis.set_title("Target-level OOF performance")
    return figure
