# Architectural & Methodological Decision Records (ADR)

## ADR-001: Leave-One-Animal-Out (LOAO) Cross-Validation
- **Status:** Accepted
- **Context:** Single-cell RNA-seq datasets exhibit strong donor/animal batch effects and transcriptional correlation among cells isolated from the same animal. Splitting randomly at the cell level leaks these animal-specific signatures, resulting in falsely high accuracy and poor real-world generalization.
- **Decision:** Cross-validation must strictly partition cells by animal ID (Leave-One-Animal-Out / GroupKFold). Cells from the same animal never appear in both train and validation partitions.
- **Consequences:** Provides an honest estimate of generalization across biological subjects; benchmark metrics may appear lower than cell-split metrics but represent true performance.

---

## ADR-002: External Data Path Abstraction (`PROJPRED_DATA_DIR`)
- **Status:** Accepted
- **Context:** Genomic count matrices and AnnData `.h5ad` files are large binary objects that should not bloat the Git repository or risk accidental commits. User dataset storage resides outside the repository (`C:\Local Projects\PCP-Prediction-Data`).
- **Decision:** All code uses `projpred.data.paths.get_data_dir()`, which checks the `PROJPRED_DATA_DIR` environment variable, falling back to `<repo_root>/data`. No paths are hardcoded. All paths use Python's `pathlib.Path`.
- **Consequences:** Reproducible execution across different user machines and automated CI environments without path edits.

---

## ADR-003: Python 3.12 Virtual Environment for Pre-Built Binary Compatibility
- **Status:** Accepted
- **Context:** The local Windows machine lacks admin rights and MSVC C/C++ compiler tools. Bleeding-edge Python 3.15 lacks pre-built Windows wheels for single-cell dependencies such as `numcodecs` and `zarr`, causing C++ build failures.
- **Decision:** Use Python 3.12 (installed per-user via `pymanager`) to leverage complete pre-compiled Windows binary wheels for `scanpy`, `anndata`, `scikit-learn`, `lightgbm`, and `shap`.
- **Consequences:** Flawless zero-admin virtual environment setup and deterministic package resolution.

---

## ADR-004: Multi-Label Modeling Strategy & Negative Label Handling
- **Status:** Accepted
- **Context:** Individual cortical pyramidal neurons frequently collateralize to multiple forebrain targets (e.g. both striatum and amygdala). Additionally, retrograde viral tracing has known false negatives (an unlabeled cell may still project if the tracer did not infect or transport).
- **Decision:** Begin with independent Binary Relevance classifiers per target (matching the Xu et al. Naive Bayes baseline), then evaluate Classifier Chains to model collateral projection correlations.
- **Consequences:** Enables direct baseline comparison before adding complexity.

---

## ADR-005: Multi-Label Metric Prioritization
- **Status:** Accepted
- **Context:** Projection targets are imbalanced and negative labels are noisy. Accuracy is misleading because a naive all-negative predictor would achieve high accuracy.
- **Decision:** Evaluate model performance using Area Under the ROC Curve (AUROC), Area Under the Precision-Recall Curve (PR-AUC / Average Precision), and target-specific F1 scores across macro and micro averages.
- **Consequences:** Transparent, publication-standard evaluation robust to class imbalance.
