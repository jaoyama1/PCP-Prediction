# Project Plan: Transcriptome-Informed Prediction of Prefrontal Cortical Projections

## Executive Summary
This project aims to predict multi-target axonal projections of individual mouse prefrontal cortex (PFC; prelimbic / infralimbic) neurons from single-cell transcriptomic profiles.

- **Primary Dataset:** MERGE-seq (Xu et al., *eLife* 2024; doi:10.7554/eLife.85419), covering 6 biological replicate mice.
- **5 Multi-label Targets:**
  1. Agranular Insular Cortex (`AI`)
  2. Dorsomedial Striatum (`DMS`)
  3. Basolateral Amygdala (`BLA`)
  4. Mediodorsal Thalamic Nucleus (`MD`)
  5. Lateral Hypothalamus (`LH`)
- **Baseline to Reproduce:** Naive Bayes on top 50 highly variable genes (HVGs), targeting reported AUROC ~0.72–0.76 and F1 ~0.06–0.42.

---

## Technical & Biological Risk Registry (Must Address Proactively)

| Risk Factor | Biological / Technical Cause | Engineering / ML Mitigation |
| :--- | :--- | :--- |
| **Data Leakage** | Cells from the same animal share technical batch effects and animal-specific biology. | **Strict Leave-One-Animal-Out CV**. Train and test sets never share animals. |
| **Noisy Negative Labels** | Retrograde viral transport failure or incomplete injection coverage causes false negatives. | Treat negatives as unlabeled/noisy; evaluate ranking metrics (PR-AUC, AUROC) alongside thresholded F1. |
| **Class Imbalance** | Infrequent projection combinations (e.g. triple collaterals vs common single projections). | Use micro/macro PR-AUC, target-stratified thresholding, and positive weighting (e.g. `scale_pos_weight`). |
| **Batch / Platform Effects** | Discrepancies between 10x, SMART-seq2, and MERGE-seq platforms. | Gene symbol harmonization, rank-based features, integration benchmarking (e.g. Harmony/Scanpy) only when necessary. |
| **Overfitting on Small Counts** | Relatively modest number of labeled cells per target. | Regularized models (Elastic Net), shallow boosted trees, strict cross-validation. |

---

## Project Roadmap

```mermaid
flowchart TD
    A["Stage 0-1: Repo Setup & Path Abstraction"] --> B["Stage 2-3: Environment & Git Hygiene"]
    B --> C["Phase 1: QC & scRNA-seq Preprocessing"]
    C --> D["Phase 2: Baseline Reproduction (Naive Bayes + LOAO CV)"]
    D --> E["Phase 3: Model Iteration (Elastic Net, LightGBM, Classifier Chains)"]
    E --> F["Phase 4: Interpretability (TreeSHAP & Logistic Coefficients)"]
    F --> G["Phase 5: External Validation (Candidate Datasets GSE273066, etc.)"]
```

### Phase 1: QC & Data Preprocessing
- Filter low-quality cells (high mitochondrial content, low UMI/gene count) and unexpressed genes.
- Standard scRNA-seq workflow: library-size normalization, log1p transformation, and HVG detection.
- Validate animal ID metadata and projection label integrity across all 6 mice.

### Phase 2: Baseline Reproduction
- Recreate the paper's Naive Bayes model using top 50 HVGs.
- Implement strict Leave-One-Animal-Out cross-validation.
- Compute AUROC, PR-AUC, F1, precision, recall across all 5 targets and macro-averages.

### Phase 3: Machine Learning Improvements
- **Models:**
  - Elastic-Net Regularized Logistic Regression (balances L1 sparsity and L2 collinearity handling).
  - Gradient Boosted Decision Trees (`LightGBM`) for non-linear interactions and robustness to unscaled features.
  - Multi-label Classifier Chains to exploit biological collateral projection correlations.
- **Feature Representations:**
  - Top-N HVGs (50, 100, 200, 500, 1000).
  - Principal Component Analysis (PCA) embeddings.
  - Cell subtype transcriptional signatures (e.g. IT vs PT vs CT pyramidal neuron subclasses).

### Phase 4: Model Interpretability & Biological Validation
- Compute TreeSHAP values for LightGBM models.
- Inspect Elastic-Net regression coefficients for each projection target.
- Compare predictive gene sets with known axonal guidance and projection-specific markers in literature.

### Phase 5: External Labeled Validation
- Assess candidate datasets: SPIDER-Seq (GSE273066), Retro-seq (GSE115746), VECTORseq (GSE189907).
- Verify target compatibility and brain region boundaries.
- Benchmark out-of-distribution generalization.
