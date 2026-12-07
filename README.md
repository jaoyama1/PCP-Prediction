# PCP-Prediction

## MERGE-seq machine-learning work (`merge_ml`)

### Purpose and current direction

The notebooks in `merge_ml/` extend the original MERGE-seq transcriptome-to-projectome benchmark into a reproducible, leakage-controlled multilabel modeling workflow. The prediction task uses gene expression from 8,210 excitatory neurons to predict five binary projection targets independently or jointly: AI, DMS, BLA, LH, and MD.

The work has progressed in stages. We first reproduced the paper's Gaussian Naive Bayes benchmark as faithfully as possible, including its original feature-selection order. We then created a separate development framework in which folds are fixed, feature learning is performed only on training cells, and every candidate is evaluated on the same out-of-fold cells. On top of this framework, we compared feature representations, conventional classifiers, structured multilabel models, and target-specific models for the especially rare LH and BLA outcomes.

The central improvement is therefore not just a different classifier. It is a stricter evaluation design that separates:

- paper reproduction from recommended model development;
- pooled-cell development from cross-sample generalization;
- feature learning from held-out evaluation;
- probability ranking from thresholded projectome recovery; and
- marginal target prediction from dependence among co-projections.

All reusable data loading, preprocessing, evaluation, plotting, and model-running functions are in `master_functions.py`. The notebooks mainly define experiment configurations, invoke those functions, validate cached results, and present the analysis.

### Data and labels

`load_mergeseq_expression_data()` reconstructs the deposited cohort from the four raw MERGE-seq transcriptome matrices and the valid projectome metadata. It checks cell identifiers, gene ordering, matrix dimensions, and the expected cohort size before returning:

- a sparse raw-count matrix for 8,210 cells;
- the endogenous gene universe after removing the five barcode features;
- metadata for samples `pfc_1` through `pfc_4`; and
- five binary labels derived from `AI_valid`, `DMS_valid`, `BLA_valid`, `LH_valid`, and `MD_valid`.

Expression is normalized with the Seurat-style transformation

```text
log(1 + raw_count / cell_library_size * 50,000)
```

unless a particular analysis explicitly operates on raw counts. The five targets are strongly imbalanced, especially BLA and LH, so average precision is more informative than raw accuracy. The code reports ROC AUC and Brier score as secondary discrimination and calibration measures, and it separately evaluates the complete predicted target set for each cell.

### Recommended notebook order

Run the notebooks from the repository root or from `merge_ml/`; each notebook resolves the project root in either location. The intended order is:

1. `merge_ml/baseline.ipynb`
2. `merge_ml/design.ipynb`
3. `merge_ml/features.ipynb`
4. `merge_ml/models.ipynb`
5. `merge_ml/structured_models.ipynb`
6. `merge_ml/targeted_lh_bla_xgboost.ipynb`

The later notebooks depend on the locked fold manifest produced by `design.ipynb`. `models.ipynb` also expects the Hallmark UCell scores produced by `features.ipynb`. Most notebooks set `USE_SAVED_RESULTS = True`, validate that the saved configuration is compatible, and load completed tables when possible. Expensive model runs use fold-level checkpoints so interrupted runs can resume without recomputing completed folds.

### 1. Paper benchmark and diagnostic baseline

`baseline.ipynb` has two distinct roles: reproduce the published benchmark and establish honest generalization diagnostics.

#### Paper-faithful reproduction

The paper benchmark uses Gaussian Naive Bayes as the visible scikit-learn equivalent of PyCaret 2.3.4's `nb` model. It follows the reported protocol:

- 100 repeated trials;
- 1,000 cells sampled without replacement per trial;
- a shuffled 70/30 train/test split;
- separate models for AI, DMS, BLA, LH, and MD;
- Seurat-v3-style highly variable gene ranking;
- HVG counts of 2, 5, 10, 20, 50, 100, 200, 300, 400, 500, 1,000, 2,000, and 5,000;
- a 50-random-gene control; and
- a prevalence-preserving balanced label-swapping control.

For fidelity, this section ranks HVGs before the train/test split because that is the order described in the paper. This reproduces the benchmark but is not the validation design used for later model selection. The paper did not report random seeds, so the reproduction adds seed 42 for determinism.

#### Barcode quality-control reconstruction

The notebook also reconstructs the pre-threshold barcode-count QC from the four deposited `bar.table` files. It verifies that strict thresholds reproduce the deposited valid labels:

- AI > 28 counts;
- DMS > 101;
- MD > 114;
- BLA > 35; and
- LH > 103.

Negative-control calls are treated as operational false positives under the paper's labeling procedure, not as anatomically verified false projections. This distinction matters because the binary target labels were created from the same thresholds; they are not an independent biological gold standard.

#### Projectome and dependency diagnostics

The baseline expands evaluation beyond five independent classification scores. It measures complete target-set recovery, projection cardinality, pattern confusion, paired comparisons, and bootstrap confidence intervals. It also compares observed target-pair co-projection rates with rates expected under animal/sample-specific marginal independence.

Residual target correlations are calculated from held-out probabilities. A significant residual correlation means that independent models leave shared structure unexplained, but it does not prove a direct biological interaction; it can also reflect omitted transcriptomic structure, model misspecification, batch effects, or measurement effects.

#### Leave-one-sample-out checkpoint

The notebook performs leave-one-sample-out (LOSO) GaussianNB evaluation using 50 training-sample-ranked HVGs. Every cell is predicted by a model that did not train on its `pfc` sample. This is the main early check of cross-sample generalization. The metadata expose sample identifiers rather than explicit animal IDs, and `pfc_4` is the FACS-sorted cohort, so `pfc_4` is interpreted separately as a protocol/domain-shift fold.

The all-cell UMAP is descriptive. Prediction overlays use LOSO predictions, so the classification status shown for each cell still comes from a model that did not train on that sample.

Outputs are stored under:

- `results/MERGEseq/paper_naive_bayes/`
- `results/MERGEseq/barcode_qc/`
- `results/MERGEseq/projectome_evaluation/`
- `results/MERGEseq/dependency_diagnostics/`
- `results/MERGEseq/leave_one_sample_out/`

### 2. Locked pooled-cell development design

`design.ipynb` replaces repeated random splitting with one fixed five-fold development design covering all 8,210 cells. These folds are used consistently by every later pooled-cell experiment.

The fold assignment uses iterative multilabel stratification on a 39-column binary matrix:

- 5 target indicators preserve the overall prevalence of AI, DMS, BLA, LH, and MD;
- 4 one-hot sample indicators preserve the proportions of `pfc_1` to `pfc_4`;
- 20 sample-by-target indicators (`4 samples x 5 targets`) preserve each target's prevalence within each sample; and
- 10 target-pair indicators (`5 choose 2`) preserve pairwise co-projection frequencies.

This balances marginal labels, sample composition, within-sample labels, and pairwise co-projections without treating all 32 possible five-target projectomes as separate classes. Many complete projectome patterns are too rare for reliable class-stratified splitting.

The saved `results/MERGEseq/design/fold_manifest.csv` is the contract for all later pooled analyses. Do not regenerate or alter it casually: changing it invalidates direct comparisons with existing candidates. The notebook audits fold sizes, target prevalence, sample composition, projection cardinality, complete label patterns, sample-by-target balance, and target-pair balance.

The first leakage-controlled candidate is GaussianNB with 50 HVGs ranked independently inside each outer training fold. Each cell receives exactly one out-of-fold prediction. The resulting baseline has macro average precision 0.178, macro ROC AUC 0.767, and macro Brier score 0.382. This is a development baseline, not a final external estimate.

Candidate selection uses macro average precision as the primary score because the positive classes are rare. Calibration, target-specific metrics, residual dependence, exact-set accuracy, Jaccard similarity, micro F1, and projection-cardinality error remain visible as constraints rather than being hidden behind one aggregate score.

### 3. Feature-representation improvements

`features.ipynb` holds the folds, GaussianNB classifier, targets, and metrics constant while changing only the representation. Any data-derived transformation is fit separately within each training fold and applied to its held-out fold.

The tested representations are:

- direct expression from the top 50, 100, 200, 500, 1,000, 2,000, or 5,000 training-fold HVGs;
- PCA with 10, 25, 50, 100, 200, or 500 components learned from 2,000 training-fold HVGs;
- ICA with 10, 25, 50, 100, or 200 components, fit from the corresponding PCA scores;
- MiniBatchNMF with 10, 25, 50, 100, or 200 nonnegative components from 2,000 HVGs;
- 50 native mouse MSigDB Hallmark UCell scores; and
- filtered mouse Reactome UCell scores.

PCA is fit once at the maximum size per fold and evaluated through nested prefixes. ICA and NMF are refit for every requested dimension because their solutions are not nested. NMF receives a fixed 100-epoch budget, so reconstruction error is retained as a diagnostic rather than interpreted as proof of convergence.

UCell provides pathway-level features using within-cell ranks. These pathway definitions are fixed external resources, so they can be calculated without learning parameters from held-out cells. Hallmark uses 50 mouse gene sets with a maximum rank of 1,500. Reactome pathways are retained only when 15-200 genes match the MERGE-seq universe and at least 50% of the original pathway is covered. Reactome's overlapping parent/child pathways are a potential mismatch for GaussianNB's conditional-independence assumption.

The strongest GaussianNB representation was 10 PCs learned from 2,000 HVGs:

- macro average precision: 0.277;
- macro ROC AUC: 0.831;
- macro Brier score: 0.068; and
- positive-cell exact-set accuracy: 0.180.

This substantially improved both ranking and calibration over the 50-HVG GaussianNB baseline. The best direct representation was 100 HVGs with macro AP 0.180; the best ICA and NMF candidates reached 0.251 and 0.228, respectively. Hallmark UCell reached 0.189, while the filtered Reactome representation reached 0.148. These rankings are classifier-specific and should not be interpreted as a universal judgment about the biological value of a representation.

Outputs are stored under `results/MERGEseq/features/`, including per-cell out-of-fold predictions, candidate specifications, target and projectome metrics, fold-local HVG rankings, representation diagnostics, pathway coverage, and leaderboards.

### 4. Model-family improvements

`models.ipynb` tests whether more flexible classifiers improve on GaussianNB while preserving the same locked outer folds.

#### Conservative XGBoost

The XGBoost sweep compares direct-HVG, PCA, and Hallmark features under one shared conservative parameter configuration. Within each outer split, the next fold is used for early stopping and the remaining three folds are used for inner training. After choosing the boosting-round count, preprocessing and the model are refit on all four outer-training folds before predicting the untouched outer fold.

This is intentionally a controlled model comparison rather than a full family-specific hyperparameter optimization. Models are unweighted, use a 0.5 decision threshold, and share depth, regularization, and feature-subsampling settings. Gain importance is descriptive and can be divided among correlated features.

The strongest XGBoost candidate used 100 PCs from 2,000 HVGs and achieved macro AP 0.343 and macro Brier score 0.053. The best direct candidate used 1,000 HVGs and reached macro AP 0.334. Hallmark XGBoost reached 0.246.

#### Nested elastic-net logistic regression

Elastic net uses nested selection inside each outer fold. The reduced default sweep compares 50 and 200 PCs plus Hallmark UCell features across `C` values 0.1 and 1.0 and `l1_ratio` values 0.5 and 0.9. Each target selects its setting by mean inner average precision before the selected specification is refit on all outer-training folds.

The optional direct-HVG elastic-net sweep tests 200 and 1,000 genes but is disabled by default because of cost. Set `RUN_ELASTIC_DIRECT_HVG_SWEEP = True` only when those comparisons are needed.

The best completed elastic-net family result used 50 PCs from 2,000 HVGs and achieved macro AP 0.345 and macro Brier score 0.058. Coefficients are expressed on fold-standardized features; stability across folds is more meaningful than a coefficient from one fitted fold.

#### Shared multi-head neural network

The neural benchmark uses a single fixed architecture rather than a hyperparameter sweep. In each outer fold, 2,000 HVGs, scaling, and a 200-PC representation are learned using training cells only. A held-in validation fold selects the epoch count; the network is then reinitialized and fit on all outer-training cells.

The network has a shared 64-to-32 hidden trunk, an any-target gate, five conditional target heads, and a six-class cardinality head. It reports both a standard 0.5 threshold rule and a cardinality-constrained top-k rule from the same probabilities. Macro AP was 0.327. The top-k rule slightly improved positive-cell exact-set recovery and micro F1, but it did not improve probability ranking because both decision rules use the same probabilities.

Model outputs are under `results/MERGEseq/models/xgboost_conservative/`, `elastic_net_reduced/`, and `multitask_mlp/`.

### 5. Structured multilabel models

`structured_models.ipynb` asks whether explicitly modeling target dependence improves complete-projectome recovery. All four candidates use the same fold-local 2,000-HVG/50-PC representation and the same untouched outer folds:

- independent calibrated elastic-net classifiers;
- an ensemble of five elastic-net classifier chains with different target orders;
- a gated classifier chain; and
- calibrated XGBoost.

Elastic-net settings are fixed at `C = 0.1` and `l1_ratio = 0.5` rather than retuned in this notebook. Each target receives a sigmoid calibrator and an inner-validation F0.5 threshold. F0.5 weights precision more heavily than recall because false additional projections are a central concern.

The classifier-chain ensemble currently has the strongest macro AP at 0.345 and the strongest positive-cell exact-set accuracy at 0.145. Independent calibrated elastic net is essentially tied in ranking performance at macro AP 0.344 and has the lowest false-extra-target rate, 0.098. The gated chain and calibrated XGBoost have macro AP values of 0.339 and 0.337. All four models show negative mean cardinality bias, meaning they tend to under-call the number of targets per cell after precision-oriented thresholding.

These results suggest that explicit target dependence yields modest gains in set recovery, not a dramatic increase in marginal discrimination. The relevant tables are in `results/MERGEseq/models/structured_comparison/`.

### 6. Targeted LH/BLA investigation

`targeted_lh_bla_xgboost.ipynb` focuses on LH and BLA because they are rare and difficult, and because pooled-cell performance may overstate generalization across samples.

For each target and outer split, nested selection compares representation, tree depth, minimum child weight, and class weighting. The grid uses:

- learning rate 0.05;
- maximum depths 1, 2, or 3;
- minimum child weights 5 or 20;
- unweighted or square-root-imbalance weighting;
- up to 2,000 rounds with 50-round early stopping; and
- inner-validation F0.5 threshold selection.

The complete grid contains 48 LH configurations and 36 BLA configurations per outer split. Pooled five-fold CV and LOSO are run separately. In LOSO, the next non-test sample is the inner validation sample, the other two samples are inner training data, and the selected model is finally refit on all three non-test samples.

The difference between pooled and LOSO results is important:

| Target | Pooled macro/overall AP | LOSO overall AP | Prevalence |
| --- | ---: | ---: | ---: |
| BLA | 0.121 | 0.072 | 0.020 |
| LH | 0.222 | 0.108 | 0.041 |

Both targets perform above their prevalence baselines, but performance drops substantially when an entire sample is excluded. This is evidence of sample or protocol shift and is the strongest reason not to treat pooled-fold results as final generalization estimates. `pfc_4` should continue to be inspected separately because it is the FACS-sorted cohort.

Outputs include pooled and LOSO predictions, target/fold metrics, all inner selection scores, selected configurations and thresholds, stable feature importance, fold-local HVG rankings, and exact run parameters under `results/MERGEseq/models/targeted_lh_bla_xgboost/`.

### Current conclusions

The improvements so far support the following working conclusions:

1. Leakage-controlled PCA features are a major improvement over feeding a small direct-HVG set to GaussianNB. The best GaussianNB macro AP increased from 0.178 for the locked 50-HVG baseline to 0.277 for 10 PCs.
2. XGBoost and elastic net improve pooled out-of-fold ranking further, reaching approximately 0.343-0.345 macro AP with PCA features.
3. A shared neural network is competitive but does not currently beat the simpler elastic-net or classifier-chain approaches.
4. Structured target modeling provides small gains in complete positive-projectome recovery, while the independent calibrated model remains competitive and controls false extra targets well.
5. Pathway scores are interpretable but currently underperform PCA for prediction. This does not imply that the pathways are biologically uninformative.
6. Pooled-cell CV remains optimistic for LH and BLA relative to LOSO. Cross-sample evaluation is therefore the required checkpoint before selecting a final pipeline.
7. Probability quality and target-set decisions must remain separate. Average precision evaluates ranking; Brier score evaluates probability error; thresholded precision, recall, false-extra-target rate, Jaccard, exact-set accuracy, and cardinality bias evaluate operating behavior.

### Guardrails for future work

- Reuse `results/MERGEseq/design/fold_manifest.csv` for all pooled comparisons.
- Fit HVG selection, scaling, PCA/ICA/NMF, calibration, thresholds, and tunable model parameters without access to the outer test fold.
- Do not use pooled-fold performance as a substitute for LOSO or external transfer performance.
- Treat `pfc` as the available grouping variable; do not call it a verified animal ID unless the metadata provide that mapping.
- Keep `pfc_4` visible as a likely protocol/domain-shift sample.
- Use macro average precision as the primary selection metric, but check calibration and projectome-level errors before declaring a winner.
- Preserve per-cell out-of-fold predictions and fold-local feature rankings so comparisons remain paired and auditable.
- Interpret feature importance and coefficients as predictive associations, not causal biological effects.
- When changing a cached experiment, update its configuration or output directory so incompatible results are not silently mixed.

The next major decision should be to freeze one preprocessing/model specification using the pooled development results, evaluate it once under the grouped generalization design, and then carry that frozen specification into the MERGE-to-SPIDER transfer analysis. Further large pooled sweeps without that checkpoint are unlikely to answer the main generalization question.
