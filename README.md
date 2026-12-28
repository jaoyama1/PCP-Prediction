# Transcriptome-informed prediction of prefrontal cortical projection patterns

Jackson Aoyama and Yordan Mintz · Machine Learning for Functional Genomics

Can gene expression predict where a mouse prefrontal neuron projects? We trained multilabel classifiers on MERGE-seq and evaluated how well their rankings transferred to SPIDER-seq. A neuron can project to several regions.

[Project archives on Google Drive (LionMail)](https://drive.google.com/drive/folders/1SWsaLb6JitBqa52t-tF0onnkVLa4xKnT) · [Data dictionary and provenance](docs/data.md) · [Executed figures notebook](merge_spider_integration/report_figures.ipynb) · [Internal model results](results/MERGEseq/models/structured_comparison/leaderboard.csv)

## Verify the reported transfer results

Sign in with a Columbia LionMail account and download `PCP-transfer.zip` from the project archives above and place it in the cloned repository root. The archive contains the harmonized matrices, cell annotations, saved predictions and report tables. Check the archive against [SHA256SUMS.txt](SHA256SUMS.txt) before opening the serialized files. Only load trusted pickle and NumPy object files.

```bash
git clone https://github.com/jaoyama1/PCP-Prediction.git
cd PCP-Prediction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
grep 'PCP-transfer.zip$' SHA256SUMS.txt | shasum -a 256 -c -
unzip -n PCP-transfer.zip
python validate_data.py
```

The validator checks cell order, matrix dimensions, label coverage and the average precision (AP) and ROC AUC of all 20 model–target pairs. It takes the saved prediction scores as input. The lock file records the Python 3.11 environment used for this check on macOS. For other platforms, use `requirements.txt`. XGBoost on macOS may also require `brew install libomp`.

The Python 3.11 validation run refitted all four model families using the harmonized cache. For all 20 combinations, AP and ROC AUC matched the saved metrics. Both reporting notebooks ran from the supplied tables and scores. The separate Python 3.12 suite passed 46 tests with the raw MERGE inputs present.

### Shared PCA-ridge model on SPIDER-seq

| Target | Measured | Positive | Prevalence | AP | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agranular insular cortex (AI) | 10,244 | 2,450 | 0.239 | 0.580 | 0.831 |
| Dorsomedial striatum (DMS) | 15,791 | 4,935 | 0.313 | 0.689 | 0.851 |
| Basolateral amygdala (BLA) | 15,791 | 951 | 0.060 | 0.271 | 0.850 |
| Lateral hypothalamus (LH) | 5,547 | 262 | 0.047 | 0.891 | 0.986 |
| Mediodorsal thalamus (MD) | 5,547 | 70 | 0.013 | 0.152 | 0.901 |

Compare AP with each target's prevalence. Only one SPIDER-seq animal contributed LH and MD observations. Barcode detection and injection coverage limit anatomical interpretation.

## Refit and regenerate figures

Use a clean copy of the data for refits. These commands write to `data/model_artifacts/` and can replace saved results.

```bash
python merge_spider_integration/ordered_transfer_benchmark.py
python merge_spider_integration/frozen_transfer.py
python validate_data.py
python -m pip install jupyterlab
python -m jupyter lab
```

In [merge_spider_integration](merge_spider_integration), run each notebook from its first cell in a fresh kernel.

1. `ordered_transfer_report.ipynb` summarizes model comparisons, target mappings and sensitivity analyses.
2. `report_figures.ipynb` creates figures and tables under `data/model_artifacts/report_figures/`.
3. For source-level analysis, extract `PCP-source-inputs.zip` at the repository root. Run `harmony.ipynb` to inspect harmonization and `gene_attribution.ipynb` for gene contributions. If the cache is absent, the benchmark builds it from the early cells of `harmony.ipynb`.

The report also describes reciprocal SPIDER-to-MERGE transfer. We could not locate the implementation or saved outputs for that direction in the available branches. The commands above cover MERGE-to-SPIDER transfer only.

## Internal model development

Extract `PCP-source-inputs.zip` at the root and install `python -m pip install -r requirements-full.txt`. Run the [MERGE notebooks](merge_ml) in order.

| Notebook | Analysis |
| --- | --- |
| `baseline.ipynb` | Gaussian Naive Bayes, barcode checks and held-out sample groups |
| `design.ipynb` | Evaluation design and reusable fold assignments |
| `features.ipynb` | Gene selection, PCA and pathway scores |
| `models.ipynb` | XGBoost, elastic net and multitask neural networks |
| `structured_models.ipynb` | Classifier chains and multilabel metrics |
| `targeted_lh_bla_xgboost.ipynb` | LH and BLA sensitivity analyses |

The notebooks reuse saved tables and checkpoints. For fresh fits, disable the applicable `USE_SAVED_*` and `NN_USE_SAVED_RESULTS` flags and use an empty checkpoint directory. Keep the supplied fold manifest for comparable splits. See [development notes](docs/merge_model_development.md) for method details and [data requirements](docs/data.md) for optional pathway resources.

The pooled classifier-chain ensemble achieved macro AP 0.345 and macro ROC AUC 0.870. Pooled folds mix cells across samples. Leave-one-sample-out evaluation holds out one of four groups, including a pooled fourth group. The [SPIDER baseline](spider_ml/baseline.ipynb) evaluates within-dataset prediction. Root-level exploratory notebooks and the integration notebooks `main_testing` and `uncorrected_transfer` are optional.

## Complementary pipeline

This [independent implementation](complementary_analysis) uses a separate 1,853-cell MERGE cohort, different barcode definitions and Python 3.12. From the [original report folder](https://drive.google.com/drive/folders/11MDEOVQ6__ufu0SK9H82LYN6YoQ22RkH?usp=sharing), copy the `processed` folder into `complementary_analysis/data/`. It contains `merge_seq_processed.h5ad` and `spider_seq_adult_ex.h5ad`. Alternatively, extract the rebuilt `PCP-complementary.zip` at the repository root. Use one set of files at a time. From a new terminal at that root, run

```bash
cd complementary_analysis
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
python scripts/train_baseline.py
python scripts/run_eda.py
python scripts/run_model_benchmark.py
python scripts/run_pca_calibration_benchmark.py
python scripts/run_spider_seq_validation.py
python scripts/run_shap_and_gene_concordance.py
```

See [input paths](docs/data.md) for regeneration. The real-input test requires the raw MERGE files. Saved [figures](complementary_analysis/results/figures) and [tables](complementary_analysis/results/tables) are available without training.
