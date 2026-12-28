# Complementary analysis of cortical projections

This directory contains the Python package and analysis scripts from
`feature/setup` at commit `12306e5`. Run commands from this directory.
For the primary 8,210-cell analysis, see the [project README](../README.md).

## Run the baseline

Use Python 3.12. Place the two [processed AnnData files](../docs/data.md)
in `data/processed/`, or set `PROJPRED_DATA_DIR` to the absolute path of
a directory containing `processed/` and optionally `raw/`.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest
.venv/bin/python scripts/train_baseline.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and use
`.venv\Scripts\python.exe` for the remaining commands. The real-data test
requires both MERGE inputs in `data/raw/merge_seq/`. It is skipped when
`pfc.projection.h5ad` is missing.

## Interpret the results

The MERGE input includes 1,853 cells. The column `animal_id` groups cells by
sample (`pfc_1` through `pfc_4`). The fourth sample pools several animals.
The code calls this split LOAO. For MERGE, each fold holds out one sample group.
SPIDER validation uses ipsilateral barcode measurements and masks unmeasured targets.

| Script under `scripts/` | Output or purpose |
| --- | --- |
| `preprocess_merge_seq.py`, `preprocess_spider_seq.py` | Build the two AnnData files |
| `run_eda.py` | UMAPs, co-projection heatmap and baseline diagnostics |
| `run_model_benchmark.py` | Nested validation and cell-type comparisons |
| `run_pca_calibration_benchmark.py` | PCA and calibration sensitivity |
| `run_spider_seq_validation.py` | External validation and within-SPIDER comparisons |
| `run_shap_and_gene_concordance.py` | Feature attribution and gene concordance |

Browse [tables](results/tables) and [figures](results/figures) for saved results.
Reruns can replace these files. The three [notebooks](notebooks) provide
interactive views of preprocessing, model comparisons and external validation.
