# Data guide

Extract each downloaded ZIP at the repository root. Check the downloads with
`shasum -a 256 -c SHA256SUMS.txt` when all three ZIPs are present.
Use a fresh directory for a new release to avoid mixing cached files from different runs.

## PCP-transfer.zip

The primary analysis uses [MERGE-seq](https://doi.org/10.7554/eLife.85419)
and [SPIDER-seq](https://doi.org/10.1093/nsr/nwag004). Files below are in
`data/model_artifacts/harmonized_cache/`.

| File | Interpretation |
| --- | --- |
| `merge_expression.npz` | Sparse log-expression, 8,210 cells × 13,090 genes |
| `spider_expression.npz` | Sparse log-expression, 15,791 cells × 13,090 genes |
| `genes.npy` | Shared gene symbols in matrix column order |
| `merge_labels.pkl` | Five binary projection labels, indexed by cell ID |
| `merge_metadata.pkl`, `spider_metadata.pkl` | Harmonized annotations in matrix row order |
| `spider_author_metadata.pkl` | Original aligned annotations with barcode measurements |

Keep the row order when joining data. The sparse matrices do not carry cell IDs.
A MERGE label of 1 denotes a validated projection. In SPIDER, any positive measured
component counts as 1. A cell with all components missing is excluded for that target.

| Target | Primary components | Complementary component |
| --- | --- | --- |
| AI | AId-C, AId-I | AId-I |
| DMS | CP-C, CP-I | CP-I |
| BLA | BLA-C, BLA-I | BLA-I |
| LH | LHA-I | LHA-I |
| MD | MD-I | MD-I |

Under `data/model_artifacts/`, `frozen_transfer/spider_scores.csv.gz` has one row
per SPIDER cell and one column per model and target. Linear models return decision
scores and XGBoost returns probabilities. Use scores for ranking. The corresponding
`spider_metrics.csv` reports AP, ROC AUC, prevalence and support.
`ordered_transfer_benchmark/` holds comparison tables, `gene_attribution/` holds
gene summaries and `report_figures/` holds plots and their underlying tables.

## PCP-source-inputs.zip

This archive includes selected source files for the primary workflow.

- `data/MERGEseq/raw/` contains the four [GSE210172](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210172) expression blocks and [GSE210173](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210173) metadata.
- `data/MERGEseq/extracted/` supplies RNA feature annotations and prethreshold barcode counts. To regenerate those counts, also place the original GSE210173_RAW.tar under `data/MERGEseq/raw/GSE210173_projectome/archive/`.
- `data/SPIDERseq/raw/GSE273066_RAW.tar` contains [SPIDER expression](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE273066). `data/SPIDERseq/extracted/Adult.Ex/` holds adult excitatory cell metadata and assay layers.
- `data/harmonization_excluded_features.csv` in Git records the exclusion policy.

The saved pathway scores are in `results/MERGEseq/features/`. To recompute them,
supply the MSigDB mouse 2026.1.Mm MH and M2 CP:REACTOME collections as
`data/MERGEseq/resources/msigdb_mouse_hallmark_2026.1.Mm.csv` and
`msigdb_mouse_reactome_2026.1.Mm.csv` in the same folder. Use one row per gene
and gene set with columns `gene_set,gene_symbol,description,collection,subcollection,database_version,source_species`.
The source catalogs are excluded from the download.

## PCP-complementary.zip

These AnnData files were rebuilt with the preprocessing scripts from the
complementary pipeline. They use a separate gene space and cohort definition.

| File under `complementary_analysis/data/processed/` | Cells | Genes |
| --- | ---: | ---: |
| `merge_seq_processed.h5ad` | 1,853 | 17,476 |
| `spider_seq_adult_ex.h5ad` | 15,791 | 26,902 |

To rebuild, activate the complementary environment and run from
`complementary_analysis/`. The download URLs are in [datasets.yaml](../complementary_analysis/configs/datasets.yaml).
The default data root is `data/` inside that directory. Set `PROJPRED_DATA_DIR` to an
existing absolute directory to override it.

```bash
python scripts/download_data.py --dataset merge_seq --confirm
python scripts/download_data.py --dataset spider_seq --confirm
python scripts/preprocess_merge_seq.py
python scripts/preprocess_spider_seq.py
```

The expected raw files are `raw/merge_seq/pfc.projection.h5ad`,
`raw/merge_seq/exn_meta_with_valid_projection.csv` and `raw/spider_seq/Adult.Ex.rds`.
The published input files and the authors' extracted R object were used to
regenerate the two files. No original processed-file hashes were available for comparison.

## Reproduction checks

The source rebuild started with the extracted source-input archive and the
versioned exclusion table, with no harmonized cache. Both sparse matrices,
gene order and MERGE labels matched the archived inputs exactly. Metadata
values matched after accounting for pandas string types.

Nine benchmark tables matched exactly. For `08_domain_adaptation.csv`, compare
rows by target and method. The row order differed and the largest absolute
numeric difference was below 2 × 10⁻¹⁶.

In `01_stabilization.csv`, the two exploratory elastic-net variants reached
the iteration limit in all four BLA folds. For LH, the unscaled variant
converged in two folds and the PC-scaled variant in three. These counts
matched the saved run. The selected BLA and LH models use ridge regression.
