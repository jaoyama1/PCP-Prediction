# Data Directory Documentation

This directory contains raw downloads and processed artifacts for the **PCP-Prediction** project.

> [!IMPORTANT]
> **Data Storage Policy:**
> - Never commit raw or processed datasets, count matrices (`.h5ad`, `.rds`, `.loom`, `.h5`, `.csv`, `.tsv`), or models to Git.
> - Datasets can reside outside this repository. Configure the path by setting the `PROJPRED_DATA_DIR` environment variable (e.g. `C:\Local Projects\PCP-Prediction-Data`) or via a local `.env` file.
> - All scripts read the data root via `projpred.data.paths.get_data_dir()`.

---

## Directory Organization

```
data/
├── raw/                 # Unmodified raw sequencing files, metadata, counts
│   ├── merge_seq/       # Xu et al. (2024) raw data files
│   └── candidates/      # Candidate external datasets (GSE273066, etc.)
└── processed/           # Filtered, normalized AnnData objects (.h5ad)
    └── merge_seq_qc.h5ad
```

---

## Dataset Registry

### 1. MERGE-seq (Xu et al., eLife 2024)
- **Status:** Primary discovery & baseline reproduction dataset
- **Citation:** Xu et al., *eLife* 2024; doi: [10.7554/eLife.85419](https://doi.org/10.7554/eLife.85419)
- **Accession:** `[UNVERIFIED]` (Pending confirmation from Dryad / GEO)
- **Source Region:** Mouse Prelimbic / Infralimbic Cortex (PFC)
- **Animals:** 6 biological replicates
- **Download Date:** Not yet downloaded (scaffolding stage)
- **Target Projection Sites:**
  - AI (Agranular Insular Cortex)
  - DMS (Dorsomedial Striatum)
  - BLA (Basolateral Amygdala)
  - MD (Mediodorsal Thalamic Nucleus)
  - LH (Lateral Hypothalamus)
- **Preprocessing Plan:** Cell QC filtering (mitochondrial % < 10%, min genes > 200), library size normalization to 10,000 counts per cell, log1p transformation, top 50 HVG selection via Seurat v3 dispersion flavor.

### 2. Candidate External Datasets (All UNVERIFIED until verified)
- **SPIDER-Seq:** Accession `GSE273066 [UNVERIFIED]`. Platform: 10x Genomics. Download Date: Not yet downloaded.
- **Retro-seq:** Accession `GSE115746 [UNVERIFIED]`. Platform: SMART-seq2. Download Date: Not yet downloaded.
- **VECTORseq:** Accession `GSE189907 [UNVERIFIED]`. Platform: 10x Genomics barcoded. Download Date: Not yet downloaded.
