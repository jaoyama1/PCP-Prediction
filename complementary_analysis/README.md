# PCP-Prediction: Transcriptome-Informed Prediction of Prefrontal Cortical Projections

A computational biology and machine learning framework for predicting multi-target axonal projections of individual mouse prefrontal cortex (prelimbic / infralimbic) neurons from single-cell RNA-sequencing profiles.

---

## Project Overview

- **Objective:** Given a single neuron's scRNA-seq profile from mouse prefrontal cortex (PFC), predict whether it projects to each of 5 forebrain targets (multi-label):
  1. Agranular Insular Cortex (`AI`)
  2. Dorsomedial Striatum (`DMS`)
  3. Basolateral Amygdala (`BLA`)
  4. Mediodorsal Thalamic Nucleus (`MD`)
  5. Lateral Hypothalamus (`LH`)
- **Primary Dataset:** MERGE-seq (Xu et al., *eLife* 2024; doi: [10.7554/eLife.85419](https://doi.org/10.7554/eLife.85419)), 6 biological replicate mice.
- **Baseline:** Gaussian/Multinomial Naive Bayes trained on the top 50 highly variable genes (HVGs; reported mean AUROC ~0.72–0.76, F1 ~0.06–0.42).
- **Core Methodological Safeguard:** **Strict Leave-One-Animal-Out (LOAO) cross-validation**. Cells from the same animal share technical batch and individual donor effects; cell-level random splits result in severe data leakage. All evaluations partition strictly by mouse.

---

## Directory Organization

```
PCP-Prediction/
├── configs/             # Experiment configs and dataset catalog
│   ├── datasets.yaml    # Registered datasets and metadata
│   └── local.example.yaml # Template for machine-specific path overrides
├── data/                # Data storage (gitignored except README.md)
│   ├── raw/             # Unprocessed sequencing matrices
│   └── processed/       # Quality-controlled AnnData objects (.h5ad)
├── docs/                # Architecture decisions (ADRs) and project plan
│   ├── datasets.md      # Candidate dataset registry (with verification flags)
│   ├── decisions.md     # Architectural Decision Records
│   └── project_plan.md  # Step-by-step milestone roadmap
├── notebooks/           # Numbered exploratory Jupyter notebooks (stripped on commit)
├── results/             # Output artifacts
│   ├── figures/         # Evaluation plots and figures
│   ├── models/          # Saved model weights (gitignored)
│   └── tables/          # Metric summaries (CSV/TSV)
├── scripts/             # CLI utility scripts
│   └── download_data.py # Resumable dataset fetcher with safety guard
├── src/projpred/        # Installable Python package
│   ├── data/            # Path resolution and Leave-One-Animal-Out splits
│   ├── evaluation/      # Multi-label AUROC, PR-AUC, F1 metrics
│   └── models/          # Baseline and advanced predictors
└── tests/               # Pytest suite
```

---

## Environment Setup (Windows PowerShell, No Admin Rights)

### 1. Configure Data Directory
To keep large data files outside the Git repository (e.g. under `C:\Local Projects\PCP-Prediction-Data`), set the `PROJPRED_DATA_DIR` environment variable for your user in PowerShell:

```powershell
# Set permanently for your user account (no admin required):
[System.Environment]::SetEnvironmentVariable("PROJPRED_DATA_DIR", "C:\Local Projects\PCP-Prediction-Data", "User")

# Or set for the current PowerShell session:
$env:PROJPRED_DATA_DIR = "C:\Local Projects\PCP-Prediction-Data"
```

Alternatively, copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```

### 2. Activate Virtual Environment
If PowerShell blocks script execution, allow local scripts for your user (no admin rights needed):
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Activate the virtual environment:
```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Verify Installation & Run Tests
```powershell
# Run the test suite:
pytest

# Run the linter:
ruff check src tests

# Verify download script safety guard:
python scripts/download_data.py --dry-run
```
