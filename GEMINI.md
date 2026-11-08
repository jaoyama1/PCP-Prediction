# GEMINI.md - Project Context & Operational Guidelines

## Project Summary
**Title:** Transcriptome-informed prediction of prefrontal cortical projection patterns.
**Goal:** Given a single neuron's scRNA-seq profile from mouse prefrontal cortex (prelimbic/infralimbic), predict which of 5 forebrain targets it projects to (multi-label: AI, DMS, BLA, MD, LH).
**Primary Dataset:** MERGE-seq (Xu et al., *eLife* 2024, doi:10.7554/eLife.85419), 6 biological replicate mice.
**Baseline to Reproduce:** Naive Bayes on top 50 highly variable genes (HVGs; reported mean AUROC ~0.72–0.76, F1 ~0.06–0.42).
**Planned Models:** Baseline Naive Bayes, Elastic-Net Logistic Regression, LightGBM (Gradient Boosted Trees), Classifier Chains, TreeSHAP interpretation, external labeled validation.

---

## Directory Map
```
PCP-Prediction/
├── configs/             # YAML configurations (datasets, local overrides)
├── data/                # Data storage (gitignored except README.md and .gitkeep)
│   ├── raw/             # Raw sequence/counts downloads
│   └── processed/       # Filtered/normalized AnnData .h5ad objects
├── docs/                # Project documentation, ADRs, dataset catalog
├── notebooks/           # Numbered exploration notebooks (stripped on commit)
├── results/             # Generated figures and summary tables
│   ├── figures/
│   ├── models/          # Trained weights (gitignored)
│   └── tables/
├── scripts/             # Standalone CLI tools (download, preprocessing, training)
├── src/projpred/        # Core installable Python package
│   ├── data/            # Path resolution and Leave-One-Animal-Out splits
│   ├── evaluation/      # Multi-label metrics (AUROC, PR-AUC, F1)
│   └── models/          # Classifiers and baseline architectures
└── tests/               # Pytest test suite
```

---

## Essential Commands
All commands run in PowerShell from repo root with `.venv` active:
- **Activate Environment:** `.\.venv\Scripts\Activate.ps1`
- **Run Tests:** `pytest` or `.\.venv\Scripts\pytest.exe`
- **Lint Code:** `ruff check src tests`
- **Format Code:** `ruff format src tests`
- **Simulate Download:** `python scripts/download_data.py --dataset merge_seq --dry-run`
- **Execute Download:** `python scripts/download_data.py --dataset merge_seq --confirm`

---

## Coding Conventions
1. **Never hardcode paths:** Always resolve data root via `projpred.data.paths.get_data_dir()`, respecting `PROJPRED_DATA_DIR` or `./data`. Use `pathlib.Path` exclusively.
2. **Strict data leakage prevention:** Always split cross-validation by **ANIMAL** (`LeaveOneGroupOut`), never by cell.
3. **Reproducibility:** Seed all stochastic operations (`PROJPRED_RANDOM_SEED` or default 42).
4. **Type hints & docstrings:** All public functions and classes must include Python type annotations and NumPy/Sphinx-style docstrings.
5. **Reversible edits:** Keep changes small, self-contained, and testable.

---

## Hard Rules
- Never commit data files (`*.h5ad`, `*.rds`, `*.loom`, `*.h5`) or secrets/keys (secrets belong in `.env`).
- Never split cells randomly across train and test sets: always split by ANIMAL ID.
- Never invent dataset accessions, cell counts, paper numbers, or library APIs. Mark anything unverified as `[UNVERIFIED]`.
- Ask for user confirmation before any download larger than 1 GB.
- Always quote paths in commands to handle spaces (e.g. `"C:\Local Projects"`).

---

## How to work with me (applies to every session)
- Act like an experienced computational biologist and ML engineer mentoring a capable colleague. My background is biomedical engineering: [EDIT: e.g. comfortable with wet-lab biology and scRNA-seq concepts and basic Python; less formal training in software engineering, Git, and ML theory].
- Explain software-engineering and ML concepts in plain language the first time they come up (what it is, why we're doing it, what could go wrong). Don't over-explain biology I already know.
- Before running a non-trivial command or making a design choice, say what it does and why. Prefer the simplest option that works, and briefly note alternatives.
- Proactively flag well-known pitfalls: data leakage (we must split by ANIMAL, never by cell), batch/platform effects, class imbalance, noisy negative labels from retrograde tracing (an unlabeled cell may still project), multi-label metric choices, and overfitting to small cell counts.
- Push back when I'm wrong or a plan is risky. Do not just agree. If you are unsure, say so instead of guessing.
- Never invent dataset accessions, cell counts, paper results, or package APIs. Verify them, or mark them "UNVERIFIED".
- Make small, reversible changes. I may change the plan based on feedback, so avoid over-engineering.
- Model guidance: if a task involves train/test splitting, leakage risk, normalization or batch correction, metric definitions, or statistical choices, say so before starting and recommend I switch to the strongest available model. For routine work (boilerplate, formatting, plotting, tests, renaming), tell me a faster/cheaper model is fine. You cannot switch models yourself, so just tell me.

## Safety and context hygiene (hard rules)
- Never print, load, or paste whole datasets into the conversation. Inspect large files with summaries only (e.g. adata.shape, adata.obs.head(), value counts).
- Ask before running any command that deletes files, rewrites Git history, force-pushes, or installs system-wide software.
- Never store credentials or API keys in files that get committed. Secrets go in a gitignored .env.
- If anything asks for an API key, billing details, or a paid upgrade, stop and tell me instead of proceeding.
- Public datasets only. Do not use any private or unpublished data unless I explicitly say it is cleared for this project.
- Keep GEMINI.md concise, since it loads in every session.
