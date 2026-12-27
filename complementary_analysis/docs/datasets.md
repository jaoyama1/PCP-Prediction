# Dataset Catalog & Candidate Validation Registry

> [!WARNING]
> Hard Project Rule: Never invent dataset accessions, cell counts, paper results, or package APIs. Verify them, or mark them `UNVERIFIED`.
> Every entry below that has not been confirmed directly against raw metadata or GEO records is explicitly marked `[UNVERIFIED]`.

---

## 1. Primary Dataset: MERGE-seq (Xu et al., eLife 2024)

- **Study Title:** Multimodal mapping of prefrontal cortex projection neurons
- **Citation:** Xu et al., *eLife* 2024; [doi:10.7554/eLife.85419](https://doi.org/10.7554/eLife.85419)
- **Status:** Primary discovery and baseline reproduction dataset
- **Accession / Repository:** Dryad / GEO [UNVERIFIED - exact GEO accession pending check]
- **Organism:** *Mus musculus* (C57BL/6J)
- **Source Tissue:** Prefrontal cortex (prelimbic [PL] and infralimbic [IL] cortex)
- **Animals:** 6 biological replicates (individual mice)
- **Cell Count:** `[UNVERIFIED - to be confirmed from raw count matrix / AnnData]`
- **Target Projection Set (5 forebrain targets):**
  1. **AI:** Agranular Insular Cortex
  2. **DMS:** Dorsomedial Striatum
  3. **BLA:** Basolateral Amygdala
  4. **MD:** Mediodorsal Thalamic Nucleus
  5. **LH:** Lateral Hypothalamus
- **Target Architecture:** Multi-label (a single cortical neuron can project to 0, 1, or multiple collaterals)
- **Baseline Results to Reproduce (Xu et al. 2024):**
  - Model: Gaussian / Multinomial Naive Bayes trained on top 50 highly variable genes (HVGs)
  - Reported AUROC: ~0.72 – 0.76 mean per target `[UNVERIFIED - verify per target]`
  - Reported F1: ~0.06 – 0.42 `[UNVERIFIED - verify per target]`
- **Known Biological / Technical Nuances:**
  - Retrograde tracing negative labels are inherently noisy (failure of retrograde transport does not guarantee absence of axonal termination).
  - High degree of class imbalance across projection targets.
  - Inter-animal batch effects require strict Leave-One-Animal-Out cross-validation.

---

## 2. External Validation Candidate 1: SPIDER-Seq

- **Status:** External validation dataset (verified metadata; per-mouse target masking required)
- **Citation:** Sun et al., *National Science Review* / bioRxiv ([doi:10.64898/2025.12.29.696799](https://doi.org/10.64898/2025.12.29.696799))
- **Accession:** GEO `GSE273066` (`GSM8420525`–`GSM8420527`) + Hugging Face (`TigerZheng/SPIDER-web`)
- **Platform:** BD Rhapsody single-cell 3' WTA (`mm10`, Illumina NovaSeq 6000) + spatial-omics (`sp.PFC.rds`, 36 slices, 32 genes, 15 targets)
- **Animals:** 3 adult C57BL/6 mice (`Adult1`, `Adult2`, `Adult3`)
- **Source Region:** Mouse prefrontal cortex (PFC; Allen CCF regions including `MOs`, `ACAd`, `ACAv`, `PL`, `ILA`, `ORBm`, `DP`)
- **Target Overlap with MERGE-seq:** 24 scRNA-seq targets total, including `AId-I` (~`AI`), `CP-I` (broader striatum than `DMS`), `BLA-I` (~`BLA`), `MD-I` (~`MD`), and `LHA-I` (~`LH`), plus 19 additional ipsilateral/contralateral targets.
- **Technical Considerations:**
  - **Per-mouse injection asymmetry:** `Adult1` carries PT subcortical targets (`MD-I`, `LHA-I`, `DR-I`, `RE-I`, `SC-I`, `VTA-I`) whereas `Adult2`/`Adult3` carry `AId-I` and additional IT targets; authors exclude `Adult2`/`Adult3` PT barcoded cells and `CT`/`NP` barcoded cells in `Figure1.R`/`Figure2.R`. Uninjected targets must be masked per mouse rather than treated as negatives.
  - **Platform shift:** BD Rhapsody vs MERGE-seq requires gene symbol harmonization (training on shared genes) and distribution alignment.
- **Related Prior Work:** Retro-seq (Tasic et al., *Nature* 2018, `GSE115746`) and BARseq (Chen et al., *Cell* 2019, multiplexed viral barcoding + in situ sequencing).

---

## 3. External Validation Candidate 2: Retro-seq

- **Status:** Candidate external validation `[UNVERIFIED]`
- **Accession:** GSE115746 `[UNVERIFIED]`
- **Citation:** Tasic et al., *Nature* 2018 / related ALM-VISp retrograde studies `[UNVERIFIED]`
- **Platform:** SMART-seq2 (plate-based full-length transcriptomics) `[UNVERIFIED]`
- **Cell Count:** `[UNVERIFIED]`
- **Source Region:** `[UNVERIFIED - check if prefrontal cortex or visual/motor]`
- **Target Overlap:** `[UNVERIFIED - confirm projection target compatibility]`
- **Technical Considerations:** Full-length cDNA vs 3' tag-based chemistry; higher gene detection rate per cell.

---

## 4. External Validation Candidate 3: VECTORseq

- **Status:** Candidate external validation `[UNVERIFIED]`
- **Accession:** GSE189907 `[UNVERIFIED]`
- **Citation:** Cheung et al. / related retrograde viral barcoding `[UNVERIFIED]`
- **Platform:** Viral barcoding + 10x Genomics scRNA-seq `[UNVERIFIED]`
- **Cell Count:** `[UNVERIFIED]`
- **Source Region:** `[UNVERIFIED - check brain region boundaries]`
- **Target Overlap:** `[UNVERIFIED - verify overlapping injection sites]`
- **Technical Considerations:** Multiplex viral barcode efficiency and cross-contamination filtering.
