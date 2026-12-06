# ARMmiR-Net

Multi-modal learning of miRNA arm-switching and histopathological features for pan-cancer
classification and prognostic biomarker discovery.

> Status: under revision. This repository contains the cohort reconstruction and a reference implementation
> of the revised model. Training configs, trained weights and evaluation scripts will be added as experiments are re-run.

## Repository layout

```
armmirnet/
  features.py                 # tumour-only miRNA arm features from GDC isoform files (miRBase v21)
  model.py                    # MASM tokens + MIL patch tokens + bidirectional cross-attention + heads
  losses.py                   # class-weighted cross-entropy + Cox partial likelihood with censoring
tests/
  test_model.py, test_features.py
scripts/
  p1_rebuild_tcga_cohort.py   # rebuilds the paired miRNA-Seq + H&E cohort from GDC metadata
results/cohort/
  cohort_counts.csv           # per-project counts (paired, tumour/normal miRNA, DX slides, OS/PFI)
  cohort_table.tex            # LaTeX table for the manuscript
  cohort_flags.txt            # projects that need exclusion or special handling
  paired_patients.csv         # patient-level list used to build train/val/test splits
  PROVENANCE.md               # data release, query filters and rules
```

## Cohort summary (GDC Data Release 46.0)

| | Value |
|---|---|
| TCGA projects with paired data | 32 of 33 (LAML has no diagnostic slides) |
| Patients with tumour miRNA-Seq + DX slide | 9,230 |
| ...of whom have a matched normal miRNA sample | 608 |
| Paired patients with OS (events) | 9,077 (2,632) |
| Paired patients with PFI (events) | 9,069 (3,000) |

## Model (revised)

- **Tumour-only inference:** one token per two-arm pre-miRNA (932 in miRBase v21) with
  [Ratio_5p, log2 total RPM, expressed flag]; matched normal tissue is not needed.
- **Slides as MIL bags:** frozen patch-encoder embeddings (default f = 1024), gated-attention pooling.
- **Token-level bidirectional cross-attention** (d = 256, 4 heads, 2 blocks).
- **Missing modality:** learned missing tokens + modality dropout, so the model runs on either modality alone.
- **Trainable parameters:** 4,000,291 (patch encoder frozen, not counted).

Run the tests:

```bash
PYTHONPATH=. python tests/test_model.py
PYTHONPATH=. python tests/test_features.py
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/p1_rebuild_tcga_cohort.py --from-api \
    --cdr TCGA-CDR-SupplementalTableS1.xlsx --save-api-tables
```

## Data

All data are public from the NCI Genomic Data Commons (https://portal.gdc.cancer.gov) and the
TCGA Pan-Cancer Clinical Data Resource (Liu et al., Cell 2018). No patient data are stored in this repository
beyond public TCGA barcodes.

## License

MIT
