# Provenance of the cohort counts

- **Source:** NCI Genomic Data Commons API (`https://api.gdc.cancer.gov/files`)
- **GDC data release:** Data Release 46.0 (10 August 2026)
- **Queried on:** 6 December 2026
- **miRNA files:** program = TCGA, data_type = "Isoform Expression Quantification", experimental_strategy = "miRNA-Seq" -> 11,441 files
- **Slides:** program = TCGA, data_type = "Slide Image", experimental_strategy = "Diagnostic Slide" -> 11,901 files
- **Survival:** TCGA Pan-Cancer Clinical Data Resource, `TCGA-CDR-SupplementalTableS1.xlsx`
  (GDC file 1b5f413e-a8d1-4d10-92eb-7c4ae739ed81; Liu J et al., Cell 2018;173(2):400-416), sheet "TCGA-CDR", 11,160 patients.

## Rules
- Patient = first 12 characters of the TCGA barcode.
- Tumour sample codes: 01, 02, 03, 05, 06, 07. Normal: 11 (Solid Tissue Normal).
- Paired = patient has >=1 tumour miRNA isoform file AND >=1 DX slide from a tumour sample.
- Survival available = paired patient with numeric status and time > 0 in TCGA-CDR (OS and PFI separately).

## How these files were produced
The counts were computed from the GDC API metadata with the same rules as
`scripts/p1_rebuild_tcga_cohort.py` (logic run in a browser session against the API,
because the build machine had no direct access to api.gdc.cancer.gov).
To reproduce independently:

    pip install -r requirements.txt
    python scripts/p1_rebuild_tcga_cohort.py --from-api --cdr TCGA-CDR-SupplementalTableS1.xlsx --save-api-tables

Counts can change slightly with later GDC releases; always report the release number.
