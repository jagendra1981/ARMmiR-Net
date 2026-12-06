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
  baselines.py                # re-implemented published approaches: ABMIL, TransMIL-style, late fusion
                              # (PORPOISE-style), Kronecker (Pathomic Fusion), guided co-attention (MCAT-style)
tests/
  test_model.py, test_features.py
scripts/
  p1_rebuild_tcga_cohort.py   # rebuilds the paired miRNA-Seq + H&E cohort from GDC metadata
  make_splits.py              # patient-level, site-grouped, class-stratified test set + 5 CV folds
  extract_mirna_features.py   # GDC isoform files -> tumour-only arm features (npz)
  extract_patch_features.py   # DX slides -> tissue patches -> frozen-encoder features (h5 per patient)
  train.py                    # one CV fold or final model; also unimodal baselines (--modality)
  evaluate.py                 # bootstrap CIs, per-class metrics, calibration, McNemar/DeLong, CV t-test
  baseline_svm.py             # SVM on arm ratios (Chen et al. 2018) on the same splits
  survival_analysis.py        # per-cancer multivariable Cox, BH-FDR, PH check, test-set confirmation, C-index, KM plots
  enrichment_analysis.py      # 5p vs 3p validated targets (miRTarBase), overlap, hypergeometric gene-set enrichment
results/splits/               # PROVISIONAL splits of the 9,230 paired patients (before slide QC)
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

## Tested environment

Python 3.13.18 with the exact package versions in `requirements-tested.txt`
(`pip install -r requirements-tested.txt`); `requirements.txt` lists minimum versions.

## Running the experiments (in order)

```bash
# 1. cohort and splits (re-run make_splits.py with --qc-pass after slide QC)
python scripts/make_splits.py --patients results/cohort/paired_patients.csv --out results/splits
# 2. features (download files with gdc-client first)
python scripts/extract_mirna_features.py --sheet mirna_sheet.tsv --data-dir gdc_mirna/ \
    --gff3 hsa_v21.gff3 --patients results/splits/splits.csv --out data/mirna_features.npz
# slide features: one process per GPU (8 GPUs on a DGX H200); restartable, finished patients are skipped
for g in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$g python scripts/extract_patch_features.py --slides-dir gdc_slides/ \
    --out-dir data/patch_features --encoder uni --macenko --shard $g --num-shards 8 & done; wait
# 3. 5-fold CV, then the final model (test set used once)
for f in 0 1 2 3 4; do python scripts/train.py --splits results/splits/splits.csv --mirna data/mirna_features.npz \
    --patch-dir data/patch_features --survival data/survival.csv --fold $f --out runs/fold$f; done
python scripts/train.py ... --final --val-fold 0 --out runs/final
python scripts/train.py ... --final --val-fold 0 --modality histo --out runs/histo_only
python scripts/train.py ... --final --val-fold 0 --modality mirna --out runs/mirna_only
# published approaches on identical data (main comparison table of the paper)
for m in abmil transmil late_fusion kronecker guided_coattn; do
  python scripts/train.py ... --final --val-fold 0 --model $m --out runs/$m; done
python scripts/baseline_svm.py --splits results/splits/splits.csv --mirna data/mirna_features.npz --final --out runs/svm_chen2018
# ablations (ablation table): one change at a time
python scripts/train.py ... --final --mirna-feats no_ratio --out runs/abl_no_ratio
python scripts/train.py ... --final --mirna-feats ratio_only --out runs/abl_ratio_only
python scripts/train.py ... --final --layers 1 --out runs/abl_L1
python scripts/train.py ... --final --lam 0 --out runs/abl_no_survival
python scripts/train.py ... --final --modality-dropout 0 --out runs/abl_no_moddrop
# the final ARMmiR-Net run also writes predictions_test_no_mirna.csv / _no_histo.csv (robustness table)
# 4. evaluation
python scripts/evaluate.py metrics runs/final/predictions_test.csv --calib runs/final/predictions_val.csv --out results/eval/final
python scripts/evaluate.py compare runs/final/predictions_test.csv runs/histo_only/predictions_test.csv --out results/eval/vs_histo
# 5. biomarker analyses (discovery on train/val, confirmation on test)
python scripts/survival_analysis.py --mirna data/mirna_features.npz --normal-mirna data/mirna_normal_features.npz \
    --splits results/splits/splits.csv --cdr TCGA-CDR-SupplementalTableS1.xlsx --endpoint OS --out results/survival
python scripts/enrichment_analysis.py --hairpins results/survival/confirmed.csv --gff3 hsa_v21.gff3 \
    --mirtarbase hsa_MTI.xlsx --gmt hallmark.gmt --out results/enrichment
```

Splitting rule: patients are grouped by tissue source site, except classes from fewer than 5 sites or
where one site holds more than 30% of patients; those are split per patient (listed in `split_report.txt`).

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

## One-command run (DGX, 8 GPUs)

1. Edit the paths at the top of `run_all.sh`.
2. `bash run_all.sh` (restartable; finished steps are skipped; times go to `logs/timings.tsv`).
3. Send back `ARMmiR-Net_results.zip` (results/, logs/ and the CSV/JSON files of runs/, no weights).
   Summary tables are in `results/summary/`.

## Test the pipeline before the DGX run (CPU, about 15 minutes)

    bash tests/pipeline_test.sh

Builds small random inputs (patient IDs `TEST-...`, 4 classes) in `pipeline_test/`, runs `run_all.sh` on them end to end
(every method, fold, ablation, evaluation, survival, enrichment, summary tables, figures, results zip) and checks the outputs.
The numbers it produces mean nothing; it only proves that every step works. Delete `pipeline_test/` afterwards.
`scripts/make_figures.py` draws all results figures from the outputs (also run automatically at the end of `run_all.sh`).
