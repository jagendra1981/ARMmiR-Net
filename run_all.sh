#!/usr/bin/env bash
# =====================================================================================
# ARMmiR-Net: complete pipeline on one multi-GPU node (written for the 8-GPU DGX H200).
#   1. edit the paths below    2. bash run_all.sh    3. send ARMmiR-Net_results.zip
# Every step is timed (logs/timings.tsv). Steps whose outputs already exist are skipped,
# so the script can simply be restarted after an interruption.
# =====================================================================================
set -euo pipefail

# ---------- paths: EDIT THESE ----------
MIRNA_SHEET=gdc_mirna_sample_sheet.tsv     # GDC sample sheet of the miRNA isoform files
MIRNA_DIR=gdc_mirna                        # gdc-client download folder for the miRNA files
SLIDE_DIR=gdc_slides                       # gdc-client download folder for the diagnostic slides
GFF3=hsa_v21.gff3                          # miRBase v21 genome annotation
CDR=TCGA-CDR-SupplementalTableS1.xlsx      # TCGA Pan-Cancer Clinical Data Resource
MTI=hsa_MTI.xlsx                           # miRTarBase human interactions
GMT=hallmark.gmt                           # gene sets for enrichment
QC_PASS=qc_pass.txt                        # HistoQC: barcodes of patients whose slides passed QC
NGPU=8
EPOCHS=60
# ---------------------------------------

mkdir -p logs data runs results
TIMES=logs/timings.tsv; [ -f "$TIMES" ] || echo -e "step\tseconds" > "$TIMES"
step() { local name=$1; shift; local t0=$(date +%s); echo "== $name"; "$@"; echo -e "$name\t$(( $(date +%s) - t0 ))" >> "$TIMES"; }
pip freeze > logs/pip_freeze.txt; python --version > logs/python_version.txt 2>&1; nvidia-smi > logs/nvidia_smi.txt || true

# ---------- 1. tests, splits ----------
step tests bash -c "PYTHONPATH=. python tests/test_model.py && PYTHONPATH=. python tests/test_features.py"
[ -f results/splits/splits.csv ] || step splits python scripts/make_splits.py \
    --patients results/cohort/paired_patients.csv --qc-pass "$QC_PASS" --out results/splits

# ---------- 2. features ----------
[ -f data/mirna_features.npz ] || step mirna_features python scripts/extract_mirna_features.py \
    --sheet "$MIRNA_SHEET" --data-dir "$MIRNA_DIR" --gff3 "$GFF3" --patients results/splits/splits.csv --out data/mirna_features.npz
[ -f data/mirna_normal_features.npz ] || step mirna_normal_features python scripts/extract_mirna_features.py --normal \
    --sheet "$MIRNA_SHEET" --data-dir "$MIRNA_DIR" --gff3 "$GFF3" --patients results/splits/splits.csv --out data/mirna_normal_features.npz
extract_patches() {
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g python scripts/extract_patch_features.py --slides-dir "$SLIDE_DIR" --out-dir data/patch_features \
        --encoder uni --macenko --patients results/splits/splits.csv --shard $g --num-shards $NGPU > logs/patches_$g.log 2>&1 &
  done; wait
}
step patch_features extract_patches
[ -f data/survival.csv ] || step survival_file python -c "
import pandas as pd; d=pd.read_excel('$CDR')
d[['bcr_patient_barcode','OS.time','OS']].set_axis(['patient','time','event'],axis=1).to_csv('data/survival.csv',index=False)"

# ---------- 3. all training runs, spread over the GPUs ----------
COMMON="--splits results/splits/splits.csv --mirna data/mirna_features.npz --patch-dir data/patch_features --survival data/survival.csv --epochs $EPOCHS"
JOBS=()
for f in 0 1 2 3 4 final; do
  if [ "$f" = final ]; then SPLIT="--final --val-fold 0"; else SPLIT="--fold $f"; fi
  JOBS+=("armmirnet_$f|$SPLIT")
  JOBS+=("mirna_only_$f|$SPLIT --modality mirna")
  JOBS+=("histo_only_$f|$SPLIT --modality histo")
  for m in abmil transmil late_fusion kronecker guided_coattn; do JOBS+=("${m}_$f|$SPLIT --model $m"); done
done
for a in "abl_no_ratio|--mirna-feats no_ratio" "abl_ratio_only|--mirna-feats ratio_only" "abl_L1|--layers 1" \
         "abl_no_survival|--lam 0" "abl_no_moddrop|--modality-dropout 0"; do
  JOBS+=("${a%%|*}_final|--final --val-fold 0 ${a#*|}")
done
run_jobs() {
  local i=0
  for job in "${JOBS[@]}"; do
    name=${job%%|*}; args=${job#*|}
    if [ -f "runs/$name/history.csv" ]; then continue; fi
    g=$(( i % NGPU )); i=$((i+1))
    CUDA_VISIBLE_DEVICES=$g python scripts/train.py $COMMON $args --out runs/$name > logs/train_$name.log 2>&1 &
    if (( i % NGPU == 0 )); then wait; fi
  done; wait
}
step training run_jobs
svm_runs() {
  for f in 0 1 2 3 4; do [ -f runs/svm_chen2018_$f/predictions_val.csv ] || \
    python scripts/baseline_svm.py --splits results/splits/splits.csv --mirna data/mirna_features.npz --fold $f --out runs/svm_chen2018_$f; done
  [ -f runs/svm_chen2018_final/predictions_test.csv ] || \
    python scripts/baseline_svm.py --splits results/splits/splits.csv --mirna data/mirna_features.npz --final --val-fold 0 --out runs/svm_chen2018_final
}
step svm svm_runs

# ---------- 4. evaluation ----------
evaluate_all() {
  for d in runs/*_final; do
    n=$(basename "$d" _final)
    [ -f "$d/predictions_test.csv" ] && python scripts/evaluate.py metrics "$d/predictions_test.csv" \
        --calib "$d/predictions_val.csv" --out "results/eval/$n" > "logs/eval_$n.log"
    [ "$n" != armmirnet ] && [ -f "$d/predictions_test.csv" ] && python scripts/evaluate.py compare \
        runs/armmirnet_final/predictions_test.csv "$d/predictions_test.csv" --out "results/eval/armmirnet_vs_$n" > "logs/cmp_$n.log"
  done
  for drop in mirna histo; do
    python scripts/evaluate.py metrics runs/armmirnet_final/predictions_test_no_$drop.csv \
        --calib runs/armmirnet_final/predictions_val.csv --out results/eval/armmirnet_no_$drop > logs/eval_no_$drop.log
  done
}
step evaluation evaluate_all

# ---------- 5. biomarkers ----------
step survival python scripts/survival_analysis.py --mirna data/mirna_features.npz --normal-mirna data/mirna_normal_features.npz \
    --splits results/splits/splits.csv --cdr "$CDR" --endpoint OS --out results/survival
step enrichment python scripts/enrichment_analysis.py --hairpins results/survival/confirmed.csv --gff3 "$GFF3" \
    --mirtarbase "$MTI" --gmt "$GMT" --out results/enrichment

# ---------- 6. summary tables and the zip to send ----------
step collect python scripts/collect_results.py --runs runs --results results --logs logs --out ARMmiR-Net_results.zip
echo "Done. Send ARMmiR-Net_results.zip"
