#!/usr/bin/env bash
# Runs run_all.sh end to end on small random test inputs (CPU, a few minutes) to check that every step,
# summary table and figure works before the DGX run. Output: pipeline_test/ (delete it afterwards).
#   bash tests/pipeline_test.sh
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
T=${1:-pipeline_test}
rm -rf "$T"; python "$REPO/tests/make_test_inputs.py" --out "$T"
cd "$T"
NGPU=2 EPOCHS=3 EVAL_B=100 SKIP_PATCHES=1 CDR=test_cdr.csv GFF3=test.gff3 MTI=test_mti.csv GMT=test.gmt QC_PASS=qc_pass.txt \
EXTRA_TRAIN="--d 32 --heads 2 --batch-size 16 --workers 0 --max-patches 64 --patience 3" \
  bash "$REPO/run_all.sh"
echo; echo "== check"
python - <<'PY'
import pandas as pd, os, zipfile
m = pd.read_csv("results/summary/main_results.csv"); print("main_results rows:", len(m), list(m.method))
assert len(m) == 9, "expected 9 methods"
for f in ["significance", "cv", "ablation", "robustness"]:
    d = pd.read_csv(f"results/summary/{f}.csv"); print(f, d.shape, "empty cells:", int(d.isna().sum().sum()))
figs = sorted(x for x in os.listdir("results/figures") if x.endswith(".pdf")); print("figures:", figs)
print("zip files:", len(zipfile.ZipFile("ARMmiR-Net_results.zip").namelist()))
print("PIPELINE TEST PASSED")
PY
