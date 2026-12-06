#!/usr/bin/env python3
"""
Collect every result into summary tables and pack what is needed for the paper into one zip.

Reads runs/<method>_<fold|final>/ (predictions, history, config) and results/ (eval, survival,
enrichment, splits). Writes results/summary/:
  main_results.csv        test-set metrics (with 95% CIs) of every method
  significance.csv        paired tests of ARMmiR-Net against every method + corrected CV t-test
  cv.csv                  mean and SD over the five folds (validation macro-F1 and macro-AUROC)
  ablation.csv, robustness.csv
then zips results/, logs/ and the small files of runs/ (no model weights).

  python scripts/collect_results.py --runs runs --results results --logs logs --out ARMmiR-Net_results.zip
"""
import argparse
import glob
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from evaluate import load, macro_auroc  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.special import softmax  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

METHODS = ["armmirnet", "mirna_only", "histo_only", "svm_chen2018", "abmil", "transmil",
           "late_fusion", "kronecker", "guided_coattn"]
ABLATIONS = ["abl_no_ratio", "abl_ratio_only", "abl_L1", "abl_no_survival", "abl_no_moddrop"]


def overall(results, name):
    p = os.path.join(results, "eval", name, "overall.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p).set_index("metric")
    return {m: f"{d.loc[m, 'value']:.4f} [{d.loc[m, 'ci_low']:.4f}, {d.loc[m, 'ci_high']:.4f}]" for m in d.index}


def fold_scores(runs, name):
    out = []
    for f in range(5):
        p = os.path.join(runs, f"{name}_{f}", "predictions_val.csv")
        if os.path.exists(p):
            _, classes, L, y = load(p)
            P = softmax(L, 1)
            out.append((f1_score(y, P.argmax(1), average="macro"), macro_auroc(P, y, len(classes))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default="ARMmiR-Net_results.zip")
    a = ap.parse_args()
    S = os.path.join(a.results, "summary"); os.makedirs(S, exist_ok=True)

    rows = []
    for m in METHODS:
        o = overall(a.results, m)
        if o:
            cfg = os.path.join(a.runs, f"{m}_final", "config.json")
            params = json.load(open(cfg)).get("trainable_params", "") if os.path.exists(cfg) else ""
            rows.append({"method": m, "trainable_params": params, **o})
    pd.DataFrame(rows).to_csv(os.path.join(S, "main_results.csv"), index=False)

    cv, sig = [], []
    ref = fold_scores(a.runs, "armmirnet")
    ntr = nte = None
    cfg = os.path.join(a.runs, "armmirnet_0", "config.json")
    if os.path.exists(cfg):
        c = json.load(open(cfg)); ntr, nte = c.get("n_train"), c.get("n_val")
    for m in METHODS:
        fs = fold_scores(a.runs, m)
        if fs:
            f1s, aucs = zip(*fs)
            cv.append({"method": m, "folds": len(fs), "macro_f1_mean": np.mean(f1s), "macro_f1_sd": np.std(f1s, ddof=1) if len(fs) > 1 else np.nan,
                       "macro_auroc_mean": np.mean(aucs), "macro_auroc_sd": np.std(aucs, ddof=1) if len(fs) > 1 else np.nan})
        if m == "armmirnet":
            continue
        row = {"method": m}
        cp = os.path.join(a.results, "eval", f"armmirnet_vs_{m}", "comparison.json")
        if os.path.exists(cp):
            row.update(json.load(open(cp)))
        dp = os.path.join(a.results, "eval", f"armmirnet_vs_{m}", "per_class_delong.csv")
        if os.path.exists(dp):
            row["classes_delong_holm_lt_0.05"] = int((pd.read_csv(dp).p_holm < 0.05).sum())
        if fs and ref and len(fs) == len(ref) and ntr and nte:
            d = np.array([r[0] for r in ref]) - np.array([x[0] for x in fs]); k = len(d)
            var = d.var(ddof=1) * (1 / k + nte / ntr)
            t = d.mean() / np.sqrt(var) if var > 0 else np.inf
            row["cv_corrected_t_p"] = 2 * stats.t.sf(abs(t), k - 1)
        sig.append(row)
    pd.DataFrame(cv).to_csv(os.path.join(S, "cv.csv"), index=False)
    pd.DataFrame(sig).to_csv(os.path.join(S, "significance.csv"), index=False)
    pd.DataFrame([{"configuration": n, **(overall(a.results, n) or {})} for n in ["armmirnet"] + ABLATIONS + ["mirna_only", "histo_only"]]) \
        .to_csv(os.path.join(S, "ablation.csv"), index=False)
    pd.DataFrame([{"setting": n, **(overall(a.results, n) or {})} for n in ["armmirnet", "armmirnet_no_mirna", "armmirnet_no_histo"]]) \
        .to_csv(os.path.join(S, "robustness.csv"), index=False)

    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for root in (a.results, a.logs):
            for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
                if os.path.isfile(p):
                    z.write(p)
        for p in glob.glob(os.path.join(a.runs, "*", "*")):
            if re.search(r"\.(csv|json)$", p):      # predictions, history, config; no weights
                z.write(p)
    print(f"summary tables in {S}; wrote {a.out}")


if __name__ == "__main__":
    main()
