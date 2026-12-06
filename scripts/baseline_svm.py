#!/usr/bin/env python3
"""
Baseline: RBF-kernel SVM on tumour miRNA arm ratios, following the classifier used by Chen et al.
(EBioMedicine 2018) for arm-switched miRNAs, applied to the same patients and splits as ARMmiR-Net.

* Features: Ratio_5p of the 932 two-arm pre-miRNAs; the top-k pre-miRNAs are selected inside the
  training data only (between-class F statistic), k chosen by validation macro-F1.
* Hyperparameters C, gamma and k are tuned on the validation fold; the test set is predicted once.
* Output: predictions_val.csv / predictions_test.csv in the same format as train.py, so that
  evaluate.py can score and compare it directly.

  python scripts/baseline_svm.py --splits results/splits/splits.csv --mirna data/mirna_features.npz \
      --final --val-fold 0 --out runs/svm_chen2018
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from armmirnet.features import select_hairpins_in_fold  # noqa: E402


def frame(patients, y, classes, scores):
    df = pd.DataFrame({"patient": patients, "y_true": [classes[i] for i in y]})
    df["y_pred"] = [classes[i] for i in scores.argmax(1)]
    for j, c in enumerate(classes):
        df[f"logit_{c}"] = scores[:, j]
    df["risk"] = 0.0
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--mirna", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--val-fold", type=int, default=0)
    ap.add_argument("--k", type=int, nargs="+", default=[50, 100, 200, 932])
    ap.add_argument("--C", type=float, nargs="+", default=[0.1, 1, 10, 100])
    ap.add_argument("--gamma", nargs="+", default=["scale", "1e-3", "1e-2"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    z = np.load(a.mirna, allow_pickle=False)
    R = {p: x[:, 0] for p, x in zip(z["patients"], z["X"])}
    sp = pd.read_csv(a.splits); sp = sp[sp.patient.isin(R)]
    classes = sorted(sp.project.unique()); cidx = {c: i for i, c in enumerate(classes)}
    vf = a.val_fold if a.final else a.fold
    tr = sp[(sp.set == "trainval") & (sp.fold != vf)]; va = sp[(sp.set == "trainval") & (sp.fold == vf)]
    Xtr = np.stack([R[p] for p in tr.patient]); ytr = np.array([cidx[c] for c in tr.project])
    Xva = np.stack([R[p] for p in va.patient]); yva = np.array([cidx[c] for c in va.project])
    order = select_hairpins_in_fold(Xtr[:, :, None], ytr)      # ranking on training patients only

    best = (-1, None)
    for k in a.k:
        cols = order[:k]
        sc = StandardScaler().fit(Xtr[:, cols])
        for C in a.C:
            for g in a.gamma:
                gam = g if g == "scale" else float(g)
                m = SVC(C=C, gamma=gam, kernel="rbf", class_weight="balanced", decision_function_shape="ovr",
                        random_state=a.seed).fit(sc.transform(Xtr[:, cols]), ytr)
                f1 = f1_score(yva, m.predict(sc.transform(Xva[:, cols])), average="macro")
                if f1 > best[0]:
                    best = (f1, (k, C, g, m, sc, cols))
    f1, (k, C, g, m, sc, cols) = best
    json.dump({"k": int(k), "C": C, "gamma": g, "val_macro_f1": f1, "classes": classes,
               "n_train": len(tr), "n_val": len(va)}, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    frame(va.patient.tolist(), yva, classes, m.decision_function(sc.transform(Xva[:, cols]))) \
        .to_csv(os.path.join(a.out, "predictions_val.csv"), index=False)
    print(f"best k={k} C={C} gamma={g} val macro-F1={f1:.4f}")
    if a.final:
        te = sp[sp.set == "test"]
        Xte = np.stack([R[p] for p in te.patient]); yte = np.array([cidx[c] for c in te.project])
        frame(te.patient.tolist(), yte, classes, m.decision_function(sc.transform(Xte[:, cols]))) \
            .to_csv(os.path.join(a.out, "predictions_test.csv"), index=False)
        print("wrote predictions_test.csv")


if __name__ == "__main__":
    main()
