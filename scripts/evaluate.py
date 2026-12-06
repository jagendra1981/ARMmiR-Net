#!/usr/bin/env python3
"""
P9/P10 - Metrics with bootstrap CIs and valid paired comparisons.

  # one model: overall + per-class metrics, confusion matrix, calibration
  python scripts/evaluate.py metrics runs/final/predictions_test.csv --calib runs/final/predictions_val.csv --out results/eval/armmirnet
  # two models on the SAME patients (held-out test set)
  python scripts/evaluate.py compare runs/final/predictions_test.csv runs/histo/predictions_test.csv --out results/eval/vs_histo
  # repeated CV: corrected resampled t-test (Nadeau & Bengio 2003) on per-fold scores
  python scripts/evaluate.py cvttest --a 0.91 0.92 0.90 0.93 0.91 --b 0.89 0.90 0.88 0.90 0.89 --n-train 6300 --n-test 1570

Prediction files come from train.py (columns: patient, y_true, y_pred, logit_<class>..., risk).
Why not Wilcoxon on 5 folds: with n = 5 the smallest attainable two-sided exact p-value is 0.0625.
"""
import argparse
import warnings
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import softmax
warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)


def load(path):
    df = pd.read_csv(path)
    classes = [c[6:] for c in df.columns if c.startswith("logit_")]
    L = df[[f"logit_{c}" for c in classes]].values
    y = np.array([classes.index(c) for c in df.y_true])
    return df, classes, L, y


def fit_temperature(L, y):
    nll = lambda T: -np.log(softmax(L / T, 1)[np.arange(len(y)), y] + 1e-12).mean()
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def ece(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def macro_auroc(P, y, K):
    present = [k for k in range(K) if 0 < (y == k).sum() < len(y)]
    return np.mean([roc_auc_score(y == k, P[:, k]) for k in present])


def scores(P, y, K):
    pred = P.argmax(1)
    top3 = np.argsort(-P, 1)[:, :3]
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", labels=np.unique(y)),
            "weighted_f1": f1_score(y, pred, average="weighted"),
            "macro_auroc": macro_auroc(P, y, K), "mcc": matthews_corrcoef(y, pred),
            "top3_accuracy": (top3 == y[:, None]).any(1).mean(), "ece": ece(P, y)}


def bootstrap(fn, n, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return np.percentile(vals, [2.5, 97.5], axis=0)


def cmd_metrics(a):
    df, classes, L, y = load(a.pred)
    K = len(classes)
    T = 1.0
    if a.calib:
        _, cc, Lv, yv = load(a.calib)
        assert cc == classes
        T = fit_temperature(Lv, yv)
    P, Pc = softmax(L, 1), softmax(L / T, 1)
    point = scores(P, y, K); point["ece_after_temperature"] = ece(Pc, y); point["temperature"] = T
    keys = [k for k in point if k not in ("temperature",)]
    ci = bootstrap(lambda i: [scores(P[i], y[i], K)[k] if k != "ece_after_temperature" else ece(Pc[i], y[i]) for k in keys], len(y), a.B)
    overall = pd.DataFrame({"metric": keys, "value": [point[k] for k in keys], "ci_low": ci[0], "ci_high": ci[1]})
    pr, rc, f1, sup = precision_recall_fscore_support(y, P.argmax(1), labels=range(K), zero_division=0)
    auc = [roc_auc_score(y == k, P[:, k]) if 0 < (y == k).sum() < len(y) else np.nan for k in range(K)]
    per = pd.DataFrame({"class": classes, "precision": pr, "recall": rc, "f1": f1, "auroc": auc, "support": sup})
    cm = pd.DataFrame(confusion_matrix(y, P.argmax(1), labels=range(K)), index=classes, columns=classes)
    pairs = [(classes[i], classes[j], int(cm.values[i, j])) for i in range(K) for j in range(K) if i != j]
    top_conf = pd.DataFrame(sorted(pairs, key=lambda x: -x[2])[:10], columns=["true", "predicted", "n"])
    os.makedirs(a.out, exist_ok=True)
    overall.to_csv(os.path.join(a.out, "overall.csv"), index=False); per.to_csv(os.path.join(a.out, "per_class.csv"), index=False)
    cm.to_csv(os.path.join(a.out, "confusion_matrix.csv")); top_conf.to_csv(os.path.join(a.out, "top_confusions.csv"), index=False)
    print(overall.round(4).to_string(index=False)); print(per.round(3).to_string(index=False)); print(top_conf.to_string(index=False))


def delong_var(pos, neg):
    """Fast DeLong structural components for one AUC (Sun & Xu 2014)."""
    m, n = len(pos), len(neg)
    allv = np.concatenate([pos, neg]); r = stats.rankdata(allv)
    rp, rn = stats.rankdata(pos), stats.rankdata(neg)
    auc = (r[:m].sum() - m * (m + 1) / 2) / (m * n)
    v10 = (r[:m] - rp) / n; v01 = 1 - (r[m:] - rn) / m
    return auc, v10, v01


def delong_paired(s1, s2, yb):
    pos, neg = yb == 1, yb == 0
    a1, x1, y1 = delong_var(s1[pos], s1[neg]); a2, x2, y2 = delong_var(s2[pos], s2[neg])
    S10 = np.cov(np.vstack([x1, x2])); S01 = np.cov(np.vstack([y1, y2]))
    S = S10 / pos.sum() + S01 / neg.sum()
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a1 - a2) / np.sqrt(var) if var > 0 else 0.0
    return a1, a2, 2 * stats.norm.sf(abs(z))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def cmd_compare(a):
    dA, cA, LA, yA = load(a.pred_a); dB, cB, LB, yB = load(a.pred_b)
    assert cA == cB, "class lists differ"
    m = dA[["patient"]].merge(dB[["patient"]].reset_index(), on="patient")
    iA = dA.reset_index().set_index("patient").loc[m.patient, "index"].values; iB = m["index"].values
    PA, PB, y = softmax(LA[iA], 1), softmax(LB[iB], 1), yA[iA]
    cA_ok, cB_ok = PA.argmax(1) == y, PB.argmax(1) == y
    b, c = int((cA_ok & ~cB_ok).sum()), int((~cA_ok & cB_ok).sum())
    p_mcn = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    K = len(cA); rng = np.random.default_rng(0); d_auc, d_f1 = [], []
    for _ in range(a.B):
        i = rng.integers(0, len(y), len(y))
        d_auc.append(macro_auroc(PA[i], y[i], K) - macro_auroc(PB[i], y[i], K))
        d_f1.append(f1_score(y[i], PA[i].argmax(1), average="macro") - f1_score(y[i], PB[i].argmax(1), average="macro"))
    boot_p = lambda d: min(1.0, 2 * min((np.array(d) <= 0).mean(), (np.array(d) >= 0).mean()))
    per = []
    for k in range(K):
        yb = (y == k).astype(int)
        if 0 < yb.sum() < len(yb):
            a1, a2, p = delong_paired(PA[:, k], PB[:, k], yb); per.append((cA[k], a1, a2, p))
    per = pd.DataFrame(per, columns=["class", "auroc_a", "auroc_b", "p_delong"]); per["p_holm"] = holm(per.p_delong)
    res = {"n_patients": int(len(y)), "acc_a": float(cA_ok.mean()), "acc_b": float(cB_ok.mean()),
           "mcnemar_b_only_a_right": b, "mcnemar_c_only_b_right": c, "mcnemar_p_exact": float(p_mcn),
           "macro_auroc_diff": float(macro_auroc(PA, y, K) - macro_auroc(PB, y, K)),
           "macro_auroc_diff_ci": list(np.percentile(d_auc, [2.5, 97.5])), "macro_auroc_diff_p_boot": boot_p(d_auc),
           "macro_f1_diff_ci": list(np.percentile(d_f1, [2.5, 97.5])), "macro_f1_diff_p_boot": boot_p(d_f1)}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "comparison.json"), "w"), indent=2)
    per.to_csv(os.path.join(a.out, "per_class_delong.csv"), index=False)
    print(json.dumps(res, indent=2)); print(per.round(4).to_string(index=False))


def cmd_cvttest(a):
    d = np.array(a.a) - np.array(a.b); k = len(d)
    var = d.var(ddof=1) * (1 / k + a.n_test / a.n_train)
    t = d.mean() / np.sqrt(var) if var > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), k - 1)
    print(json.dumps({"mean_diff": d.mean(), "t": t, "df": k - 1, "p": p}, indent=2))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("metrics"); m.add_argument("pred"); m.add_argument("--calib"); m.add_argument("--B", type=int, default=1000); m.add_argument("--out", default="results/eval")
    c = sub.add_parser("compare"); c.add_argument("pred_a"); c.add_argument("pred_b"); c.add_argument("--B", type=int, default=1000); c.add_argument("--out", default="results/eval/compare")
    t = sub.add_parser("cvttest"); t.add_argument("--a", type=float, nargs="+", required=True); t.add_argument("--b", type=float, nargs="+", required=True)
    t.add_argument("--n-train", type=int, required=True); t.add_argument("--n-test", type=int, required=True)
    a = ap.parse_args()
    {"metrics": cmd_metrics, "compare": cmd_compare, "cvttest": cmd_cvttest}[a.cmd](a)


if __name__ == "__main__":
    main()
