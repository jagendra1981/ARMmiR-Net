#!/usr/bin/env python3
"""
Draw every results figure of the paper from the outputs of run_all.sh (no numbers are typed by hand).

  python scripts/make_figures.py --runs runs --results results --out figures

Writes PDF (vector, for LaTeX) and PNG (preview) of:
  fig_main_results   macro-F1 and macro-AUROC with 95% CIs, every method          (tab:main_results)
  fig_confusion      row-normalised confusion matrix of ARMmiR-Net on the test set (fig:confusion)
  fig_perclass       per-class F1: ARMmiR-Net vs miRNA-only vs slide-only          (tab:classwise)
  fig_calibration    reliability diagram before / after temperature scaling        (fig:calibration)
  fig_ablation       macro-F1 of the ablations                                     (tab:ablation)
  fig_training       training / validation curves of the final models
  fig_attention      mean miRNA-token attention per cancer type + patch attention  (fig:attention)
  fig_km_*           Kaplan-Meier curves copied from results/survival              (fig:km)
A method or file that is missing is skipped with a note, so the script also runs on partial results.
"""
import argparse
import glob
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import softmax  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from evaluate import fit_temperature, load  # noqa: E402

LABEL = {"armmirnet": "ARMmiR-Net", "mirna_only": "miRNA-only", "histo_only": "Slide-only",
         "svm_chen2018": "SVM (Chen 2018)", "abmil": "ABMIL", "transmil": "TransMIL-style",
         "late_fusion": "Late fusion", "kronecker": "Kronecker fusion", "guided_coattn": "Guided co-attn.",
         "abl_no_ratio": "w/o Ratio$_{5p}$", "abl_ratio_only": "Ratio$_{5p}$ only", "abl_L1": "1 fusion block",
         "abl_no_survival": "w/o survival loss", "abl_no_moddrop": "w/o modality dropout"}
METHODS = ["svm_chen2018", "abmil", "transmil", "late_fusion", "kronecker", "guided_coattn",
           "mirna_only", "histo_only", "armmirnet"]
ABL = ["armmirnet", "abl_no_ratio", "abl_ratio_only", "abl_L1", "abl_no_survival", "abl_no_moddrop"]
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
MAIN, GREY = "#1f4e79", "#9aa5b1"


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def overall(res, n):
    p = os.path.join(res, "eval", n, "overall.csv")
    return pd.read_csv(p).set_index("metric") if os.path.exists(p) else None


def fig_main(res, out):
    rows = [(m, overall(res, m)) for m in METHODS]
    rows = [(m, d) for m, d in rows if d is not None]
    if not rows:
        return print("skip fig_main_results: no results/eval/*/overall.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.32 * len(rows) + 0.8), sharey=True)
    y = np.arange(len(rows))
    for ax, met, title in zip(axes, ["macro_f1", "macro_auroc"], ["Macro-F1", "Macro-AUROC"]):
        v = np.array([d.loc[met, "value"] for _, d in rows])
        lo = v - np.array([d.loc[met, "ci_low"] for _, d in rows]); hi = np.array([d.loc[met, "ci_high"] for _, d in rows]) - v
        col = [MAIN if m == "armmirnet" else GREY for m, _ in rows]
        ax.barh(y, v, color=col, height=0.6)
        ax.errorbar(v, y, xerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
        for yi, vi, hii in zip(y, v, hi):
            ax.text(min(vi + hii, 1.0) + 0.005, yi, f"{vi:.3f}", va="center", fontsize=6.5)
        ax.set_xlim(max(0, (v - lo).min() - 0.05), 1.08); ax.set_title(title); ax.set_xlabel("test set, 95% bootstrap CI")
    axes[0].set_yticks(y); axes[0].set_yticklabels([LABEL.get(m, m) for m, _ in rows])
    save(fig, out, "fig_main_results")


def fig_confusion(res, out, name="armmirnet"):
    p = os.path.join(res, "eval", name, "confusion_matrix.csv")
    if not os.path.exists(p):
        return print("skip fig_confusion:", p, "missing")
    cm = pd.read_csv(p, index_col=0)
    nrm = cm.div(cm.sum(1).replace(0, 1), axis=0)
    k = len(cm)
    fig, ax = plt.subplots(figsize=(0.2 * k + 1.6, 0.2 * k + 1.2))
    im = ax.imshow(nrm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(k)); ax.set_xticklabels(cm.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(k)); ax.set_yticklabels(cm.index, fontsize=6)
    for i in range(k):
        for j in range(k):
            if cm.values[i, j] and (i == j or nrm.values[i, j] >= 0.05):
                ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=4.5,
                        color="white" if nrm.values[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.03, label="fraction of true class")
    save(fig, out, "fig_confusion")


def fig_perclass(res, out):
    d = {m: os.path.join(res, "eval", m, "per_class.csv") for m in ["armmirnet", "mirna_only", "histo_only"]}
    d = {m: pd.read_csv(p).set_index("class") for m, p in d.items() if os.path.exists(p)}
    if "armmirnet" not in d:
        return print("skip fig_perclass: armmirnet per_class.csv missing")
    order = d["armmirnet"].sort_values("f1").index
    x = np.arange(len(order)); w = 0.8 / len(d)
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for i, (m, df) in enumerate(d.items()):
        ax.bar(x + (i - (len(d) - 1) / 2) * w, df.loc[order, "f1"], w, label=LABEL[m],
               color=[MAIN, "#e07b39", "#6aa84f"][i])
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=90, fontsize=6.5); ax.set_ylabel("F1 (test set)")
    ax.set_ylim(0, 1.05); ax.legend(frameon=False, ncol=3, loc="lower right")
    save(fig, out, "fig_perclass")


def reliability(P, y, bins=10):
    conf, pred = P.max(1), P.argmax(1); edges = np.linspace(0, 1, bins + 1)
    c, a, n = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            c.append(conf[s].mean()); a.append((pred[s] == y[s]).mean()); n.append(s.sum())
    return np.array(c), np.array(a), np.array(n)


def fig_calibration(runs, out, name="armmirnet"):
    pt, pv = os.path.join(runs, f"{name}_final", "predictions_test.csv"), os.path.join(runs, f"{name}_final", "predictions_val.csv")
    if not (os.path.exists(pt) and os.path.exists(pv)):
        return print("skip fig_calibration: predictions of", name, "missing")
    _, _, L, y = load(pt); _, _, Lv, yv = load(pv)
    T = fit_temperature(Lv, yv)
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), sharey=True)
    for ax, P, title in zip(axes, [softmax(L, 1), softmax(L / T, 1)], ["Before", f"After temperature scaling (T = {T:.2f})"]):
        c, a, n = reliability(P, y)
        ece = np.sum(n / n.sum() * np.abs(a - c))
        ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
        ax.bar(c, a, width=0.08, color=MAIN, alpha=0.8, edgecolor="white")
        ax.set_title(f"{title}\nECE = {ece:.3f}", fontsize=7.5); ax.set_xlabel("Confidence"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel("Accuracy")
    save(fig, out, "fig_calibration")


def fig_ablation(res, out):
    rows = [(m, overall(res, m)) for m in ABL]
    rows = [(m, d) for m, d in rows if d is not None]
    if len(rows) < 2:
        return print("skip fig_ablation: fewer than 2 ablation results")
    v = np.array([d.loc["macro_f1", "value"] for _, d in rows])
    lo = v - np.array([d.loc["macro_f1", "ci_low"] for _, d in rows]); hi = np.array([d.loc["macro_f1", "ci_high"] for _, d in rows]) - v
    fig, ax = plt.subplots(figsize=(3.6, 0.3 * len(rows) + 0.7))
    y = np.arange(len(rows))
    ax.barh(y, v, color=[MAIN if m == "armmirnet" else GREY for m, _ in rows], height=0.6)
    ax.errorbar(v, y, xerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
    ax.axvline(v[0], ls=":", c=MAIN, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([LABEL.get(m, m) for m, _ in rows]); ax.invert_yaxis()
    ax.set_xlim(max(0, (v - lo).min() - 0.05), 1.0); ax.set_xlabel("Macro-F1 (test set, 95% CI)")
    save(fig, out, "fig_ablation")


def fig_training(runs, out):
    hs = [(m, os.path.join(runs, f"{m}_final", "history.csv")) for m in ["armmirnet", "mirna_only", "histo_only"]]
    hs = [(m, pd.read_csv(p)) for m, p in hs if os.path.exists(p)]
    if not hs:
        return print("skip fig_training: no history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
    for (m, h), c in zip(hs, [MAIN, "#e07b39", "#6aa84f"]):
        axes[0].plot(h.epoch, h.train_loss, c=c, lw=1, label=f"{LABEL[m]} train")
        axes[0].plot(h.epoch, h.val_loss, c=c, lw=1, ls="--", label=f"{LABEL[m]} val")
        axes[1].plot(h.epoch, h.val_macro_f1, c=c, lw=1, label=LABEL[m])
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend(frameon=False, fontsize=6)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation macro-F1"); axes[1].legend(frameon=False, fontsize=6)
    save(fig, out, "fig_training")


def fig_attention(runs, out, patch_dir=None, top=20, n_slides=2):
    p = os.path.join(runs, "armmirnet_final", "attention_mirna.csv")
    if not os.path.exists(p):
        return print("skip fig_attention: attention_mirna.csv missing (written by train.py --final for armmirnet)")
    a = pd.read_csv(p)
    mean = a.drop(columns="patient").groupby("class").mean()
    rel = mean / mean.values.mean()                                   # >1: attended more than average
    keep = rel.max(0).sort_values(ascending=False).index[:top]
    show_slides = patch_dir and os.path.exists(os.path.join(runs, "armmirnet_final", "attention_patches.h5"))
    fig = plt.figure(figsize=(7.2, 0.18 * len(rel) + 1.4))
    ax = fig.add_axes([0.08, 0.15, 0.55 if show_slides else 0.85, 0.8])
    im = ax.imshow(np.log2(rel[keep].values), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(keep))); ax.set_xticklabels([k.replace("hsa-", "") for k in keep], rotation=90, fontsize=6)
    ax.set_yticks(range(len(rel))); ax.set_yticklabels(rel.index, fontsize=6)
    ax.set_title(f"miRNA-token attention (top {len(keep)} pre-miRNAs), log$_2$ relative to mean", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.03)
    if show_slides:
        import h5py
        with h5py.File(os.path.join(runs, "armmirnet_final", "attention_patches.h5"), "r") as hf:
            pids = list(hf.keys())[:n_slides]
            for k, pid in enumerate(pids):
                w = hf[pid][:]
                with h5py.File(os.path.join(patch_dir, f"{pid}.h5"), "r") as hp:
                    xy = hp["coords"][:]
                axs = fig.add_axes([0.72, 0.15 + k * 0.42, 0.25, 0.36])
                axs.scatter(xy[:, 0], -xy[:, 1], c=w / w.max(), cmap="inferno", s=6, marker="s")
                axs.set_title(f"{pid}: patch attention", fontsize=6.5); axs.set_xticks([]); axs.set_yticks([]); axs.set_aspect("equal")
    save(fig, out, "fig_attention")


def copy_km(res, out):
    for p in sorted(glob.glob(os.path.join(res, "survival", "km_*.png")))[:8]:
        shutil.copy(p, os.path.join(out, "fig_" + os.path.basename(p)))
        print("copied", os.path.basename(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--patch-dir", default=None, help="patch-feature folder (coordinates for the attention maps)")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_main(a.results, a.out); fig_confusion(a.results, a.out); fig_perclass(a.results, a.out)
    fig_calibration(a.runs, a.out); fig_ablation(a.results, a.out); fig_training(a.runs, a.out)
    fig_attention(a.runs, a.out, a.patch_dir); copy_km(a.results, a.out)


if __name__ == "__main__":
    main()
