#!/usr/bin/env python3
"""
P4/P5 - Leakage-safe patient splits.

* Unit = patient (TCGA barcode[:12]); one patient never appears in two sets.
* Grouped by tissue source site (TSS = barcode characters 6-7, e.g. TCGA-**A2**-A04P): all patients from
  one site go to the same set, so the model cannot exploit site-specific staining or processing.
* Stratified by cancer type (StratifiedGroupKFold), so every set keeps roughly the class proportions.
* A held-out test set (~15%) is drawn first and used ONCE; the remaining patients get 5 CV folds.

Usage:
  python scripts/make_splits.py --patients results/cohort/paired_patients.csv \
      [--qc-pass qc_pass.txt] [--min-class 0] [--seed 2026] --out results/splits

Outputs: splits.csv (patient, project, tss, set, fold), split_counts.csv, split_counts.tex, split_report.txt
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", required=True, help="paired_patients.csv from the P1 script")
    ap.add_argument("--qc-pass", help="optional text file: one patient barcode per line that passed slide QC")
    ap.add_argument("--exclude-projects", default="LAML", help="comma-separated projects to drop")
    ap.add_argument("--min-class", type=int, default=0, help="drop classes with fewer patients than this")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--min-sites", type=int, default=5,
                    help="classes from fewer tissue source sites are split per patient instead of per site")
    ap.add_argument("--max-site-share", type=float, default=0.30,
                    help="classes where one site holds more than this share of patients are split per patient")
    ap.add_argument("--out", default="results/splits")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.patients)
    df = df.rename(columns={"patient_barcode": "patient"})
    df["tss"] = df["patient"].str.slice(5, 7)
    report = [f"input patients: {len(df)}"]
    excl = [p for p in a.exclude_projects.split(",") if p]
    df = df[~df["project"].isin(excl)]
    report.append(f"after excluding {excl}: {len(df)}")
    if a.qc_pass:
        keep = set(open(a.qc_pass).read().split())
        df = df[df["patient"].isin(keep)]
        report.append(f"after slide QC: {len(df)}")
    counts = df["project"].value_counts()
    small = counts[counts < a.min_class].index.tolist()
    if small:
        df = df[~df["project"].isin(small)]
        report.append(f"dropped classes with <{a.min_class} patients: {small} -> {len(df)}")
    df = df.reset_index(drop=True)

    nsites = df.groupby("project")["tss"].nunique()
    share = df.groupby("project")["tss"].agg(lambda x: x.value_counts(normalize=True).iloc[0])
    few = sorted(set(nsites[nsites < a.min_sites].index) | set(share[share > a.max_site_share].index))
    df["grouping"] = np.where(df["project"].isin(few), "patient", "site")
    df["group"] = np.where(df["grouping"] == "site", "site_" + df["tss"], "pt_" + df["patient"])
    if few:
        report.append(f"classes split per patient (<{a.min_sites} sites or one site >{a.max_site_share:.0%}): "
                      + ", ".join(f"{c} ({nsites[c]} sites, largest {share[c]:.0%})" for c in few))
    y, g = df["project"].values, df["group"].values
    # 1) held-out test set: pick the fold of a StratifiedGroupKFold whose size is closest to test_frac
    k_test = max(2, int(round(1 / a.test_frac)))
    sgkf = StratifiedGroupKFold(n_splits=k_test, shuffle=True, random_state=a.seed)
    best = min(sgkf.split(df, y, g), key=lambda s: abs(len(s[1]) / len(df) - a.test_frac))
    df["set"] = "trainval"
    df.loc[best[1], "set"] = "test"
    # make sure every class has test patients: move the smallest whole site of a missing class into test,
    # as long as the class keeps at least one site in train/val (site grouping is preserved)
    moved = []
    for c in sorted(df["project"].unique()):
        if c in few or ((df.project == c) & (df.set == "test")).any():
            continue
        sites = df[(df.project == c) & (df.set == "trainval")].groupby("tss").size().sort_values()
        if len(sites) >= 2:
            s0 = sites.index[0]
            df.loc[(df.tss == s0) & (df.grouping == "site"), "set"] = "test"
            moved.append(f"{c}: site {s0} ({sites.iloc[0]} patients of {c}, {(df.tss == s0).sum()} in total)")
    # 2) CV folds on the remaining patients
    tv = df[df["set"] == "trainval"].index.values
    df["fold"] = -1
    sg2 = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed + 1)
    for f, (_, val_idx) in enumerate(sg2.split(df.loc[tv], y[tv], g[tv])):
        df.loc[tv[val_idx], "fold"] = f

    # leakage checks
    assert df.groupby("patient")["set"].nunique().max() == 1
    G = df[df.grouping == "site"]   # site-grouped patients: no site may appear on both sides
    test_sites, tv_sites = set(G.loc[G.set == "test", "tss"]), set(G.loc[G.set == "trainval", "tss"])
    assert not (test_sites & tv_sites), "a tissue source site appears in both test and train/val"
    for f in range(a.folds):
        vs = set(G.loc[G.fold == f, "tss"]); ts = set(G.loc[(G.set == "trainval") & (G.fold != f), "tss"])
        assert not (vs & ts), f"fold {f}: site overlap"

    df[["patient", "project", "tss", "grouping", "set", "fold"]].to_csv(os.path.join(a.out, "splits.csv"), index=False)
    tab = pd.crosstab(df["project"], df["set"]).reindex(columns=["trainval", "test"], fill_value=0)
    tab["total"] = tab.sum(axis=1)
    tab["test_frac"] = (tab["test"] / tab["total"]).round(3)
    missing = tab.index[tab["test"] == 0].tolist()
    tab.to_csv(os.path.join(a.out, "split_counts.csv"))
    with open(os.path.join(a.out, "split_counts.tex"), "w") as fh:
        fh.write("\\begin{tabular}{lrrr}\n\\toprule\nProject & Train/val & Test & Total \\\\\n\\midrule\n")
        for p, r in tab.iterrows():
            fh.write(f"{p} & {r.trainval:,} & {r.test:,} & {r.total:,} \\\\\n")
        fh.write(f"\\midrule\nTotal & {tab.trainval.sum():,} & {tab.test.sum():,} & {tab.total.sum():,} \\\\\n\\bottomrule\n\\end{{tabular}}\n")
    if moved:
        report.append("sites moved to test so every class is tested: " + "; ".join(moved))
    report += [f"test patients: {(df.set == 'test').sum()} ({(df.set == 'test').mean():.1%})",
               f"tissue source sites: {df.tss.nunique()} (test {len(test_sites)}, train/val {len(tv_sites)})",
               f"classes with NO test patients (site grouping can cause this; report them): {missing}",
               "per-class test share: min {:.1%}, median {:.1%}, max {:.1%}".format(tab.test_frac.min(), tab.test_frac.median(), tab.test_frac.max()),
               "fold sizes: " + ", ".join(str((df.fold == f).sum()) for f in range(a.folds))]
    open(os.path.join(a.out, "split_report.txt"), "w").write("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
