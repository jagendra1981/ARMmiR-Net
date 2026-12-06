#!/usr/bin/env python3
"""
Small random inputs in exactly the formats run_all.sh expects, to test the whole pipeline (training of every
method, evaluation, survival, enrichment, summary tables, figures) on a CPU in minutes, before the DGX run.
Every file is written under one folder and every patient ID starts with TEST-, so nothing here can be
confused with TCGA data. The numbers these inputs produce mean nothing; only the plumbing is tested.

  python tests/make_test_inputs.py --out pipeline_test
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd

CLASSES = ["AAA", "BBB", "CCC", "DDD"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="pipeline_test")
    ap.add_argument("--per-class", type=int, default=80)
    ap.add_argument("--hairpins", type=int, default=40)
    ap.add_argument("--patch-dim", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    O = a.out
    for d in ["data/patch_features", "results/splits", "results/cohort"]:
        os.makedirs(os.path.join(O, d), exist_ok=True)

    H = [f"hsa-mir-t{i}" for i in range(a.hairpins)]
    rows, X, Xn, Pn = [], [], [], []
    centre = {c: rng.uniform(0.2, 0.8, a.hairpins) for c in CLASSES}           # class-dependent arm ratios
    pcent = {c: rng.normal(0, 1, a.patch_dim) for c in CLASSES}
    for ci, c in enumerate(CLASSES):
        for k in range(a.per_class):
            pid = f"TEST-{ci:02d}{k // 16:02d}-{k:04d}"                          # TEST-<class><site>-<n>
            r = np.clip(centre[c] + rng.normal(0, 0.12, a.hairpins), 0.01, 0.99)
            ab = rng.normal(6, 1.5, a.hairpins)
            X.append(np.stack([r, ab, (ab > 3).astype(float)], 1))
            if k < 16:
                Xn.append(np.stack([np.clip(r + rng.normal(0, 0.1, a.hairpins), 0.01, 0.99), ab, np.ones(a.hairpins)], 1)); Pn.append(pid)
            n = rng.integers(30, 80)
            with h5py.File(os.path.join(O, "data/patch_features", f"{pid}.h5"), "w") as h:
                h["features"] = (pcent[c] * 0.6 + rng.normal(0, 1, (n, a.patch_dim))).astype(np.float32)
                g = int(np.ceil(np.sqrt(n)))
                h["coords"] = np.array([[(i % g) * 224, (i // g) * 224] for i in range(n)], dtype=np.int64)
            rows.append({"project": c, "patient_barcode": pid, "site": f"{ci:02d}{k // 16:02d}"})
    X = np.array(X, np.float32)
    P = [r["patient_barcode"] for r in rows]
    np.savez_compressed(os.path.join(O, "data/mirna_features.npz"), X=X, patients=np.array(P), hairpins=np.array(H),
                        sample_used=np.array([p + "-01A" for p in P]))
    np.savez_compressed(os.path.join(O, "data/mirna_normal_features.npz"), X=np.array(Xn, np.float32), patients=np.array(Pn),
                        hairpins=np.array(H), sample_used=np.array([p + "-11A" for p in Pn]))

    # splits in the format of make_splits.py: site 4 of each class -> test, others -> 5 folds
    sp = pd.DataFrame(rows).rename(columns={"patient_barcode": "patient", "site": "tss"})
    sp["grouping"] = "site"
    sp["set"] = np.where(sp.tss.str[-1] == "4", "test", "trainval")
    sp["fold"] = -1
    tv = sp.set == "trainval"
    sp.loc[tv, "fold"] = rng.permutation(np.arange(tv.sum()) % 5)
    sp[["patient", "project", "tss", "grouping", "set", "fold"]].to_csv(os.path.join(O, "results/splits/splits.csv"), index=False)
    pd.DataFrame(rows)[["project", "patient_barcode"]].assign(has_matched_normal_mirna=lambda d: d.patient_barcode.isin(Pn).astype(int)) \
        .to_csv(os.path.join(O, "results/cohort/paired_patients.csv"), index=False)

    # clinical file with TCGA-CDR column names; survival depends on the ratio of hairpin 0 in class AAA
    age = rng.normal(60, 10, len(P)); haz = np.exp(10 * (X[:, 0, 0] - 0.5) * (sp.project.values == "AAA"))
    t = rng.exponential(1500 / haz); cens = rng.exponential(2500, len(P))
    cdr = pd.DataFrame({"bcr_patient_barcode": P, "OS.time": np.minimum(t, cens).round() + 1, "OS": (t <= cens).astype(int),
                        "age_at_initial_pathologic_diagnosis": age.round(), "gender": rng.choice(["MALE", "FEMALE"], len(P)),
                        "ajcc_pathologic_tumor_stage": rng.choice(["Stage I", "Stage II", "Stage III", "Stage IV"], len(P))})
    cdr.to_csv(os.path.join(O, "test_cdr.csv"), index=False)

    # miRBase-style gff3, miRTarBase-style table and a GMT file for the enrichment step
    genes = [f"GENE{i}" for i in range(300)]
    with open(os.path.join(O, "test.gff3"), "w") as f:
        for i, h in enumerate(H):
            f.write(f"chr1\t.\tmiRNA_primary_transcript\t{i*100+1}\t{i*100+80}\t.\t+\t.\tID=MI{i:07d};Alias=MI{i:07d};Name={h}\n")
            for arm, off in (("5p", 5), ("3p", 50)):
                f.write(f"chr1\t.\tmiRNA\t{i*100+off}\t{i*100+off+21}\t.\t+\t.\tID=MIMAT{i:05d}{arm[0]};Alias=MIMAT{i:05d}{arm[0]};"
                        f"Name={h.replace('mir', 'miR')}-{arm};Derives_from=MI{i:07d}\n")
    mti = [{"miRNA": f"{h.replace('mir', 'miR')}-{arm}", "Target Gene": g, "Support Type": "Functional MTI"}
           for h in H for arm in ("5p", "3p") for g in rng.choice(genes, 25, replace=False)]
    pd.DataFrame(mti).to_csv(os.path.join(O, "test_mti.csv"), index=False)
    with open(os.path.join(O, "test.gmt"), "w") as f:
        for j in range(12):
            f.write(f"SET_{j}\tna\t" + "\t".join(rng.choice(genes, 30, replace=False)) + "\n")
    open(os.path.join(O, "qc_pass.txt"), "w").write("\n".join(P) + "\n")
    print(f"test inputs in {O}: {len(P)} patients, {len(CLASSES)} classes, {a.hairpins} hairpins, patch dim {a.patch_dim}")


if __name__ == "__main__":
    main()
