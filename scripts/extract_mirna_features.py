#!/usr/bin/env python3
"""
Build tumour-only miRNA arm features for every paired patient.

Inputs
  --sheet     GDC sample sheet (TSV) for the miRNA-Seq Isoform Expression Quantification files
  --data-dir  folder where gdc-client downloaded them (<data-dir>/<File ID>/<File Name>)
  --gff3      miRBase v21 hsa.gff3 (https://www.mirbase.org/download/PREVIOUS_RELEASES/21/genomes)
  --patients  paired_patients.csv (or splits.csv) - only these patients are processed
Output
  --out       .npz with X (N, n_m, 3) float32, patients (N,), hairpins (n_m,), sample_used (N,)

One tumour sample per patient: primary tumour (01) first, then 03, 02, 06, 05, 07; ties -> first file.
With --normal, one Solid Tissue Normal sample (11) per patient instead (for survival_analysis.py --normal-mirna).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from armmirnet.features import load_arm_map, arm_features  # noqa: E402

PRIORITY = ["01", "03", "02", "06", "05", "07"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--gff3", required=True)
    ap.add_argument("--patients", required=True)
    ap.add_argument("--out", default="data/mirna_features.npz")
    ap.add_argument("--normal", action="store_true", help="use Solid Tissue Normal samples (code 11) instead of tumour")
    a = ap.parse_args()

    codes = ["11"] if a.normal else PRIORITY
    arm_map = load_arm_map(a.gff3)
    hairpins = sorted(arm_map)
    print(f"two-arm pre-miRNAs in annotation: {len(hairpins)}")
    pts = pd.read_csv(a.patients)
    pcol = "patient" if "patient" in pts.columns else "patient_barcode"
    wanted = set(pts[pcol])

    sh = pd.read_csv(a.sheet, sep="\t", dtype=str)
    sh = sh.assign(sample=sh["Sample ID"].str.split(",").str[0].str.strip())
    sh = sh.assign(patient=sh["sample"].str[:12], code=sh["sample"].str[13:15])
    sh = sh[sh["patient"].isin(wanted) & sh["code"].isin(codes)]
    sh = sh.assign(rank=sh["code"].map({c: i for i, c in enumerate(codes)})).sort_values(["patient", "rank"])
    chosen = sh.groupby("patient").head(1)

    X, P, S, missing = [], [], [], []
    for _, r in chosen.iterrows():
        path = os.path.join(a.data_dir, r["File ID"], r["File Name"])
        if not os.path.exists(path):
            missing.append(path)
            continue
        X.append(arm_features(path, arm_map, hairpins)); P.append(r["patient"]); S.append(r["sample"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, X=np.stack(X), patients=np.array(P), hairpins=np.array(hairpins), sample_used=np.array(S))
    print(f"{'normal' if a.normal else 'tumour'} samples: patients with features: {len(P)} / {len(wanted)}; missing files: {len(missing)}")
    no_mirna = sorted(wanted - set(P))
    if no_mirna:
        print(f"patients without a usable tumour miRNA file: {len(no_mirna)} (first: {no_mirna[:5]})")


if __name__ == "__main__":
    main()
