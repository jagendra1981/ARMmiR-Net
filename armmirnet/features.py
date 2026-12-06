"""
Tumour-only miRNA arm features from GDC isoform expression quantification files.

GDC isoform files (tab-separated) contain, per read isoform:
  miRNA_ID, isoform_coords, read_count, reads_per_million_miRNA_mapped, cross-mapped, miRNA_region
miRNA_region is e.g. "mature,MIMAT0000062", "precursor", "stemloop" or "unannotated".

Arm assignment uses miRBase v21 hsa.gff3: each mature product (type "miRNA") has a Name with a
-5p/-3p suffix and a Derives_from hairpin accession. In v21, 932 of the 1,881 human hairpins have
both a 5p and a 3p mature product, and all of them carry the suffix.
"""
from __future__ import annotations

import gzip
from collections import defaultdict

import numpy as np
import pandas as pd

EPS = 1.0  # pseudocount in RPM: Ratio_5p = (r5 + EPS) / (r5 + r3 + 2*EPS); defined when both arms are 0


def load_arm_map(gff3_path: str):
    """Return {hairpin_name: {"5p": [MIMAT,...], "3p": [MIMAT,...]}} for hairpins with both arms."""
    opener = gzip.open if gff3_path.endswith(".gz") else open
    hp_name, mats = {}, []
    with opener(gff3_path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9:
                continue
            attrs = dict(kv.split("=", 1) for kv in f[8].split(";") if "=" in kv)
            if f[2] == "miRNA_primary_transcript":
                hp_name[attrs["ID"]] = attrs["Name"]
            elif f[2] == "miRNA":
                mats.append(attrs)
    arms = defaultdict(lambda: {"5p": [], "3p": []})
    for a in mats:
        name, hp = a.get("Name", ""), hp_name.get(a.get("Derives_from"))
        if hp is None:
            continue
        if name.endswith("-5p"):
            arms[hp]["5p"].append(a["Alias"] if "Alias" in a else a["ID"])
        elif name.endswith("-3p"):
            arms[hp]["3p"].append(a["Alias"] if "Alias" in a else a["ID"])
    return {h: v for h, v in arms.items() if v["5p"] and v["3p"]}


def mature_rpm(isoform_path: str) -> pd.DataFrame:
    """Sum RPM of mature reads per (hairpin, MIMAT)."""
    df = pd.read_csv(isoform_path, sep="\t")
    df = df[df["miRNA_region"].astype(str).str.startswith("mature,")]
    df = df.assign(mimat=df["miRNA_region"].str.split(",").str[1])
    return df.groupby(["miRNA_ID", "mimat"])["reads_per_million_miRNA_mapped"].sum().reset_index()


def arm_features(isoform_path: str, arm_map: dict, hairpins: list[str], min_rpm: float = 1.0) -> np.ndarray:
    """(n_m, 3) array: [Ratio_5p, log2(RPM_5p + RPM_3p + 1), expressed flag] in the order of `hairpins`."""
    rpm = mature_rpm(isoform_path)
    lut = {(h, m): v for h, m, v in rpm.itertuples(index=False)}
    out = np.zeros((len(hairpins), 3), dtype=np.float32)
    for i, h in enumerate(hairpins):
        r5 = sum(lut.get((h, m), 0.0) for m in arm_map[h]["5p"])
        r3 = sum(lut.get((h, m), 0.0) for m in arm_map[h]["3p"])
        out[i] = [(r5 + EPS) / (r5 + r3 + 2 * EPS), np.log2(r5 + r3 + 1.0), float(r5 + r3 >= min_rpm)]
    return out


def select_hairpins_in_fold(X_train: np.ndarray, y_train: np.ndarray, top_m: int | None = None) -> np.ndarray:
    """Rank hairpins by the between-class F statistic of Ratio_5p, computed on the TRAINING fold only.

    Returns indices of the selected hairpins (all, sorted by F, if top_m is None). Never call this on data
    that includes validation or test patients: that is feature-selection leakage.
    """
    ratio = X_train[:, :, 0]
    classes = np.unique(y_train)
    grand = ratio.mean(0)
    ss_b = sum((y_train == c).sum() * (ratio[y_train == c].mean(0) - grand) ** 2 for c in classes)
    ss_w = sum(((ratio[y_train == c] - ratio[y_train == c].mean(0)) ** 2).sum(0) for c in classes)
    F = (ss_b / (len(classes) - 1)) / (ss_w / (len(y_train) - len(classes)) + 1e-12)
    order = np.argsort(-F)
    return order if top_m is None else order[:top_m]
