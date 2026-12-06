#!/usr/bin/env python3
"""
P19 - Do the 5p and 3p arms of prognostic pre-miRNAs regulate different genes and pathways?

For each selected pre-miRNA (e.g. confirmed hits from survival_analysis.py):
  1. collect experimentally validated targets of its 5p and 3p mature miRNAs from miRTarBase
     (default: only "Functional MTI" evidence, i.e. not the weak class);
  2. report target overlap between the arms (Jaccard index);
  3. test enrichment of each arm's targets, and of the pooled 5p and pooled 3p targets, in gene sets from a
     GMT file (e.g. MSigDB Hallmark or KEGG/Reactome) with a one-sided hypergeometric test, background =
     all genes with at least one validated target interaction; Benjamini-Hochberg FDR per target list.

Runs offline. Inputs you download once:
  --gff3       miRBase v21 hsa.gff3   (mature names with -5p/-3p and their hairpin)
  --mirtarbase miRTarBase human file (columns include 'miRNA', 'Target Gene', 'Support Type'), .csv/.xlsx/.tsv
  --gmt        gene-set file in GMT format

  python scripts/enrichment_analysis.py --hairpins results/survival/confirmed.csv --gff3 hsa_v21.gff3 \
      --mirtarbase hsa_MTI.xlsx --gmt h.all.v2024.Hs.symbols.gmt --out results/enrichment
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import hypergeom


def bh(p):
    p = np.asarray(p, float); n = len(p)
    if n == 0:
        return p
    o = np.argsort(p); q = np.empty(n); run = 1.0
    for r in range(n - 1, -1, -1):
        run = min(run, p[o[r]] * n / (r + 1)); q[o[r]] = run
    return q


def arm_names(gff3):
    """{hairpin name: {'5p': {mature names}, '3p': {mature names}}} from miRBase gff3."""
    hp, out = {}, defaultdict(lambda: {"5p": set(), "3p": set()})
    rows = []
    for line in open(gff3):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 9:
            continue
        at = dict(kv.split("=", 1) for kv in f[8].split(";") if "=" in kv)
        if f[2] == "miRNA_primary_transcript":
            hp[at["ID"]] = at["Name"]
        elif f[2] == "miRNA":
            rows.append(at)
    for at in rows:
        h, n = hp.get(at.get("Derives_from")), at.get("Name", "")
        if h and n.endswith(("-5p", "-3p")):
            out[h][n[-2:]].add(n)
    return out


def read_gmt(path, min_size=10, max_size=500):
    sets = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) > 2:
            g = set(x for x in f[2:] if x)
            if min_size <= len(g) <= max_size:
                sets[f[0]] = g
    return sets


def enrich(genes, sets, background):
    genes = genes & background
    N, n = len(background), len(genes)
    res = []
    for name, s in sets.items():
        s = s & background
        k = len(genes & s)
        if k == 0:
            continue
        p = hypergeom.sf(k - 1, N, len(s), n)
        res.append({"gene_set": name, "overlap": k, "set_size": len(s), "list_size": n,
                    "fold": (k / n) / (len(s) / N) if n else np.nan, "p": p})
    df = pd.DataFrame(res)
    if len(df):
        df["q_bh"] = bh(df.p.values); df = df.sort_values("p")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hairpins", required=True, help="CSV with a 'mirna' column (pre-miRNA names) or a text file, one per line")
    ap.add_argument("--gff3", required=True)
    ap.add_argument("--mirtarbase", required=True)
    ap.add_argument("--gmt", required=True)
    ap.add_argument("--include-weak", action="store_true", help="also use 'Functional MTI (Weak)' evidence")
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--out", default="results/enrichment")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    empty = os.path.getsize(a.hairpins) < 2
    hp = [] if empty else pd.read_csv(a.hairpins)["mirna"].dropna().unique().tolist() if a.hairpins.endswith(".csv") else \
        [x.strip() for x in open(a.hairpins) if x.strip()]
    if not hp:   # nothing survived the survival analysis: write empty outputs and stop without an error
        pd.DataFrame(columns=["hairpin", "note"]).assign(note=[]).to_csv(os.path.join(a.out, "arm_targets.csv"), index=False)
        open(os.path.join(a.out, "NOTE.txt"), "w").write("No confirmed pre-miRNAs in the input; enrichment not run.\n")
        print("no confirmed pre-miRNAs: enrichment skipped"); return
    arms = arm_names(a.gff3)
    m = a.mirtarbase
    mt = pd.read_excel(m) if m.endswith((".xlsx", ".xls")) else pd.read_csv(m, sep=None, engine="python")
    if "Support Type" in mt and not a.include_weak:
        mt = mt[~mt["Support Type"].astype(str).str.contains("Weak", case=False)]
    targets = mt.groupby("miRNA")["Target Gene"].apply(lambda s: set(s.astype(str)))
    background = set(mt["Target Gene"].astype(str))
    sets = read_gmt(a.gmt)

    summary, pooled = [], {"5p": set(), "3p": set()}
    for h in hp:
        if h not in arms:
            summary.append({"pre_miRNA": h, "note": "not a two-arm pre-miRNA in the annotation"}); continue
        t = {arm: set().union(*[targets.get(n, set()) for n in arms[h][arm]]) for arm in ("5p", "3p")}
        pooled["5p"] |= t["5p"]; pooled["3p"] |= t["3p"]
        u = t["5p"] | t["3p"]
        summary.append({"pre_miRNA": h, "mature_5p": ";".join(sorted(arms[h]["5p"])), "mature_3p": ";".join(sorted(arms[h]["3p"])),
                        "targets_5p": len(t["5p"]), "targets_3p": len(t["3p"]), "shared": len(t["5p"] & t["3p"]),
                        "jaccard": len(t["5p"] & t["3p"]) / len(u) if u else np.nan})
        for arm in ("5p", "3p"):
            if len(t[arm]) >= 5:
                enrich(t[arm], sets, background).to_csv(os.path.join(a.out, f"enrich_{h}_{arm}.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(a.out, "arm_target_summary.csv"), index=False)
    for arm in ("5p", "3p"):
        df = enrich(pooled[arm], sets, background)
        df.to_csv(os.path.join(a.out, f"enrich_pooled_{arm}.csv"), index=False)
        print(f"pooled {arm}: {len(pooled[arm])} targets, gene sets with q<{a.fdr}: {int((df.q_bh < a.fdr).sum()) if len(df) else 0}")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
