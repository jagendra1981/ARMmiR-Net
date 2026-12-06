#!/usr/bin/env python3
"""
P17 - Prognostic value of miRNA arm features, per cancer type, with discovery/validation separation.

Two analyses per cancer type c and two-arm pre-miRNA j:
  * continuous : Cox model on the tumour arm ratio Ratio_5p (HR per +0.1), needs no normal tissue.
  * switch     : Cox model on a binary arm-switch status (tumour dominant arm differs from the dominant arm
                 of matched normal tissue of type c). Run only where c has >= --min-normals normal samples
                 among TRAINING patients (Proposition 1: 47 normals are needed for tau = 0.2 at 95%).

Every model is multivariable (age, sex, stage where available), fitted on train/val patients only
(discovery). Benjamini-Hochberg FDR is applied across all tests of an analysis. Each test is checked
for proportional hazards (Schoenfeld residuals). Findings with q < --fdr are re-tested on the held-out
test patients (validation) and counted as confirmed only if the hazard ratio has the same direction
and p < 0.05. Optionally, a C-index comparison (clinical-only vs clinical + confirmed miRNAs) on test patients.

  python scripts/survival_analysis.py --mirna data/mirna_features.npz --splits results/splits/splits.csv \
      --cdr TCGA-CDR-SupplementalTableS1.xlsx --endpoint OS \
      [--normal-mirna data/mirna_normal_features.npz] --out results/survival

The normal-tissue npz has the same format as the tumour npz (build it with extract_mirna_features.py on
Solid Tissue Normal samples). Outputs: survival_continuous.csv, survival_switch.csv, confirmed.csv,
cindex.csv, top_hits.tex, km_<cancer>_<miRNA>.png
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def bh(p):
    p = np.asarray(p, float); n = len(p)
    if n == 0:
        return p
    o = np.argsort(p); q = np.empty(n); run = 1.0
    for r in range(n - 1, -1, -1):
        run = min(run, p[o[r]] * n / (r + 1)); q[o[r]] = run
    return q


def load_clinical(path, endpoint):
    cdr = pd.read_excel(path, sheet_name=0) if path.endswith((".xlsx", ".xls")) else pd.read_csv(path)
    cdr = cdr.rename(columns={"bcr_patient_barcode": "patient"})
    out = pd.DataFrame({"patient": cdr["patient"],
                        "time": pd.to_numeric(cdr[f"{endpoint}.time"], errors="coerce"),
                        "event": pd.to_numeric(cdr[endpoint], errors="coerce")})
    if "age_at_initial_pathologic_diagnosis" in cdr:
        out["age"] = pd.to_numeric(cdr["age_at_initial_pathologic_diagnosis"], errors="coerce")
    if "gender" in cdr:
        out["male"] = (cdr["gender"].astype(str).str.upper() == "MALE").astype(float)
    if "ajcc_pathologic_tumor_stage" in cdr:
        st = cdr["ajcc_pathologic_tumor_stage"].astype(str).str.upper()
        late = st.str.contains(r"STAGE (III|IV)", regex=True)
        known = st.str.contains("STAGE")
        out["late_stage"] = np.where(known, late.astype(float), np.nan)
    return out.dropna(subset=["time", "event"]).query("time > 0")


def fit_cox(df, var, covars):
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test
    cols = [var] + [c for c in covars if c in df and df[c].notna().mean() > 0.8 and df[c].nunique() > 1]
    d = df[["time", "event"] + cols].dropna()
    if len(d) < 30 or d["event"].sum() < 10 or d[var].nunique() < 2:
        return None
    cph = CoxPHFitter(penalizer=0.01)
    try:
        cph.fit(d, "time", "event")
        s = cph.summary.loc[var]
        ph = proportional_hazard_test(cph, d, time_transform="rank").summary.loc[var, "p"]
    except Exception:
        return None
    return {"n": len(d), "events": int(d["event"].sum()), "coef": s["coef"], "hr": s["exp(coef)"],
            "hr_lo": s["exp(coef) lower 95%"], "hr_hi": s["exp(coef) upper 95%"], "p": s["p"],
            "ph_p": float(ph), "covariates": ",".join(cols[1:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirna", required=True)
    ap.add_argument("--normal-mirna")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--cdr", required=True)
    ap.add_argument("--endpoint", default="OS", choices=["OS", "PFI", "DSS", "DFI"])
    ap.add_argument("--min-expressed", type=float, default=0.5, help="pre-miRNA expressed in >= this share of patients")
    ap.add_argument("--min-normals", type=int, default=47)
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--max-km", type=int, default=6)
    ap.add_argument("--out", default="results/survival")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    z = np.load(a.mirna, allow_pickle=False)
    X, P, H = z["X"], list(z["patients"]), list(z["hairpins"])
    sp = pd.read_csv(a.splits).set_index("patient")
    clin = load_clinical(a.cdr, a.endpoint).drop_duplicates("patient").set_index("patient")
    covars = [c for c in ["age", "male", "late_stage"] if c in clin]
    pidx = {p: i for i, p in enumerate(P)}
    normals = None
    if a.normal_mirna:
        zn = np.load(a.normal_mirna, allow_pickle=False)
        assert list(zn["hairpins"]) == H, "tumour and normal npz must use the same hairpin order"
        normals = {p: x for p, x in zip(zn["patients"], zn["X"])}

    rows = {"continuous": [], "switch": []}
    store = {}
    for c in sorted(sp.project.unique()):
        pts = [p for p in sp.index[sp.project == c] if p in pidx and p in clin.index]
        disc = [p for p in pts if sp.loc[p, "set"] == "trainval"]
        if len(disc) < 30:
            continue
        Xd = X[[pidx[p] for p in disc]]
        expressed = (Xd[:, :, 2].mean(0) >= a.min_expressed)
        base = clin.loc[disc].copy()
        ref = None
        if normals is not None:
            nn = [p for p in disc if p in normals]
            if len(nn) >= a.min_normals:
                ref = np.median(np.stack([normals[p][:, 0] for p in nn]), 0)   # class normal reference, training only
        for j in np.where(expressed)[0]:
            d = base.copy(); r = Xd[:, j, 0]
            d["ratio10"] = r * 10.0                                         # HR per +0.1 in Ratio_5p
            res = fit_cox(d, "ratio10", covars)
            if res:
                rows["continuous"].append({"cancer": c, "mirna": H[j], **res}); store[("continuous", c, H[j])] = j
            if ref is not None:
                d["switch"] = (np.sign(r - 0.5) != np.sign(ref[j] - 0.5)).astype(float)
                res = fit_cox(d, "switch", covars)
                if res:
                    rows["switch"].append({"cancer": c, "mirna": H[j], **res}); store[("switch", c, H[j])] = j

    confirmed = []
    for kind, rr in rows.items():
        df = pd.DataFrame(rr)
        if df.empty:
            df.to_csv(os.path.join(a.out, f"survival_{kind}.csv"), index=False); continue
        df["q_bh"] = bh(df["p"].values)
        df["ph_ok"] = df["ph_p"] > 0.05
        df = df.sort_values("q_bh")
        # validation on held-out test patients
        val = []
        for _, r in df[df.q_bh < a.fdr].iterrows():
            j = store[(kind, r.cancer, r.mirna)]
            tst = [p for p in sp.index[(sp.project == r.cancer) & (sp.set == "test")] if p in pidx and p in clin.index]
            d = clin.loc[tst].copy(); rt = X[[pidx[p] for p in tst], j, 0]
            if kind == "continuous":
                d["v"] = rt * 10.0
            else:
                nn = [p for p in sp.index[(sp.project == r.cancer) & (sp.set == "trainval")] if normals is not None and p in normals]
                refj = np.median([normals[p][j, 0] for p in nn])
                d["v"] = (np.sign(rt - 0.5) != np.sign(refj - 0.5)).astype(float)
            t = fit_cox(d, "v", covars) if len(tst) else None
            ok = bool(t and np.sign(t["coef"]) == np.sign(r.coef) and t["p"] < 0.05)
            val.append({"cancer": r.cancer, "mirna": r.mirna, "test_n": t["n"] if t else 0,
                        "test_hr": t["hr"] if t else np.nan, "test_p": t["p"] if t else np.nan, "confirmed": ok})
            if ok:
                confirmed.append({"analysis": kind, **r.to_dict(), "test_hr": t["hr"], "test_p": t["p"]})
        if val:
            df = df.merge(pd.DataFrame(val), on=["cancer", "mirna"], how="left")
        df.to_csv(os.path.join(a.out, f"survival_{kind}.csv"), index=False)
        print(f"[{kind}] tests: {len(df)}, q<{a.fdr}: {(df.q_bh < a.fdr).sum()}, confirmed on test: {int(df.get('confirmed', pd.Series(dtype=bool)).fillna(False).sum())}")

    conf = pd.DataFrame(confirmed, columns=None if confirmed else ["analysis", "cancer", "mirna"])   # header even when empty
    conf.to_csv(os.path.join(a.out, "confirmed.csv"), index=False)

    # C-index on test patients: clinical only vs clinical + confirmed continuous miRNAs (fitted on train/val)
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index
    cidx = []
    for c in (conf[conf.analysis == "continuous"].cancer.unique() if len(conf) else []):
        js = [store[("continuous", c, m)] for m in conf[(conf.cancer == c) & (conf.analysis == "continuous")].mirna]
        def frame(s):
            pts = [p for p in sp.index[(sp.project == c) & (sp.set == s)] if p in pidx and p in clin.index]
            cv = [x for x in covars if clin.loc[pts, x].notna().mean() > 0.8]   # same rule as fit_cox (e.g. no AJCC stage in LGG)
            d = clin.loc[pts, ["time", "event"] + cv].copy()
            for k, j in enumerate(js):
                d[f"m{k}"] = X[[pidx[p] for p in pts], j, 0] * 10.0
            return d.dropna()
        tr, te = frame("trainval"), frame("test")
        out = {"cancer": c, "n_test": len(te), "n_mirna": len(js)}
        for name, cols in [("clinical", covars), ("clinical+mirna", covars + [f"m{k}" for k in range(len(js))])]:
            cols = [x for x in cols if x in tr and x in te and tr[x].nunique() > 1]
            try:
                m = CoxPHFitter(penalizer=0.01).fit(tr[["time", "event"] + cols], "time", "event")
                out[f"cindex_{name}"] = concordance_index(te["time"], -m.predict_partial_hazard(te[cols]), te["event"])
            except Exception:
                out[f"cindex_{name}"] = np.nan
        cidx.append(out)
    pd.DataFrame(cidx).to_csv(os.path.join(a.out, "cindex.csv"), index=False)

    # LaTeX table of confirmed findings and Kaplan-Meier plots (median split of Ratio_5p, test patients)
    with open(os.path.join(a.out, "top_hits.tex"), "w") as fh:
        fh.write("\\begin{tabular}{llrrrrrr}\n\\toprule\nAnalysis & Cancer & pre-miRNA & HR (95\\% CI) & $q$ & PH $p$ & Test HR & Test $p$ \\\\\n\\midrule\n")
        for _, r in conf.iterrows():
            fh.write(f"{r.analysis} & {r.cancer} & {r.mirna} & {r.hr:.2f} ({r.hr_lo:.2f}--{r.hr_hi:.2f}) & {r.q_bh:.3g} & {r.ph_p:.2f} & {r.test_hr:.2f} & {r.test_p:.3g} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    if len(conf):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from lifelines import KaplanMeierFitter
        from lifelines.statistics import logrank_test
        for _, r in conf.head(a.max_km).iterrows():
            j = store[(r.analysis, r.cancer, r.mirna)]
            tst = [p for p in sp.index[(sp.project == r.cancer) & (sp.set == "test")] if p in pidx and p in clin.index]
            d = clin.loc[tst, ["time", "event"]].copy(); d["v"] = X[[pidx[p] for p in tst], j, 0]
            hi = d["v"] > d["v"].median()
            fig, ax = plt.subplots(figsize=(4.2, 3.4), dpi=200)
            for g, lab in [(~hi, "low Ratio$_{5p}$"), (hi, "high Ratio$_{5p}$")]:
                KaplanMeierFitter().fit(d.time[g], d.event[g], label=f"{lab} (n={g.sum()})").plot_survival_function(ax=ax, ci_show=False)
            p = logrank_test(d.time[hi], d.time[~hi], d.event[hi], d.event[~hi]).p_value
            ax.set_title(f"{r.cancer} {r.mirna} (test set, log-rank p={p:.3g})", fontsize=8)
            ax.set_xlabel(f"{a.endpoint} time (days)"); ax.set_ylabel("Survival probability")
            fig.tight_layout(); fig.savefig(os.path.join(a.out, f"km_{r.cancer}_{r.mirna}.png")); plt.close(fig)
    print(f"confirmed findings: {len(conf)}; outputs in {a.out}")


if __name__ == "__main__":
    main()
