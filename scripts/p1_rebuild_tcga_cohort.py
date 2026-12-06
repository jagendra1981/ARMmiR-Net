#!/usr/bin/env python3
"""
P1 - Rebuild the ARMmiR-Net cohort from the source (TCGA / GDC).

Counts, per TCGA project:
  * Patients (paired)   : patients with BOTH a tumour miRNA-Seq isoform file AND a diagnostic (DX) H&E slide
  * Tumour miRNA        : patients with >=1 tumour miRNA-Seq isoform file
  * Normal miRNA        : patients with >=1 Solid Tissue Normal miRNA-Seq isoform file
  * Matched normal      : paired patients that ALSO have a normal miRNA sample (needed for Delta Ratio_5p)
  * DX slides           : patients with >=1 diagnostic slide
  * Survival available  : paired patients with non-missing endpoint + time in TCGA-CDR
  * Events              : of those, patients with event = 1

Every number comes from the input files or the GDC API. Nothing is estimated.

------------------------------------------------------------------------------------
TWO WAYS TO RUN
------------------------------------------------------------------------------------
A) From GDC sample sheets you downloaded from portal.gdc.cancer.gov (Cart -> Sample Sheet):
     python p1_rebuild_tcga_cohort.py \
         --mirna-sheet  gdc_sample_sheet_mirna_isoform.tsv \
         --slide-sheet  gdc_sample_sheet_dx_slides.tsv \
         --cdr          TCGA-CDR-SupplementalTableS1.xlsx

   Build the two carts on the GDC portal with these filters:
     miRNA : Program = TCGA, Data Category = Transcriptome Profiling,
             Data Type = Isoform Expression Quantification, Experimental Strategy = miRNA-Seq
     Slides: Program = TCGA, Data Type = Slide Image, Experimental Strategy = Diagnostic Slide

B) Directly from the public GDC API (no download of the data itself; metadata only):
     python p1_rebuild_tcga_cohort.py --from-api --cdr TCGA-CDR-SupplementalTableS1.xlsx
     (add --save-api-tables to keep the raw metadata as TSV for your supplement)

TCGA-CDR = Liu J et al., Cell 2018;173(2):400-416 (Pan-Cancer Clinical Data Resource),
file "TCGA-CDR-SupplementalTableS1.xlsx" from the GDC PanCanAtlas publication page.
If --cdr is omitted, the survival columns are left empty (not guessed).

Requirements: pip install pandas openpyxl requests
Outputs (in --outdir, default ./cohort_output):
  cohort_counts.csv, cohort_table.tex, cohort_flags.txt, paired_patients.csv
------------------------------------------------------------------------------------
"""
import argparse
import json
import os
import sys

import pandas as pd

TCGA_NAMES = {
    "ACC": "Adrenocortical Carcinoma", "BLCA": "Bladder Urothelial Carcinoma",
    "BRCA": "Breast Invasive Carcinoma", "CESC": "Cervical Squamous Cell Carcinoma and Endocervical Adenocarcinoma",
    "CHOL": "Cholangiocarcinoma", "COAD": "Colon Adenocarcinoma",
    "DLBC": "Lymphoid Neoplasm Diffuse Large B-cell Lymphoma", "ESCA": "Esophageal Carcinoma",
    "GBM": "Glioblastoma Multiforme", "HNSC": "Head and Neck Squamous Cell Carcinoma",
    "KICH": "Kidney Chromophobe", "KIRC": "Kidney Renal Clear Cell Carcinoma",
    "KIRP": "Kidney Renal Papillary Cell Carcinoma", "LAML": "Acute Myeloid Leukemia",
    "LGG": "Brain Lower Grade Glioma", "LIHC": "Liver Hepatocellular Carcinoma",
    "LUAD": "Lung Adenocarcinoma", "LUSC": "Lung Squamous Cell Carcinoma",
    "MESO": "Mesothelioma", "OV": "Ovarian Serous Cystadenocarcinoma",
    "PAAD": "Pancreatic Adenocarcinoma", "PCPG": "Pheochromocytoma and Paraganglioma",
    "PRAD": "Prostate Adenocarcinoma", "READ": "Rectum Adenocarcinoma",
    "SARC": "Sarcoma", "SKCM": "Skin Cutaneous Melanoma",
    "STAD": "Stomach Adenocarcinoma", "TGCT": "Testicular Germ Cell Tumors",
    "THCA": "Thyroid Carcinoma", "THYM": "Thymoma",
    "UCEC": "Uterine Corpus Endometrial Carcinoma", "UCS": "Uterine Carcinosarcoma",
    "UVM": "Uveal Melanoma",
}

# TCGA sample-type codes (barcode characters 14-15)
TUMOUR_CODES = {"01", "02", "03", "05", "06", "07"}   # primary, recurrent, blood-derived cancer, additional, metastatic
NORMAL_CODES = {"11"}                                # solid tissue normal
MIN_PAIRED = 30

GDC_FILES = "https://api.gdc.cancer.gov/files"


# ----------------------------------------------------------------------------- helpers
def explode_field(df, col):
    """GDC sample sheets put several IDs in one cell separated by ', '."""
    df = df.copy()
    df[col] = df[col].astype(str).str.split(r",\s*")
    return df.explode(col)


def sample_code(barcode):
    b = str(barcode)
    return b[13:15] if len(b) >= 15 else None


def patient_of(barcode):
    return str(barcode)[:12]


def tidy(df, project_col, sample_col):
    """Return one row per (project, patient, sample_code)."""
    df = explode_field(df, sample_col)
    df = explode_field(df, project_col)
    out = pd.DataFrame({
        "project": df[project_col].str.replace("TCGA-", "", regex=False).str.strip(),
        "sample": df[sample_col].str.strip(),
    })
    out = out[out["sample"].str.startswith("TCGA-")]
    out["patient"] = out["sample"].map(patient_of)
    out["code"] = out["sample"].map(sample_code)
    return out.drop_duplicates()


# ----------------------------------------------------------------------------- inputs: sample sheets
def read_sheet(path):
    df = pd.read_csv(path, sep="\t", dtype=str)
    need = {"Project ID", "Sample ID"}
    if not need.issubset(df.columns):
        sys.exit(f"{path}: expected GDC sample-sheet columns {need}, found {list(df.columns)}")
    return tidy(df, "Project ID", "Sample ID")


def check_sheet_types(path, expect_type, expect_strategy=None):
    df = pd.read_csv(path, sep="\t", dtype=str)
    if "Data Type" in df.columns:
        bad = df[df["Data Type"] != expect_type]
        if len(bad):
            print(f"WARNING {path}: {len(bad)} rows are not '{expect_type}' "
                  f"(found {bad['Data Type'].unique().tolist()}). They are dropped.")
    return df


# ----------------------------------------------------------------------------- inputs: GDC API
def gdc_query(filters, fields):
    import requests
    rows, start, size = [], 0, 5000
    while True:
        params = {"filters": filters, "fields": ",".join(fields),
                  "format": "JSON", "size": size, "from": start}
        r = requests.post(GDC_FILES, json=params, timeout=120)
        r.raise_for_status()
        data = r.json()["data"]
        for hit in data["hits"]:
            for case in hit.get("cases", []):
                proj = case.get("project", {}).get("project_id", "")
                for s in case.get("samples", []):
                    rows.append({"Project ID": proj, "Sample ID": s.get("submitter_id", ""),
                                 "File ID": hit.get("id", "")})
        total = data["pagination"]["total"]
        start += size
        print(f"  fetched {min(start, total)}/{total} files")
        if start >= total:
            break
    return pd.DataFrame(rows)


def api_tables():
    base = {"op": "in", "content": {"field": "cases.project.program.name", "value": ["TCGA"]}}
    mirna_f = {"op": "and", "content": [
        base,
        {"op": "in", "content": {"field": "data_type", "value": ["Isoform Expression Quantification"]}},
        {"op": "in", "content": {"field": "experimental_strategy", "value": ["miRNA-Seq"]}},
    ]}
    slide_f = {"op": "and", "content": [
        base,
        {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
        {"op": "in", "content": {"field": "experimental_strategy", "value": ["Diagnostic Slide"]}},
    ]}
    fields = ["id", "cases.project.project_id", "cases.samples.submitter_id"]
    print("Querying GDC for miRNA-Seq isoform files ...")
    m = gdc_query(mirna_f, fields)
    print("Querying GDC for diagnostic slides ...")
    s = gdc_query(slide_f, fields)
    return m, s


# ----------------------------------------------------------------------------- survival
def read_cdr(path, endpoint):
    if path.lower().endswith((".xlsx", ".xls")):
        cdr = pd.read_excel(path, sheet_name=0, dtype=str)
    else:
        cdr = pd.read_csv(path, sep=None, engine="python", dtype=str)
    need = {"bcr_patient_barcode", endpoint, f"{endpoint}.time"}
    if not need.issubset(cdr.columns):
        sys.exit(f"{path}: expected columns {need}")
    cdr = cdr[["bcr_patient_barcode", endpoint, f"{endpoint}.time"]].copy()
    cdr.columns = ["patient", "event", "time"]
    cdr["event"] = pd.to_numeric(cdr["event"], errors="coerce")
    cdr["time"] = pd.to_numeric(cdr["time"], errors="coerce")
    cdr = cdr.dropna(subset=["event", "time"])
    cdr = cdr[cdr["time"] > 0]
    return cdr.drop_duplicates("patient")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mirna-sheet")
    ap.add_argument("--slide-sheet")
    ap.add_argument("--from-api", action="store_true")
    ap.add_argument("--save-api-tables", action="store_true")
    ap.add_argument("--cdr", help="TCGA-CDR-SupplementalTableS1.xlsx")
    ap.add_argument("--endpoint", default="OS", choices=["OS", "PFI", "DSS", "DFI"])
    ap.add_argument("--outdir", default="cohort_output")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    if a.from_api:
        m_raw, s_raw = api_tables()
        if a.save_api_tables:
            m_raw.to_csv(os.path.join(a.outdir, "gdc_mirna_isoform_files.tsv"), sep="\t", index=False)
            s_raw.to_csv(os.path.join(a.outdir, "gdc_dx_slide_files.tsv"), sep="\t", index=False)
        mirna = tidy(m_raw, "Project ID", "Sample ID")
        slides = tidy(s_raw, "Project ID", "Sample ID")
    else:
        if not (a.mirna_sheet and a.slide_sheet):
            sys.exit("Give --mirna-sheet and --slide-sheet, or use --from-api")
        check_sheet_types(a.mirna_sheet, "Isoform Expression Quantification")
        check_sheet_types(a.slide_sheet, "Slide Image")
        mirna = read_sheet(a.mirna_sheet)
        slides = read_sheet(a.slide_sheet)

    # DX slides are named ...-01Z-00-DX1; keep tumour-sample slides only
    slides = slides[slides["code"].isin(TUMOUR_CODES)]
    m_tum = mirna[mirna["code"].isin(TUMOUR_CODES)]
    m_nor = mirna[mirna["code"].isin(NORMAL_CODES)]

    cdr = read_cdr(a.cdr, a.endpoint) if a.cdr else None

    projects = sorted(set(mirna["project"]) | set(slides["project"]))
    rows, flags, paired_rows = [], [], []
    for p in projects:
        tum = set(m_tum.loc[m_tum.project == p, "patient"])
        nor = set(m_nor.loc[m_nor.project == p, "patient"])
        dx = set(slides.loc[slides.project == p, "patient"])
        paired = tum & dx
        row = {
            "Project": p,
            "Full name": TCGA_NAMES.get(p, ""),
            "Patients (paired)": len(paired),
            "Tumour miRNA": len(tum),
            "Normal miRNA": len(nor),
            "Matched normal (paired)": len(paired & nor),
            "DX slides": len(dx),
            "Survival available": "",
            "Events": "",
        }
        if cdr is not None:
            sv = cdr[cdr.patient.isin(paired)]
            row["Survival available"] = len(sv)
            row["Events"] = int((sv.event == 1).sum())
        rows.append(row)
        paired_rows += [{"project": p, "patient": x, "has_normal_mirna": x in nor} for x in sorted(paired)]
        if len(dx) == 0:
            flags.append(f"{p}: NO diagnostic slides -> cannot be in a paired miRNA+H&E cohort")
        elif len(paired) < MIN_PAIRED:
            flags.append(f"{p}: only {len(paired)} paired patients (<{MIN_PAIRED}) -> merge, drop, or report separately")
        if len(paired & nor) < 10:
            flags.append(f"{p}: {len(paired & nor)} paired patients with matched normal miRNA -> Delta Ratio_5p unreliable")

    df = pd.DataFrame(rows)
    total = {"Project": "Total", "Full name": f"{(df['Patients (paired)'] > 0).sum()} projects with >=1 paired patient"}
    for c in ["Patients (paired)", "Tumour miRNA", "Normal miRNA", "Matched normal (paired)", "DX slides"]:
        total[c] = int(df[c].sum())
    total["Survival available"] = int(pd.to_numeric(df["Survival available"]).sum()) if cdr is not None else ""
    total["Events"] = int(pd.to_numeric(df["Events"]).sum()) if cdr is not None else ""
    df = pd.concat([df, pd.DataFrame([total])], ignore_index=True)

    csv_path = os.path.join(a.outdir, "cohort_counts.csv")
    df.to_csv(csv_path, index=False)
    pd.DataFrame(paired_rows).to_csv(os.path.join(a.outdir, "paired_patients.csv"), index=False)
    with open(os.path.join(a.outdir, "cohort_flags.txt"), "w") as fh:
        fh.write("\n".join(flags) + "\n")

    # LaTeX (booktabs + threeparttable, matches the manuscript preamble)
    cols = ["Project", "Full name", "Patients (paired)", "Tumour miRNA", "Normal miRNA",
            "DX slides", "Survival available", "Events"]
    lines = [r"\begin{table}[H]", r"\centering", r"\small", r"\begin{threeparttable}",
             r"\caption{TCGA cohort: patients with paired miRNA-Seq and diagnostic H\&E slides}",
             r"\label{tab:datasets}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Project & Full name & Paired & Tumour miRNA & Normal miRNA & DX slides & Survival & Events \\",
             r"\midrule"]
    for _, r in df.iterrows():
        if r["Project"] == "Total":
            lines.append(r"\midrule")
        cells = [str(r[c]).replace("&", r"\&") for c in cols]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}", r"\small",
              rf"\item \textit{{Note:}} Paired = patients with a tumour miRNA-Seq isoform quantification file "
              rf"and a diagnostic (DX) H\&E slide in the GDC harmonized release. Survival = {a.endpoint} from "
              r"TCGA-CDR (Liu et al., 2018) with non-missing time and status.",
              r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}"]
    with open(os.path.join(a.outdir, "cohort_table.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print("\nFlags:\n" + ("\n".join(flags) if flags else "none"))
    print(f"\nWritten to {a.outdir}/  (record the GDC data release shown at portal.gdc.cancer.gov and today's date)")


if __name__ == "__main__":
    main()
