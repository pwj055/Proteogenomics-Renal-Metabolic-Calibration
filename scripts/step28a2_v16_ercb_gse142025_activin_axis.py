"""
v16.0 Module M3 Part B (100% Local Sandboxed):
Completes Activin C / Receptor Axis lookup in:
  1. GSE142025 human kidney RNA-seq (Control n=9, Early DN n=6, Advanced DN n=21 — exact group labels from series matrix!)
  2. ERCB microdissected Glomeruli (GSE104948) & Tubulointerstitium (GSE104954) across Control, DKD, and non-DKD CKD.
Writes strictly to: 03_results_tables/PlanB_KIReports/v16_commsbio_edition/
"""
import os, sys, re, gzip, tarfile
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.stdout.reconfigure(line_buffering=True)
BASE    = os.environ.get("PROJECT_ROOT", ".")
GEO_DIR = os.path.join(BASE, "01_raw_data_intake", "GEO_cache")
OUT_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v16_commsbio_edition")
os.makedirs(OUT_DIR, exist_ok=True)

AXIS_GENES = [
    "INHBC", "INHBE", "INHBA", "INHBB",
    "ACVR1C", "ACVR1B", "ACVR1", "ACVR2A", "ACVR2B",
    "FST", "FSTL3", "SMAD2", "SMAD3", "SMAD4", "SMAD7", "SERPINE1"
]


def parse_gse142025():
    print("=== [M3.2a] GSE142025 Human Kidney Biopsy RNA-seq (Early DN / Advanced DN / Control) ===", flush=True)
    # 1. Read exact GSM -> group from GSE142025_series_matrix.txt.gz
    sm_p = os.path.join(GEO_DIR, "GSE142025_series_matrix.txt.gz")
    gsms, titles = [], []
    with gzip.open(sm_p, "rt", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("!Sample_geo_accession"):
                gsms = [x.strip('"') for x in ln.strip().split("\t")[1:]]
            elif ln.startswith("!Sample_title"):
                titles = [x.strip('"') for x in ln.strip().split("\t")[1:]]
    gsm_grp = {}
    for g, t in zip(gsms, titles):
        if t.startswith("N"):
            gsm_grp[g] = "Control"
        elif t.startswith("B"):
            gsm_grp[g] = "Early_DN"
        elif t.startswith("A"):
            gsm_grp[g] = "Adv_DN"
        else:
            gsm_grp[g] = t
    print("  Series matrix counts:", pd.Series(list(gsm_grp.values())).value_counts().to_dict(), flush=True)

    # 2. Extract counts from GSE142025_RAW.tar
    tar_p = os.path.join(GEO_DIR, "GSE142025_RAW.tar")
    rows = []
    with tarfile.open(tar_p, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            gsm = m.name.split("_")[0]
            grp = gsm_grp.get(gsm, "Unknown")
            f = tf.extractfile(m)
            raw = gzip.decompress(f.read()).decode("utf-8", errors="ignore") if m.name.endswith(".gz") else f.read().decode("utf-8", errors="ignore")
            tot = 0.0
            vals = {}
            for ln in raw.splitlines():
                parts = ln.strip().split("\t")
                if len(parts) < 2:
                    continue
                try:
                    v = float(parts[-1])
                except Exception:
                    continue
                tot += v
                gn = parts[0].strip('"')
                if gn in AXIS_GENES:
                    vals[gn] = v
            for gn in AXIS_GENES:
                v = vals.get(gn, 0.0)
                rows.append({"gsm": gsm, "group": grp, "gene": gn, "count": v, "log2_cpm1": np.log2((v / max(tot, 1.0)) * 1e6 + 1.0)})

    df = pd.DataFrame(rows)
    out_stats = []
    for gn in AXIS_GENES:
        sg = df[df["gene"] == gn]
        c = sg[sg["group"] == "Control"]["log2_cpm1"].values
        e = sg[sg["group"] == "Early_DN"]["log2_cpm1"].values
        a = sg[sg["group"] == "Adv_DN"]["log2_cpm1"].values
        p_adv = float(stats.mannwhitneyu(a, c, alternative="two-sided").pvalue)
        p_edn = float(stats.mannwhitneyu(e, c, alternative="two-sided").pvalue)
        out_stats.append({
            "gene": gn, "n_ctrl": len(c), "n_edn": len(e), "n_adn": len(a),
            "ctrl_mean": round(float(c.mean()), 3), "edn_mean": round(float(e.mean()), 3), "adn_mean": round(float(a.mean()), 3),
            "edn_vs_ctrl_lfc": round(float(e.mean() - c.mean()), 3), "edn_vs_ctrl_p": p_edn,
            "adn_vs_ctrl_lfc": round(float(a.mean() - c.mean()), 3), "adn_vs_ctrl_p": p_adv,
        })
    df_s = pd.DataFrame(out_stats)
    for pcol, fcol in [("adn_vs_ctrl_p", "adn_vs_ctrl_fdr"), ("edn_vs_ctrl_p", "edn_vs_ctrl_fdr")]:
        df_s[fcol] = np.nan
        m = df_s[pcol].notna()
        if m.any():
            df_s.loc[m, fcol] = multipletests(df_s.loc[m, pcol], method="fdr_bh")[1]
    df_s.to_csv(os.path.join(OUT_DIR, "table_v16_gse142025_dn_activin_axis.csv"), index=False)
    print(df_s[["gene", "ctrl_mean", "edn_mean", "adn_mean", "adn_vs_ctrl_lfc", "adn_vs_ctrl_p", "adn_vs_ctrl_fdr"]].to_string(index=False))


def parse_ercb():
    print("\n=== [M3.2b] ERCB Microdissected Glomeruli (GSE104948) & Tubulointerstitium (GSE104954) ===", flush=True)
    # Map Entrez ID -> Symbol from Homo_sapiens.gene_info.gz
    e2g = {}
    gi_p = os.path.join(GEO_DIR, "Homo_sapiens.gene_info.gz")
    with gzip.open(gi_p, "rt", encoding="utf-8", errors="ignore") as f:
        next(f)
        for ln in f:
            p = ln.split("\t")
            if len(p) > 2 and p[0] == "9606" and p[2] in AXIS_GENES:
                e2g[p[1]] = p[2]
    print(f"  Mapped Entrez IDs for axis genes ({len(e2g)}/{len(AXIS_GENES)}): {e2g}", flush=True)

    rows = []
    for gse, comp in [("GSE104948", "Glomeruli"), ("GSE104954", "Tubulointerstitium")]:
        for gpl in ["GPL22945", "GPL24120"]:
            fp = os.path.join(GEO_DIR, f"{gse}-{gpl}_series_matrix.txt.gz")
            if not os.path.exists(fp):
                continue
            gsms, chars = [], []
            data_lines = []
            in_tab = False
            with gzip.open(fp, "rt", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if ln.startswith("!Sample_geo_accession"):
                        gsms = [x.strip('"') for x in ln.strip().split("\t")[1:]]
                    elif ln.startswith("!Sample_characteristics_ch1") and "diagnosis:" in ln.lower():
                        chars = [x.strip('"') for x in ln.strip().split("\t")[1:]]
                    elif ln.startswith("!series_matrix_table_begin"):
                        in_tab = True
                        hdr = next(f).strip().split("\t")
                        continue
                    elif ln.startswith("!series_matrix_table_end"):
                        break
                    elif in_tab:
                        parts = ln.strip().split("\t")
                        pid = parts[0].strip('"')
                        ent = pid.replace("_at", "")
                        if ent in e2g:
                            data_lines.append((e2g[ent], [float(x) if x not in ("", "NA", "null") else np.nan for x in parts[1:]]))
            # Identify Living Donor / Tumor Nephrectomy (LD) vs Diabetic Nephropathy (DN)
            uniq_d = sorted(set(chars))
            print(f"    unique diagnoses ({gse}-{gpl}): {uniq_d[:8]}", flush=True)
            idx_ld = [i for i, t in enumerate(chars) if any(k in t.lower() for k in ("living", "tumor nephrectomy", "healthy", "normal", "control", "ld"))]
            idx_dn = [i for i, t in enumerate(chars) if "diabetic" in t.lower() or "dkd" in t.lower()]
            print(f"  {gse}-{gpl} ({comp}): total={len(gsms)}, LD={len(idx_ld)}, DN={len(idx_dn)}, matched_genes={len(data_lines)}", flush=True)
            for gn, vals in data_lines:
                v_ld = np.array([vals[i] for i in idx_ld if i < len(vals)], dtype=float)
                v_dn = np.array([vals[i] for i in idx_dn if i < len(vals)], dtype=float)
                v_ld = v_ld[np.isfinite(v_ld)]; v_dn = v_dn[np.isfinite(v_dn)]
                if len(v_ld) >= 3 and len(v_dn) >= 3:
                    p = float(stats.mannwhitneyu(v_dn, v_ld, alternative="two-sided").pvalue)
                    rows.append({
                        "cohort": f"{gse}_{gpl}", "compartment": comp, "gene": gn,
                        "n_ld": len(v_ld), "n_dn": len(v_dn),
                        "ld_mean": round(float(v_ld.mean()), 3), "dn_mean": round(float(v_dn.mean()), 3),
                        "diff_dn_minus_ld": round(float(v_dn.mean() - v_ld.mean()), 3), "mwu_p": p
                    })
    if rows:
        df_e = pd.DataFrame(rows)
        df_e["fdr"] = multipletests(df_e["mwu_p"], method="fdr_bh")[1]
        df_e.to_csv(os.path.join(OUT_DIR, "table_v16_ercb_biopsy_activin_axis.csv"), index=False)
        sig = df_e[df_e["fdr"] < 0.05].sort_values("mwu_p")
        print(f"  ERCB FDR < 0.05 hits ({len(sig)}/{len(df_e)}):")
        print(sig[["cohort", "compartment", "gene", "n_ld", "n_dn", "diff_dn_minus_ld", "mwu_p", "fdr"]].to_string(index=False))


if __name__ == "__main__":
    parse_gse142025()
    parse_ercb()
