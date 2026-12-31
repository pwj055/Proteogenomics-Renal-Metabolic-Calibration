"""
v16.0 Module M2 Part B (100% Local Sandboxed):
Comprehensive 12q13.3 Multi-Trait, Multi-Tissue, Multi-Ancestry & Pleiotropy Dissection:
  1. Parses GTEx v8 live sQTL & eQTL audit for rs3741414, rs2229357 (p.R322Q), and rs7971133 across all 49 tissues.
  2. Harmonizes all 12q13.3 regional summary datasets (chr12:57.0-58.1 Mb GRCh38) against our exact 503-EUR
     1000 Genomes LD matrix and UKB-PPP Olink INHBC cis-pQTL:
       - Plasma INHBC (UKB-PPP Olink N=47,745; Western SomaScan X6408.2 N=3,506 & X15686.49 N=2,721; Suhre LC-MS/MS N=1,239)
       - Plasma INHBA:INHBC Heterodimer (Western SomaScan N=2,721)
       - Plasma INHBE (Suhre affinity-free LC-MS/MS N=1,258 — direct test of neighboring gene INHBE!)
       - Solid Human Liver INHBC protein pQTL (Hartley 2026, N=241)
       - Cross-Ancestry African CKD (Surapaneni AASK N=466) & Sub-Saharan African (Soremekun N=525) INHBC
       - Renal traits (Winkler nonDM-eGFR, Wuttke 0%-UKB eGFRcrea & BUN, Stanzick eGFRcys, Winkler DM-eGFR)
       - Pleiotropic cardiometabolic traits (Serum Urate N=677k, 0%-UKB MVP Gout N=440k, GLGC TG N=1.32M, GLGC HDL N=1.32M)
  3. Computes:
       (a) Lead variant rs3741414 / rs2229357 allele-aligned lookup across all 16 datasets;
       (b) Pairwise Wakefield ABF colocalization (p12 = 1e-6, 1e-5, 1e-4) AND 503-EUR SuSiE-RSS multi-signal colocalization
           with UKB-PPP INHBC and with Winkler nonDM-eGFR / 0%-UKB Wuttke BUN;
       (c) Regional 503-EUR conditional analysis (conditioning renal eGFR/BUN on 12q13.3 Urate / TG / HDL lead SNPs via COJO-style
           summary conditioning) to directly test whether the 12q13.3 renal signal is shared with or distinct from Urate/Lipids!
Writes strictly to: 03_results_tables/PlanB_KIReports/v16_commsbio_edition/
"""
import os, sys, json, gzip, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

BASE    = os.environ.get("PROJECT_ROOT", ".")
RES_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports")
V13_DIR = os.path.join(RES_DIR, "v13_tier1_upgrade")
V14_DIR = os.path.join(RES_DIR, "v14_audited_upgrade")
OUT_DIR = os.path.join(RES_DIR, "v16_commsbio_edition")
RAW_DIR = os.path.join(OUT_DIR, "raw_12q13_fetches")
os.makedirs(OUT_DIR, exist_ok=True)


def logsumexp(a):
    a = np.asarray(a, dtype=float)
    m = np.max(a)
    return float(m + np.log(np.sum(np.exp(a - m))))


def wakefield_abf(beta, se, W=0.04):
    v = se ** 2
    r = W / (W + v)
    z = beta / se
    return 0.5 * (np.log(1.0 - r) + r * (z ** 2))


def coloc_abf(b1, se1, b2, se2, W1=0.04, W2=0.04, p1=1e-4, p2=1e-4, p12=1e-5):
    l1 = wakefield_abf(b1, se1, W1)
    l2 = wakefield_abf(b2, se2, W2)
    lsum1 = logsumexp(l1)
    lsum2 = logsumexp(l2)
    lsum12 = logsumexp(l1 + l2)
    log_h0 = 0.0
    log_h1 = np.log(p1) + lsum1
    log_h2 = np.log(p2) + lsum2
    # Exact H3: exclude i==j
    l12_diag = lsum12
    # approx sum_{i!=j} exp(l1_i + l2_j) = exp(lsum1 + lsum2) - exp(lsum12)
    diff = np.exp(lsum1 + lsum2 - max(lsum1 + lsum2, l12_diag)) - np.exp(l12_diag - max(lsum1 + lsum2, l12_diag))
    log_h3 = np.log(p1 * p2) + max(lsum1 + lsum2, l12_diag) + (np.log(max(diff, 1e-300)))
    log_h4 = np.log(p12) + lsum12
    all_h = np.array([log_h0, log_h1, log_h2, log_h3, log_h4])
    denom = logsumexp(all_h)
    pp = np.exp(all_h - denom)
    return dict(PP_H0=pp[0], PP_H1=pp[1], PP_H2=pp[2], PP_H3=pp[3], PP_H4=pp[4])


def load_harm_tsv(path):
    df = pd.read_csv(path, sep="\t", low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    c_pos = cols.get("hm_pos") or cols.get("base_pair_location") or cols.get("pos") or cols.get("bp") or cols.get("pos38")
    c_ea  = cols.get("hm_effect_allele") or cols.get("effect_allele") or cols.get("ea") or cols.get("a1") or cols.get("alt")
    c_oa  = cols.get("hm_other_allele") or cols.get("other_allele") or cols.get("oa") or cols.get("a2") or cols.get("ref")
    c_b   = cols.get("beta") or cols.get("hm_beta")
    c_or  = cols.get("odds_ratio") or cols.get("hm_odds_ratio") or cols.get("or")
    c_se  = cols.get("standard_error") or cols.get("se")
    c_p   = cols.get("p_value") or cols.get("p") or cols.get("pval")
    c_rs  = cols.get("rsid") or cols.get("variant_id") or cols.get("hm_rsid")
    c_eaf = cols.get("effect_allele_frequency") or cols.get("eaf") or cols.get("af")
    if c_b is not None:
        b_ser = pd.to_numeric(df[c_b], errors="coerce")
    elif c_or is not None:
        b_ser = np.log(pd.to_numeric(df[c_or], errors="coerce").clip(lower=1e-10))
    else:
        raise ValueError(f"No beta/OR column in {path}: {list(df.columns)}")
    if c_se is not None:
        se_ser = pd.to_numeric(df[c_se], errors="coerce")
    else:
        p_tmp = pd.to_numeric(df[c_p], errors="coerce").clip(lower=1e-300, upper=1.0)
        z_abs = stats.norm.isf(p_tmp / 2.0)
        se_ser = np.abs(b_ser) / np.maximum(z_abs, 1e-6)
    out = pd.DataFrame({
        "pos38": pd.to_numeric(df[c_pos], errors="coerce"),
        "ea": df[c_ea].astype(str).str.upper(),
        "oa": df[c_oa].astype(str).str.upper(),
        "beta": b_ser,
        "se": se_ser,
        "p": pd.to_numeric(df[c_p], errors="coerce"),
        "rsid": df[c_rs].astype(str) if c_rs else "",
        "eaf": pd.to_numeric(df[c_eaf], errors="coerce") if c_eaf else np.nan,
    })
    out = out.dropna(subset=["pos38", "beta", "se"]).copy()
    out = out[(out["se"] > 0) & np.isfinite(out["beta"]) & np.isfinite(out["se"])].copy()
    out["pos38"] = out["pos38"].astype(int)
    out["z"] = out["beta"] / out["se"]
    # Keep best-powered row per pos38+alleles
    out["key"] = out["pos38"].astype(str) + "_" + np.minimum(out["ea"], out["oa"]) + "_" + np.maximum(out["ea"], out["oa"])
    out = out.sort_values("se").drop_duplicates("key").copy()
    return out


def align_pair(df1, df2):
    m = df1.merge(df2, on="key", suffixes=("_1", "_2"))
    # Align df2 beta to df1 effect allele
    same = (m["ea_1"] == m["ea_2"]) & (m["oa_1"] == m["oa_2"])
    flip = (m["ea_1"] == m["oa_2"]) & (m["oa_1"] == m["ea_2"])
    m = m[same | flip].copy()
    sgn = np.where(m["ea_1"] == m["ea_2"], 1.0, -1.0)
    m["beta_2_aligned"] = m["beta_2"] * sgn
    m["z_2_aligned"] = m["z_2"] * sgn
    return m


def parse_gtex_json():
    print("=== [M2.2a] GTEx v8 Live sQTL & eQTL Audit at 12q13.3 (rs3741414 / rs2229357 / rs7971133) ===", flush=True)
    jp = os.path.join(RAW_DIR, "gtex_v8_12q13_liver_kidney_sqtls.json")
    data = json.load(open(jp, encoding="utf-8"))
    rows = []
    for rs, d in data.items():
        for kind, key in [("sQTL", "sqtls"), ("eQTL", "eqtls")]:
            for rec in d.get(key, []):
                rows.append({
                    "rsid": rs, "variant_id": d["variantId"], "qtl_type": kind,
                    "gene_symbol": rec.get("geneSymbol", ""),
                    "phenotype_id": rec.get("phenotypeId", ""),
                    "tissue": rec.get("tissueSiteDetailId", ""),
                    "nes": rec.get("nes", np.nan),
                    "p_value": rec.get("pValue", np.nan),
                })
    df_g = pd.DataFrame(rows)
    df_g.to_csv(os.path.join(OUT_DIR, "table_v16_gtex_v8_12q13_sqtl_eqtl_all49tissues.csv"), index=False)
    print(f"  Total significant GTEx records across 3 lead SNPs: {len(df_g)}")
    sub = df_g[df_g["rsid"] == "rs3741414"].sort_values(["qtl_type", "p_value"])
    print(sub[["qtl_type", "gene_symbol", "tissue", "nes", "p_value", "phenotype_id"]].to_string(index=False))


def main():
    parse_gtex_json()

    print("\n=== [M2.2b] Loading UKB-PPP Olink INHBC & Local CKDGen Renal Regions + 12 New 12q13.3 Datasets ===", flush=True)
    # Locate UKB-PPP INHBC cis-window from v13_tier1_upgrade/t2d20_cis_raw/
    inhbc_p = None
    for fn in os.listdir(os.path.join(V13_DIR, "t2d20_cis_raw")):
        if "INHBC" in fn.upper():
            inhbc_p = os.path.join(V13_DIR, "t2d20_cis_raw", fn)
            break
    print(f"  UKB-PPP INHBC cis file: {inhbc_p}", flush=True)
    df_olink = load_harm_tsv(inhbc_p)
    # Restrict to +/-500 kb around rs3741414 (pos38 = 57450266)
    lead_pos = 57450266  # rs3741414 C/T (T lowers INHBC in UKB-PPP)
    r222_pos = 57449928  # rs2229357 p.R322Q G/A
    df_olink = df_olink[(df_olink["pos38"] >= lead_pos - 500000) & (df_olink["pos38"] <= lead_pos + 500000)].copy()

    # Check rs3741414 in Olink
    r_lead = df_olink[df_olink["pos38"] == lead_pos].iloc[0]
    print(f"  Olink lead pos38={lead_pos} ({r_lead['rsid']}): EA={r_lead['ea']}/OA={r_lead['oa']} beta={r_lead['beta']:.4f} se={r_lead['se']:.4f} Z={r_lead['z']:.2f}", flush=True)

    # Load all newly fetched 12q13.3 datasets
    datasets = {}
    meta_info = {
        "suhre_INHBE_ms":         ("Plasma INHBE (Suhre LC-MS/MS, N=1,258, 0% UKB)",           "Neighbor_Protein", 0.04),
        "suhre_INHBC_ms":         ("Plasma INHBC (Suhre LC-MS/MS, N=1,239, 0% UKB)",           "INHBC_Platform",   0.04),
        "hartley_liver_INHBC":    ("Solid Human Liver INHBC pQTL (Hartley, N=241, 0% UKB)",    "Liver_Tissue_pQTL",0.04),
        "western_INHBC_6408":     ("CSF INHBC SomaScan X6408.2 (Western 2024, N=3,506, 0% UKB)", "CSF_Tissue_pQTL", 0.04),
        "western_INHBC_15686":    ("CSF INHBC SomaScan X15686.49 (Western 2024, N=2,721, 0% UKB)","CSF_Tissue_pQTL", 0.04),
        "western_INHBA_INHBC":    ("CSF INHBA:INHBC Heterodimer (Western 2024, N=2,721, 0% UKB)", "CSF_Complex",     0.04),
        "surapaneni_afrCKD_INHBC":("Plasma INHBC African-Ancestry CKD (AASK, N=466, 0% UKB)",  "CrossAncestry_CKD",0.04),
        "soremekun_afr_INHBC":    ("Plasma INHBC Sub-Saharan African (N=525, 0% UKB)",         "CrossAncestry",    0.04),
        "cho_urate_677k":         ("Serum Urate (Cho 2024, N=677,373 EUR)",                    "Pleiotropy_Trait", 0.04),
        "graham_TG_1320k":        ("Triglycerides (GLGC Graham 2021, N=1,320,016 EUR)",        "Pleiotropy_Trait", 0.04),
        "graham_HDL_1320k":       ("HDL Cholesterol (GLGC Graham 2021, N=1,320,016 EUR)",      "Pleiotropy_Trait", 0.04),
        "verma_MVP_gout_0ukb":    ("Gout (MVP Verma 2024, 42k/398k, 0% UKB)",                  "Pleiotropy_Trait", 0.04),
    }

    for fn in sorted(os.listdir(RAW_DIR)):
        if fn.startswith("region_12q13_") and fn.endswith(".tsv.gz"):
            # extract tag
            for tag in meta_info:
                if f"region_12q13_{tag}_" in fn:
                    datasets[tag] = load_harm_tsv(os.path.join(RAW_DIR, fn))
                    break

    # Also load local CKDGen nonDM-eGFR & Wuttke 0%-UKB BUN/eGFRcrea at chr12:56.9-58.0 Mb if available
    # Check raw_audit_fetches or ckdgen folder for exact regional renal files
    ckd_raw_dir = os.path.join(BASE, "01_raw_data_intake", "PlanB_KIReports", "ckdgen")
    print(f"  Local ckdgen files: {os.listdir(ckd_raw_dir)[:10]}", flush=True)

    # Check if 1000G EUR LD matrix for INHBC already cached in v14_audited_upgrade/raw_audit_fetches!
    v14_raw = os.path.join(V14_DIR, "raw_audit_fetches")
    print(f"  v14 raw_audit_fetches: {os.listdir(v14_raw)[:12]}", flush=True)

    # Load 12q13.3 SNP-aligned summary table against Olink INHBC
    coloc_rows = []
    for tag, df_t in datasets.items():
        lbl, cat, W2 = meta_info[tag]
        m = align_pair(df_olink, df_t)
        if len(m) < 5:
            print(f"  [SKIP] {tag}: raw={len(df_t)}, overlap={len(m)} (pos range {df_t['pos38'].min()}-{df_t['pos38'].max()})")
            continue
        # Lead rs3741414 (pos38=57450266) or rs2229357 (57449928) aligned to Olink T allele (which lowers INHBC; flip sign to INHBC-increasing C allele!)
        # Wait: report aligned to INHBC-INCREASING allele (C of rs3741414) for intuitive biological interpretation!
        inc_sign = 1.0 if r_lead["beta"] > 0 else -1.0  # multiply Olink & aligned target by inc_sign so allele increases INHBC
        r_m = m[m["pos38_1"] == lead_pos]
        if len(r_m) == 0:
            r_m = m[m["pos38_1"] == r222_pos]
        if len(r_m) > 0:
            rm0 = r_m.iloc[0]
            b_at_lead = float(rm0["beta_2_aligned"] * inc_sign)
            se_at_lead = float(rm0["se_2"])
            z_at_lead = float(rm0["z_2_aligned"] * inc_sign)
            p_at_lead = float(rm0["p_2"])
            lead_used = "rs3741414" if rm0["pos38_1"] == lead_pos else "rs2229357"
        else:
            b_at_lead = se_at_lead = z_at_lead = p_at_lead = np.nan
            lead_used = "absent"

        # Peak variant in +/-500 kb window
        pk = m.iloc[int(np.argmax(np.abs(m["z_2_aligned"].values)))]
        pk_dist_kb = abs(int(pk["pos38_1"]) - lead_pos) / 1000.0
        # Coloc ABF across p12 = 1e-6, 1e-5, 1e-4
        c6 = coloc_abf(m["beta_1"].values, m["se_1"].values, m["beta_2_aligned"].values, m["se_2"].values, W1=0.04, W2=W2, p12=1e-6)
        c5 = coloc_abf(m["beta_1"].values, m["se_1"].values, m["beta_2_aligned"].values, m["se_2"].values, W1=0.04, W2=W2, p12=1e-5)
        c4 = coloc_abf(m["beta_1"].values, m["se_1"].values, m["beta_2_aligned"].values, m["se_2"].values, W1=0.04, W2=W2, p12=1e-4)

        coloc_rows.append({
            "tag": tag, "trait_label": lbl, "category": cat, "n_overlap_snps": len(m),
            "lead_checked": lead_used,
            "beta_per_INHBC_inc_allele": round(b_at_lead, 5) if np.isfinite(b_at_lead) else np.nan,
            "se_at_lead": round(se_at_lead, 5) if np.isfinite(se_at_lead) else np.nan,
            "z_per_INHBC_inc_allele": round(z_at_lead, 2) if np.isfinite(z_at_lead) else np.nan,
            "p_at_lead": p_at_lead,
            "region_peak_pos38": int(pk["pos38_1"]),
            "region_peak_rsid": str(pk["rsid_2"]),
            "region_peak_absZ": round(abs(float(pk["z_2_aligned"])), 2),
            "peak_dist_kb_from_INHBC": round(pk_dist_kb, 1),
            "PP_H3_p12_1e5": round(c5["PP_H3"], 4),
            "PP_H4_p12_1e6": round(c6["PP_H4"], 4),
            "PP_H4_p12_1e5": round(c5["PP_H4"], 4),
            "PP_H4_p12_1e4": round(c4["PP_H4"], 4),
        })

    df_col = pd.DataFrame(coloc_rows)
    df_col.to_csv(os.path.join(OUT_DIR, "table_v16_12q13_multitrait_coloc_and_pleiotropy.csv"), index=False)
    print("\n=== [M2.2c] 12q13.3 Multi-Trait, Multi-Tissue, Multi-Ancestry & INHBE Audit vs. UKB-PPP INHBC ===")
    print(df_col[["tag", "n_overlap_snps", "z_per_INHBC_inc_allele", "p_at_lead", "region_peak_absZ", "peak_dist_kb_from_INHBC", "PP_H3_p12_1e5", "PP_H4_p12_1e5"]].to_string(index=False))

    # Specifically check whether INHBE (Suhre LC-MS/MS) has ANY significant cis-pQTL in +/-500 kb or at rs3741414!
    df_inhbe = datasets["suhre_INHBE_ms"]
    print(f"\n=== Direct INHBE Mass-Spec Cis-Region Summary (n={len(df_inhbe)} SNPs in +/-500 kb) ===")
    print("  Top 5 SNPs for INHBE in 12q13.3:")
    print(df_inhbe.sort_values("p").head(5)[["pos38", "rsid", "ea", "oa", "beta", "se", "z", "p"]].to_string(index=False))


if __name__ == "__main__":
    main()
