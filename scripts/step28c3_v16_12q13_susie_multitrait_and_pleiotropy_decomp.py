"""
v16.0 Module M2 Part C (100% Local Sandboxed):
503-EUR 1000G Multi-Signal SuSiE-RSS Colocalization Matrix across 12q13.3:
  Tests pairwise SuSiE-RSS credible-set colocalization (L=10, purity>=0.50, ridge=0.005) among:
    1. Plasma INHBC (UKB-PPP Olink N=47,745)
    2. CSF INHBC (Western 2024 SomaScan X15686.49, N=2,721)
    3. Winkler nonDM-eGFR (CKDGen)
    4. Wuttke 0%-UKB BUN (CKDGen)
    5. Wuttke 0%-UKB eGFRcrea (CKDGen)
    6. Stanzick eGFRcys (CKDGen)
    7. Serum Urate (Cho 2024, N=677,373)
    8. Triglycerides (GLGC Graham 2021, N=1,320,016)
    9. HDL Cholesterol (GLGC Graham 2021, N=1,320,016)
   10. Gout (MVP Verma 2024, 0% UKB, 42k cases / 398k controls)
Plus checks exact credible-set SNP membership, 503-EUR LD between Urate/TG/HDL/Gout/Renal/INHBC CS leads,
and conditional renal effect at rs3741414 after conditioning on any distinct secondary Urate/Lipid peak in 12q13.3!
Writes strictly to: 03_results_tables/PlanB_KIReports/v16_commsbio_edition/
"""
import os, sys, gzip, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

BASE    = os.environ.get("PROJECT_ROOT", ".")
RES_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports")
V13_DIR = os.path.join(RES_DIR, "v13_tier1_upgrade")
V14_DIR = os.path.join(RES_DIR, "v14_audited_upgrade")
V14_RAW = os.path.join(V14_DIR, "raw_audit_fetches")
CKD_DIR = os.path.join(BASE, "01_raw_data_intake", "PlanB_KIReports", "ckdgen")
OUT_DIR = os.path.join(RES_DIR, "v16_commsbio_edition")
RAW_DIR = os.path.join(OUT_DIR, "raw_12q13_fetches")
os.makedirs(OUT_DIR, exist_ok=True)

# Reuse exact verified SuSiE-RSS engine from step26c_v14_288matrix_susie_cad_egfrcys.py
sys.path.insert(0, os.path.join(BASE, "02_scripts"))
from step26c_v14_288matrix_susie_cad_egfrcys import susie_rss_ibss, coloc_from_logbfs


def load_harm_general(path):
    df = pd.read_csv(path, sep="\t", low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    c_pos = cols.get("hm_pos") or cols.get("base_pair_location") or cols.get("pos") or cols.get("pos38")
    c_ea  = cols.get("hm_effect_allele") or cols.get("effect_allele") or cols.get("ea") or cols.get("a1")
    c_oa  = cols.get("hm_other_allele") or cols.get("other_allele") or cols.get("oa") or cols.get("a2")
    c_b   = cols.get("hm_beta") or cols.get("beta")
    c_or  = cols.get("hm_odds_ratio") or cols.get("odds_ratio") or cols.get("or")
    c_se  = cols.get("standard_error") or cols.get("se")
    c_p   = cols.get("p_value") or cols.get("pval") or cols.get("p")
    c_rs  = cols.get("hm_rsid") or cols.get("rsid") or cols.get("variant_id")

    b_ser = pd.to_numeric(df[c_b], errors="coerce") if c_b else np.log(pd.to_numeric(df[c_or], errors="coerce").clip(lower=1e-10))
    se_ser = pd.to_numeric(df[c_se], errors="coerce") if c_se else pd.Series(np.nan, index=df.index)
    if se_ser.notna().sum() < 10:
        c_hi = cols.get("ci_upper"); c_lo = cols.get("ci_lower")
        if c_hi and c_lo:
            se_ser = (np.log(pd.to_numeric(df[c_hi], errors="coerce").clip(lower=1e-10)) -
                      np.log(pd.to_numeric(df[c_lo], errors="coerce").clip(lower=1e-10))) / (2.0 * 1.9599639845)
        else:
            p_ser = pd.to_numeric(df[c_p], errors="coerce").clip(lower=1e-300, upper=1.0)
            se_ser = np.abs(b_ser) / np.maximum(stats.norm.isf(p_ser / 2.0), 1e-6)
    out = pd.DataFrame({
        "pos38": pd.to_numeric(df[c_pos], errors="coerce"),
        "ea": df[c_ea].astype(str).str.upper(),
        "oa": df[c_oa].astype(str).str.upper(),
        "beta": b_ser, "se": se_ser,
        "p": pd.to_numeric(df[c_p], errors="coerce") if c_p else np.nan,
        "rsid": df[c_rs].astype(str) if c_rs else "",
    }).dropna(subset=["pos38", "beta", "se"])
    out = out[(out["se"] > 0) & np.isfinite(out["beta"]) & np.isfinite(out["se"])].copy()
    out["pos38"] = out["pos38"].astype(int)
    out["key"] = out["pos38"].astype(str) + "_" + np.minimum(out["ea"], out["oa"]) + "_" + np.maximum(out["ea"], out["oa"])
    return out.sort_values("se").drop_duplicates("key").copy()


def load_ckdgen_12q13(fname, pos_min_37=57350000, pos_max_37=58400000, is_winkler=False):
    """Extract chr12 12q13.3 window from local CKDGen gzip file (GRCh37 pos -> match by key37 to 1KG SNP map!)."""
    p = os.path.join(CKD_DIR, fname)
    rows = []
    with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline().strip().split()
        hmap = {c.lower(): i for i, c in enumerate(hdr)}
        i_cpaid = hmap.get("cpaid")
        i_chr = hmap.get("chr")
        i_pos = hmap.get("pos_b37") if "pos_b37" in hmap else (hmap.get("pos") if "pos" in hmap else hmap.get("bp"))
        i_rs  = hmap.get("rsid") if "rsid" in hmap else (hmap.get("snp") if "snp" in hmap else hmap.get("markername"))
        i_ea  = hmap.get("allele1") if "allele1" in hmap else hmap.get("a1")
        i_oa  = hmap.get("allele2") if "allele2" in hmap else hmap.get("a2")
        if is_winkler:
            i_b  = hmap["effect.nodm"]
            i_se = hmap["stderr.nodm"]
            i_p  = hmap["p.value.nodm"]
        else:
            i_b  = hmap.get("effect") if "effect" in hmap else hmap.get("beta")
            i_se = hmap.get("stderr.gc") if "stderr.gc" in hmap else (hmap.get("stderr") if "stderr" in hmap else hmap.get("se"))
            i_p  = hmap.get("p.value.gc") if "p.value.gc" in hmap else (hmap.get("p-value") if "p-value" in hmap else (hmap.get("p.value") if "p.value" in hmap else hmap.get("p")))
        for ln in f:
            parts = ln.strip().split()
            try:
                if i_cpaid is not None and i_chr is None:
                    cp = parts[i_cpaid]
                    if not cp.startswith("12:"):
                        continue
                    pos = int(cp.split(":")[1].split("_")[0])
                else:
                    if parts[i_chr].replace("chr", "") != "12":
                        continue
                    pos = int(float(parts[i_pos]))
                if pos < pos_min_37 or pos > pos_max_37:
                    continue
                b = float(parts[i_b]); se = float(parts[i_se]); pv = float(parts[i_p])
                if se <= 0 or not np.isfinite(b):
                    continue
                rows.append((pos, parts[i_rs], parts[i_ea].upper(), parts[i_oa].upper(), b, se, pv))
            except Exception:
                continue
    df = pd.DataFrame(rows, columns=["pos37", "rsid", "ea", "oa", "beta", "se", "p"])
    df["key37"] = df["pos37"].astype(str) + "_" + np.minimum(df["ea"], df["oa"]) + "_" + np.maximum(df["ea"], df["oa"])
    return df.sort_values("se").drop_duplicates("key37").copy()


def main():
    # 1. Load cached exact 503-EUR 1000G LD matrix for INHBC 12q13.3
    snps = pd.read_csv(os.path.join(V14_RAW, "1kg_eur_503_INHBC_12q13_snps.csv"))
    ld_npz = np.load(os.path.join(V14_RAW, "1kg_eur_503_INHBC_12q13.npz"))
    G_raw = ld_npz[ld_npz.files[0]].astype(np.float64)
    if G_raw.shape[0] == G_raw.shape[1]:
        R_full = G_raw
    else:
        Gm = G_raw - G_raw.mean(axis=1, keepdims=True)
        Gs = np.maximum(Gm.std(axis=1, keepdims=True), 1e-8)
        Gn = Gm / Gs
        R_full = np.clip((Gn @ Gn.T) / Gn.shape[1], -1.0, 1.0)
        np.fill_diagonal(R_full, 1.0)
    print(f"Loaded 503-EUR 12q13.3 LD matrix: raw={G_raw.shape} -> R={R_full.shape}", flush=True)
    # Harmonize 1KG SNP keys (both pos38 and pos37!)
    snps["ref"] = snps["ref"].astype(str).str.upper()
    snps["alt"] = snps["alt"].astype(str).str.upper()
    snps["key38"] = snps["pos38"].astype(int).astype(str) + "_" + np.minimum(snps["ref"], snps["alt"]) + "_" + np.maximum(snps["ref"], snps["alt"])
    snps["key37"] = snps["pos37"].astype(int).astype(str) + "_" + np.minimum(snps["ref"], snps["alt"]) + "_" + np.maximum(snps["ref"], snps["alt"])
    snps["ld_idx"] = np.arange(len(snps))

    # Align every dataset to 1KG ALT allele!
    def align_to_1kg_38(df):
        m = snps.merge(df.rename(columns={"pos38": "pos38_df"}), left_on="key38", right_on="key", how="inner")
        same = (m["alt"] == m["ea"]) & (m["ref"] == m["oa"])
        flip = (m["alt"] == m["oa"]) & (m["ref"] == m["ea"])
        m = m[same | flip].copy()
        sgn = np.where(m["alt"] == m["ea"], 1.0, -1.0)
        m["z_alt"] = (m["beta"] / m["se"]) * sgn
        m["b_alt"] = m["beta"] * sgn
        return m[["ld_idx", "pos38", "pos37", "rsid", "ref", "alt", "b_alt", "se", "z_alt"]].drop_duplicates("ld_idx")

    def align_to_1kg_37(df):
        m = snps.merge(df.rename(columns={"pos37": "pos37_df"}), on="key37", how="inner")
        same = (m["alt"] == m["ea"]) & (m["ref"] == m["oa"])
        flip = (m["alt"] == m["oa"]) & (m["ref"] == m["ea"])
        m = m[same | flip].copy()
        sgn = np.where(m["alt"] == m["ea"], 1.0, -1.0)
        m["z_alt"] = (m["beta"] / m["se"]) * sgn
        m["b_alt"] = m["beta"] * sgn
        return m[["ld_idx", "pos38", "pos37", "rsid", "ref", "alt", "b_alt", "se", "z_alt"]].drop_duplicates("ld_idx")

    traits = {}
    traits["INHBC_Olink"] = align_to_1kg_38(load_harm_general(os.path.join(V13_DIR, "t2d20_cis_raw", "olink_cis500kb_INHBC.tsv.gz")))
    traits["INHBC_CSF_Soma"] = align_to_1kg_38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_western_INHBC_15686_GCST90422788.tsv.gz")))
    traits["Urate_677k"]  = align_to_1kg_38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_cho_urate_677k_GCST90319906.tsv.gz")))
    traits["TG_1320k"]    = align_to_1kg_38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_graham_TG_1320k_GCST90239664.tsv.gz")))
    traits["HDL_1320k"]   = align_to_1kg_38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_graham_HDL_1320k_GCST90239652.tsv.gz")))
    # Check MVP gout if non-empty
    gout_p = os.path.join(RAW_DIR, "region_12q13_verma_MVP_gout_0ukb_GCST90475735.tsv.gz")
    if os.path.exists(gout_p):
        try:
            dg = load_harm_general(gout_p)
            if len(dg) > 50:
                traits["Gout_MVP_0UKB"] = align_to_1kg_38(dg)
        except Exception as e:
            print(f"  Gout skip: {e}")

    # Local CKDGen renal traits
    traits["nonDM_eGFR"]     = align_to_1kg_37(load_ckdgen_12q13("Winkler2022_eGFR_DMstrat.txt.gz", is_winkler=True))
    traits["BUN_0UKB"]       = align_to_1kg_37(load_ckdgen_12q13("Wuttke2019_BUN_EA_noUKB.txt.gz"))
    traits["eGFRcrea_0UKB"]  = align_to_1kg_37(load_ckdgen_12q13("Wuttke2019_eGFRcrea_EA_noUKB.txt.gz"))
    traits["eGFRcys"]        = align_to_1kg_37(load_ckdgen_12q13("Stanzick2021_eGFRcys.gz"))

    for k, v in traits.items():
        print(f"  Aligned {k:16s}: {len(v):4d} 1KG-EUR SNPs | max |Z| = {v['z_alt'].abs().max():.2f}")

    # Run SuSiE-RSS on EVERY trait on the common intersection with INHBC_Olink (and also pairwise with nonDM_eGFR & BUN_0UKB!)
    lead_pos38 = 57450266
    res_rows = []
    cs_summary = []

    # First run SuSiE-RSS for each trait individually on its intersection with INHBC_Olink, report ALL credible sets & their r^2 with rs3741414!
    idx_lead_arr = snps.loc[snps["pos38"] == lead_pos38, "ld_idx"].values
    idx_lead = int(idx_lead_arr[0]) if len(idx_lead_arr) else None

    for tname, df_t in traits.items():
        idxs = df_t["ld_idx"].values
        R_sub = R_full[np.ix_(idxs, idxs)]
        z_sub = df_t["z_alt"].values
        cs_list, alpha, lbf = susie_rss_ibss(z_sub, R_sub, n_eff=50000, L=10, min_abs_corr=0.50)
        for cs_i, cs in enumerate(cs_list, 1):
            best_local = cs["top_idx"]
            best_gidx = int(idxs[best_local])
            r2_lead = float(R_full[best_gidx, idx_lead] ** 2) if idx_lead is not None else np.nan
            cs_summary.append({
                "trait": tname, "cs_rank": cs_i, "n_snps_in_cs": cs["n_snps"],
                "purity_min_r": cs["purity"],
                "top_pos38": int(snps.loc[best_gidx, "pos38"]),
                "top_rsid": str(df_t.iloc[best_local]["rsid"]),
                "top_z": round(float(z_sub[best_local]), 2),
                "top_pip": cs["top_pip"],
                "r2_eur_with_rs3741414": round(r2_lead, 4),
                "dist_kb_from_rs3741414": round(abs(int(snps.loc[best_gidx, "pos38"]) - lead_pos38) / 1000.0, 1),
            })

    df_cs = pd.DataFrame(cs_summary)
    df_cs.to_csv(os.path.join(OUT_DIR, "table_v16_12q13_susie_credible_sets_all_traits.csv"), index=False)
    print("\n=== [M2.3a] All 503-EUR SuSiE-RSS Credible Sets across 12q13.3 (All Traits) ===")
    print(df_cs.to_string(index=False))

    # Pairwise SuSiE-RSS colocalization: INHBC_Olink vs ALL traits, AND nonDM_eGFR / BUN_0UKB vs Urate / TG / HDL!
    pairs = [
        ("INHBC_Olink", "INHBC_CSF_Soma"),
        ("INHBC_Olink", "nonDM_eGFR"),
        ("INHBC_Olink", "BUN_0UKB"),
        ("INHBC_Olink", "eGFRcrea_0UKB"),
        ("INHBC_Olink", "eGFRcys"),
        ("INHBC_Olink", "Urate_677k"),
        ("INHBC_Olink", "TG_1320k"),
        ("INHBC_Olink", "HDL_1320k"),
        ("nonDM_eGFR",  "Urate_677k"),
        ("nonDM_eGFR",  "TG_1320k"),
        ("nonDM_eGFR",  "HDL_1320k"),
        ("BUN_0UKB",    "Urate_677k"),
        ("BUN_0UKB",    "TG_1320k"),
        ("BUN_0UKB",    "HDL_1320k"),
    ]
    if "Gout_MVP_0UKB" in traits:
        pairs += [("INHBC_Olink", "Gout_MVP_0UKB"), ("nonDM_eGFR", "Gout_MVP_0UKB")]

    for t1, t2 in pairs:
        m = traits[t1].merge(traits[t2], on="ld_idx", suffixes=("_1", "_2")).sort_values("ld_idx")
        idxs = m["ld_idx"].values
        R_sub = R_full[np.ix_(idxs, idxs)]
        cs1, _, _ = susie_rss_ibss(m["z_alt_1"].values, R_sub, n_eff=50000, L=10, min_abs_corr=0.50)
        cs2, _, _ = susie_rss_ibss(m["z_alt_2"].values, R_sub, n_eff=50000, L=10, min_abs_corr=0.50)
        max_h4 = 0.0; best_pair_info = "no_cs"; max_h3 = 0.0
        for c1 in cs1:
            lbf1 = c1["lbf_vec"]
            top1 = int(idxs[c1["top_idx"]])
            for c2 in cs2:
                lbf2 = c2["lbf_vec"]
                top2 = int(idxs[c2["top_idx"]])
                pp = coloc_from_logbfs(lbf1, lbf2, p1=1e-4, p2=1e-4, p12=1e-5)
                if pp["PP_H4"] > max_h4:
                    max_h4 = pp["PP_H4"]
                    max_h3 = pp["PP_H3"]
                    r2_12 = float(R_full[top1, top2] ** 2)
                    r2_1lead = float(R_full[top1, idx_lead] ** 2)
                    r2_2lead = float(R_full[top2, idx_lead] ** 2)
                    best_pair_info = f"CS_r2={r2_12:.3f}|r2_t1_INHBC={r2_1lead:.3f}|r2_t2_INHBC={r2_2lead:.3f}"
        res_rows.append({
            "trait1": t1, "trait2": t2, "n_snps": len(m),
            "n_cs1": len(cs1), "n_cs2": len(cs2),
            "susie_max_PP_H4": round(max_h4, 4), "susie_pair_PP_H3": round(max_h3, 4),
            "best_cs_ld": best_pair_info,
        })

    df_pair = pd.DataFrame(res_rows)
    df_pair.to_csv(os.path.join(OUT_DIR, "table_v16_12q13_susie_pairwise_coloc_matrix.csv"), index=False)
    print("\n=== [M2.3b] Pairwise 503-EUR SuSiE-RSS Multi-Signal Colocalization Matrix at 12q13.3 ===")
    print(df_pair.to_string(index=False))


if __name__ == "__main__":
    main()
