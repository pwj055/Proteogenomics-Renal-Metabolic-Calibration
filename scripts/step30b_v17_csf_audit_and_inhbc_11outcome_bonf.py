"""
v17.0 Step 2 (100% Local Sandboxed):
1. Complete Western 2024 CSF Offset, UMOD-PDILT rs77924615 Leave-One-Locus-Out Diagnosis,
   MR-Egger Intercept, Analytical Polygenic Reverse-MR MDE / Power Ratio (N=3,506 vs N=2,338),
   1,000-Draw Random-Sign IV Null, and Exact Paired Olink-vs-CSF SD/IQR Compartmental Contrasts.
2. Clean 14-SNP Non-Coding INHBC Allelic Series Separation:
   - Exposure-Instrument Biofluid Validity Control: INHBC_CSF_Soma (same protein behind BBB)
   - 11 Distinct Outcome Traits with explicit Bonferroni (alpha = 0.05/11 = 0.00455) & BH-FDR (n=11).
Writes strictly to: 03_results_tables/PlanB_KIReports/v17_commsbio_focused/
"""
import os, sys, json, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

BASE    = os.environ.get("PROJECT_ROOT", ".")
REV_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v9_reverse_mr")
V10_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v10_upgrades")
V13_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v13_tier1_upgrade")
V16_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v16_commsbio_edition")
OUT_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v17_commsbio_focused")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(BASE, "02_scripts"))
from step20c_v12_proteome_wide_analysis import ivw_re
from step24f_v13_analyze_triplatform_replication import harmonize_ext


def main():
    t0 = time.time()
    print("=== [v17 Step 2A] Western 2024 CSF Offset Diagnosis, rs77924615 LOO, & Power/MDE Audit ===", flush=True)
    df_eg = pd.read_csv(os.path.join(REV_DIR, "ivs_Wuttke2019_eGFRcrea_noUKB_GRCh38.csv"))
    df_bn = pd.read_csv(os.path.join(V10_DIR, "ivs_Wuttke2019_BUN_noUKB_GRCh38.csv"))
    for d in (df_eg, df_bn):
        d["chr"] = d["chr"].astype(int).astype(str)
        d["pos38"] = d["pos38"].astype(int)

    m_csf = pd.read_csv(os.path.join(V16_DIR, "table_v16_paired_plasma_vs_csf_782.csv"))
    ext_dir = os.path.join(V16_DIR, "western2024_csf_extracts")

    # Recompute exact leave-one-locus-out (excluding UMOD-PDILT rs77924615) & MR-Egger intercept across ALL 782 CSF proteins!
    loo_rows = []
    # Also collect SNP-by-protein matrix for random-sign null!
    snp_list = df_eg["rsid"].tolist()
    snp_idx_map = {r: i for i, r in enumerate(snp_list)}
    BX_vec = df_eg["beta"].values.astype(float)
    Z_mat = np.full((len(m_csf), len(snp_list)), np.nan)
    BY_mat = np.full((len(m_csf), len(snp_list)), np.nan)
    SE_mat = np.full((len(m_csf), len(snp_list)), np.nan)

    for row_i, r in m_csf.iterrows():
        g = r["protein"]
        p_ext = os.path.join(ext_dir, f"western_csf_iv_{g}.tsv")
        df_out = pd.read_csv(p_ext, sep="\t")
        ex_reg = [("16", 19300000, 21400000)] if g == "UMOD" else ([("20", 22600000, 24600000)] if g == "CST3" else None)

        m_eg = harmonize_ext(df_eg, df_out, 567460.0, 3506.0, False, ex_reg)
        ms = m_eg[m_eg["steiger_pass"]].copy()
        for _, sr in ms.iterrows():
            j = snp_idx_map.get(sr["rsid"])
            if j is not None:
                BY_mat[row_i, j] = sr["by"]
                SE_mat[row_i, j] = sr["sey"]
                Z_mat[row_i, j]  = (sr["by"] / sr["sey"]) * np.sign(sr["bx"])

        # Exclude UMOD-PDILT locus (rs77924615, chr16:19.3-21.4 Mb)
        ms_noU = ms[~((ms["chr"].astype(str) == "16") & (ms["pos38"] >= 19300000) & (ms["pos38"] <= 21400000))]
        b_noU, se_noU, p_noU = ivw_re(ms_noU["bx"].values, ms_noU["sex"].values, ms_noU["by"].values, ms_noU["sey"].values)[:3]

        # MR-Egger intercept
        sgn_x = np.where(ms["bx"].values < 0, -1.0, 1.0)
        bx_pos = ms["bx"].values * sgn_x
        by_pos = ms["by"].values * sgn_x
        w = 1.0 / (ms["sey"].values ** 2)
        X_eg = np.column_stack([np.ones(len(bx_pos)), bx_pos])
        XtW = X_eg.T * w
        beta_eg = np.linalg.solve(XtW @ X_eg, XtW @ by_pos)
        resid = by_pos - X_eg @ beta_eg
        phi = max(1.0, float(np.sum(w * resid ** 2)) / max(1, len(bx_pos) - 2))
        cov_eg = np.linalg.inv(XtW @ X_eg) * phi
        eg_int = float(beta_eg[0]); eg_int_se = float(np.sqrt(cov_eg[0, 0]))
        eg_int_p = float(2.0 * stats.norm.sf(abs(eg_int / max(eg_int_se, 1e-12))))

        # Also BUN excl UMOD-PDILT
        m_bn = harmonize_ext(df_bn, df_out, 243029.0, 3506.0, False, ex_reg)
        ms_bn = m_bn[m_bn["steiger_pass"]]
        ms_bn_noU = ms_bn[~((ms_bn["chr"].astype(str) == "16") & (ms_bn["pos38"] >= 19300000) & (ms_bn["pos38"] <= 21400000))]
        b_bn_noU = ivw_re(ms_bn_noU["bx"].values, ms_bn_noU["sex"].values, ms_bn_noU["by"].values, ms_bn_noU["sey"].values)[0] if len(ms_bn_noU) >= 15 else np.nan

        loo_rows.append({
            "protein": g, "bio_class": r["bio_class"], "is_bg": r["is_bg"],
            "olink_egfr_b": r["egfr_sf_b"], "olink_egfr_fdr": r["egfr_fdr_proteome"],
            "yang_plasma_egfr_b": r["yang_plasma_egfr_b"], "yang_plasma_egfr_se": r["yang_plasma_egfr_se"],
            "csf_egfr_b": r["ext_egfr_b"], "csf_egfr_se": r["ext_egfr_se"], "csf_egfr_p": r["ext_egfr_p"],
            "csf_egfr_noUMOD_b": round(float(b_noU), 4), "csf_egfr_noUMOD_se": round(float(se_noU), 4), "csf_egfr_noUMOD_p": float(p_noU),
            "csf_bun_b": r["ext_bun_b"], "csf_bun_noUMOD_b": round(float(b_bn_noU), 4) if np.isfinite(b_bn_noU) else np.nan,
            "csf_egger_int": round(eg_int, 5), "csf_egger_int_p": eg_int_p,
        })

    df_loo = pd.DataFrame(loo_rows)
    df_loo.to_csv(os.path.join(OUT_DIR, "table_v17_csf_782_umod_loo_and_egger.csv"), index=False)

    bg = df_loo[(df_loo["is_bg"] == True) & df_loo["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"])].copy()
    print(f"  All 782 CSF proteins:")
    print(f"    Primary 222-IV median CSF eGFR={df_loo['csf_egfr_b'].median():+.4f} | BUN={df_loo['csf_bun_b'].median():+.4f}")
    print(f"    Excl UMOD-PDILT median CSF eGFR={df_loo['csf_egfr_noUMOD_b'].median():+.4f} | BUN={df_loo['csf_bun_noUMOD_b'].median():+.4f}")
    print(f"    MR-Egger intercept median={df_loo['csf_egger_int'].median():+.5f} (frac P<0.05={(df_loo['csf_egger_int_p']<0.05).mean()*100:.1f}%)")

    # Correlation & 3-class KW after excluding rs77924615!
    r_noU, p_noU = stats.pearsonr(df_loo["olink_egfr_b"], df_loo["csf_egfr_noUMOD_b"])
    r_pl, p_pl = stats.pearsonr(df_loo["olink_egfr_b"], df_loo["yang_plasma_egfr_b"])
    r_12_noU, _ = stats.pearsonr(df_loo["yang_plasma_egfr_b"], df_loo["csf_egfr_noUMOD_b"])
    z_st_noU = (np.arctanh(r_pl) - np.arctanh(r_noU)) / np.sqrt((2.0 - 2.0 * r_12_noU) / (len(df_loo) - 3.0))
    p_st_noU = float(2.0 * stats.norm.sf(abs(z_st_noU)))

    s_u = bg[bg["bio_class"] == "Soluble_Secreted"]["csf_egfr_noUMOD_b"].values
    m_u = bg[bg["bio_class"] == "Membrane_Ectodomain"]["csf_egfr_noUMOD_b"].values
    i_u = bg[bg["bio_class"] == "Intracellular"]["csf_egfr_noUMOD_b"].values
    kw_noU_h, kw_noU_p = stats.kruskal(s_u, m_u, i_u)
    print(f"    Excl UMOD-PDILT CSF vs Olink r={r_noU:+.4f} (P={p_noU:.3g}) | Steiger vs Plasma Z={z_st_noU:.2f} (P={p_st_noU:.2e})")
    print(f"    Excl UMOD-PDILT CSF Medians: Sol={np.median(s_u):+.4f}, Mem={np.median(m_u):+.4f}, Int={np.median(i_u):+.4f} | 3-Class KW P={kw_noU_p:.4g}")

    # Exact paired Olink Plasma vs Western CSF Sol-minus-Int contrast (SD and IQR normalized!)
    ol_s = bg[bg["bio_class"] == "Soluble_Secreted"]["olink_egfr_b"].values
    ol_i = bg[bg["bio_class"] == "Intracellular"]["olink_egfr_b"].values
    ol_iqr = float(bg["olink_egfr_b"].quantile(0.75) - bg["olink_egfr_b"].quantile(0.25))
    csf_s = bg[bg["bio_class"] == "Soluble_Secreted"]["csf_egfr_b"].values
    csf_i = bg[bg["bio_class"] == "Intracellular"]["csf_egfr_b"].values
    csf_iqr = float(bg["csf_egfr_b"].quantile(0.75) - bg["csf_egfr_b"].quantile(0.25))
    ol_diff = float(np.median(ol_s) - np.median(ol_i))
    csf_diff = float(np.median(csf_s) - np.median(csf_i))
    csf_noU_diff = float(np.median(s_u) - np.median(i_u))
    print(f"    Exact Paired Sol-minus-Int (n=774 BG):")
    print(f"      Olink Plasma: {ol_diff:+.4f} SD ({ol_diff/ol_iqr:+.3f} IQR)")
    print(f"      Western CSF (all 222): {csf_diff:+.4f} SD ({csf_diff/csf_iqr:+.3f} IQR) -> {abs(ol_diff/csf_diff):.1f}x smaller (SD) / {abs((ol_diff/ol_iqr)/(csf_diff/csf_iqr)):.1f}x smaller (IQR)")
    print(f"      Western CSF (no UMOD): {csf_noU_diff:+.4f} SD")

    # Scale-free Paired Z Wilcoxon after excluding rs77924615
    sig_o = df_loo[df_loo["olink_egfr_fdr"] < 0.05].dropna(subset=["yang_plasma_egfr_b", "yang_plasma_egfr_se", "csf_egfr_noUMOD_b", "csf_egfr_noUMOD_se"])
    sgn_o = np.sign(sig_o["olink_egfr_b"].values)
    z_pl = (sig_o["yang_plasma_egfr_b"].values / sig_o["yang_plasma_egfr_se"].values) * sgn_o
    z_cs_noU = (sig_o["csf_egfr_noUMOD_b"].values / sig_o["csf_egfr_noUMOD_se"].values) * sgn_o
    wp_noU = float(stats.wilcoxon(z_pl, z_cs_noU).pvalue)
    sign_noU = float((np.sign(sig_o["csf_egfr_noUMOD_b"]) == np.sign(sig_o["olink_egfr_b"])).mean() * 100.0)
    print(f"    Olink FDR<0.05 (n={len(sig_o)}): Excl-UMOD CSF sign conc={sign_noU:.1f}%, Paired scale-free Z Wilcoxon P={wp_noU:.3e}")

    # Analytical Polygenic Reverse-MR Power / MDE Calculation (Western CSF N=3,506 vs Yang Plasma N=2,338)!
    # Under standardized outcome (Var(Y)=1), SE(beta_IVW) = 1 / sqrt(N_out * R^2_eGFR_IVs)
    # Using empirical median SE(beta_IVW) across 782 CSF proteins (which are in SD units) vs Olink (N=47,745) and analytical N=2,338 SD-scale!
    r2_egfr = float(np.sum((df_eg["beta"].values ** 2) / (df_eg["beta"].values ** 2 + df_eg["se"].values ** 2 * 567460.0)))
    se_theory_csf  = 1.0 / np.sqrt(3506.0 * r2_egfr)
    se_theory_yang = 1.0 / np.sqrt(2338.0 * r2_egfr)
    emp_se_csf     = float(df_loo["csf_egfr_se"].median())
    # MDE at 80% power, two-sided alpha=0.05 (z_a + z_b = 1.96 + 0.8416 = 2.8016)
    mde80_csf_emp  = 2.8016 * emp_se_csf
    mde80_yang_std = 2.8016 * emp_se_csf * np.sqrt(3506.0 / 2338.0)
    # Power to detect a strong filtration tail effect (beta = -1.20 SD/ln-eGFR) at alpha=0.05
    pwr_csf_12  = float(stats.norm.sf(1.96 - 1.20 / emp_se_csf))
    pwr_yang_12 = float(stats.norm.sf(1.96 - 1.20 / (emp_se_csf * np.sqrt(3506.0 / 2338.0))))
    # Also check analytical power for 247-protein sign concordance & correlation!
    print(f"  [Polygenic Reverse-MR Power / MDE Audit] (R^2_eGFR = {r2_egfr*100:.2f}%):")
    print(f"    Western CSF (N=3,506): empirical med SE = {emp_se_csf:.3f} SD (theory {se_theory_csf:.3f}) | 80% MDE = {mde80_csf_emp:.2f} SD | Power(beta=-1.20) = {pwr_csf_12*100:.1f}%")
    print(f"    Yang Plasma (N=2,338): expected SD-scale SE = {emp_se_csf*np.sqrt(3506/2338):.3f} SD (theory {se_theory_yang:.3f}) | 80% MDE = {mde80_yang_std:.2f} SD | Power(beta=-1.20) = {pwr_yang_12*100:.1f}%")
    print(f"    SE precision advantage of CSF over Plasma: {np.sqrt(3506/2338):.2f}x tighter SE (50% larger N)")

    # 1,000-Draw Random-Sign Exposure Null for 222 IVs in CSF (preserves exact inter-protein covariance of Western CSF!)
    rng = np.random.default_rng(17)
    W_mat = 1.0 / np.where(np.isfinite(SE_mat) & (SE_mat > 0), SE_mat ** 2, np.nan)
    valid = np.isfinite(BY_mat) & np.isfinite(W_mat)
    W_clean = np.where(valid, W_mat, 0.0)
    BY_clean = np.where(valid, BY_mat, 0.0)
    denom_vec = W_clean @ (BX_vec ** 2)
    ol_b = df_loo["olink_egfr_b"].values
    null_rs, null_meds = [], []
    for _ in range(1000):
        flips = rng.choice([-1.0, 1.0], size=len(BX_vec))
        bx_f = BX_vec * flips
        b_null = (W_clean * BY_clean) @ bx_f / np.maximum(denom_vec, 1e-12)
        null_rs.append(float(np.corrcoef(ol_b, b_null)[0, 1]))
        null_meds.append(float(np.median(b_null)))
    null_rs = np.asarray(null_rs); null_meds = np.asarray(null_meds)
    obs_r_csf = float(np.corrcoef(ol_b, df_loo["csf_egfr_b"].values)[0, 1])
    emp_null_p = float(np.mean(np.abs(null_rs) >= abs(obs_r_csf)))
    emp_med_p  = float(np.mean(np.abs(null_meds) >= abs(float(df_loo["csf_egfr_b"].median()))))
    print(f"  [1,000-Draw Random-Sign 222-IV Null Preserving CSF Covariance]:")
    print(f"    Null |r| 95th pct = {np.percentile(np.abs(null_rs), 95):.4f} | Observed CSF r={obs_r_csf:+.4f} -> empirical null P={emp_null_p:.3f}")
    print(f"    Null |median| 95th pct = {np.percentile(np.abs(null_meds), 95):.4f} | Observed CSF median={df_loo['csf_egfr_b'].median():+.4f} -> empirical null P={emp_med_p:.3f}")

    # Save concise CSF audit table
    csf_audit = {
        "n_paired": int(len(df_loo)), "n_bg_paired": int(len(bg)),
        "olink_sol_minus_int_sd": round(ol_diff, 4), "olink_sol_minus_int_iqr": round(ol_diff / ol_iqr, 4),
        "csf_sol_minus_int_sd": round(csf_diff, 4), "csf_sol_minus_int_iqr": round(csf_diff / csf_iqr, 4),
        "sd_attenuation_fold": round(abs(ol_diff / csf_diff), 2),
        "iqr_attenuation_fold": round(abs((ol_diff / ol_iqr) / (csf_diff / csf_iqr)), 2),
        "csf_primary_med_egfr": round(float(df_loo["csf_egfr_b"].median()), 4),
        "csf_primary_med_bun": round(float(df_loo["csf_bun_b"].median()), 4),
        "csf_noUMOD_med_egfr": round(float(df_loo["csf_egfr_noUMOD_b"].median()), 4),
        "csf_noUMOD_med_bun": round(float(df_loo["csf_bun_noUMOD_b"].median()), 4),
        "csf_noUMOD_vs_olink_r": round(float(r_noU), 4), "csf_noUMOD_vs_olink_p": float(p_noU),
        "csf_noUMOD_steiger_z": round(float(z_st_noU), 3), "csf_noUMOD_steiger_p": float(p_st_noU),
        "csf_noUMOD_kw_p": float(kw_noU_p), "csf_noUMOD_sign_pct": round(sign_noU, 1), "csf_noUMOD_wilcox_p": float(wp_noU),
        "csf_emp_med_se": round(emp_se_csf, 4), "csf_mde80": round(mde80_csf_emp, 3),
        "yang_std_mde80": round(mde80_yang_std, 3), "csf_pwr_12": round(pwr_csf_12 * 100, 1), "yang_pwr_12": round(pwr_yang_12 * 100, 1),
        "rand_sign_null_r_p": round(emp_null_p, 4), "rand_sign_null_med_p": round(emp_med_p, 4),
        "rand_sign_null_med_95pct": round(float(np.percentile(np.abs(null_meds), 95)), 4),
    }
    with open(os.path.join(OUT_DIR, "summary_v17_csf_offset_power_audit.json"), "w", encoding="utf-8") as f:
        json.dump(csf_audit, f, indent=2)

    # Part 2B: 14-SNP Non-Coding INHBC Allelic Series — Separate Exposure Validity Check vs 11 Distinct Outcomes!
    print("\n=== [v17 Step 2B] 14-SNP Non-Coding INHBC Allelic Series: 11-Outcome Bonferroni & BH-FDR ===", flush=True)
    df_nc = pd.read_csv(os.path.join(V16_DIR, "table_v16_inhbc_noncoding_multicis_mr_summary.csv"))
    # Exclude FastingIns_91k (only 1 SNP, no multi-SNP IVW) and separate INHBC_CSF_Soma (exposure-instrument validity) & INHBC_MS_0UKB (same protein MS)
    val_mask = df_nc["outcome"].isin(["INHBC_CSF_Soma", "INHBC_MS_0UKB"])
    out11 = df_nc[(~val_mask) & df_nc["p_noncoding_RE"].notna()].copy()
    out11["role"] = np.where(out11["outcome"].isin(["WHRadjBMI_342k", "INHBE_MS_0UKB", "CAD_Nikpay_0UKB"]),
                             "Negative_Control",
                             np.where(out11["outcome"].isin(["eGFRcys", "BUN_0UKB", "nonDM_eGFR", "eGFRcrea_0UKB"]),
                                      "Renal_Outcome", "Cardiometabolic_Outcome"))
    n_out = len(out11)
    out11["p_bonf_11"] = np.minimum(1.0, out11["p_noncoding_RE"].values * n_out)
    out11["fdr_11"]    = multipletests(out11["p_noncoding_RE"].values, method="fdr_bh")[1]
    out11["tier"] = np.where(out11["p_bonf_11"] < 0.05, "Bonferroni_Pass",
                    np.where(out11["fdr_11"] < 0.05, "FDR_Pass_Nominal",
                    np.where(out11["p_noncoding_RE"] < 0.05, "Nominal_Only", "Null")))
    val_df = df_nc[val_mask].copy()
    val_df["role"] = "Instrument_Validity_SameProtein"
    val_df["p_bonf_11"] = np.nan; val_df["fdr_11"] = np.nan; val_df["tier"] = "Instrument_Check"
    comb = pd.concat([val_df, out11], ignore_index=True)
    comb.to_csv(os.path.join(OUT_DIR, "table_v17_inhbc_noncoding_11outcome_bonf.csv"), index=False)
    print(f"  Distinct outcomes tested: n = {n_out} (Bonferroni threshold alpha = {0.05/n_out:.5f})")
    print(comb[["outcome", "role", "n_iv_noncoding_excl_R322Q", "b_noncoding_only", "p_noncoding_RE", "p_bonf_11", "fdr_11", "noncoding_same_sign", "tier"]].to_string(index=False))
    print(f"\n=== v17 Step 2 DONE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
