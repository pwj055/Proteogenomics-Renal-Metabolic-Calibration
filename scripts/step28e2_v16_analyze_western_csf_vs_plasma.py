"""
v16.0 Paired Biofluid Anatomical Control Analysis (100% Local Sandboxed):
Applies the IDENTICAL Hemani et al. (2017) Fisher-z Steiger orientation (alpha=0.05),
multiplicative random-effects IVW, and 179-SNP MVMR3 pipeline as Yang 2025 Plasma SomaScan 7k
to all 782 overlapping human CSF proteins from Western et al. 2024 Nat Genet (N = 3,506 EUR, 0% UKB).
Writes strictly to: 03_results_tables/PlanB_KIReports/v16_commsbio_edition/ (preserves v13-v15 untouched!)
"""
import os, sys, json, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

BASE    = os.environ.get("PROJECT_ROOT", ".")
REV_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v9_reverse_mr")
V10_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v10_upgrades")
V11_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v11_upgrades")
V13_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v13_tier1_upgrade")
V16_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v16_commsbio_edition")
EXT_DIR = os.path.join(V16_DIR, "western2024_csf_extracts")

sys.path.insert(0, os.path.join(BASE, "02_scripts"))
from step20c_v12_proteome_wide_analysis import (
    ivw_re, weighted_median_fast, build_aligned_3exp_matrix, r2_cont
)
from step24f_v13_analyze_triplatform_replication import steiger_not_reverse, harmonize_ext


def main():
    t0 = time.time()
    n_out = 3506.0
    df_bp = pd.read_csv(os.path.join(V13_DIR, "table_v13_proteome_2905_calibration_resource.csv"))
    df_eg = pd.read_csv(os.path.join(REV_DIR, "ivs_Wuttke2019_eGFRcrea_noUKB_GRCh38.csv"))
    df_bn = pd.read_csv(os.path.join(V10_DIR, "ivs_Wuttke2019_BUN_noUKB_GRCh38.csv"))
    df_t2 = pd.read_csv(os.path.join(REV_DIR, "ivs_FinnGenR12_T2D_noUKB.csv"))
    df_bm = pd.read_csv(os.path.join(V11_DIR, "ivs_GIANT2015_BMI_noUKB_GRCh38.csv"))
    for d in (df_eg, df_bn, df_t2, df_bm):
        d["chr"] = d["chr"].astype(int).astype(str)
        d["pos38"] = d["pos38"].astype(int)
    m3 = build_aligned_3exp_matrix()

    df_ov = pd.read_csv(os.path.join(V16_DIR, "western2024_csf_somascan_olink_overlap_manifest.csv"))
    bp_map = df_bp.set_index("protein").to_dict("index")
    rows = []

    print(f"=== [M2-CSF] Analyzing Western 2024 Human CSF SomaScan 7k (N=3,506, 0% UKB; manifest={len(df_ov)}) ===", flush=True)
    for _, ovr in df_ov.iterrows():
        g = ovr["gene_mapped"]
        p_ext = os.path.join(EXT_DIR, f"western_csf_iv_{g}.tsv")
        if not os.path.exists(p_ext) or os.path.getsize(p_ext) < 400 or g not in bp_map:
            continue
        df_out = pd.read_csv(p_ext, sep="\t")
        if len(df_out) < 120:
            continue
        ex_reg = [("16", 19300000, 21400000)] if g == "UMOD" else ([("20", 22600000, 24600000)] if g == "CST3" else None)

        m_eg = harmonize_ext(df_eg, df_out, 567460.0, n_out, False, ex_reg)
        ms_eg = m_eg[m_eg["steiger_pass"]]
        if len(ms_eg) < 40:
            continue
        b_e, se_e, p_e, _, _ = ivw_re(ms_eg["bx"].values, ms_eg["sex"].values, ms_eg["by"].values, ms_eg["sey"].values)
        wm_e = weighted_median_fast(ms_eg["bx"].values, ms_eg["by"].values, ms_eg["sey"].values)

        m_bn = harmonize_ext(df_bn, df_out, 243029.0, n_out, False, ex_reg)
        ms_bn = m_bn[m_bn["steiger_pass"]]
        b_b, se_b, p_b = ivw_re(ms_bn["bx"].values, ms_bn["sex"].values, ms_bn["by"].values, ms_bn["sey"].values)[:3] if len(ms_bn) >= 18 else (np.nan, np.nan, np.nan)

        m_t2 = harmonize_ext(df_t2, df_out, 486367.0, n_out, True, ex_reg)
        ms_t2 = m_t2[m_t2["steiger_pass"]]
        b_t, se_t, p_t = ivw_re(ms_t2["bx"].values, ms_t2["sex"].values, ms_t2["by"].values, ms_t2["sey"].values)[:3] if len(ms_t2) >= 15 else (np.nan, np.nan, np.nan)

        m_bm = harmonize_ext(df_bm, df_out, 338366.0, n_out, False, ex_reg)
        ms_bm = m_bm[m_bm["steiger_pass"]]
        b_m, se_m, p_m = ivw_re(ms_bm["bx"].values, ms_bm["sex"].values, ms_bm["by"].values, ms_bm["sey"].values)[:3] if len(ms_bm) >= 20 else (np.nan, np.nan, np.nan)

        mo = m3.merge(df_out[["rsid", "ea_out", "oa_out", "beta_out", "se_out"]], on="rsid", how="inner")
        ea_o = mo["ea_out"].astype(str).str.upper(); oa_o = mo["oa_out"].astype(str).str.upper()
        sgn = np.where((ea_o == mo["ea_bmi"]) & (oa_o == mo["oa_bmi"]), 1.0,
                       np.where((ea_o == mo["oa_bmi"]) & (oa_o == mo["ea_bmi"]), -1.0, np.nan))
        mo["by"] = pd.to_numeric(mo["beta_out"], errors="coerce") * sgn
        mo["sey"] = pd.to_numeric(mo["se_out"], errors="coerce")
        mo = mo.dropna(subset=["by", "sey"]); mo = mo[mo["sey"] > 0]
        if ex_reg:
            for ch_e, p0, p1 in ex_reg:
                mo = mo[~((mo["chr"].astype(str) == str(ch_e)) & (mo["pos38"] >= p0) & (mo["pos38"] <= p1))]
        r2y = r2_cont(mo["by"].values, mo["sey"].values, n_out)
        mo_sf = mo[steiger_not_reverse(mo["r2_max3"].values, 338366.0, r2y, n_out, alpha=0.05)]
        if len(mo_sf) >= 60:
            X = mo_sf[["b_egfr", "b_t2d", "b_bmi"]].values
            y = mo_sf["by"].values; w = 1.0 / (mo_sf["sey"].values ** 2)
            fit = sm.WLS(y, X, weights=w).fit()
            Q = float(np.sum(w * (y - fit.fittedvalues) ** 2))
            phi = max(1.0, Q / max(1, len(y) - 3))
            se_re = np.sqrt(np.diag(fit.cov_params() * (phi / fit.scale)))
            bv = fit.params
            pv = [float(2.0 * stats.norm.sf(abs(bv[k] / se_re[k]))) for k in range(3)]
            mv_e_b, mv_e_p, mv_t_b, mv_t_se, mv_t_p, mv_m_b, mv_m_se, mv_m_p = float(bv[0]), pv[0], float(bv[1]), float(se_re[1]), pv[1], float(bv[2]), float(se_re[2]), pv[2]
        else:
            mv_e_b = mv_e_p = mv_t_b = mv_t_se = mv_t_p = mv_m_b = mv_m_se = mv_m_p = np.nan

        ol = bp_map[g]
        rows.append({
            "protein": g, "accession": ovr["accession"], "bio_class": ol["bio_class"],
            "is_bg": ol["is_bg"], "oligo_eff_mw_kda": ol["oligo_eff_mw_kda"],
            "egfr_sf_b": ol["egfr_sf_b"], "egfr_sf_se": ol["egfr_sf_se"], "egfr_fdr_proteome": ol["egfr_fdr_proteome"],
            "bun_sf_b": ol["bun_sf_b"],
            "mvmr3_t2d_b": ol["mvmr3_t2d_b"], "mvmr3_t2d_fdr_proteome": ol["mvmr3_t2d_fdr_proteome"],
            "mvmr3_bmi_b": ol["mvmr3_bmi_b"], "mvmr3_bmi_fdr_proteome": ol["mvmr3_bmi_fdr_proteome"],
            "ext_egfr_n": len(ms_eg), "ext_egfr_b": round(b_e, 4), "ext_egfr_se": round(se_e, 4), "ext_egfr_p": p_e, "ext_egfr_wm_b": round(wm_e, 4),
            "ext_bun_b": round(b_b, 4) if np.isfinite(b_b) else np.nan, "ext_bun_p": p_b,
            "ext_t2d_b": round(b_t, 4) if np.isfinite(b_t) else np.nan, "ext_t2d_p": p_t,
            "ext_bmi_b": round(b_m, 4) if np.isfinite(b_m) else np.nan, "ext_bmi_p": p_m,
            "ext_mvmr3_egfr_b": round(mv_e_b, 4) if np.isfinite(mv_e_b) else np.nan, "ext_mvmr3_egfr_p": mv_e_p,
            "ext_mvmr3_t2d_b": round(mv_t_b, 4) if np.isfinite(mv_t_b) else np.nan, "ext_mvmr3_t2d_se": round(mv_t_se, 4) if np.isfinite(mv_t_se) else np.nan, "ext_mvmr3_t2d_p": mv_t_p,
            "ext_mvmr3_bmi_b": round(mv_m_b, 4) if np.isfinite(mv_m_b) else np.nan, "ext_mvmr3_bmi_se": round(mv_m_se, 4) if np.isfinite(mv_m_se) else np.nan, "ext_mvmr3_bmi_p": mv_m_p,
        })

    df_csf = pd.DataFrame(rows)
    for pc, fc in [("ext_egfr_p", "ext_egfr_fdr"), ("ext_bun_p", "ext_bun_fdr"), ("ext_mvmr3_t2d_p", "ext_mvmr3_t2d_fdr"), ("ext_mvmr3_bmi_p", "ext_mvmr3_bmi_fdr")]:
        df_csf[fc] = np.nan
        msk = df_csf[pc].notna()
        if msk.sum() > 0:
            df_csf.loc[msk, fc] = multipletests(df_csf.loc[msk, pc].values, method="fdr_bh")[1]
    df_csf.to_csv(os.path.join(V16_DIR, "table_v16_western2024_csf_reverse_mr.csv"), index=False)

    df_yang = pd.read_csv(os.path.join(V13_DIR, "table_v13_yang2025_soma_replication.csv"))
    m = df_csf.merge(
        df_yang[["protein", "ext_egfr_b", "ext_egfr_se", "ext_egfr_p", "ext_mvmr3_bmi_b", "ext_mvmr3_bmi_p"]].rename(
            columns={"ext_egfr_b": "yang_plasma_egfr_b", "ext_egfr_se": "yang_plasma_egfr_se",
                     "ext_egfr_p": "yang_plasma_egfr_p", "ext_mvmr3_bmi_b": "yang_plasma_mvmr3_bmi_b",
                     "ext_mvmr3_bmi_p": "yang_plasma_mvmr3_bmi_p"}),
        on="protein", how="left"
    )
    m.to_csv(os.path.join(V16_DIR, "table_v16_paired_plasma_vs_csf_782.csv"), index=False)

    print(f"\n=== PAIRED BIOFLUID CONTROL RESULTS (n = {len(m)} proteins on IDENTICAL SomaScan 7k) ===")
    sub_e = m.dropna(subset=["egfr_sf_b", "ext_egfr_b"])
    r_csf, p_csf = stats.pearsonr(sub_e["egfr_sf_b"], sub_e["ext_egfr_b"])
    rho_csf, prho_csf = stats.spearmanr(sub_e["egfr_sf_b"], sub_e["ext_egfr_b"])
    sub_y = m.dropna(subset=["egfr_sf_b", "yang_plasma_egfr_b"])
    r_pl, p_pl = stats.pearsonr(sub_y["egfr_sf_b"], sub_y["yang_plasma_egfr_b"])
    r_pyc, p_pyc = stats.pearsonr(sub_y["yang_plasma_egfr_b"], sub_y["ext_egfr_b"])
    print(f"  Olink Plasma vs. Yang Plasma SomaScan (N=2,338, n={len(sub_y)}): r = {r_pl:+.4f} (P = {p_pl:.2e})")
    print(f"  Olink Plasma vs. Western CSF SomaScan (N=3,506, n={len(sub_e)}): r = {r_csf:+.4f} (P = {p_csf:.2e}), rho = {rho_csf:+.4f} (P = {prho_csf:.2e})")
    print(f"  Yang Plasma SomaScan vs. Western CSF SomaScan (n={len(sub_y)}):  r = {r_pyc:+.4f} (P = {p_pyc:.2e})")

    # 3-Class Compartmental Test in CSF vs Yang Plasma (on exact same paired subset!)
    bg = m[(m["is_bg"] == True) & m["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"])].dropna(subset=["ext_egfr_b"])
    s_c = bg[bg["bio_class"] == "Soluble_Secreted"]["ext_egfr_b"].values
    m_c = bg[bg["bio_class"] == "Membrane_Ectodomain"]["ext_egfr_b"].values
    i_c = bg[bg["bio_class"] == "Intracellular"]["ext_egfr_b"].values
    kw_h, kw_p = stats.kruskal(s_c, m_c, i_c)
    p_si = float(stats.mannwhitneyu(s_c, i_c).pvalue)
    p_mi = float(stats.mannwhitneyu(m_c, i_c).pvalue)
    print(f"  CSF 3-Class Compartmental KW (n={len(bg)}): H={kw_h:.3f}, P={kw_p:.4g}")
    print(f"    CSF Medians: Soluble={np.median(s_c):+.4f} (n={len(s_c)}), Membrane={np.median(m_c):+.4f} (n={len(m_c)}), Intracellular={np.median(i_c):+.4f} (n={len(i_c)})")
    print(f"    CSF Sol vs Int P={p_si:.4g} | Mem vs Int P={p_mi:.4g}")
    # Also check CSF eGFR-BUN mirror
    eb_csf = bg.dropna(subset=["ext_egfr_b", "ext_bun_b"])
    r_eb_c, p_eb_c = stats.pearsonr(eb_csf["ext_egfr_b"], eb_csf["ext_bun_b"])
    print(f"    CSF internal eGFR-BUN mirror (n={len(eb_csf)}): r={r_eb_c:+.4f} (P={p_eb_c:.2e})")

    # Paired Plasma vs CSF comparison on Olink eGFR FDR<0.05 proteins AND strong negative tail (<= -0.8)
    for tag_sub, cond in [
        ("Olink eGFR FDR<0.05", m["egfr_fdr_proteome"] < 0.05),
        ("Olink Strong Filtration Tail (beta<=-0.8)", m["egfr_sf_b"] <= -0.8),
    ]:
        pr = m[cond].dropna(subset=["yang_plasma_egfr_b", "ext_egfr_b", "egfr_sf_b"])
        s_pl = (np.sign(pr["yang_plasma_egfr_b"]) == np.sign(pr["egfr_sf_b"])).mean() * 100.0
        s_cs = (np.sign(pr["ext_egfr_b"]) == np.sign(pr["egfr_sf_b"])).mean() * 100.0
        # Signed difference (plasma - CSF) & magnitude difference (|plasma| - |CSF|)
        w_p = float(stats.wilcoxon(pr["yang_plasma_egfr_b"].values, pr["ext_egfr_b"].values).pvalue)
        # Fisher z / Steiger / paired difference in signed slope projected onto Olink sign
        proj_pl = pr["yang_plasma_egfr_b"].values * np.sign(pr["egfr_sf_b"].values)
        proj_cs = pr["ext_egfr_b"].values * np.sign(pr["egfr_sf_b"].values)
        w_proj_p = float(stats.wilcoxon(proj_pl, proj_cs).pvalue)
        print(f"  [{tag_sub}] (paired n={len(pr)}):")
        print(f"    Yang Plasma: med={pr['yang_plasma_egfr_b'].median():+.4f} (proj={np.median(proj_pl):+.4f}), sign conc={s_pl:.1f}%, P<0.05 same-sign={((pr['yang_plasma_egfr_p']<0.05)&(np.sign(pr['yang_plasma_egfr_b'])==np.sign(pr['egfr_sf_b']))).mean()*100:.1f}%")
        print(f"    Western CSF: med={pr['ext_egfr_b'].median():+.4f} (proj={np.median(proj_cs):+.4f}), sign conc={s_cs:.1f}%, P<0.05 same-sign={((pr['ext_egfr_p']<0.05)&(np.sign(pr['ext_egfr_b'])==np.sign(pr['egfr_sf_b']))).mean()*100:.1f}%")
        print(f"    Paired Wilcoxon (raw P={w_p:.3e} | sign-projected P={w_proj_p:.3e})")

    # MVMR3 BMI concordance in CSF vs Plasma!
    sb = m.dropna(subset=["mvmr3_bmi_b", "ext_mvmr3_bmi_b", "yang_plasma_mvmr3_bmi_b"])
    sb_sig = sb[sb["mvmr3_bmi_fdr_proteome"] < 0.05]
    rb_pl, pb_pl = stats.pearsonr(sb["mvmr3_bmi_b"], sb["yang_plasma_mvmr3_bmi_b"])
    rb_cs, pb_cs = stats.pearsonr(sb["mvmr3_bmi_b"], sb["ext_mvmr3_bmi_b"])
    rb_pl_s, pb_pl_s = stats.pearsonr(sb_sig["mvmr3_bmi_b"], sb_sig["yang_plasma_mvmr3_bmi_b"])
    rb_cs_s, pb_cs_s = stats.pearsonr(sb_sig["mvmr3_bmi_b"], sb_sig["ext_mvmr3_bmi_b"])
    print(f"  [MVMR3 BMI Biofluid Contrast] (paired n={len(sb)}; Olink BMI FDR<0.05 n={len(sb_sig)}):")
    print(f"    Yang Plasma BMI vs Olink: all r={rb_pl:+.4f} (P={pb_pl:.2e}) | BMI-sig r={rb_pl_s:+.4f} (P={pb_pl_s:.2e}), sign={(np.sign(sb_sig['yang_plasma_mvmr3_bmi_b'])==np.sign(sb_sig['mvmr3_bmi_b'])).mean()*100:.1f}%")
    print(f"    Western CSF BMI vs Olink: all r={rb_cs:+.4f} (P={pb_cs:.2e}) | BMI-sig r={rb_cs_s:+.4f} (P={pb_cs_s:.2e}), sign={(np.sign(sb_sig['ext_mvmr3_bmi_b'])==np.sign(sb_sig['mvmr3_bmi_b'])).mean()*100:.1f}%")

    # Save concise JSON summary
    summary = {
        "n_paired_total": int(len(m)),
        "olink_vs_yang_plasma_r": round(float(r_pl), 4), "olink_vs_yang_plasma_p": float(p_pl),
        "olink_vs_western_csf_r": round(float(r_csf), 4), "olink_vs_western_csf_p": float(p_csf),
        "olink_vs_western_csf_rho": round(float(rho_csf), 4), "olink_vs_western_csf_rho_p": float(prho_csf),
        "yang_plasma_vs_western_csf_r": round(float(r_pyc), 4), "yang_plasma_vs_western_csf_p": float(p_pyc),
        "csf_bg_n": int(len(bg)), "csf_3class_kw_H": round(float(kw_h), 4), "csf_3class_kw_p": float(kw_p),
        "csf_med_sol": round(float(np.median(s_c)), 4), "csf_med_mem": round(float(np.median(m_c)), 4), "csf_med_int": round(float(np.median(i_c)), 4),
        "csf_sol_vs_int_p": p_si, "csf_mem_vs_int_p": p_mi,
        "csf_egfr_bun_r": round(float(r_eb_c), 4), "csf_egfr_bun_p": float(p_eb_c),
        "bmi_sig_n": int(len(sb_sig)), "bmi_sig_plasma_r": round(float(rb_pl_s), 4), "bmi_sig_csf_r": round(float(rb_cs_s), 4),
        "bmi_sig_csf_p": float(pb_cs_s),
    }
    with open(os.path.join(V16_DIR, "summary_v16_paired_csf_vs_plasma.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== Paired CSF-vs-Plasma Analysis DONE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
