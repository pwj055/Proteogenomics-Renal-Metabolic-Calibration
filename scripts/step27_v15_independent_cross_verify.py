#!/usr/bin/env python3
"""
v15.0 Submission-Ready Cross-Verification & Complete Traceability Manifest Builder (100% Sandboxed)
- Checks LOO stability of all 20 core T2D proteins inside the balanced 187-SNP sensitivity panel (SW-F_T2D=23.37)
- Independently recomputes core headline numbers directly from raw/primary outputs with zero shared project imports
- Writes:
    * table_v15_187snp_t2d20_loo_stability.csv
    * table_v15_independent_cross_verification.csv
    * table_v15_manuscript_number_traceability_manifest.csv
"""
import os, sys, math
import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(line_buffering=True)

BASE = os.environ.get("PROJECT_ROOT", ".")
RES  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports")
V12  = os.path.join(RES, "v12_proteome_wide")
V13  = os.path.join(RES, "v13_tier1_upgrade")
V14  = os.path.join(RES, "v14_audited_upgrade")
RAW  = os.path.join(V14, "raw_audit_fetches")
V15  = os.path.join(RES, "v15_submission_ready")


def standalone_bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float); n = len(p)
    order = np.argsort(p); q = p[order] * n / np.arange(1, n + 1, dtype=float)
    q = np.clip(np.minimum.accumulate(q[::-1])[::-1], 0.0, 1.0)
    out = np.empty(n, dtype=float); out[order] = q
    return out


def standalone_wls_mvmr(X, y, sey):
    W = 1.0 / (sey ** 2); XtW = X.T * W[None, :]
    cov_inv = np.linalg.inv(XtW @ X)
    b = cov_inv @ (XtW @ y); res = y - X @ b
    phi = max(1.0, float(np.sum(W * res * res)) / max(1, len(y) - X.shape[1]))
    se = np.sqrt(np.diag(cov_inv) * phi)
    p = 2.0 * stats.norm.sf(np.abs(b / se))
    return b, se, p


def main():
    print("=== [1] LOO Stability of All 20 Core T2D Proteins in Balanced 187-SNP Sensitivity Panel (SW-F_T2D=23.37) ===")
    m187 = pd.read_csv(os.path.join(V15, "table_v15_mvmr3_true_fullT2D_snp_list.csv"))
    gws_t2d_rs = m187.loc[m187["p_t2d"] < 5e-8, "rsid"].tolist()
    df_t20 = pd.read_csv(os.path.join(V13, "table_v13_t2d20_integrated_closure.csv"))
    loo_rows = []
    for prot in df_t20["protein"].tolist():
        d_out = pd.read_csv(os.path.join(V12, "olink_full_extracts", f"v12_iv_{prot}.tsv"), sep="\t")
        d_out["k38"] = d_out["chr_out"].astype(str) + ":" + d_out["pos38_out"].astype(int).astype(str)
        m = m187.merge(d_out[["k38","ea_out","oa_out","beta_out","se_out"]].drop_duplicates("k38"), on="k38")
        ea1 = m["ea_bmi"].astype(str).str.upper(); oa1 = m["oa_bmi"].astype(str).str.upper()
        ea2 = m["ea_out"].astype(str).str.upper(); oa2 = m["oa_out"].astype(str).str.upper()
        sgn = np.where((ea1==ea2)&(oa1==oa2), 1.0, np.where((ea1==oa2)&(oa1==ea2), -1.0, np.nan))
        m["by"] = pd.to_numeric(m["beta_out"], errors="coerce") * sgn
        m["sey"] = pd.to_numeric(m["se_out"], errors="coerce")
        m = m.dropna(subset=["by","sey"]); m = m[m["sey"] > 0]
        zy2 = (m["by"] / m["sey"]) ** 2; r2y = zy2 / (zy2 + 47745.0 - 2.0)
        ms = m[m["r2_max3"].values > r2y].reset_index(drop=True)
        bf, sef, pf = standalone_wls_mvmr(ms[["b_egfr","b_t2d","b_bmi"]].values, ms["by"].values, ms["sey"].values)
        lps = []; lbs = []; worst_p = 0.0; worst_snp = ""
        for rs_d in gws_t2d_rs:
            sub = ms[ms["rsid"] != rs_d]
            if len(sub) == len(ms): continue
            bl, sel, pl = standalone_wls_mvmr(sub[["b_egfr","b_t2d","b_bmi"]].values, sub["by"].values, sub["sey"].values)
            lbs.append(bl[1]); lps.append(pl[1])
            if pl[1] > worst_p: worst_p = pl[1]; worst_snp = rs_d
        loo_rows.append({
            "protein": prot, "b187": round(bf[1],4), "se187": round(sef[1],4), "p187": pf[1],
            "n_gws_t2d_loo": len(lps), "min_abs_b": round(float(np.min(np.abs(lbs))),4),
            "pct_p05": round(float(np.mean(np.array(lps) < 0.05)*100), 1),
            "pct_p001": round(float(np.mean(np.array(lps) < 0.001)*100), 1),
            "worst_snp": worst_snp, "worst_p": worst_p
        })
    df_loo187 = pd.DataFrame(loo_rows)
    df_loo187.to_csv(os.path.join(V15, "table_v15_187snp_t2d20_loo_stability.csv"), index=False)
    print(df_loo187[["protein","b187","p187","min_abs_b","pct_p05","pct_p001","worst_snp","worst_p"]].to_string(index=False))

    print("\n=== [2] Standalone Cross-Verification & Full v15 Traceability Manifest ===")
    checks, manifest = [], []
    def log_c(item, prim, indep, tol, sf, loc, unit=""):
        diff = abs(float(prim) - float(indep)); ok = diff <= tol
        checks.append({"item": item, "primary_value": prim, "independent_recompute": round(float(indep),6),
                       "abs_diff": round(diff,6), "tolerance": tol, "status": "PASS" if ok else "FAIL", "source_file": sf, "source_locator": loc})
        manifest.append({"claim_id": item, "verified_value": prim, "units": unit, "source_table": sf, "row_filter": loc})
        if not ok: print(f"  [FAIL] {item}: {prim} vs {indep}")

    df_res = pd.read_csv(os.path.join(V13, "table_v13_proteome_2905_calibration_resource.csv"))
    fdr_eg = standalone_bh_fdr(df_res["egfr_sf_p"].values)
    df_res["f_eg"] = fdr_eg
    bg = df_res[df_res["is_bg"] & df_res["bio_class"].isin(["Soluble_Secreted","Membrane_Ectodomain","Intracellular"])]
    sol = bg[bg["bio_class"]=="Soluble_Secreted"]; mem = bg[bg["bio_class"]=="Membrane_Ectodomain"]; inr = bg[bg["bio_class"]=="Intracellular"]
    ext = bg[bg["bio_class"].isin(["Soluble_Secreted","Membrane_Ectodomain"])]

    log_c("n_proteome_total", 2905, len(df_res), 0, "table_v13_proteome_2905_calibration_resource.csv", "len(df)", "proteins")
    log_c("n_bg_known_topology", 2863, len(bg), 0, "table_v13_proteome_2905_calibration_resource.csv", "is_bg & known bio_class", "proteins")
    log_c("sol_egfr_fdr05_pct", 46.68, float((sol["f_eg"]<0.05).mean()*100), 0.05, "table_v13_proteome_2905_calibration_resource.csv", "Soluble_Secreted", "%")
    log_c("mem_egfr_fdr05_pct", 46.47, float((mem["f_eg"]<0.05).mean()*100), 0.05, "table_v13_proteome_2905_calibration_resource.csv", "Membrane_Ectodomain", "%")
    log_c("int_egfr_fdr05_pct", 11.90, float((inr["f_eg"]<0.05).mean()*100), 0.05, "table_v13_proteome_2905_calibration_resource.csv", "Intracellular", "%")
    log_c("all2905_egfr_bun_r", -0.8146, float(np.corrcoef(df_res["egfr_sf_b"], df_res["bun_sf_b"])[0,1]), 0.0005, "table_v13_proteome_2905_calibration_resource.csv", "corrcoef(egfr,bun) all 2905", "r")
    log_c("ext1602_egfr_bun_r", -0.8240, float(np.corrcoef(ext["egfr_sf_b"], ext["bun_sf_b"])[0,1]), 0.0005, "table_v13_proteome_2905_calibration_resource.csv", "corrcoef(egfr,bun) ext 1602", "r")
    log_c("bun_vs_noUrea_r", 0.9891, float(np.corrcoef(df_res["bun_sf_b"], df_res["bun_noUrea_b"])[0,1]), 0.0005, "table_v13_proteome_2905_calibration_resource.csv", "corrcoef(bun, bun_noUrea)", "r")

    sub65 = sol[sol["oligo_eff_mw_kda"] < 65.0].dropna(subset=["pI","egfr_sf_b"])
    ac = sub65[sub65["pI"]<6.0]["egfr_sf_b"].values; ne = sub65[(sub65["pI"]>=6.0)&(sub65["pI"]<=8.0)]["egfr_sf_b"].values; ba = sub65[sub65["pI"]>8.0]["egfr_sf_b"].values
    log_c("sub65_pi_kw_p", 0.8358, float(stats.kruskal(ac, ne, ba).pvalue), 0.0005, "table_v15_pi_tost_and_kw_audit.csv", "3-group KW", "P")
    df_tost = pd.read_csv(os.path.join(V15, "table_v15_pi_tost_and_kw_audit.csv"))
    log_c("sub65_pi_tost_010_p", 0.03803, float(df_tost[df_tost["delta"]==0.10].iloc[0]["tost_p"]), 0.0002, "table_v15_pi_tost_and_kw_audit.csv", "delta==0.10", "P")
    log_c("sub65_pi_tost_015_p", 0.00314, float(df_tost[df_tost["delta"]==0.15].iloc[0]["tost_p"]), 0.0002, "table_v15_pi_tost_and_kw_audit.csv", "delta==0.15", "P")

    df_288 = pd.read_csv(os.path.join(V15, "table_v15_complete_288_forward_cismr_matrix.csv"))
    log_c("forward_288_valid_count", 288, int(df_288["mr_p"].notna().sum()), 0, "table_v15_complete_288_forward_cismr_matrix.csv", "mr_p.notna()", "tests")
    log_c("finngen_126_valid_count", 126, int(((df_288["source"]=="FinnGen_R12") & df_288["mr_p"].notna()).sum()), 0, "table_v15_complete_288_forward_cismr_matrix.csv", "FinnGen_R12 valid", "tests")
    r_nf = df_288[(df_288["gene"]=="NFASC") & (df_288["endpoint"]=="FinnGen_I9_CHD")].iloc[0]
    log_c("nfasc_chd_fdr126", 0.0654, float(r_nf["fdr_by_source"]), 0.0005, "table_v15_complete_288_forward_cismr_matrix.csv", "NFASC & FinnGen_I9_CHD", "FDR_126")
    log_c("nfasc_chd_fdr288", 0.0299, float(r_nf["fdr_global_288"]), 0.0005, "table_v15_complete_288_forward_cismr_matrix.csv", "NFASC & FinnGen_I9_CHD", "FDR_288")
    r_ic = df_288[(df_288["gene"]=="INHBC") & (df_288["endpoint"]=="FinnGen_I9_CHD")].iloc[0]
    log_c("inhbc_chd_fdr126", 0.2387, float(r_ic["fdr_by_source"]), 0.0005, "table_v15_complete_288_forward_cismr_matrix.csv", "INHBC & FinnGen_I9_CHD", "FDR_126")

    df_187 = pd.read_csv(os.path.join(V15, "table_v15_mvmr3_true_fullT2D_ldpruned_sensitivity.csv"))
    log_c("mvmr187_t2d_fdr05_count", 130, int((df_187["fullT2D_t2d_fdr"]<0.05).sum()), 0, "table_v15_mvmr3_true_fullT2D_ldpruned_sensitivity.csv", "fullT2D_t2d_fdr<0.05", "proteins")
    log_c("mvmr187_bmi_fdr05_count", 494, int((df_187["fullT2D_bmi_fdr"]<0.05).sum()), 0, "table_v15_mvmr3_true_fullT2D_ldpruned_sensitivity.csv", "fullT2D_bmi_fdr<0.05", "proteins")
    log_c("mvmr187_inhbc_fdr", 0.0008, float(df_187[df_187["protein"]=="INHBC"].iloc[0]["fullT2D_t2d_fdr"]), 0.0001, "table_v15_mvmr3_true_fullT2D_ldpruned_sensitivity.csv", "protein=='INHBC'", "FDR")
    log_c("mvmr187_retains_t2d20", 20, int(df_187[df_187["protein"].isin(df_t20["protein"])]["fullT2D_t2d_fdr"].lt(0.05).sum()), 0, "table_v15_mvmr3_true_fullT2D_ldpruned_sensitivity.csv", "T2D-20 retained", "proteins")

    df_nld = pd.read_csv(os.path.join(V15, "table_v15_12q13_neighbor_ensembl_eur_ld.csv"))
    log_c("stat6_r2_with_inhbc", 0.0695, float(df_nld[df_nld["gene"]=="STAT6"].iloc[0]["r2_eur_with_rs3741414"]), 0.0005, "table_v15_12q13_neighbor_ensembl_eur_ld.csv", "gene=='STAT6'", "r^2")
    df_px = pd.read_csv(os.path.join(V15, "table_v15_sod3_rs1799895_nikpay_proxies.csv"))
    log_c("sod3_max_nikpay_proxy_r2", 0.0579, float(df_px["r2_with_rs1799895"].max()), 0.0005, "table_v15_sod3_rs1799895_nikpay_proxies.csv", "max(r2_with_rs1799895)", "r^2")

    df_su = pd.read_csv(os.path.join(V13, "table_v13_suhre2025_ms_replication.csv"))
    log_c("suhre_intracell_median", 0.1767, float(df_su[df_su["bio_class"]=="Intracellular"]["ext_egfr_b"].median()), 0.0005, "table_v13_suhre2025_ms_replication.csv", "Intracellular median", "SD/ln-eGFR")
    df_kp = pd.read_csv(os.path.join(V14, "table_v14_kpmp_myeloid_exact_6188_perm.csv"))
    log_c("kpmp_cd163_exact_6188_p", 1.0/math.comb(17,5), float(df_kp[(df_kp["bucket"]=="Pan_Myeloid_Ungated")&(df_kp["contrast"]=="DKD_vs_Ref")&(df_kp["gene"]=="CD163")].iloc[0]["exact_perm_p"]), 1e-6, "table_v14_kpmp_myeloid_exact_6188_perm.csv", "CD163 exact P", "P")

    df_chk = pd.DataFrame(checks); df_man = pd.DataFrame(manifest)
    df_chk.to_csv(os.path.join(V15, "table_v15_independent_cross_verification.csv"), index=False)
    df_man.to_csv(os.path.join(V15, "table_v15_manuscript_number_traceability_manifest.csv"), index=False)
    np_c = int((df_chk["status"]=="PASS").sum())
    print(f"\n=== v15 Cross-Verification: {np_c}/{len(df_chk)} PASSED ===")
    assert np_c == len(df_chk)

if __name__ == "__main__":
    main()
