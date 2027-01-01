"""
Step 34 (v20.0 Pre-Submission Polish Audit):
Computes exact summary metrics from existing verified tables (zero new GWAS!)
to support reviewer methodological reporting checks:
  1. Proteome-wide Reverse-MR sensitivity concordance (IVW-RE vs. Weighted Median, MR-Egger,
     Egger intercept P, Cochran's Q, and compartmental gradient restricted to Egger-intercept-null proteins).
  2. Clean n=727 predicted Rh proxy collinearity and formula sensitivity (full scaled Rh vs. raw
     unscaled monomeric AlphaFold Rg vs. 1D oligomer MW replacing Rh).
  3. Exact Suhre NP-MS INHBE effect estimate, 95% CI, and 80%-power minimum detectable effect (MDE).
  4. Forward 288-pair cis-MR single-variant instrument summary (1 lead SNP/protein, F range).
Runs out-of-the-box from the repository root (`python scripts/step34_v20_reviewer_metrics_audit.py`).
"""
import os
import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

REPO_ROOT = os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def resolve_table(filename):
    """Locate table in flat repo `results/` or structured local subdirectories."""
    flat = os.path.join(RESULTS_DIR, filename)
    if os.path.exists(flat):
        return flat
    for sub in ("v13_tier1_upgrade", "v15_submission_ready", "v16_commsbio_edition", "v18_final_calibrated"):
        cand = os.path.join(REPO_ROOT, "03_results_tables", "PlanB_KIReports", sub, filename)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"Could not locate required input table: {filename}")


def wls_r2(y, yhat, w):
    ybar = float(np.sum(w * y) / np.sum(w))
    return float(1.0 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - ybar) ** 2))


def eval_spec(sol, cols):
    X = sol[cols].values.astype(float)
    y = sol["egfr_sf_b"].values.astype(float)
    w = 1.0 / np.maximum(sol["egfr_sf_se"].values.astype(float) ** 2, 1e-6)
    n = len(y)
    res = sm.WLS(y, sm.add_constant(X, has_constant="add"), weights=w).fit()
    in_r2 = float(res.rsquared)

    fam_counts = sol["protein_family"].value_counts()
    fold_bins = [[] for _ in range(10)]
    fold_sizes = [0] * 10
    for fam, cnt in fam_counts.items():
        bm = int(np.argmin(fold_sizes))
        fold_bins[bm].append(fam)
        fold_sizes[bm] += cnt
    fmap = {fam: fi for fi, fl in enumerate(fold_bins) for fam in fl}
    folds = sol["protein_family"].map(fmap).values
    yhat_fam = np.zeros(n)
    for fi in range(10):
        te = folds == fi
        tr = ~te
        r_tr = sm.WLS(y[tr], sm.add_constant(X[tr], has_constant="add"), weights=w[tr]).fit()
        yhat_fam[te] = r_tr.predict(sm.add_constant(X[te], has_constant="add"))
    fam_r2 = wls_r2(y, yhat_fam, w)

    r2_reps = []
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        perm = rng.permutation(n)
        flds = np.array_split(perm, 10)
        yh = np.zeros(n)
        for fi in range(10):
            te = flds[fi]
            tr = np.concatenate([flds[j] for j in range(10) if j != fi])
            r_tr = sm.WLS(y[tr], sm.add_constant(X[tr], has_constant="add"), weights=w[tr]).fit()
            yh[te] = r_tr.predict(sm.add_constant(X[te], has_constant="add"))
        r2_reps.append(wls_r2(y, yh, w))

    res_cl = sm.WLS(y, sm.add_constant(X, has_constant="add"), weights=w).fit(
        cov_type="cluster", cov_kwds={"groups": sol["protein_family"].values}
    )
    return {
        "in_sample_r2_pct": round(in_r2 * 100.0, 2),
        "cv10x10_r2_mean_pct": round(float(np.mean(r2_reps)) * 100.0, 2),
        "fam_cv_r2_pct": round(fam_r2 * 100.0, 2),
        "size_col_t_fam_cluster": round(float(res_cl.tvalues[1]), 2),
        "size_col_p_fam_cluster": float(res_cl.pvalues[1]),
    }


def main():
    df13 = pd.read_csv(resolve_table("table_v13_proteome_2905_calibration_resource.csv"))
    m_wm = df13[["egfr_sf_b", "egfr_wm_b"]].dropna()
    r_wm = float(stats.pearsonr(m_wm["egfr_sf_b"], m_wm["egfr_wm_b"])[0])
    rho_wm = float(stats.spearmanr(m_wm["egfr_sf_b"], m_wm["egfr_wm_b"])[0])

    m_eg = df13[["egfr_sf_b", "egfr_egger_b"]].dropna()
    r_eg = float(stats.pearsonr(m_eg["egfr_sf_b"], m_eg["egfr_egger_b"])[0])
    rho_eg = float(stats.spearmanr(m_eg["egfr_sf_b"], m_eg["egfr_egger_b"])[0])

    m_uf = df13[["egfr_sf_b", "egfr_unfilt_b"]].dropna()
    r_uf = float(stats.pearsonr(m_uf["egfr_sf_b"], m_uf["egfr_unfilt_b"])[0])

    sig_all = df13[df13["egfr_fdr_proteome"] < 0.05]
    wm_sign_conc = float((np.sign(sig_all["egfr_sf_b"]) == np.sign(sig_all["egfr_wm_b"])).mean() * 100.0)
    eg_sign_conc = float((np.sign(sig_all["egfr_sf_b"]) == np.sign(sig_all["egfr_egger_b"])).mean() * 100.0)

    q_het_pct = float((df13["egfr_Q_p"] < 0.05).mean() * 100.0)
    int_p05_pct = float((df13["egfr_egger_int_p"] < 0.05).mean() * 100.0)
    int_med_p = float(df13["egfr_egger_int_p"].median())
    int_fdr05_n = int((stats.false_discovery_control(df13["egfr_egger_int_p"].dropna().values) < 0.05).sum())

    bg = df13[(df13["is_bg"] == True) & df13["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"])].copy()

    def kw_by_col(sub, col):
        s_v = sub[sub["bio_class"] == "Soluble_Secreted"][col].dropna().values
        m_v = sub[sub["bio_class"] == "Membrane_Ectodomain"][col].dropna().values
        i_v = sub[sub["bio_class"] == "Intracellular"][col].dropna().values
        kw_p = float(stats.kruskal(s_v, m_v, i_v).pvalue)
        return {
            "n_sol": len(s_v), "n_mem": len(m_v), "n_int": len(i_v),
            "med_sol": round(float(np.median(s_v)), 3),
            "med_mem": round(float(np.median(m_v)), 3),
            "med_int": round(float(np.median(i_v)), 3),
            "kw_p": kw_p,
        }

    wm_comp = kw_by_col(bg, "egfr_wm_b")
    eg_comp = kw_by_col(bg, "egfr_egger_b")
    noint_comp = kw_by_col(bg[bg["egfr_egger_int_p"] >= 0.05], "egfr_sf_b")

    df18 = pd.read_csv(resolve_table("table_v18_alphafold_model_proxies_master.csv"))
    df18["log10_oligo_mw"] = np.log10(np.maximum(df18["oligo_eff_mw_kda"].astype(float), 1.0))
    df18["log10_rh_eff"] = np.log10(np.maximum(df18["af_rh_glyc_oligo_A"].astype(float), 1.0))
    df18["log10_rg_raw"] = np.log10(np.maximum(df18["af_rg_all_A"].astype(float), 1.0))
    gtex_cols = ["gtex_tau", "gtex_liver_log2tpm", "gtex_kidney_log2tpm", "gtex_blood_log2tpm", "gtex_adipose_log2tpm"]
    common_rest = ["af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols
    req = ["log10_oligo_mw", "log10_rh_eff", "log10_rg_raw"] + common_rest + ["egfr_sf_b", "egfr_sf_se"]
    sol = df18[(df18["is_bg"] == True) & (df18["bio_class"] == "Soluble_Secreted") & (df18["af_length_consistent"] == True)].dropna(subset=req).copy().reset_index(drop=True)
    assert len(sol) == 727

    r_rh_oligo = float(stats.pearsonr(sol["log10_rh_eff"], sol["log10_oligo_mw"])[0])
    r_rh_rg = float(stats.pearsonr(sol["log10_rh_eff"], sol["log10_rg_raw"])[0])
    r_rg_oligo = float(stats.pearsonr(sol["log10_rg_raw"], sol["log10_oligo_mw"])[0])

    spec_rh = eval_spec(sol, ["log10_rh_eff"] + common_rest)
    spec_rg = eval_spec(sol, ["log10_rg_raw"] + common_rest)
    spec_omw = eval_spec(sol, ["log10_oligo_mw"] + common_rest)

    df16 = pd.read_csv(resolve_table("table_v16_12q13_multitrait_coloc_and_pleiotropy.csv")).set_index("tag")
    be = df16.loc["suhre_INHBE_ms"]
    bc = df16.loc["suhre_INHBC_ms"]
    be_b, be_se = float(be["beta_per_INHBC_inc_allele"]), float(be["se_at_lead"])
    bc_b, bc_se = float(bc["beta_per_INHBC_inc_allele"]), float(bc["se_at_lead"])
    inhbe_stats = {
        "beta": round(be_b, 4),
        "se": round(be_se, 4),
        "ci95_lo": round(be_b - 1.96 * be_se, 4),
        "ci95_hi": round(be_b + 1.96 * be_se, 4),
        "p": float(be["p_at_lead"]),
        "mde_80pct_power_alpha005_sd": round(2.8016 * be_se, 4),
        "inhbc_ms_beta": round(bc_b, 4),
        "inhbc_ms_ci95_lo": round(bc_b - 1.96 * bc_se, 4),
        "inhbc_ms_ci95_hi": round(bc_b + 1.96 * bc_se, 4),
    }

    df288 = pd.read_csv(resolve_table("table_v15_complete_288_forward_cismr_matrix.csv"))
    f_col = [c for c in df288.columns if "f" in c.lower() and ("iv" in c.lower() or "cis" in c.lower() or "lead" in c.lower() or c.lower() in ("f", "f_stat"))]
    if f_col:
        f_per_gene = df288.groupby("gene")[f_col[0]].first().astype(float)
    else:
        b_c = [c for c in df288.columns if "bx" in c.lower() or "exp_b" in c.lower()][0]
        s_c = [c for c in df288.columns if "sex" in c.lower() or "exp_se" in c.lower()][0]
        df288["_F"] = (df288[b_c].astype(float) / df288[s_c].astype(float)) ** 2
        f_per_gene = df288.groupby("gene")["_F"].first()
    fwd_iv_summary = {
        "n_genes": int(len(f_per_gene)),
        "snps_per_gene": 1,
        "f_min": round(float(f_per_gene.min()), 1),
        "f_median": round(float(f_per_gene.median()), 1),
        "f_max": round(float(f_per_gene.max()), 1),
    }

    out = {
        "reverse_mr_sensitivity_2905": {
            "n_total": int(len(df13)),
            "n_fdr05": int(len(sig_all)),
            "pearson_r_ivw_vs_wm": round(r_wm, 4),
            "spearman_rho_ivw_vs_wm": round(rho_wm, 4),
            "fdr05_sign_concordance_wm_pct": round(wm_sign_conc, 1),
            "pearson_r_ivw_vs_egger": round(r_eg, 4),
            "spearman_rho_ivw_vs_egger": round(rho_eg, 4),
            "fdr05_sign_concordance_egger_pct": round(eg_sign_conc, 1),
            "pearson_r_sf_vs_unfilt": round(r_uf, 4),
            "cochran_q_p05_pct": round(q_het_pct, 1),
            "egger_intercept_p05_pct": round(int_p05_pct, 1),
            "egger_intercept_median_p": round(int_med_p, 3),
            "egger_intercept_fdr05_count": int_fdr05_n,
            "compartmental_wm": wm_comp,
            "compartmental_egger": eg_comp,
            "compartmental_ivw_egger_int_null": noint_comp,
        },
        "rh_proxy_collinearity_and_formula_sensitivity_727": {
            "n_clean_soluble": 727,
            "r_log10_rh_vs_log10_oligo_mw": round(r_rh_oligo, 3),
            "r_log10_rh_vs_log10_raw_rg": round(r_rh_rg, 3),
            "r_log10_raw_rg_vs_log10_oligo_mw": round(r_rg_oligo, 3),
            "m6_primary_scaled_rh": spec_rh,
            "m6_raw_unscaled_monomer_rg": spec_rg,
            "m6_1d_oligo_mw_replacing_rh": spec_omw,
        },
        "inhbe_suhre_ms_precision": inhbe_stats,
        "forward_288_single_iv_summary": fwd_iv_summary,
    }

    df_y = pd.read_csv(resolve_table("table_v13_yang2025_soma_replication.csv"))
    df_s = pd.read_csv(resolve_table("table_v13_suhre2025_ms_replication.csv"))
    df_c = pd.read_csv(resolve_table("table_v16_western2024_csf_reverse_mr.csv"))
    ry_std, py_std = stats.pearsonr(df_y["olink_egfr_b"], df_y["ext_egfr_b"] / df_y["ext_egfr_se"])
    rs_std, ps_std = stats.pearsonr(df_s["olink_egfr_b"], df_s["ext_egfr_b"] / df_s["ext_egfr_se"])

    m6_cols = ["log10_rh_eff"] + common_rest
    m7_cols = ["log10_oligo_mw"] + m6_cols
    yg_sub = sol.merge(df_y[["protein", "ext_egfr_b", "ext_egfr_se"]], on="protein").reset_index(drop=True)
    tr_y = sol[~sol["protein"].isin(yg_sub["protein"])].copy()
    w_try = 1.0 / (tr_y["egfr_sf_se"] ** 2)
    p_m1 = sm.WLS(tr_y["egfr_sf_b"], sm.add_constant(tr_y[["log10_oligo_mw"]]), weights=w_try).fit().predict(sm.add_constant(yg_sub[["log10_oligo_mw"]])).values
    p_m6 = sm.WLS(tr_y["egfr_sf_b"], sm.add_constant(tr_y[m6_cols]), weights=w_try).fit().predict(sm.add_constant(yg_sub[m6_cols])).values
    p_m7 = sm.WLS(tr_y["egfr_sf_b"], sm.add_constant(tr_y[m7_cols]), weights=w_try).fit().predict(sm.add_constant(yg_sub[m7_cols])).values
    yz = (yg_sub["ext_egfr_b"] / yg_sub["ext_egfr_se"]).values
    r_m1_z, p_m1_z = stats.pearsonr(p_m1, yz)
    r_m6_z, p_m6_z = stats.pearsonr(p_m6, yz)
    r_m7_z, p_m7_z = stats.pearsonr(p_m7, yz)
    rng_z = np.random.default_rng(2027)
    dr6_b = np.array([stats.pearsonr(p_m6[ix], yz[ix])[0] - stats.pearsonr(p_m1[ix], yz[ix])[0]
                      for ix in (rng_z.integers(0, len(yz), size=len(yz)) for _ in range(2000))])
    p_dr6 = float(min(1.0, 2.0 * min((np.sum(dr6_b <= 0) + 1) / 2001.0, (np.sum(dr6_b >= 0) + 1) / 2001.0)))

    m_pair = df13[["protein", "mvmr3_bmi_b", "mvmr3_bmi_fdr_proteome"]].merge(
        df_y[["protein", "ext_bmi_b"]], on="protein"
    ).merge(df_c[["protein", "ext_bmi_b"]], on="protein", suffixes=("_yg", "_csf"))
    sig121 = m_pair["mvmr3_bmi_fdr_proteome"] < 0.05
    ry_b782 = float(stats.pearsonr(m_pair["mvmr3_bmi_b"], m_pair["ext_bmi_b_yg"])[0])
    rc_b782 = float(stats.pearsonr(m_pair["mvmr3_bmi_b"], m_pair["ext_bmi_b_csf"])[0])
    ry_b121 = float(stats.pearsonr(m_pair.loc[sig121, "mvmr3_bmi_b"], m_pair.loc[sig121, "ext_bmi_b_yg"])[0])
    rc_b121 = float(stats.pearsonr(m_pair.loc[sig121, "mvmr3_bmi_b"], m_pair.loc[sig121, "ext_bmi_b_csf"])[0])

    out["cross_cohort_se_standardized_and_bmi_concordance"] = {
        "yang_834_egfr_se_standardized_r": round(float(ry_std), 4),
        "yang_834_egfr_se_standardized_p": float(py_std),
        "suhre_601_egfr_se_standardized_r": round(float(rs_std), 4),
        "suhre_601_egfr_se_standardized_p": float(ps_std),
        "yang_196_oos_se_standardized": {
            "m1_r": round(float(r_m1_z), 4), "m1_p": float(p_m1_z),
            "m6_r": round(float(r_m6_z), 4), "m6_p": float(p_m6_z),
            "m7_r": round(float(r_m7_z), 4), "m7_p": float(p_m7_z),
            "dr_m6_minus_m1": round(float(r_m6_z - r_m1_z), 4),
            "dr_m6_minus_m1_ci95": [round(float(np.percentile(dr6_b, 2.5)), 4), round(float(np.percentile(dr6_b, 97.5)), 4)],
            "dr_m6_minus_m1_boot_p": round(p_dr6, 4),
        },
        "bmi_82iv_univariable_concordance": {
            "all_782_yang_r": round(ry_b782, 4),
            "all_782_csf_r": round(rc_b782, 4),
            "all_782_delta_r": round(ry_b782 - rc_b782, 4),
            "sig_121_yang_r": round(ry_b121, 4),
            "sig_121_csf_r": round(rc_b121, 4),
            "sig_121_delta_r": round(ry_b121 - rc_b121, 4),
        },
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "summary_v20_reviewer_audit_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path} successfully.")


if __name__ == "__main__":
    main()
