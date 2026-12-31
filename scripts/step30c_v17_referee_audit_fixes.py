"""
v17.1 Referee-Audit Statistical Reinforcements (100% Local Sandboxed):
1. 10x10-fold repeated cross-validation (mean +/- SD across 10 seeds) for exact-chain 3D models M0-M7.
2. GTEx v8 Adipose vs. Fibroblast / Artery / Stromal mechanism audit for gtex_adipose_log2tpm (t = -4.99).
3. Biological effect-size anchoring of the +/-0.10 SD/ln-eGFR TOST equivalence margin.
4. Exact-chain 3D metrics (Rh, IDR, N-glyc/SASA) for all 24 clinical DKD biomarkers (for Table 1).
5. Covariance-exact 2,000-replicate 222-IV Joint Block Bootstrap & Eigenvalue N_eff Audit comparing
   Yang 2025 Plasma SomaScan vs. Western 2024 CSF SomaScan across all 782 paired proteins!
"""
import os, sys, gzip, json, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

BASE     = os.environ.get("PROJECT_ROOT", ".")
REV_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v9_reverse_mr")
V13_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v13_tier1_upgrade")
V16_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v16_commsbio_edition")
V17_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v17_commsbio_focused")
GTEX_GCT = os.path.join(BASE, "01_raw_data_intake", "PlanB_KIReports", "gtex_v8",
                        "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz")

sys.path.insert(0, os.path.join(BASE, "02_scripts"))
from step24f_v13_analyze_triplatform_replication import harmonize_ext


def wls_fit_predict(X_tr, y_tr, w_tr, X_te):
    X1 = sm.add_constant(X_tr, has_constant="add")
    res = sm.WLS(y_tr, X1, weights=w_tr).fit()
    X2 = sm.add_constant(X_te, has_constant="add")
    return res.predict(X2), res


def repeated_cv_10x10(df, cols, ycol="egfr_sf_b", secol="egfr_sf_se", n_repeats=10, k=10):
    sub = df.dropna(subset=cols + [ycol, secol]).copy().reset_index(drop=True)
    X = sub[cols].values.astype(float)
    y = sub[ycol].values.astype(float)
    w = 1.0 / np.maximum(sub[secol].values.astype(float) ** 2, 1e-6)
    n = len(y)
    r2_reps, r_reps = [], []
    for seed in range(n_repeats):
        rng = np.random.default_rng(100 + seed)
        perm = rng.permutation(n)
        folds = np.array_split(perm, k)
        yhat = np.zeros(n)
        for fi in range(k):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k) if j != fi])
            yhat[te], _ = wls_fit_predict(X[tr], y[tr], w[tr], X[te])
        ybar = float(np.sum(w * y) / np.sum(w))
        ss_res = float(np.sum(w * (y - yhat) ** 2))
        ss_tot = float(np.sum(w * (y - ybar) ** 2))
        r2_reps.append(1.0 - ss_res / ss_tot)
        r_reps.append(float(stats.pearsonr(y, yhat)[0]))
    return {
        "n": n, "k_pred": len(cols),
        "cv10x10_r2_mean": round(float(np.mean(r2_reps)), 4),
        "cv10x10_r2_sd": round(float(np.std(r2_reps, ddof=1)), 4),
        "cv10x10_r_mean": round(float(np.mean(r_reps)), 4),
        "cv10x10_r_sd": round(float(np.std(r_reps, ddof=1)), 4),
    }


def part1_repeated_cv_and_adipose_audit():
    print("=== [1] 10x10 Repeated CV, GTEx Adipose Stromal Audit, TOST Anchor & DKD-24 3D Metrics ===", flush=True)
    df = pd.read_csv(os.path.join(V17_DIR, "table_v17_alphafold3d_exactchain_master.csv"))
    df["log10_mono_mw"] = np.log10(np.maximum(df["glyc_circ_mw_kda"].astype(float), 1.0))
    df["log10_oligo_mw"] = np.log10(np.maximum(df["oligo_eff_mw_kda"].astype(float), 1.0))
    df["log10_rh_eff"] = np.log10(np.maximum(df["af_rh_glyc_oligo_A"].astype(float), 1.0))
    sol = df[(df["is_bg"] == True) & (df["bio_class"] == "Soluble_Secreted")].copy()
    gtex_cols = ["gtex_tau", "gtex_liver_log2tpm", "gtex_kidney_log2tpm", "gtex_blood_log2tpm", "gtex_adipose_log2tpm"]
    req_all = ["log10_mono_mw", "log10_oligo_mw", "log10_rh_eff", "af_asphericity", "af_idr50_frac",
               "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols + ["egfr_sf_b", "egfr_sf_se"]
    sol_c = sol.dropna(subset=req_all).copy().reset_index(drop=True)

    models = [
        ("M0_1D_Monomer_MW",              ["log10_mono_mw"]),
        ("M1_1D_Oligomer_MW",             ["log10_oligo_mw"]),
        ("M4_3D_Geom_Rh_Asph_IDR",        ["log10_rh_eff", "af_asphericity", "af_idr50_frac"]),
        ("M5_3D_Geom_SASA_Charge_NGlyc",  ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"]),
        ("M6_Full_3D_NGlyc_GTEx_Origin",  ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols),
        ("M7_OligoMW_3D_NGlyc_GTEx_Full", ["log10_oligo_mw", "log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols),
    ]
    cv_rows = []
    for name, cols in models:
        r = repeated_cv_10x10(sol_c, cols)
        r["model"] = name
        cv_rows.append(r)
        print(f"  {name:32s} | 10x10 CV R^2 = {r['cv10x10_r2_mean']*100:.2f}% +/- {r['cv10x10_r2_sd']*100:.2f}% | r = {r['cv10x10_r_mean']:.3f} +/- {r['cv10x10_r_sd']:.3f}")
    pd.DataFrame(cv_rows).to_csv(os.path.join(V17_DIR, "table_v17_3d_repeated_cv10x10.csv"), index=False)

    # Biological anchor for TOST +/-0.10 SD/ln-eGFR
    w = 1.0 / np.maximum(sol_c["egfr_sf_se"].values ** 2, 1e-6)
    y = sol_c["egfr_sf_b"].values
    X_m1 = sm.add_constant(sol_c[["log10_oligo_mw"]].values)
    r_m1 = sm.WLS(y, X_m1, weights=w).fit()
    b_2x_mw = float(r_m1.params[1] * np.log10(2.0))
    X_m6 = sm.add_constant(sol_c[["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols].values)
    r_m6 = sm.WLS(y, X_m6, weights=w).fit()
    sd_rh = float(sol_c["log10_rh_eff"].std())
    sd_ng = float(sol_c["nglyc_sasa_dens"].std())
    b_1sd_rh = float(r_m6.params[1] * sd_rh)
    b_1sd_ng = float(r_m6.params[5] * sd_ng)
    print(f"  TOST +/-0.10 biological anchors: 2x MW shift = {b_2x_mw:+.4f} SD/ln-eGFR | 1-SD 3D Rh = {b_1sd_rh:+.4f} | 1-SD N-Glyc/SASA = {b_1sd_ng:+.4f} | Soluble median = {sol_c['egfr_sf_b'].median():+.4f}")

    # GTEx Adipose Stromal / Vascular / Fibroblast Mechanism Audit
    print("  Loading GTEx v8 54-tissue median TPM for adipose stromal/vascular dissection...", flush=True)
    with gzip.open(GTEX_GCT, "rt", encoding="utf-8") as f:
        _ = f.readline(); _ = f.readline()
        gtex = pd.read_csv(f, sep="\t")
    gtex["gene"] = gtex["Description"].astype(str).str.strip()
    gtex = gtex.drop_duplicates("gene").set_index("gene")
    stromal_map = {
        "gtex_fibro_log2tpm":  ["Cells - Cultured fibroblasts"],
        "gtex_artery_log2tpm": ["Artery - Aorta", "Artery - Coronary", "Artery - Tibial"],
        "gtex_lung_log2tpm":   ["Lung"],
        "gtex_muscle_log2tpm": ["Muscle - Skeletal"],
        "gtex_gi_log2tpm":     ["Pancreas", "Stomach", "Small Intestine - Terminal Ileum", "Colon - Transverse"],
    }
    for col_new, t_cols in stromal_map.items():
        present = [c for c in t_cols if c in gtex.columns]
        vals = np.log2(gtex[present].mean(axis=1) + 1.0)
        sol_c[col_new] = sol_c["protein"].map(vals.to_dict())

    ad_sub = sol_c.dropna(subset=list(stromal_map.keys())).copy()
    r_ad_art = float(stats.pearsonr(ad_sub["gtex_adipose_log2tpm"], ad_sub["gtex_artery_log2tpm"])[0])
    r_ad_fib = float(stats.pearsonr(ad_sub["gtex_adipose_log2tpm"], ad_sub["gtex_fibro_log2tpm"])[0])
    r_ad_lng = float(stats.pearsonr(ad_sub["gtex_adipose_log2tpm"], ad_sub["gtex_lung_log2tpm"])[0])
    print(f"  Adipose co-expression across n={len(ad_sub)} soluble BG: r(Artery)={r_ad_art:.3f}, r(Fibroblast)={r_ad_fib:.3f}, r(Lung)={r_ad_lng:.3f}")

    # Compare M6 Adipose t before vs after adding Artery + Fibroblast + Lung + GI
    cols_m6 = ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols
    cols_ext = cols_m6 + ["gtex_artery_log2tpm", "gtex_fibro_log2tpm", "gtex_lung_log2tpm", "gtex_gi_log2tpm"]
    w_a = 1.0 / np.maximum(ad_sub["egfr_sf_se"].values ** 2, 1e-6)
    res_base = sm.WLS(ad_sub["egfr_sf_b"].values, sm.add_constant(ad_sub[cols_m6]), weights=w_a).fit()
    res_ext  = sm.WLS(ad_sub["egfr_sf_b"].values, sm.add_constant(ad_sub[cols_ext]), weights=w_a).fit()
    # Also check variance inflation factor (VIF) between log10_oligo_mw and log10_rh_eff in M7
    r_mw_rh = float(stats.pearsonr(sol_c["log10_oligo_mw"], sol_c["log10_rh_eff"])[0])
    ad_audit = {
        "n_soluble": int(len(ad_sub)),
        "r_adipose_vs_artery": round(r_ad_art, 3),
        "r_adipose_vs_fibroblast": round(r_ad_fib, 3),
        "r_adipose_vs_lung": round(r_ad_lng, 3),
        "m6_adipose_t": round(float(res_base.tvalues["gtex_adipose_log2tpm"]), 3),
        "m6_adipose_p": float(res_base.pvalues["gtex_adipose_log2tpm"]),
        "m6_plus_stromal_adipose_t": round(float(res_ext.tvalues["gtex_adipose_log2tpm"]), 3),
        "m6_plus_stromal_adipose_p": float(res_ext.pvalues["gtex_adipose_log2tpm"]),
        "m6_plus_stromal_artery_t": round(float(res_ext.tvalues["gtex_artery_log2tpm"]), 3),
        "m6_plus_stromal_fibro_t": round(float(res_ext.tvalues["gtex_fibro_log2tpm"]), 3),
        "m6_plus_stromal_gi_t": round(float(res_ext.tvalues["gtex_gi_log2tpm"]), 3),
        "m6_plus_stromal_r2": round(float(res_ext.rsquared), 4),
        "r_log10_oligo_mw_vs_log10_rh_eff": round(r_mw_rh, 3),
        "tost_anchor_2x_mw_shift": round(b_2x_mw, 4),
        "tost_anchor_1sd_rh": round(b_1sd_rh, 4),
        "tost_anchor_1sd_nglyc": round(b_1sd_ng, 4),
    }
    print(f"  Adipose t: M6 = {ad_audit['m6_adipose_t']} (P={ad_audit['m6_adipose_p']:.2e}) -> +Artery/Fibro/Lung/GI = {ad_audit['m6_plus_stromal_adipose_t']} (P={ad_audit['m6_plus_stromal_adipose_p']:.3f}; Artery t={ad_audit['m6_plus_stromal_artery_t']}, Fibro t={ad_audit['m6_plus_stromal_fibro_t']}, GI t={ad_audit['m6_plus_stromal_gi_t']}, R^2={ad_audit['m6_plus_stromal_r2']:.4f})")
    print(f"  M7 collinearity: r(log10_oligo_mw, log10_rh_eff) = {r_mw_rh:.3f}")
    with open(os.path.join(V17_DIR, "summary_v17_adipose_stromal_and_anchors.json"), "w", encoding="utf-8") as f:
        json.dump(ad_audit, f, indent=2)

    # Exact-chain 3D metrics for the 24 clinical DKD biomarkers + INHBC/SOD3
    dkd24 = ["UMOD", "TNFRSF1A", "CST3", "LCN2", "WFDC2", "TNFRSF1B", "GDF15", "TIMP2", "F3", "CXCL10",
             "SPON1", "IGFBP7", "VCAM1", "IL6R", "HAVCR1", "ITGB2", "SELE", "ICAM1", "F2R", "MMP7",
             "CCL2", "PECAM1", "EGF", "EPHB2", "INHBC", "SOD3"]
    sub_d = df[df["protein"].isin(dkd24)][["protein", "bio_class", "oligo_eff_mw_kda", "af_rh_glyc_oligo_A", "af_idr50_frac",
                                           "nglyc_sasa_dens", "af_surf_q_density_per1000A2", "gtex_organ_group"]].copy()
    sub_d.to_csv(os.path.join(V17_DIR, "table_v17_dkd24_exactchain_3d_metrics.csv"), index=False)
    print(f"  Saved exact-chain 3D metrics for {len(sub_d)} clinical/key markers.")


def part2_joint_222iv_block_bootstrap():
    print("\n=== [2] Joint 2,000-Replicate 222-IV Block Bootstrap & Eigenvalue N_eff (Plasma vs CSF) ===", flush=True)
    df_eg = pd.read_csv(os.path.join(REV_DIR, "ivs_Wuttke2019_eGFRcrea_noUKB_GRCh38.csv"))
    df_eg["chr"] = df_eg["chr"].astype(int).astype(str)
    df_eg["pos38"] = df_eg["pos38"].astype(int)
    snp_list = df_eg["rsid"].tolist()
    snp_idx = {r: i for i, r in enumerate(snp_list)}
    M = len(snp_list)
    umod_mask = ~((df_eg["chr"] == "16") & (df_eg["pos38"] >= 19300000) & (df_eg["pos38"] <= 21400000)).values

    m_csf = pd.read_csv(os.path.join(V16_DIR, "table_v16_paired_plasma_vs_csf_782.csv")).reset_index(drop=True)
    P_n = len(m_csf)
    yang_dir = os.path.join(V13_DIR, "yang2025_soma_extracts")
    csf_dir  = os.path.join(V16_DIR, "western2024_csf_extracts")

    # Build vectorized (P_n x M) IVW numerator/denominator matrices for Yang Plasma AND Western CSF!
    # For IVW: beta_hat = sum_j (w_j * bx_j * by_j) / sum_j (w_j * bx_j^2), where w_j = 1 / sey_j^2
    num_pl = np.zeros((P_n, M)); den_pl = np.zeros((P_n, M)); z_pl = np.full((P_n, M), np.nan)
    num_cs = np.zeros((P_n, M)); den_cs = np.zeros((P_n, M)); z_cs = np.full((P_n, M), np.nan)

    for i, r in m_csf.iterrows():
        g = r["protein"]
        ex_reg = [("16", 19300000, 21400000)] if g == "UMOD" else ([("20", 22600000, 24600000)] if g == "CST3" else None)

        df_y = pd.read_csv(os.path.join(yang_dir, f"yang2025_soma_iv_{g}.tsv"), sep="\t")
        my = harmonize_ext(df_eg, df_y, 567460.0, 2338.0, False, ex_reg)
        my = my[my["steiger_pass"]]
        for _, sr in my.iterrows():
            j = snp_idx.get(sr["rsid"])
            if j is not None:
                w = 1.0 / (sr["sey"] ** 2)
                num_pl[i, j] = w * sr["bx"] * sr["by"]
                den_pl[i, j] = w * (sr["bx"] ** 2)
                z_pl[i, j]   = (sr["by"] / sr["sey"]) * np.sign(sr["bx"])

        df_c = pd.read_csv(os.path.join(csf_dir, f"western_csf_iv_{g}.tsv"), sep="\t")
        mc = harmonize_ext(df_eg, df_c, 567460.0, 3506.0, False, ex_reg)
        mc = mc[mc["steiger_pass"]]
        for _, sr in mc.iterrows():
            j = snp_idx.get(sr["rsid"])
            if j is not None:
                w = 1.0 / (sr["sey"] ** 2)
                num_cs[i, j] = w * sr["bx"] * sr["by"]
                den_cs[i, j] = w * (sr["bx"] ** 2)
                z_cs[i, j]   = (sr["by"] / sr["sey"]) * np.sign(sr["bx"])

    # Eigenvalue-based effective independent protein count N_eff (Galwey 2009: (sum sqrt(lambda))^2 / sum lambda)
    def calc_neff(Z_m):
        Zf = np.nan_to_num(Z_m, nan=0.0)
        # Standardize rows (proteins) across the 222 IVs
        Zf = Zf - Zf.mean(axis=1, keepdims=True)
        sd = Zf.std(axis=1, keepdims=True)
        sd[sd < 1e-9] = 1.0
        Zn = Zf / sd
        # Covariance / correlation eigenvalues via SVD of Zn / sqrt(M)
        s = np.linalg.svd(Zn / np.sqrt(M), compute_uv=False)
        lam = s ** 2
        lam = lam[lam > 1e-9]
        neff_galwey = float((np.sum(np.sqrt(lam)) ** 2) / np.sum(lam))
        pc1_var = float(lam[0] / np.sum(lam))
        return round(neff_galwey, 1), round(pc1_var * 100.0, 2)

    neff_pl, pc1_pl = calc_neff(z_pl)
    neff_cs, pc1_cs = calc_neff(z_cs)
    print(f"  Galwey N_eff (out of 782): Yang Plasma = {neff_pl} (PC1 = {pc1_pl:.1f}%) | Western CSF = {neff_cs} (PC1 = {pc1_cs:.1f}%)")

    olink_b = m_csf["egfr_sf_b"].values.astype(float)
    olink_sig = (m_csf["egfr_fdr_proteome"].values < 0.05) & (olink_b < 0)
    is_sol = ((m_csf["is_bg"] == True) & (m_csf["bio_class"] == "Soluble_Secreted")).values
    is_int = ((m_csf["is_bg"] == True) & (m_csf["bio_class"] == "Intracellular")).values
    is_bg3 = ((m_csf["is_bg"] == True) & m_csf["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"])).values

    # Observed IVW point estimates
    b_pl_obs = np.sum(num_pl, axis=1) / np.maximum(np.sum(den_pl, axis=1), 1e-12)
    b_cs_obs = np.sum(num_cs, axis=1) / np.maximum(np.sum(den_cs, axis=1), 1e-12)
    b_pl_noU = np.sum(num_pl[:, umod_mask], axis=1) / np.maximum(np.sum(den_pl[:, umod_mask], axis=1), 1e-12)
    b_cs_noU = np.sum(num_cs[:, umod_mask], axis=1) / np.maximum(np.sum(den_cs[:, umod_mask], axis=1), 1e-12)

    def metrics_pair(b_pl, b_cs):
        r_pl = float(stats.pearsonr(olink_b, b_pl)[0])
        r_cs = float(stats.pearsonr(olink_b, b_cs)[0])
        iqr_pl = float(np.percentile(b_pl[is_bg3], 75) - np.percentile(b_pl[is_bg3], 25))
        iqr_cs = float(np.percentile(b_cs[is_bg3], 75) - np.percentile(b_cs[is_bg3], 25))
        si_pl = float((np.median(b_pl[is_sol]) - np.median(b_pl[is_int])) / max(iqr_pl, 1e-9))
        si_cs = float((np.median(b_cs[is_sol]) - np.median(b_cs[is_int])) / max(iqr_cs, 1e-9))
        sgn_pl = float(np.mean(b_pl[olink_sig] < 0))
        sgn_cs = float(np.mean(b_cs[olink_sig] < 0))
        return r_pl, r_cs, r_pl - r_cs, si_pl, si_cs, (-si_pl) - (-si_cs), sgn_pl - sgn_cs

    obs_all = metrics_pair(b_pl_obs, b_cs_obs)
    obs_noU = metrics_pair(b_pl_noU, b_cs_noU)

    # 2,000-replicate Joint 222-IV Block Bootstrap (and 221-IV excl. rs77924615)
    B = 2000
    rng = np.random.default_rng(2026)

    def run_boot(n_pl, d_pl, n_cs, d_cs):
        m_iv = n_pl.shape[1]
        dr_arr, dsi_arr, dsgn_arr = np.zeros(B), np.zeros(B), np.zeros(B)
        for bi in range(B):
            idx = rng.integers(0, m_iv, size=m_iv)
            w_cnt = np.bincount(idx, minlength=m_iv).astype(float)
            bp = (n_pl @ w_cnt) / np.maximum(d_pl @ w_cnt, 1e-12)
            bc = (n_cs @ w_cnt) / np.maximum(d_cs @ w_cnt, 1e-12)
            _, _, dr, _, _, dsi, dsgn = metrics_pair(bp, bc)
            dr_arr[bi] = dr; dsi_arr[bi] = dsi; dsgn_arr[bi] = dsgn

        def summ(arr, obs_v):
            lo, hi = np.percentile(arr, [2.5, 97.5])
            p_one = float((np.sum(arr <= 0) + 1) / (B + 1))
            p_two = float(min(1.0, 2.0 * min(p_one, (np.sum(arr >= 0) + 1) / (B + 1))))
            return {
                "obs": round(float(obs_v), 4),
                "boot_mean": round(float(np.mean(arr)), 4),
                "ci95_lo": round(float(lo), 4),
                "ci95_hi": round(float(hi), 4),
                "p_two_sided": p_two,
            }
        return {
            "delta_r_plasma_minus_csf": summ(dr_arr, metrics_pair(n_pl.sum(1)/np.maximum(d_pl.sum(1),1e-12), n_cs.sum(1)/np.maximum(d_cs.sum(1),1e-12))[2]),
            "delta_sol_int_iqr_plasma_minus_csf": summ(dsi_arr, metrics_pair(n_pl.sum(1)/np.maximum(d_pl.sum(1),1e-12), n_cs.sum(1)/np.maximum(d_cs.sum(1),1e-12))[5]),
            "delta_sign_conc_plasma_minus_csf": summ(dsgn_arr, metrics_pair(n_pl.sum(1)/np.maximum(d_pl.sum(1),1e-12), n_cs.sum(1)/np.maximum(d_cs.sum(1),1e-12))[6]),
        }

    boot_all = run_boot(num_pl, den_pl, num_cs, den_cs)
    boot_noU = run_boot(num_pl[:, umod_mask], den_pl[:, umod_mask], num_cs[:, umod_mask], den_cs[:, umod_mask])

    out = {
        "n_paired": P_n, "n_boot": B,
        "galwey_neff_yang_plasma": neff_pl, "pc1_pct_yang_plasma": pc1_pl,
        "galwey_neff_western_csf": neff_cs, "pc1_pct_western_csf": pc1_cs,
        "all_222iv_bootstrap": boot_all,
        "excl_rs77924615_221iv_bootstrap": boot_noU,
    }
    with open(os.path.join(V17_DIR, "summary_v17_csf_222iv_block_bootstrap.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("  [ALL 222 IVs] Joint Block Bootstrap (B=2,000):")
    for k, v in boot_all.items():
        print(f"    {k:36s}: obs={v['obs']:+.4f} | 95% CI [{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}] | emp P={v['p_two_sided']:.4g}")
    print("  [Excl. rs77924615, 221 IVs] Joint Block Bootstrap (B=2,000):")
    for k, v in boot_noU.items():
        print(f"    {k:36s}: obs={v['obs']:+.4f} | 95% CI [{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}] | emp P={v['p_two_sided']:.4g}")


if __name__ == "__main__":
    t0 = time.time()
    part1_repeated_cv_and_adipose_audit()
    part2_joint_222iv_block_bootstrap()
    print(f"\n=== Completed v17.1 Referee-Audit Reinforcements in {time.time()-t0:.1f}s ===")
