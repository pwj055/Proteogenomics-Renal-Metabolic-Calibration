"""
Step 33b (v19.0 Frozen Pre-Submission Lock):
Sync GTEx v8 Adipose / Arterial / Fibroblast / Lung / GI Stromal Co-Expression Sensitivity
directly to the clean length-consistent n = 727 soluble cohort (excluding the 4 AlphaFold F1-truncated
ultra-large proteins COL6A3, PDZD2, TG, VWF), eliminating the last n = 731 vs n = 727 mismatch.
100% Local Sandboxed.
"""
import os, gzip, json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

BASE     = os.environ.get("PROJECT_ROOT", ".")
V18_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v18_final_calibrated")
V19_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v19_frozen_lock")
GTEX_GCT = os.path.join(BASE, "01_raw_data_intake", "PlanB_KIReports", "gtex_v8",
                        "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz")
os.makedirs(V19_DIR, exist_ok=True)


def main():
    df = pd.read_csv(os.path.join(V18_DIR, "table_v18_alphafold_model_proxies_master.csv"))
    df["log10_mono_mw"]  = np.log10(np.maximum(df["glyc_circ_mw_kda"].astype(float), 1.0))
    df["log10_oligo_mw"] = np.log10(np.maximum(df["oligo_eff_mw_kda"].astype(float), 1.0))
    df["log10_rh_eff"]   = np.log10(np.maximum(df["af_rh_glyc_oligo_A"].astype(float), 1.0))

    gtex_cols = ["gtex_tau", "gtex_liver_log2tpm", "gtex_kidney_log2tpm",
                 "gtex_blood_log2tpm", "gtex_adipose_log2tpm"]
    cols_m6 = ["log10_rh_eff", "af_asphericity", "af_idr50_frac",
               "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols
    req = ["log10_mono_mw", "log10_oligo_mw"] + cols_m6 + ["egfr_sf_b", "egfr_sf_se"]

    sol = df[
        (df["is_bg"] == True)
        & (df["bio_class"] == "Soluble_Secreted")
        & (df["af_length_consistent"] == True)
    ].dropna(subset=req).copy().reset_index(drop=True)
    assert len(sol) == 727, f"Expected n=727 clean soluble proteins, got {len(sol)}"

    with gzip.open(GTEX_GCT, "rt", encoding="utf-8") as f:
        _ = f.readline()
        _ = f.readline()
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
        sol[col_new] = sol["protein"].map(vals.to_dict())

    ad_sub = sol.dropna(subset=list(stromal_map.keys())).copy().reset_index(drop=True)
    assert len(ad_sub) == 727, f"Expected all 727 proteins mapped in GTEx, got {len(ad_sub)}"

    r_ad_art = float(stats.pearsonr(ad_sub["gtex_adipose_log2tpm"], ad_sub["gtex_artery_log2tpm"])[0])
    r_ad_fib = float(stats.pearsonr(ad_sub["gtex_adipose_log2tpm"], ad_sub["gtex_fibro_log2tpm"])[0])
    r_ad_lng = float(stats.pearsonr(ad_sub["gtex_adipose_log2tpm"], ad_sub["gtex_lung_log2tpm"])[0])

    cols_ext = cols_m6 + ["gtex_artery_log2tpm", "gtex_fibro_log2tpm", "gtex_lung_log2tpm", "gtex_gi_log2tpm"]
    w = 1.0 / np.maximum(ad_sub["egfr_sf_se"].values ** 2, 1e-6)
    y = ad_sub["egfr_sf_b"].values

    res_base = sm.WLS(y, sm.add_constant(ad_sub[cols_m6]), weights=w).fit()
    res_ext  = sm.WLS(y, sm.add_constant(ad_sub[cols_ext]), weights=w).fit()

    b_base = float(res_base.params["gtex_adipose_log2tpm"])
    b_ext  = float(res_ext.params["gtex_adipose_log2tpm"])
    t_base = float(res_base.tvalues["gtex_adipose_log2tpm"])
    t_ext  = float(res_ext.tvalues["gtex_adipose_log2tpm"])
    p_base = float(res_base.pvalues["gtex_adipose_log2tpm"])
    p_ext  = float(res_ext.pvalues["gtex_adipose_log2tpm"])
    atten_beta_pct = (1.0 - (b_ext / b_base)) * 100.0
    atten_t_pct    = (1.0 - (t_ext / t_base)) * 100.0

    # Also family-clustered SEs for the extended stromal model
    res_ext_cl = sm.WLS(y, sm.add_constant(ad_sub[cols_ext]), weights=w).fit(
        cov_type="cluster", cov_kwds={"groups": ad_sub["protein_family"].values}
    )

    out = {
        "n_soluble_clean": int(len(ad_sub)),
        "r_adipose_vs_artery": round(r_ad_art, 3),
        "r_adipose_vs_lung": round(r_ad_lng, 3),
        "r_adipose_vs_fibroblast": round(r_ad_fib, 3),
        "m6_r2": round(float(res_base.rsquared), 4),
        "m6_plus_stromal_r2": round(float(res_ext.rsquared), 4),
        "m6_adipose_beta_raw": round(b_base, 5),
        "m6_plus_stromal_adipose_beta_raw": round(b_ext, 5),
        "adipose_beta_attenuation_pct": round(atten_beta_pct, 1),
        "m6_adipose_t_wls": round(t_base, 3),
        "m6_adipose_p_wls": p_base,
        "m6_plus_stromal_adipose_t_wls": round(t_ext, 3),
        "m6_plus_stromal_adipose_p_wls": p_ext,
        "adipose_t_attenuation_pct": round(atten_t_pct, 1),
        "m6_plus_stromal_adipose_t_fam_cluster": round(float(res_ext_cl.tvalues["gtex_adipose_log2tpm"]), 3),
        "m6_plus_stromal_adipose_p_fam_cluster": float(res_ext_cl.pvalues["gtex_adipose_log2tpm"]),
        "m6_plus_stromal_artery_t_wls": round(float(res_ext.tvalues["gtex_artery_log2tpm"]), 3),
        "m6_plus_stromal_fibro_t_wls": round(float(res_ext.tvalues["gtex_fibro_log2tpm"]), 3),
        "m6_plus_stromal_lung_t_wls": round(float(res_ext.tvalues["gtex_lung_log2tpm"]), 3),
        "m6_plus_stromal_gi_t_wls": round(float(res_ext.tvalues["gtex_gi_log2tpm"]), 3),
    }

    out_path = os.path.join(V19_DIR, "summary_v19_adipose_stromal_727.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
