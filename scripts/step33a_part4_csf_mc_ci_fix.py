"""
Step 33a Part 4 Fix (v19.0): Exact Covariance-Calibrated Within-CSF 782-Protein Simulation Sensitivity
Uses exact western2024_csf_extracts (782 x 222) sign-flip residual covariance model (preserving exact
PC1=16.9%, Galwey N_eff=120.4), calibrates critical r threshold against 2,000 0%-signal empirical null draws
(two-sided alpha=0.05 / one-sided alpha=0.025 -> empirical Type-I error ~2.5% / ~5%), and reports exact
500-draw Monte Carlo Clopper-Pearson 95% CIs at 0%, 25%, 50%, and 100% of observed plasma Olink slopes.
Updates summary_v19_frozen_diagnostics.json cleanly in place.
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy import stats

BASE    = os.environ.get("PROJECT_ROOT", ".")
RES_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports")
V9_DIR  = os.path.join(RES_DIR, "v9_reverse_mr")
V16_DIR = os.path.join(RES_DIR, "v16_commsbio_edition")
V19_DIR = os.path.join(RES_DIR, "v19_frozen_lock")

sys.path.insert(0, os.path.join(BASE, "02_scripts"))
from step24f_v13_analyze_triplatform_replication import harmonize_ext


def main():
    df_eg = pd.read_csv(os.path.join(V9_DIR, "ivs_Wuttke2019_eGFRcrea_noUKB_GRCh38.csv"))
    df_eg["chr"] = df_eg["chr"].astype(int).astype(str)
    df_eg["pos38"] = df_eg["pos38"].astype(int)
    snp_idx = {r: i for i, r in enumerate(df_eg["rsid"].tolist())}
    M = len(snp_idx)

    m_csf = pd.read_csv(os.path.join(V16_DIR, "table_v16_paired_plasma_vs_csf_782.csv")).reset_index(drop=True)
    P_n = len(m_csf)
    csf_dir = os.path.join(V16_DIR, "western2024_csf_extracts")

    num_cs = np.zeros((P_n, M), dtype=np.float64)
    den_cs = np.zeros((P_n, M), dtype=np.float64)
    for i, r in m_csf.iterrows():
        g = r["protein"]
        ex_reg = [("16", 19300000, 21400000)] if g == "UMOD" else ([("20", 22600000, 24600000)] if g == "CST3" else None)
        mc = harmonize_ext(df_eg, pd.read_csv(os.path.join(csf_dir, f"western_csf_iv_{g}.tsv"), sep="\t"), 567460.0, 3506.0, False, ex_reg)
        mc = mc[mc["steiger_pass"]]
        for _, sr in mc.iterrows():
            j = snp_idx.get(sr["rsid"])
            if j is not None:
                w = 1.0 / (sr["sey"] ** 2)
                num_cs[i, j] = w * sr["bx"] * sr["by"]
                den_cs[i, j] = w * (sr["bx"] ** 2)

    den_sum = np.maximum(den_cs.sum(axis=1), 1e-12)
    olink_b = m_csf["egfr_sf_b"].values.astype(float)

    # 1. Empirical null distribution under H0: 0% plasma effect, preserving EXACT 782x222 CSF covariance via random IV sign flips
    rng_null = np.random.default_rng(202801)
    n_null = 2000
    r_null = np.zeros(n_null)
    for k in range(n_null):
        flips = rng_null.choice([-1.0, 1.0], size=M)
        noise_b = (num_cs @ flips) / den_sum
        r_null[k] = stats.pearsonr(olink_b, noise_b)[0]
    r_crit_one025 = float(np.percentile(r_null, 97.5))
    r_crit_one050 = float(np.percentile(r_null, 95.0))
    print(f"Covariance-preserving 0%-signal empirical null (n_null={n_null}, N_eff~120): SD(r_null)={np.std(r_null):.4f} | 95th={r_crit_one050:.4f}, 97.5th={r_crit_one025:.4f}")

    def clopper_pearson(k_suc, n_tot):
        lo = 0.0 if k_suc == 0 else float(stats.beta.ppf(0.025, k_suc, n_tot - k_suc + 1))
        hi = 1.0 if k_suc == n_tot else float(stats.beta.ppf(0.975, k_suc + 1, n_tot - k_suc))
        return round(lo * 100.0, 1), round(hi * 100.0, 1)

    # 2. 500-draw simulation under H1: frac * olink_b + exact sign-flipped CSF empirical noise
    rng_sim = np.random.default_rng(202802)
    n_sim = 500
    out_sim = {
        "n_proteins": P_n, "n_sim": n_sim, "n_null_calib": n_null,
        "error_model": "Rademacher random-sign flips across 222 eGFR IVs preserving exact 782x222 Western CSF residual covariance (PC1=16.9%, Galwey N_eff=120.4)",
        "null_r_sd": round(float(np.std(r_null, ddof=1)), 4),
        "cov_calibrated_r_crit_one_sided_0025": round(r_crit_one025, 4),
        "cov_calibrated_r_crit_one_sided_005": round(r_crit_one050, 4),
        "scenarios": {}
    }
    for frac in [0.0, 0.25, 0.50, 1.00]:
        rs = np.zeros(n_sim)
        for s in range(n_sim):
            flips = rng_sim.choice([-1.0, 1.0], size=M)
            noise_b = (num_cs @ flips) / den_sum
            sim_b = frac * olink_b + noise_b
            rs[s] = stats.pearsonr(olink_b, sim_b)[0]
        k_025 = int(np.sum(rs > r_crit_one025))
        k_050 = int(np.sum(rs > r_crit_one050))
        lo_25, hi_25 = clopper_pearson(k_025, n_sim)
        lo_50, hi_50 = clopper_pearson(k_050, n_sim)
        out_sim["scenarios"][f"{int(frac*100)}pct_plasma_effect"] = {
            "mean_sim_r": round(float(np.mean(rs)), 4),
            "sd_sim_r": round(float(np.std(rs, ddof=1)), 4),
            "k_pass_one025": k_025,
            "power_cov_calibrated_pct": round(k_025 / n_sim * 100.0, 1),
            "mc_95ci_cp_pct": [lo_25, hi_25],
            "power_one05_pct": round(k_050 / n_sim * 100.0, 1),
            "mc_95ci_one05_pct": [lo_50, hi_50],
        }
        print(f"  {int(frac*100):3d}% plasma effect | mean r={np.mean(rs):+.3f} (SD={np.std(rs):.3f}) | Cov-Calib Power (one-sided 0.025, r>{r_crit_one025:.3f}) = {k_025/n_sim*100:5.1f}% [95% MC CI {lo_25:.1f}%–{hi_25:.1f}%] | (one-sided 0.05) = {k_050/n_sim*100:5.1f}% [{lo_50:.1f}%–{hi_50:.1f}%]")

    sp = os.path.join(V19_DIR, "summary_v19_frozen_diagnostics.json")
    d = json.load(open(sp, encoding="utf-8"))
    d["csf_agg_power_cov_calibrated"] = out_sim
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    print(f"Updated -> {sp}")


if __name__ == "__main__":
    main()
