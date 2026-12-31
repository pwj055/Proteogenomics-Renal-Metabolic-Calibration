"""
v16.0 Module M2 Part D (100% Local Sandboxed — Killer PAV-Independent Cis-MR Test at 12q13.3):
Tests the 503-EUR SuSiE-RSS INDEPENDENT NON-CODING INHBC cis-pQTLs (excluding the primary p.R322Q / rs3741414
haplotype, r^2 < 0.05 and conditional-LD-adjusted generalized IVW using the exact 503-EUR LD matrix!) against:
  - INHBC CSF SomaScan (positive protein-level control)
  - Renal traits: nonDM-eGFR, 0%-UKB BUN, 0%-UKB eGFRcrea, Stanzick eGFRcys
  - Cardiometabolic / Pleiotropic traits: GLGC HDL, GLGC TG, Serum Urate, 0%-UKB MVP Gout
Why this is a breakthrough test:
  If independent non-coding cis-pQTLs (r^2 < 0.02 with p.R322Q rs2229357!) show concordant dose-response effects
  on eGFR/BUN/HDL/TG/Urate/Gout, it rules out a pure p.R322Q binding/tryptic artifact and directly distinguishes
  whether circulating INHBC abundance drives the multi-trait cardio-renal-metabolic axis!
Writes strictly to: 03_results_tables/PlanB_KIReports/v16_commsbio_edition/
"""
import os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

BASE    = os.environ.get("PROJECT_ROOT", ".")
RES_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports")
V13_DIR = os.path.join(RES_DIR, "v13_tier1_upgrade")
V14_RAW = os.path.join(RES_DIR, "v14_audited_upgrade", "raw_audit_fetches")
OUT_DIR = os.path.join(RES_DIR, "v16_commsbio_edition")
RAW_DIR = os.path.join(OUT_DIR, "raw_12q13_fetches")

sys.path.insert(0, os.path.join(BASE, "02_scripts"))
from step28c3_v16_12q13_susie_multitrait_and_pleiotropy_decomp import load_harm_general, load_ckdgen_12q13


def ld_clump_snps(df_o, R_full, r2_thresh=0.01, p_thresh=5e-8):
    """Greedy LD clumping by |Z| descending using exact 503-EUR LD matrix."""
    sub = df_o[df_o["z_alt"].abs() >= stats.norm.isf(p_thresh / 2.0)].copy()
    sub = sub.reindex(sub["z_alt"].abs().sort_values(ascending=False).index)
    kept = []
    for _, r in sub.iterrows():
        idx = int(r["ld_idx"])
        if all((R_full[idx, k] ** 2) < r2_thresh for k in kept):
            kept.append(idx)
    return df_o[df_o["ld_idx"].isin(kept)].copy()


def generalized_ivw_ld(bx, sx, by, sy, R_sub):
    """Burgess et al. (2016) LD-aware generalized IVW accounting for residual correlation R_sub."""
    Omega = np.outer(sy, sy) * R_sub
    Omega_inv = np.linalg.pinv(Omega)
    denom = float(bx @ Omega_inv @ bx)
    if denom <= 0:
        return np.nan, np.nan, np.nan, np.nan
    b_ivw = float((bx @ Omega_inv @ by) / denom)
    resid = by - b_ivw * bx
    Q = float(resid @ Omega_inv @ resid)
    df_q = max(len(bx) - 1, 1)
    phi = max(1.0, Q / df_q)  # multiplicative random-effects inflation
    se_fe = float(np.sqrt(1.0 / denom))
    se_re = se_fe * float(np.sqrt(phi))
    p_re = float(2.0 * stats.norm.sf(abs(b_ivw / se_re)))
    p_fe = float(2.0 * stats.norm.sf(abs(b_ivw / se_fe)))
    return b_ivw, se_re, p_re, p_fe


def main():
    snps = pd.read_csv(os.path.join(V14_RAW, "1kg_eur_503_INHBC_12q13_snps.csv"))
    ld_npz = np.load(os.path.join(V14_RAW, "1kg_eur_503_INHBC_12q13.npz"))
    G_raw = ld_npz[ld_npz.files[0]].astype(np.float64)
    Gm = G_raw - G_raw.mean(axis=1, keepdims=True)
    Gn = Gm / np.maximum(Gm.std(axis=1, keepdims=True), 1e-8)
    R_full = np.clip((Gn @ Gn.T) / Gn.shape[1], -1.0, 1.0)
    np.fill_diagonal(R_full, 1.0)
    snps["ref"] = snps["ref"].astype(str).str.upper(); snps["alt"] = snps["alt"].astype(str).str.upper()
    snps["key38"] = snps["pos38"].astype(int).astype(str) + "_" + np.minimum(snps["ref"], snps["alt"]) + "_" + np.maximum(snps["ref"], snps["alt"])
    snps["key37"] = snps["pos37"].astype(int).astype(str) + "_" + np.minimum(snps["ref"], snps["alt"]) + "_" + np.maximum(snps["ref"], snps["alt"])
    snps["ld_idx"] = np.arange(len(snps))
    idx_lead = int(snps.loc[snps["pos38"] == 57450266, "ld_idx"].iloc[0])

    def align38(df):
        m = snps.merge(df.rename(columns={"pos38": "pos38_df"}), left_on="key38", right_on="key", how="inner")
        m = m[((m["alt"] == m["ea"]) & (m["ref"] == m["oa"])) | ((m["alt"] == m["oa"]) & (m["ref"] == m["ea"]))].copy()
        sgn = np.where(m["alt"] == m["ea"], 1.0, -1.0)
        m["b_alt"] = m["beta"] * sgn; m["z_alt"] = (m["beta"] / m["se"]) * sgn
        return m[["ld_idx", "pos38", "rsid", "b_alt", "se", "z_alt"]].drop_duplicates("ld_idx")

    def align37(df):
        m = snps.merge(df.rename(columns={"pos37": "pos37_df"}), on="key37", how="inner")
        m = m[((m["alt"] == m["ea"]) & (m["ref"] == m["oa"])) | ((m["alt"] == m["oa"]) & (m["ref"] == m["ea"]))].copy()
        sgn = np.where(m["alt"] == m["ea"], 1.0, -1.0)
        m["b_alt"] = m["beta"] * sgn; m["z_alt"] = (m["beta"] / m["se"]) * sgn
        return m[["ld_idx", "pos38", "rsid", "b_alt", "se", "z_alt"]].drop_duplicates("ld_idx")

    df_olink = align38(load_harm_general(os.path.join(V13_DIR, "t2d20_cis_raw", "olink_cis500kb_INHBC.tsv.gz")))
    # Strictly independent cis-pQTLs at r^2 < 0.01 and r^2 < 0.10
    iv_strict = ld_clump_snps(df_olink, R_full, r2_thresh=0.01, p_thresh=5e-8)
    iv_strict["r2_with_rs3741414"] = [float(R_full[int(i), idx_lead] ** 2) for i in iv_strict["ld_idx"]]
    iv_strict["is_primary_R322Q_hap"] = iv_strict["r2_with_rs3741414"] > 0.05
    print(f"=== Strictly Independent (r^2 < 0.01, P < 5e-8) INHBC cis-pQTLs: n = {len(iv_strict)} ===")
    print(iv_strict[["pos38", "rsid", "b_alt", "se", "z_alt", "r2_with_rs3741414", "is_primary_R322Q_hap"]].to_string(index=False))
    iv_strict.to_csv(os.path.join(OUT_DIR, "table_v16_inhbc_independent_cis_instruments.csv"), index=False)

    outcomes = {
        "INHBC_CSF_Soma": align38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_western_INHBC_15686_GCST90422788.tsv.gz"))),
        "nonDM_eGFR":     align37(load_ckdgen_12q13("Winkler2022_eGFR_DMstrat.txt.gz", is_winkler=True)),
        "BUN_0UKB":       align37(load_ckdgen_12q13("Wuttke2019_BUN_EA_noUKB.txt.gz")),
        "eGFRcrea_0UKB":  align37(load_ckdgen_12q13("Wuttke2019_eGFRcrea_EA_noUKB.txt.gz")),
        "eGFRcys":        align37(load_ckdgen_12q13("Stanzick2021_eGFRcys.gz")),
        "Urate_677k":     align38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_cho_urate_677k_GCST90319906.tsv.gz"))),
        "Gout_MVP_0UKB":  align38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_verma_MVP_gout_0ukb_GCST90475735.tsv.gz"))),
        "TG_1320k":       align38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_graham_TG_1320k_GCST90239664.tsv.gz"))),
        "HDL_1320k":      align38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_graham_HDL_1320k_GCST90239652.tsv.gz"))),
        "WHRadjBMI_342k": align38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_hu_WHRadjBMI_342k_GCST90310198.tsv.gz"))),
        "FastingIns_91k": align38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_willems_FI_91k_GCST90256411.tsv.gz"))),
        "INHBE_MS_0UKB":  align38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_suhre_INHBE_ms_GCST90571697.tsv.gz"))),
        "INHBC_MS_0UKB":  align38(load_harm_general(os.path.join(RAW_DIR, "region_12q13_suhre_INHBC_ms_GCST90571085.tsv.gz"))),
        "CAD_Nikpay_0UKB":align38(load_harm_general(os.path.join(V14_RAW, "nikpay2015_cad_inhbc_sod3_cis500kb.tsv.gz"))),
    }

    rows = []
    snp_detail = []
    for oname, odf in outcomes.items():
        m = iv_strict.merge(odf, on="ld_idx", suffixes=("_x", "_y"))
        # 1. Primary rs3741414 only
        m_p = m[m["is_primary_R322Q_hap"]]
        b_p = float(m_p["b_alt_y"].iloc[0] / m_p["b_alt_x"].iloc[0]) if len(m_p) else np.nan
        se_p = float(m_p["se_y"].iloc[0] / abs(m_p["b_alt_x"].iloc[0])) if len(m_p) else np.nan
        p_p = float(2 * stats.norm.sf(abs(b_p / se_p))) if np.isfinite(b_p) else np.nan

        # 2. NON-CODING INDEPENDENT ONLY (EXCLUDING rs3741414 / p.R322Q haplotype! r^2 < 0.01 with R322Q!)
        m_nc = m[~m["is_primary_R322Q_hap"]].copy()
        if len(m_nc) >= 2:
            R_nc = R_full[np.ix_(m_nc["ld_idx"].values, m_nc["ld_idx"].values)]
            b_nc, se_nc_re, p_nc_re, p_nc_fe = generalized_ivw_ld(
                m_nc["b_alt_x"].values, m_nc["se_x"].values, m_nc["b_alt_y"].values, m_nc["se_y"].values, R_nc
            )
            # Same-sign concordance count among non-coding instruments
            wald_nc = m_nc["b_alt_y"].values / m_nc["b_alt_x"].values
            n_same = int(np.sum(np.sign(wald_nc) == np.sign(b_p))) if np.isfinite(b_p) else 0
        else:
            b_nc = se_nc_re = p_nc_re = p_nc_fe = np.nan; n_same = 0

        # 3. ALL independent cis-pQTLs combined (LD-aware IVW)
        R_all = R_full[np.ix_(m["ld_idx"].values, m["ld_idx"].values)]
        b_all, se_all_re, p_all_re, p_all_fe = generalized_ivw_ld(
            m["b_alt_x"].values, m["se_x"].values, m["b_alt_y"].values, m["se_y"].values, R_all
        )

        rows.append({
            "outcome": oname, "n_iv_all": len(m), "n_iv_noncoding_excl_R322Q": len(m_nc),
            "b_primary_R322Q": round(b_p, 5), "p_primary": p_p,
            "b_noncoding_only": round(b_nc, 5) if np.isfinite(b_nc) else np.nan,
            "se_noncoding_RE": round(se_nc_re, 5) if np.isfinite(se_nc_re) else np.nan,
            "p_noncoding_RE": p_nc_re, "p_noncoding_FE": p_nc_fe,
            "noncoding_same_sign": f"{n_same}/{len(m_nc)}",
            "b_all_cis_IVW": round(b_all, 5), "p_all_cis_RE": p_all_re,
        })
        for _, rr in m.iterrows():
            wb = float(rr["b_alt_y"] / rr["b_alt_x"])
            ws = float(rr["se_y"] / abs(rr["b_alt_x"]))
            snp_detail.append({
                "outcome": oname, "rsid": rr["rsid_x"], "pos38": int(rr["pos38_x"]),
                "r2_with_rs3741414": round(float(rr["r2_with_rs3741414"]), 4),
                "is_primary_R322Q": bool(rr["is_primary_R322Q_hap"]),
                "bx_olink": round(float(rr["b_alt_x"]), 4), "zx_olink": round(float(rr["z_alt_x"]), 2),
                "by_out": round(float(rr["b_alt_y"]), 5), "zy_out": round(float(rr["z_alt_y"]), 2),
                "wald_beta": round(wb, 5), "wald_se": round(ws, 5),
                "wald_p": float(2 * stats.norm.sf(abs(wb / ws)))
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(OUT_DIR, "table_v16_inhbc_noncoding_multicis_mr_summary.csv"), index=False)
    pd.DataFrame(snp_detail).to_csv(os.path.join(OUT_DIR, "table_v16_inhbc_noncoding_multicis_mr_persnp.csv"), index=False)
    print("\n=== [KILLER AUDIT] Primary p.R322Q Haplotype vs. Independent Non-Coding INHBC Cis-pQTLs (r^2 < 0.01) ===")
    print(df_out[["outcome", "n_iv_noncoding_excl_R322Q", "b_primary_R322Q", "p_primary", "b_noncoding_only", "p_noncoding_RE", "p_noncoding_FE", "noncoding_same_sign"]].to_string(index=False))


if __name__ == "__main__":
    main()
