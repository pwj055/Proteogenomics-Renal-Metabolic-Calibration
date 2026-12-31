"""
Quick addendum to step30c: Joint IV Block Bootstrap for:
  (1) UKB-PPP Olink Plasma vs. Western 2024 CSF Sol-Int contrast (exact 222-IV joint resample)
  (2) Yang 2025 Plasma vs. Western 2024 CSF BMI correlation & Sol-Int (exact 82-IV joint resample)
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
BASE    = os.environ.get("PROJECT_ROOT", ".")
REV_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v9_reverse_mr")
V11_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v11_upgrades")
V12_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v12_proteome_wide")
V13_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v13_tier1_upgrade")
V16_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v16_commsbio_edition")
V17_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v17_commsbio_focused")

sys.path.insert(0, os.path.join(BASE, "02_scripts"))
from step24f_v13_analyze_triplatform_replication import harmonize_ext


def main():
    df_eg = pd.read_csv(os.path.join(REV_DIR, "ivs_Wuttke2019_eGFRcrea_noUKB_GRCh38.csv"))
    df_bm = pd.read_csv(os.path.join(V11_DIR, "ivs_GIANT2015_BMI_noUKB_GRCh38.csv"))
    for d in (df_eg, df_bm):
        d["chr"] = d["chr"].astype(int).astype(str)
        d["pos38"] = d["pos38"].astype(int)

    m_csf = pd.read_csv(os.path.join(V16_DIR, "table_v16_paired_plasma_vs_csf_782.csv")).reset_index(drop=True)
    P_n = len(m_csf)
    ol_dir = os.path.join(V12_DIR, "olink_full_extracts")
    yg_dir = os.path.join(V13_DIR, "yang2025_soma_extracts")
    cs_dir = os.path.join(V16_DIR, "western2024_csf_extracts")

    # 1. Olink vs Western CSF exact 222-IV Joint Block Bootstrap for Sol-Int SD & IQR contrast
    snp_eg = {r: i for i, r in enumerate(df_eg["rsid"].tolist())}
    M_eg = len(snp_eg)
    umod_mask = ~((df_eg["chr"] == "16") & (df_eg["pos38"] >= 19300000) & (df_eg["pos38"] <= 21400000)).values
    n_ol = np.zeros((P_n, M_eg)); d_ol = np.zeros((P_n, M_eg))
    n_cs = np.zeros((P_n, M_eg)); d_cs = np.zeros((P_n, M_eg))

    # 2. Yang Plasma vs Western CSF exact 82-IV Joint Block Bootstrap for BMI (on Olink BMI FDR<0.05 & all 782)
    snp_bm = {r: i for i, r in enumerate(df_bm["rsid"].tolist())}
    M_bm = len(snp_bm)
    nb_yg = np.zeros((P_n, M_bm)); db_yg = np.zeros((P_n, M_bm))
    nb_cs = np.zeros((P_n, M_bm)); db_cs = np.zeros((P_n, M_bm))

    for i, r in m_csf.iterrows():
        g = r["protein"]
        ex_reg = [("16", 19300000, 21400000)] if g == "UMOD" else ([("20", 22600000, 24600000)] if g == "CST3" else None)

        # Olink eGFR (check v12_proteome_wide + v11_upgrades fallback)
        p_ol = os.path.join(ol_dir, f"v12_iv_{g}.tsv")
        if os.path.exists(p_ol):
            df_o = pd.read_csv(p_ol, sep="\t").rename(columns={"chr_out": "chr", "pos38_out": "pos38"})
            mo = harmonize_ext(df_eg, df_o, 567460.0, 47745.0, False, ex_reg)
            mo = mo[mo["steiger_pass"]]
            for _, sr in mo.iterrows():
                j = snp_eg.get(sr["rsid"])
                if j is not None:
                    w = 1.0 / (sr["sey"] ** 2)
                    n_ol[i, j] = w * sr["bx"] * sr["by"]; d_ol[i, j] = w * (sr["bx"] ** 2)

        # Western CSF eGFR & BMI
        df_c = pd.read_csv(os.path.join(cs_dir, f"western_csf_iv_{g}.tsv"), sep="\t")
        mc = harmonize_ext(df_eg, df_c, 567460.0, 3506.0, False, ex_reg)
        mc = mc[mc["steiger_pass"]]
        for _, sr in mc.iterrows():
            j = snp_eg.get(sr["rsid"])
            if j is not None:
                w = 1.0 / (sr["sey"] ** 2)
                n_cs[i, j] = w * sr["bx"] * sr["by"]; d_cs[i, j] = w * (sr["bx"] ** 2)

        mcb = harmonize_ext(df_bm, df_c, 338366.0, 3506.0, False, None)
        mcb = mcb[mcb["steiger_pass"]]
        for _, sr in mcb.iterrows():
            j = snp_bm.get(sr["rsid"])
            if j is not None:
                w = 1.0 / (sr["sey"] ** 2)
                nb_cs[i, j] = w * sr["bx"] * sr["by"]; db_cs[i, j] = w * (sr["bx"] ** 2)

        # Yang Plasma BMI
        df_y = pd.read_csv(os.path.join(yg_dir, f"yang2025_soma_iv_{g}.tsv"), sep="\t")
        myb = harmonize_ext(df_bm, df_y, 338366.0, 2338.0, False, None)
        myb = myb[myb["steiger_pass"]]
        for _, sr in myb.iterrows():
            j = snp_bm.get(sr["rsid"])
            if j is not None:
                w = 1.0 / (sr["sey"] ** 2)
                nb_yg[i, j] = w * sr["bx"] * sr["by"]; db_yg[i, j] = w * (sr["bx"] ** 2)

    is_sol = ((m_csf["is_bg"] == True) & (m_csf["bio_class"] == "Soluble_Secreted")).values
    is_int = ((m_csf["is_bg"] == True) & (m_csf["bio_class"] == "Intracellular")).values
    is_bg3 = ((m_csf["is_bg"] == True) & m_csf["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"])).values
    ol_bmi_b = m_csf["mvmr3_bmi_b"].values.astype(float)
    bmi_sig = (m_csf["mvmr3_bmi_fdr_proteome"].values < 0.05)

    B = 2000; rng = np.random.default_rng(2027)
    def boot_sol_int(no, do, nc, dc):
        m = no.shape[1]
        d_sd, d_iqr = np.zeros(B), np.zeros(B)
        def calc(bo, bc):
            sd_o = -(np.median(bo[is_sol]) - np.median(bo[is_int]))
            sd_c = -(np.median(bc[is_sol]) - np.median(bc[is_int]))
            iq_o = sd_o / max(np.percentile(bo[is_bg3], 75) - np.percentile(bo[is_bg3], 25), 1e-9)
            iq_c = sd_c / max(np.percentile(bc[is_bg3], 75) - np.percentile(bc[is_bg3], 25), 1e-9)
            return sd_o - sd_c, iq_o - iq_c
        obs_sd, obs_iq = calc(no.sum(1)/np.maximum(do.sum(1),1e-12), nc.sum(1)/np.maximum(dc.sum(1),1e-12))
        for bi in range(B):
            w = np.bincount(rng.integers(0, m, size=m), minlength=m).astype(float)
            bo = (no @ w) / np.maximum(do @ w, 1e-12)
            bc = (nc @ w) / np.maximum(dc @ w, 1e-12)
            d_sd[bi], d_iqr[bi] = calc(bo, bc)
        out = {}
        for name, arr, ob in [("olink_minus_csf_sol_int_sd", d_sd, obs_sd), ("olink_minus_csf_sol_int_iqr", d_iqr, obs_iq)]:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            p1 = (np.sum(arr <= 0) + 1) / (B + 1); p2 = min(1.0, 2.0 * min(p1, (np.sum(arr >= 0) + 1) / (B + 1)))
            out[name] = {"obs": round(float(ob), 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4), "p_two_sided": float(p2)}
        return out

    # BMI 82-IV Joint Block Bootstrap (Yang Plasma vs Western CSF correlation with Olink BMI)
    dr_bmi_all, dr_bmi_sig = np.zeros(B), np.zeros(B)
    by_obs = nb_yg.sum(1) / np.maximum(db_yg.sum(1), 1e-12)
    bc_obs = nb_cs.sum(1) / np.maximum(db_cs.sum(1), 1e-12)
    obs_bmi_all = float(stats.pearsonr(ol_bmi_b, by_obs)[0] - stats.pearsonr(ol_bmi_b, bc_obs)[0])
    obs_bmi_sig = float(stats.pearsonr(ol_bmi_b[bmi_sig], by_obs[bmi_sig])[0] - stats.pearsonr(ol_bmi_b[bmi_sig], bc_obs[bmi_sig])[0])
    for bi in range(B):
        w = np.bincount(rng.integers(0, M_bm, size=M_bm), minlength=M_bm).astype(float)
        by = (nb_yg @ w) / np.maximum(db_yg @ w, 1e-12)
        bc = (nb_cs @ w) / np.maximum(db_cs @ w, 1e-12)
        dr_bmi_all[bi] = float(stats.pearsonr(ol_bmi_b, by)[0] - stats.pearsonr(ol_bmi_b, bc)[0])
        dr_bmi_sig[bi] = float(stats.pearsonr(ol_bmi_b[bmi_sig], by[bmi_sig])[0] - stats.pearsonr(ol_bmi_b[bmi_sig], bc[bmi_sig])[0])

    def summ(arr, ob):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p1 = (np.sum(arr <= 0) + 1) / (B + 1); p2 = min(1.0, 2.0 * min(p1, (np.sum(arr >= 0) + 1) / (B + 1)))
        return {"obs": round(float(ob), 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4), "p_two_sided": float(p2)}

    res = {
        "olink_vs_csf_all222_sol_int": boot_sol_int(n_ol, d_ol, n_cs, d_cs),
        "olink_vs_csf_noUMOD221_sol_int": boot_sol_int(n_ol[:, umod_mask], d_ol[:, umod_mask], n_cs[:, umod_mask], d_cs[:, umod_mask]),
        "bmi_82iv_yang_vs_csf_all782_dr": summ(dr_bmi_all, obs_bmi_all),
        "bmi_82iv_yang_vs_csf_sig121_dr": summ(dr_bmi_sig, obs_bmi_sig),
    }
    p_prev = os.path.join(V17_DIR, "summary_v17_csf_222iv_block_bootstrap.json")
    prev = json.load(open(p_prev, encoding="utf-8"))
    prev.update(res)
    with open(p_prev, "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
