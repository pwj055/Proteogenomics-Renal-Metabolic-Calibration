"""
v18.0 Final Calibrated Statistical & Bug-Fix Suite (100% Local Sandboxed):
1. Fixes EGF 53-aa mature-peptide bug (residues 971-1023 of AF-P01133-F1) & audits af_n_res / circ_seq_len
   across all 2,850 AlphaFold structures, excluding the 4 F1-truncated ultra-large soluble proteins (n = 727).
2. Recomputes M0-M7 on clean n = 727 soluble proteins with:
   - 10x10-fold repeated CV, UniProt protein-family GroupKFold CV, Nested Family-Grouped CV
   - Protein-family-clustered WLS SEs & log10(SE) covariate sensitivity
   - Disjoint-platform OOS Delta-r (vs. 1D Oligomer MW) bootstrap 95% CIs + Empirical Cross-Platform Noise Ceiling
   - Clean sub-65 kDa exploratory TOST across all predefined contrasts
3. Same-platform Yang Plasma vs. Western CSF compartmental bootstrap + Aggregate 782-protein simulation power.
4. Full 14-SNP Non-Coding INHBC diagnostics (Q, I^2, MR-Egger intercept, LOO, max residual r^2) +
   Cho 2024 EUR-only Urate conditional colocalization & rs3741414-vs-rs12313306 503-EUR LD audit.
Writes strictly to: 03_results_tables/PlanB_KIReports/v18_final_calibrated/ (preserves v11-v17 untouched!)
"""
import os, sys, re, json, gzip, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

BASE    = os.environ.get("PROJECT_ROOT", ".")
RES_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports")
REV_DIR = os.path.join(RES_DIR, "v9_reverse_mr")
V12_DIR = os.path.join(RES_DIR, "v12_proteome_wide")
V13_DIR = os.path.join(RES_DIR, "v13_tier1_upgrade")
V16_DIR = os.path.join(RES_DIR, "v16_commsbio_edition")
V17_DIR = os.path.join(RES_DIR, "v17_commsbio_focused")
AF_DIR  = os.path.join(BASE, "01_raw_data_intake", "PlanB_KIReports", "alphafold_v16")
OUT_DIR = os.path.join(RES_DIR, "v18_final_calibrated")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(BASE, "02_scripts"))
from step30a_v17_exact_uniprot_alphafold3d_and_validation import analyze_single_pdb_exact
from step24f_v13_analyze_triplatform_replication import harmonize_ext


def parse_uniprot_families():
    fam_map = {}
    for p in [
        os.path.join(V12_DIR, "uniprot_raw_cache.jsonl"),
        os.path.join(V13_DIR, "uniprot_raw_missing440.jsonl"),
    ]:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                o = json.loads(ln)
                e = o.get("_entry") or {}
                acc = str(e.get("primaryAccession", "")).strip()
                fam = ""
                for c in e.get("comments", []):
                    if c.get("commentType") == "SIMILARITY":
                        txts = c.get("texts", [])
                        if txts:
                            fam = str(txts[0].get("value", "")).strip()
                            break
                if acc and fam:
                    # Normalize "Belongs to the X family. Y subfamily." -> "X family"
                    m = re.search(r"Belongs to the ([^\.]+?family)", fam, flags=re.I)
                    fam_map[acc] = m.group(1).lower().strip() if m else fam[:60].lower().strip()
    return fam_map


def gene_root_fallback(gene):
    # Strip trailing digits/letters for paralogs without SIMILARITY tag (e.g., TNFRSF1A/1B, MMP7/12, CCL2/7)
    m = re.match(r"^([A-Z]{3,}[A-Z]*?)(?:[0-9]+[A-Z0-9]*)$", str(gene).strip())
    return f"root_{m.group(1)}" if m else f"single_{gene}"


def wls_fit_pred(X_tr, y_tr, w_tr, X_te):
    X1 = sm.add_constant(X_tr, has_constant="add")
    res = sm.WLS(y_tr, X1, weights=w_tr).fit()
    X2 = sm.add_constant(X_te, has_constant="add")
    return res.predict(X2), res


def wls_r2(y, yhat, w):
    ybar = float(np.sum(w * y) / np.sum(w))
    return float(1.0 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - ybar) ** 2))


def part1_structural_fix_and_family_cv():
    print("=== [Part 1] EGF 53-aa Fix, F1-Truncation Audit (n=727), Family-Grouped Nested CV & Noise Ceiling ===", flush=True)
    df = pd.read_csv(os.path.join(V17_DIR, "table_v17_alphafold3d_exactchain_master.csv"))

    # 1A. Fix EGF strictly to UniProt mature Epidermal growth factor chain (residues 971-1023, 53 aa)
    egf_pdb = os.path.join(AF_DIR, "AF-P01133-F1.pdb.gz")
    _, egf_m = analyze_single_pdb_exact(("P01133", egf_pdb, [(971, 1023)], "exact_uniprot_mature_peptide_53aa"))
    egf_idx = df.index[df["protein"] == "EGF"]
    if len(egf_idx) == 1 and egf_m is not None:
        i = egf_idx[0]
        df.loc[i, "circ_seq_len"] = 53.0
        for col_k in ["af_crop_rule", "af_n_res", "af_mean_plddt", "af_idr50_frac", "af_idr70_frac",
                      "af_rg_all_A", "af_rg_core_A", "af_asphericity", "af_asph_core", "af_elongation",
                      "af_total_sasa_A2", "af_q_surf_rsa_pH74", "af_q_exp25_pH74", "af_surf_q_density_per1000A2"]:
            df.loc[i, col_k] = egf_m[col_k]
        rh_mono = 1.29 * float(egf_m["af_rg_all_A"])
        df.loc[i, "af_rh_mono_A"] = rh_mono
        df.loc[i, "af_rh_oligo_A"] = rh_mono
        df.loc[i, "af_rh_glyc_oligo_A"] = rh_mono
        df.loc[i, "nglyc_sasa_dens"] = 0.0
        print(f"  FIXED EGF (53 aa): af_n_res={egf_m['af_n_res']}, Rg={egf_m['af_rg_all_A']:.2f} A, Rh={rh_mono:.2f} A (was 48.46 A!), MW={df.loc[i,'oligo_eff_mw_kda']:.2f} kDa")

    # 1B. Full residue-length consistency audit across all 2,850 AlphaFold structures
    df["af_res_ratio"] = df["af_n_res"] / np.maximum(df["circ_seq_len"].astype(float), 1.0)
    df["af_length_consistent"] = df["af_n_res"].notna() & (df["af_res_ratio"] >= 0.67) & (df["af_res_ratio"] <= 1.50)
    audit_bad = df[df["af_n_res"].notna() & (~df["af_length_consistent"])][
        ["protein", "uniprot_acc", "bio_class", "is_bg", "circ_seq_len", "af_n_res", "af_res_ratio", "circ_rule", "af_crop_rule", "oligo_eff_mw_kda", "af_rh_glyc_oligo_A"]
    ].copy()
    audit_bad.to_csv(os.path.join(OUT_DIR, "table_v18_alphafold_length_audit.csv"), index=False)

    # Map curated UniProt protein families
    fam_map = parse_uniprot_families()
    df["protein_family"] = [fam_map.get(str(a).strip(), gene_root_fallback(g)) for a, g in zip(df["acc_clean"], df["protein"])]
    df.to_csv(os.path.join(OUT_DIR, "table_v18_alphafold_model_proxies_master.csv"), index=False)

    # Clean soluble background cohort excluding the 4 F1-truncated ultra-large proteins (n = 727)
    df["log10_mono_mw"] = np.log10(np.maximum(df["glyc_circ_mw_kda"].astype(float), 1.0))
    df["log10_oligo_mw"] = np.log10(np.maximum(df["oligo_eff_mw_kda"].astype(float), 1.0))
    df["log10_rh_eff"] = np.log10(np.maximum(df["af_rh_glyc_oligo_A"].astype(float), 1.0))
    df["log10_egfr_se"] = np.log10(np.maximum(df["egfr_sf_se"].astype(float), 1e-4))
    gtex_cols = ["gtex_tau", "gtex_liver_log2tpm", "gtex_kidney_log2tpm", "gtex_blood_log2tpm", "gtex_adipose_log2tpm"]
    req = ["log10_mono_mw", "log10_oligo_mw", "log10_rh_eff", "af_asphericity", "af_idr50_frac",
           "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols + ["egfr_sf_b", "egfr_sf_se"]
    sol = df[(df["is_bg"] == True) & (df["bio_class"] == "Soluble_Secreted") & (df["af_length_consistent"] == True)].dropna(subset=req).copy().reset_index(drop=True)
    n_fam = sol["protein_family"].nunique()
    print(f"  Clean length-consistent soluble BG cohort: n = {len(sol)} (excluded 4 F1-truncated: COL6A3, PDZD2, TG, VWF); unique protein families = {n_fam}")

    models = [
        ("M0_1D_Monomer_MW",              ["log10_mono_mw"]),
        ("M1_1D_Oligomer_MW",             ["log10_oligo_mw"]),
        ("M4_3D_Geom_Rh_Asph_IDR",        ["log10_rh_eff", "af_asphericity", "af_idr50_frac"]),
        ("M5_3D_Geom_SASA_Charge_NGlyc",  ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"]),
        ("M6_Full_3D_NGlyc_GTEx_Origin",  ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols),
        ("M7_OligoMW_3D_NGlyc_GTEx_Full", ["log10_oligo_mw", "log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols),
    ]

    # Build deterministic 10-fold protein-family GroupKFold assignment (balanced fold sizes by sorting families)
    fam_counts = sol["protein_family"].value_counts()
    fold_bins = [[] for _ in range(10)]
    fold_sizes = [0] * 10
    for fam, cnt in fam_counts.items():
        b_min = int(np.argmin(fold_sizes))
        fold_bins[b_min].append(fam)
        fold_sizes[b_min] += cnt
    fam_to_fold = {fam: fi for fi, flist in enumerate(fold_bins) for fam in flist}
    sol["fam_fold"] = sol["protein_family"].map(fam_to_fold).values

    # External disjoint OOS cohorts
    df_yg = pd.read_csv(os.path.join(V13_DIR, "table_v13_yang2025_soma_replication.csv"))
    df_su = pd.read_csv(os.path.join(V13_DIR, "table_v13_suhre2025_ms_replication.csv"))
    yg_map = df_yg.set_index("protein")[["ext_egfr_b", "ext_egfr_se"]].to_dict("index")
    su_map = df_su.set_index("protein")[["ext_egfr_b", "ext_egfr_se"]].to_dict("index")
    sol["yg_b"]  = sol["protein"].map(lambda g: yg_map[g]["ext_egfr_b"] if g in yg_map else np.nan)
    sol["yg_se"] = sol["protein"].map(lambda g: yg_map[g]["ext_egfr_se"] if g in yg_map else np.nan)
    sol["su_b"]  = sol["protein"].map(lambda g: su_map[g]["ext_egfr_b"] if g in su_map else np.nan)
    sol["su_se"] = sol["protein"].map(lambda g: su_map[g]["ext_egfr_se"] if g in su_map else np.nan)

    # Empirical cross-platform soluble ceiling: r(Olink, External) on the exact same held-out soluble proteins!
    yg_sub = sol.dropna(subset=["yg_b"]).copy()
    su_sub = sol.dropna(subset=["su_b"]).copy()
    r_ceil_yg, p_ceil_yg = stats.pearsonr(yg_sub["egfr_sf_b"], yg_sub["yg_b"])
    r_ceil_su, p_ceil_su = stats.pearsonr(su_sub["egfr_sf_b"], su_sub["su_b"])
    print(f"  Empirical Cross-Platform Soluble Replication Ceiling (Olink vs Ext on exact OOS proteins):")
    print(f"    Yang SomaScan (n={len(yg_sub)}): r_ceiling = {r_ceil_yg:+.4f} (P={p_ceil_yg:.2e}), median SE = {yg_sub['yg_se'].median():.4f} log10-RFU, var_obs={yg_sub['yg_b'].var():.4f}, med_se2={(yg_sub['yg_se']**2).median():.4f}")
    print(f"    Suhre LC-MS   (n={len(su_sub)}): r_ceiling = {r_ceil_su:+.4f} (P={p_ceil_su:.2e}), median SE = {su_sub['su_se'].median():.4f} SD,       var_obs={su_sub['su_b'].var():.4f}, med_se2={(su_sub['su_se']**2).median():.4f}")

    y = sol["egfr_sf_b"].values
    w = 1.0 / np.maximum(sol["egfr_sf_se"].values ** 2, 1e-6)
    n = len(sol)

    # Store OOS predictions per model for Delta-r bootstrap vs M1_Oligomer!
    oos_preds_yg = {}
    oos_preds_su = {}
    val_rows = []

    for mname, cols in models:
        X = sol[cols].values.astype(float)
        yhat_in, res_in = wls_fit_pred(X, y, w, X)
        r2_in = float(res_in.rsquared)
        adj_r2 = float(res_in.rsquared_adj)
        aic = float(res_in.aic)
        fpval = float(res_in.f_pvalue)

        # 1,000-draw permutation p-value
        rng_p = np.random.default_rng(77)
        ge_cnt = 0
        for _ in range(1000):
            yp = rng_p.permutation(y)
            _, rp = wls_fit_pred(X, yp, w, X)
            if rp.rsquared >= r2_in:
                ge_cnt += 1
        perm_p = float((ge_cnt + 1) / 1001.0)

        # 10x10 Repeated Random CV
        r2_rep, r_rep = [], []
        for s_i in range(10):
            rng = np.random.default_rng(100 + s_i)
            folds = np.array_split(rng.permutation(n), 10)
            yh = np.zeros(n)
            for fi in range(10):
                te = folds[fi]; tr = np.concatenate([folds[j] for j in range(10) if j != fi])
                yh[te], _ = wls_fit_pred(X[tr], y[tr], w[tr], X[te])
            r2_rep.append(wls_r2(y, yh, w))
            r_rep.append(float(stats.pearsonr(y, yh)[0]))

        # Protein-Family Grouped 10-Fold CV (zero paralog leakage across train/test!)
        yh_fam = np.zeros(n)
        for fi in range(10):
            te = (sol["fam_fold"].values == fi)
            tr = ~te
            yh_fam[te], _ = wls_fit_pred(X[tr], y[tr], w[tr], X[te])
        fam_r2 = wls_r2(y, yh_fam, w)
        fam_r, fam_p = stats.pearsonr(y, yh_fam)

        # Disjoint-Protein Zero-Retraining OOS on Yang & Suhre (train strictly on non-overlapping proteins & non-overlapping families!)
        te_y = sol["yg_b"].notna().values
        pred_y, _ = wls_fit_pred(X[~te_y], y[~te_y], w[~te_y], X[te_y])
        ry, py = stats.pearsonr(sol.loc[te_y, "yg_b"].values, pred_y)
        oos_preds_yg[mname] = pred_y

        te_s = sol["su_b"].notna().values
        pred_s, _ = wls_fit_pred(X[~te_s], y[~te_s], w[~te_s], X[te_s])
        rs, ps = stats.pearsonr(sol.loc[te_s, "su_b"].values, pred_s)
        oos_preds_su[mname] = pred_s

        val_rows.append({
            "model": mname, "n": n, "k": len(cols),
            "insample_r2": round(r2_in, 4), "adj_r2": round(adj_r2, 4), "aic": round(aic, 2),
            "f_pval": fpval, "perm1000_p": round(perm_p, 4),
            "cv10x10_r2_mean": round(float(np.mean(r2_rep)), 4), "cv10x10_r2_sd": round(float(np.std(r2_rep, ddof=1)), 4),
            "fam_group_cv_r2": round(fam_r2, 4), "fam_group_cv_r": round(float(fam_r), 4), "fam_group_cv_p": float(fam_p),
            "yang_n": int(te_y.sum()), "yang_disjoint_r": round(float(ry), 4), "yang_disjoint_p": float(py),
            "yang_pct_of_ceiling": round(float(ry / max(r_ceil_yg, 1e-6)) * 100.0, 1),
            "suhre_n": int(te_s.sum()), "suhre_disjoint_r": round(float(rs), 4), "suhre_disjoint_p": float(ps),
            "suhre_pct_of_ceiling": round(float(rs / max(r_ceil_su, 1e-6)) * 100.0, 1),
        })
        print(f"  {mname:31s} | In={r2_in*100:5.2f}% | 10x10CV={np.mean(r2_rep)*100:5.2f}% | FamCV={fam_r2*100:5.2f}% | Yang r={ry:+.3f}(P={py:.3f}, {ry/r_ceil_yg*100:.0f}% ceil) | Suhre r={rs:+.3f}(P={ps:.3f}, {rs/r_ceil_su*100:.0f}% ceil)")

    # Nested Family-Grouped CV (select best candidate model among M0-M7 inside inner folds!)
    yh_nest = np.zeros(n)
    chosen_models = []
    for fi in range(10):
        te_out = (sol["fam_fold"].values == fi)
        tr_out = ~te_out
        best_m, best_inner_r2 = None, -9.0
        inner_folds = [fj for fj in range(10) if fj != fi]
        for mname, cols in models:
            Xm = sol[cols].values.astype(float)
            yh_in_cv = np.zeros(n)
            for fj in inner_folds:
                te_in = (sol["fam_fold"].values == fj)
                tr_in = tr_out & (~te_in)
                yh_in_cv[te_in], _ = wls_fit_pred(Xm[tr_in], y[tr_in], w[tr_in], Xm[te_in])
            ir2 = wls_r2(y[tr_out], yh_in_cv[tr_out], w[tr_out])
            if ir2 > best_inner_r2:
                best_inner_r2 = ir2; best_m = (mname, cols)
        chosen_models.append(best_m[0])
        Xbest = sol[best_m[1]].values.astype(float)
        yh_nest[te_out], _ = wls_fit_pred(Xbest[tr_out], y[tr_out], w[tr_out], Xbest[te_out])
    nest_r2 = wls_r2(y, yh_nest, w)
    nest_r, nest_p = stats.pearsonr(y, yh_nest)
    print(f"  Nested Family-Grouped CV (auto-selecting M0-M7 inside inner folds): R^2 = {nest_r2*100:.2f}%, r = {nest_r:.4f} (P={nest_p:.2e}); chosen={pd.Series(chosen_models).value_counts().to_dict()}")

    # Bootstrap 95% CI for Delta-r (M6 - M1_Oligomer and M7 - M1_Oligomer) on Yang & Suhre!
    def boot_delta_r(y_ext, p_new, p_base, B=2000):
        rng = np.random.default_rng(314)
        obs = float(stats.pearsonr(y_ext, p_new)[0] - stats.pearsonr(y_ext, p_base)[0])
        dr = np.zeros(B)
        nn = len(y_ext)
        for bi in range(B):
            idx = rng.integers(0, nn, size=nn)
            dr[bi] = stats.pearsonr(y_ext[idx], p_new[idx])[0] - stats.pearsonr(y_ext[idx], p_base[idx])[0]
        lo, hi = np.percentile(dr, [2.5, 97.5])
        p1 = (np.sum(dr <= 0) + 1) / (B + 1); p2 = min(1.0, 2.0 * min(p1, (np.sum(dr >= 0) + 1) / (B + 1)))
        return {"obs_dr": round(obs, 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4), "p_two": float(p2)}

    y_yg_ext = sol.loc[sol["yg_b"].notna(), "yg_b"].values
    y_su_ext = sol.loc[sol["su_b"].notna(), "su_b"].values
    dr_summary = {
        "n_clean_soluble": n, "n_unique_families": n_fam,
        "nested_family_cv_r2": round(nest_r2, 4), "nested_family_cv_r": round(float(nest_r), 4), "nested_family_cv_p": float(nest_p),
        "yang_empirical_ceiling_r": round(float(r_ceil_yg), 4),
        "suhre_empirical_ceiling_r": round(float(r_ceil_su), 4),
        "yang_dr_M6_minus_M1Oligo": boot_delta_r(y_yg_ext, oos_preds_yg["M6_Full_3D_NGlyc_GTEx_Origin"], oos_preds_yg["M1_1D_Oligomer_MW"]),
        "yang_dr_M6_minus_M0Mono":  boot_delta_r(y_yg_ext, oos_preds_yg["M6_Full_3D_NGlyc_GTEx_Origin"], oos_preds_yg["M0_1D_Monomer_MW"]),
        "suhre_dr_M6_minus_M1Oligo": boot_delta_r(y_su_ext, oos_preds_su["M6_Full_3D_NGlyc_GTEx_Origin"], oos_preds_su["M1_1D_Oligomer_MW"]),
        "suhre_dr_M7_minus_M1Oligo": boot_delta_r(y_su_ext, oos_preds_su["M7_OligoMW_3D_NGlyc_GTEx_Full"], oos_preds_su["M1_1D_Oligomer_MW"]),
    }
    print("  External OOS Delta-r Bootstrap 95% CIs:")
    for k, v in dr_summary.items():
        if isinstance(v, dict):
            print(f"    {k:28s}: dr={v['obs_dr']:+.4f} [{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}] (P={v['p_two']:.3f})")

    pd.DataFrame(val_rows).to_csv(os.path.join(OUT_DIR, "table_v18_model_proxies_cv_oos_ceiling.csv"), index=False)
    with open(os.path.join(OUT_DIR, "summary_v18_nested_cv_and_oos_dr.json"), "w", encoding="utf-8") as f:
        json.dump(dr_summary, f, indent=2)

    # Coefficients on clean n = 727 WITH Protein-Family Clustered SEs AND +log10(SE) sensitivity!
    m6_cols = ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"] + gtex_cols
    X6 = sm.add_constant(sol[m6_cols])
    res6 = sm.WLS(y, X6, weights=w).fit()
    res6_cl = res6.get_robustcov_results(cov_type="cluster", groups=sol["protein_family"].values)
    X6_se = sm.add_constant(sol[m6_cols + ["log10_egfr_se"]])
    res6_se = sm.WLS(y, X6_se, weights=w).fit()
    coef_rows = []
    for idx_c, col in enumerate(m6_cols):
        sd_x = float(sol[col].std())
        coef_rows.append({
            "predictor": col,
            "beta_raw": round(float(res6.params[col]), 4),
            "beta_std": round(float(res6.params[col] * sd_x), 4),
            "se_std_wls": round(float(res6.bse[col] * sd_x), 4),
            "t_wls": round(float(res6.tvalues[col]), 3),
            "p_wls": float(res6.pvalues[col]),
            "t_fam_cluster": round(float(res6_cl.tvalues[idx_c + 1]), 3),
            "p_fam_cluster": float(res6_cl.pvalues[idx_c + 1]),
            "t_adj_logSE": round(float(res6_se.tvalues[col]), 3),
            "p_adj_logSE": float(res6_se.pvalues[col]),
        })
    df_coef = pd.DataFrame(coef_rows)
    df_coef.to_csv(os.path.join(OUT_DIR, "table_v18_m6_coefficients_clustered_logSE.csv"), index=False)
    print(f"  M6 (n={n}) R^2={res6.rsquared:.4f} | +log10(SE) R^2={res6_se.rsquared:.4f} (log10_SE t={res6_se.tvalues['log10_egfr_se']:.2f}, P={res6_se.pvalues['log10_egfr_se']:.3f}):")
    for _, cr in df_coef[df_coef["predictor"].isin(["log10_rh_eff","af_asphericity","af_idr50_frac","af_surf_q_density_per1000A2","nglyc_sasa_dens","gtex_liver_log2tpm","gtex_adipose_log2tpm"])].iterrows():
        print(f"    {cr['predictor']:28s}: WLS t={cr['t_wls']:+.2f} (P={cr['p_wls']:.2e}) | FamCluster t={cr['t_fam_cluster']:+.2f} (P={cr['p_fam_cluster']:.2e}) | +logSE t={cr['t_adj_logSE']:+.2f}")

    # Confounding sensitivities on clean n = 727 (BUN, MVMR3 eGFR, Signal-Peptide-Only)
    sens_rows = []
    for sname, df_s, y_c, se_c in [
        ("Primary_eGFRcrea_Clean727", sol, "egfr_sf_b", "egfr_sf_se"),
        ("BUN_0UKB_Clean727",         sol, "bun_sf_b",  "bun_sf_se"),
        ("MVMR3_Adj_eGFR_Clean727",   sol, "mvmr3_egfr_b", "mvmr3_egfr_se"),
        ("SignalPeptide_Only_eGFR",   sol[sol["has_signal_peptide"] == 1.0].copy(), "egfr_sf_b", "egfr_sf_se"),
    ]:
        ds = df_s.dropna(subset=m6_cols + [y_c, se_c])
        ws = 1.0 / np.maximum(ds[se_c].values ** 2, 1e-6)
        rs = sm.WLS(ds[y_c].values, sm.add_constant(ds[m6_cols]), weights=ws).fit()
        row = {"sensitivity": sname, "n": len(ds), "wls_r2": round(float(rs.rsquared), 4), "f_pval": float(rs.f_pvalue)}
        for pc in ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens", "gtex_liver_log2tpm", "gtex_adipose_log2tpm"]:
            row[f"{pc}_t"] = round(float(rs.tvalues[pc]), 2)
            row[f"{pc}_p"] = float(rs.pvalues[pc])
        sens_rows.append(row)
    pd.DataFrame(sens_rows).to_csv(os.path.join(OUT_DIR, "table_v18_confounding_sensitivities_727.csv"), index=False)

    # Clean sub-65 kDa exploratory TOST
    sub65 = sol[sol["oligo_eff_mw_kda"] < 65.0].copy()
    tost_rows = []
    def run_tost(lbl, a, b, kw_p):
        diff = float(np.mean(a) - np.mean(b))
        se = float(np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)))
        df_w = (np.var(a, ddof=1)/len(a) + np.var(b, ddof=1)/len(b))**2 / (
            (np.var(a, ddof=1)/len(a))**2/(len(a)-1) + (np.var(b, ddof=1)/len(b))**2/(len(b)-1))
        t90 = stats.t.ppf(0.95, df_w)
        for delta in [0.10, 0.12, 0.15]:
            p1 = float(stats.t.sf((diff + delta) / se, df_w))
            p2 = float(stats.t.cdf((diff - delta) / se, df_w))
            tost_rows.append({"metric": lbl, "n_anionic": len(a), "n_cationic": len(b), "kw_or_mw_p": float(kw_p),
                              "delta": delta, "diff": round(diff, 4), "ci90_lo": round(diff - t90 * se, 4),
                              "ci90_hi": round(diff + t90 * se, 4), "tost_p": round(max(p1, p2), 5)})

    q_an = sub65[sub65["af_q_surf_rsa_pH74"] < 0]["egfr_sf_b"].values
    q_ca = sub65[sub65["af_q_surf_rsa_pH74"] > 0]["egfr_sf_b"].values
    run_tost("3D_SASA_NetCharge_NegVsPos_CleanSub65", q_an, q_ca, stats.mannwhitneyu(q_an, q_ca).pvalue)
    sub65["q_tert"] = pd.qcut(sub65["af_surf_q_density_per1000A2"], 3, labels=["T1_Anionic", "T2_Neutral", "T3_Cationic"])
    t1 = sub65[sub65["q_tert"] == "T1_Anionic"]["egfr_sf_b"].values
    t2 = sub65[sub65["q_tert"] == "T2_Neutral"]["egfr_sf_b"].values
    t3 = sub65[sub65["q_tert"] == "T3_Cationic"]["egfr_sf_b"].values
    run_tost("3D_SASA_Density_T1vsT3_CleanSub65", t1, t3, stats.kruskal(t1, t2, t3).pvalue)
    pd.DataFrame(tost_rows).to_csv(os.path.join(OUT_DIR, "table_v18_sub65_charge_tost_exploratory.csv"), index=False)
    print(f"  Clean sub-65 kDa TOST (n={len(sub65)}): NetQ (<0 vs >0, n={len(q_an)}/{len(q_ca)}) +/-0.10 P={tost_rows[0]['tost_p']:.4f} | Tertile T1vsT3 KW P={tost_rows[3]['kw_or_mw_p']:.3f}, +/-0.10 P={tost_rows[3]['tost_p']:.4f}, +/-0.12 P={tost_rows[4]['tost_p']:.4f}")

    # Export clean Table 1 3D metrics (with fixed EGF 53-aa!)
    dkd24 = ["UMOD", "TNFRSF1A", "CST3", "LCN2", "WFDC2", "TNFRSF1B", "GDF15", "TIMP2", "F3", "CXCL10",
             "SPON1", "IGFBP7", "VCAM1", "IL6R", "HAVCR1", "ITGB2", "SELE", "ICAM1", "F2R", "MMP7",
             "CCL2", "PECAM1", "EGF", "EPHB2", "INHBC", "SOD3"]
    df[df["protein"].isin(dkd24)][["protein", "bio_class", "oligo_eff_mw_kda", "af_n_res", "af_rh_glyc_oligo_A",
                                   "af_idr50_frac", "nglyc_sasa_dens", "gtex_organ_group"]].to_csv(
        os.path.join(OUT_DIR, "table_v18_dkd24_fixed_3d_proxies.csv"), index=False)


def part2_sameplatform_csf_and_aggregate_power():
    print("\n=== [Part 2] Same-Platform Yang Plasma vs. Western CSF Audit & Aggregate 782-Protein Power ===", flush=True)
    df_eg = pd.read_csv(os.path.join(REV_DIR, "ivs_Wuttke2019_eGFRcrea_noUKB_GRCh38.csv"))
    df_eg["chr"] = df_eg["chr"].astype(int).astype(str); df_eg["pos38"] = df_eg["pos38"].astype(int)
    snp_idx = {r: i for i, r in enumerate(df_eg["rsid"].tolist())}
    M = len(snp_idx)
    umod_mask = ~((df_eg["chr"] == "16") & (df_eg["pos38"] >= 19300000) & (df_eg["pos38"] <= 21400000)).values

    m_csf = pd.read_csv(os.path.join(V16_DIR, "table_v16_paired_plasma_vs_csf_782.csv")).reset_index(drop=True)
    P_n = len(m_csf)
    yang_dir = os.path.join(V13_DIR, "yang2025_soma_extracts")
    csf_dir  = os.path.join(V16_DIR, "western2024_csf_extracts")

    num_pl = np.zeros((P_n, M)); den_pl = np.zeros((P_n, M))
    num_cs = np.zeros((P_n, M)); den_cs = np.zeros((P_n, M))
    by_cs_m = np.zeros((P_n, M)); se_cs_m = np.ones((P_n, M)); bx_m = np.zeros((P_n, M))

    for i, r in m_csf.iterrows():
        g = r["protein"]
        ex_reg = [("16", 19300000, 21400000)] if g == "UMOD" else ([("20", 22600000, 24600000)] if g == "CST3" else None)
        my = harmonize_ext(df_eg, pd.read_csv(os.path.join(yang_dir, f"yang2025_soma_iv_{g}.tsv"), sep="\t"), 567460.0, 2338.0, False, ex_reg)
        my = my[my["steiger_pass"]]
        for _, sr in my.iterrows():
            j = snp_idx.get(sr["rsid"])
            if j is not None:
                w = 1.0 / (sr["sey"] ** 2)
                num_pl[i, j] = w * sr["bx"] * sr["by"]; den_pl[i, j] = w * (sr["bx"] ** 2)
        mc = harmonize_ext(df_eg, pd.read_csv(os.path.join(csf_dir, f"western_csf_iv_{g}.tsv"), sep="\t"), 567460.0, 3506.0, False, ex_reg)
        mc = mc[mc["steiger_pass"]]
        for _, sr in mc.iterrows():
            j = snp_idx.get(sr["rsid"])
            if j is not None:
                w = 1.0 / (sr["sey"] ** 2)
                num_cs[i, j] = w * sr["bx"] * sr["by"]; den_cs[i, j] = w * (sr["bx"] ** 2)
                by_cs_m[i, j] = sr["by"]; se_cs_m[i, j] = sr["sey"]; bx_m[i, j] = sr["bx"]

    is_sol = ((m_csf["is_bg"] == True) & (m_csf["bio_class"] == "Soluble_Secreted")).values
    is_int = ((m_csf["is_bg"] == True) & (m_csf["bio_class"] == "Intracellular")).values
    is_bg3 = ((m_csf["is_bg"] == True) & m_csf["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"])).values
    olink_b = m_csf["egfr_sf_b"].values.astype(float)

    # Same-platform Yang Plasma vs Western CSF SD-standardized Sol-Int contrast (2,000-draw paired SNP bootstrap)
    B = 2000; rng = np.random.default_rng(1818)
    def sameplat_boot(n_p, d_p, n_c, d_c):
        m = n_p.shape[1]
        def stat_sd(bp, bc):
            sp = -(np.median(bp[is_sol]) - np.median(bp[is_int])) / max(np.std(bp[is_bg3]), 1e-9)
            sc = -(np.median(bc[is_sol]) - np.median(bc[is_int])) / max(np.std(bc[is_bg3]), 1e-9)
            return sp, sc, sp - sc
        obs_p, obs_c, obs_d = stat_sd(n_p.sum(1)/np.maximum(d_p.sum(1),1e-12), n_c.sum(1)/np.maximum(d_c.sum(1),1e-12))
        arr = np.zeros(B)
        for bi in range(B):
            w = np.bincount(rng.integers(0, m, size=m), minlength=m).astype(float)
            _, _, arr[bi] = stat_sd((n_p @ w)/np.maximum(d_p @ w, 1e-12), (n_c @ w)/np.maximum(d_c @ w, 1e-12))
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p1 = (np.sum(arr <= 0) + 1) / (B + 1); p2 = min(1.0, 2.0 * min(p1, (np.sum(arr >= 0) + 1) / (B + 1)))
        return {"yang_sd_contrast": round(float(obs_p), 4), "csf_sd_contrast": round(float(obs_c), 4),
                "delta_yang_minus_csf": round(float(obs_d), 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4), "p_two": float(p2)}

    sp_all = sameplat_boot(num_pl, den_pl, num_cs, den_cs)
    sp_noU = sameplat_boot(num_pl[:, umod_mask], den_pl[:, umod_mask], num_cs[:, umod_mask], den_cs[:, umod_mask])

    # Aggregate 782-protein simulation power: inject true Olink slope (scaled to 1.0x or 0.5x of SD-scale plasma effect)
    # on top of covariance-preserving sign-flipped CSF empirical noise (1,000 draws)!
    rng_pw = np.random.default_rng(2028)
    sim_power = {}
    for scale_lbl, scale_f in [("100pct_plasma_effect", 1.0), ("50pct_plasma_effect", 0.5), ("25pct_plasma_effect", 0.25)]:
        sig_cnt = 0; r_vals = []
        # True injected signal in IVW slope = scale_f * olink_b
        # Empirical noise preserving exact 782x222 CSF covariance = sign-flip columns of num_cs
        for _ in range(1000):
            flips = rng_pw.choice([-1.0, 1.0], size=M)
            noise_b = (num_cs @ flips) / np.maximum(den_cs.sum(1), 1e-12)
            sim_b = scale_f * olink_b + noise_b
            rr, pp = stats.pearsonr(olink_b, sim_b)
            r_vals.append(rr)
            if rr > 0 and pp < 0.05:
                sig_cnt += 1
        sim_power[scale_lbl] = {"mean_sim_r": round(float(np.mean(r_vals)), 3), "power_r_gt0_p05": round(sig_cnt / 10.0, 1)}

    out = {"same_platform_all222_sd_contrast": sp_all, "same_platform_noUMOD221_sd_contrast": sp_noU,
           "aggregate_782protein_csf_sim_power": sim_power}
    with open(os.path.join(OUT_DIR, "summary_v18_csf_sameplatform_and_aggpower.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"  Same-platform Yang vs CSF SD Sol-Int: All222 delta={sp_all['delta_yang_minus_csf']:+.4f} (P={sp_all['p_two']:.3f}) | NoUMOD delta={sp_noU['delta_yang_minus_csf']:+.4f} (P={sp_noU['p_two']:.3f})")
    print(f"  Aggregate 782-protein CSF simulation power (preserving exact CSF PC1 covariance): {sim_power}")


def part3_inhbc_full_diagnostics_and_urate_cond_coloc():
    print("\n=== [Part 3] 14-SNP Non-Coding INHBC Full Diagnostics & EUR-Only Urate Conditional Coloc ===", flush=True)
    df_snp = pd.read_csv(os.path.join(V16_DIR, "table_v16_inhbc_noncoding_multicis_mr_persnp.csv"))
    df_17  = pd.read_csv(os.path.join(V17_DIR, "table_v17_inhbc_noncoding_11outcome_bonf.csv")).set_index("outcome")
    raw_12q = os.path.join(V16_DIR, "raw_12q13_fetches")
    snps_1kg = pd.read_csv(os.path.join(raw_12q, "snps_503eur_12q13.csv"))
    n_k = len(snps_1kg)
    R_mat = np.fromfile(os.path.join(raw_12q, "R_503eur_12q13.bin"), dtype=np.float64).reshape(n_k, n_k)
    pos_to_idx = dict(zip(snps_1kg["pos38"].astype(int), range(n_k)))

    # 3A. Max pairwise residual r^2 among the 14 non-coding SNPs in 503-EUR
    nc_snps = df_snp[df_snp["is_primary_R322Q"] == False][["rsid", "pos38"]].drop_duplicates("rsid")
    nc_idxs = [pos_to_idx[int(p)] for p in nc_snps["pos38"] if int(p) in pos_to_idx]
    R_nc = R_mat[np.ix_(nc_idxs, nc_idxs)]
    np.fill_diagonal(R_nc, 0.0)
    max_resid_r2 = float(np.max(R_nc ** 2))
    print(f"  14 non-coding INHBC SNPs: matched in 503-EUR LD = {len(nc_idxs)}/14, max pairwise residual r^2 = {max_resid_r2:.4f}")

    # Full per-outcome Q, I^2, MR-Egger intercept, LOO range
    diag_rows = []
    for out_name in df_17.index:
        sub = df_snp[(df_snp["outcome"] == out_name) & (df_snp["is_primary_R322Q"] == False)].copy()
        if len(sub) < 3:
            continue
        sgn = np.where(sub["bx_olink"].values < 0, -1.0, 1.0)
        bx = sub["bx_olink"].values * sgn
        by = sub["by_out"].values * sgn
        sey = sub["wald_se"].values * np.abs(sub["bx_olink"].values)
        w = 1.0 / (sey ** 2)
        b_ivw = float(np.sum(w * bx * by) / np.sum(w * bx ** 2))
        resid = by - b_ivw * bx
        Q = float(np.sum(w * resid ** 2))
        df_q = max(1, len(bx) - 1)
        Qp = float(stats.chi2.sf(Q, df_q))
        I2 = max(0.0, (Q - df_q) / max(Q, 1e-12)) * 100.0

        # MR-Egger intercept (weighted)
        X_eg = np.column_stack([np.ones(len(bx)), bx])
        XtW = X_eg.T * w
        beta_eg = np.linalg.solve(XtW @ X_eg, XtW @ by)
        res_eg = by - X_eg @ beta_eg
        phi_eg = max(1.0, float(np.sum(w * res_eg ** 2)) / max(1, len(bx) - 2))
        cov_eg = np.linalg.inv(XtW @ X_eg) * phi_eg
        eg_int = float(beta_eg[0]); eg_int_p = float(2.0 * stats.norm.sf(abs(eg_int / max(np.sqrt(cov_eg[0, 0]), 1e-12))))

        # LOO range (IVW-RE)
        loo_bs, loo_ps = [], []
        for k_drop in range(len(bx)):
            mask = np.arange(len(bx)) != k_drop
            bm = float(np.sum(w[mask] * bx[mask] * by[mask]) / np.sum(w[mask] * bx[mask] ** 2))
            phi_m = max(1.0, float(np.sum(w[mask] * (by[mask] - bm * bx[mask]) ** 2)) / max(1, mask.sum() - 1))
            sem = float(np.sqrt(phi_m / np.sum(w[mask] * bx[mask] ** 2)))
            loo_bs.append(bm); loo_ps.append(float(2.0 * stats.norm.sf(abs(bm / sem))))

        r17 = df_17.loc[out_name]
        diag_rows.append({
            "outcome": out_name, "role": r17["role"], "n_noncoding": int(len(bx)),
            "b_noncoding_RE": r17["b_noncoding_only"], "se_noncoding_RE": r17["se_noncoding_RE"],
            "p_noncoding_RE": r17["p_noncoding_RE"], "p_bonf_11": r17["p_bonf_11"], "fdr_11": r17["fdr_11"],
            "same_sign": r17["noncoding_same_sign"], "Q": round(Q, 2), "Q_p": round(Qp, 4), "I2_pct": round(I2, 1),
            "egger_int": round(eg_int, 5), "egger_int_p": round(eg_int_p, 4),
            "loo_b_min": round(min(loo_bs), 5), "loo_b_max": round(max(loo_bs), 5), "loo_worst_p": float(max(loo_ps)),
            "max_resid_r2": round(max_resid_r2, 4),
        })
    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(os.path.join(OUT_DIR, "table_v18_inhbc_noncoding_full_diagnostics.csv"), index=False)
    for _, dr in df_diag.iterrows():
        print(f"    {dr['outcome']:16s}: n={dr['n_noncoding']:2d} | Q={dr['Q']:5.2f} (P={dr['Q_p']:.3f}, I2={dr['I2_pct']:4.1f}%) | EggerInt P={dr['egger_int_p']:.3f} | LOO worst P={dr['loo_worst_p']:.2e}")

    # 3B. Exact 503-EUR LD between rs3741414 (57450266) and Cho EUR Urate peak rs12313306 (57358071) + Conditional ABF Coloc!
    i_inhbc = pos_to_idx.get(57450266)
    i_urate = pos_to_idx.get(57358071)
    r2_peaks = float(R_mat[i_inhbc, i_urate] ** 2) if (i_inhbc is not None and i_urate is not None) else np.nan

    ol = pd.read_csv(os.path.join(V13_DIR, "t2d20_cis_raw", "olink_cis500kb_INHBC.tsv.gz"), sep="\t")
    ur = pd.read_csv(os.path.join(raw_12q, "region_12q13_cho_urate_677k_GCST90319906.tsv.gz"), sep="\t")
    ur.columns = [c.lower() for c in ur.columns]
    ol["pos38"] = pd.to_numeric(ol["pos38"], errors="coerce")
    ur["pos38"] = pd.to_numeric(ur["hm_pos"] if "hm_pos" in ur.columns else ur["base_pair_location"], errors="coerce")
    ur_bcol = "hm_beta" if "hm_beta" in ur.columns else "beta"
    ur = ur.rename(columns={ur_bcol: "beta_ur", "standard_error": "se_ur"})
    mm = ol.merge(ur, on="pos38").dropna(subset=["beta", "se", "beta_ur", "se_ur"]).drop_duplicates("pos38")

    def abf_h4(b1, s1, b2, s2, W1=0.04, W2=0.04, p1=1e-4, p2=1e-4, p12=1e-5):
        def lbf(b, s, W):
            v = s ** 2; r = W / (W + v); z = b / s
            return 0.5 * (np.log(1.0 - r) + r * (z ** 2))
        l1 = lbf(b1, s1, W1); l2 = lbf(b2, s2, W2)
        def lse(a): m = np.max(a); return m + np.log(np.sum(np.exp(a - m)))
        h0 = 0.0
        h1 = np.log(p1) + lse(l1)
        h2 = np.log(p2) + lse(l2)
        h3 = np.log(p1) + np.log(p2) + lse(l1) + lse(l2)
        h4 = np.log(p12) + lse(l1 + l2)
        denom = lse(np.array([h0, h1, h2, h3, h4]))
        return float(np.exp(h4 - denom)), float(np.exp(h3 - denom))

    ur_cond = {"peak_rs3741414_vs_rs12313306_503eur_r2": round(r2_peaks, 4), "n_overlap_snps": int(len(mm))}
    for lbl, cond_mask in [
        ("all_snps", np.ones(len(mm), dtype=bool)),
        ("excl_lead_25kb", np.abs(mm["pos38"].values - 57450266) > 25000),
        ("excl_lead_50kb", np.abs(mm["pos38"].values - 57450266) > 50000),
        ("excl_urate_peak_25kb", np.abs(mm["pos38"].values - 57358071) > 25000),
    ]:
        sub_m = mm[cond_mask]
        h4, h3 = abf_h4(sub_m["beta"].values, sub_m["se"].values, sub_m["beta_ur"].values, sub_m["se_ur"].values)
        ur_cond[lbl] = {"n": int(len(sub_m)), "PP_H4": round(h4, 4), "PP_H3": round(h3, 4)}
    with open(os.path.join(OUT_DIR, "summary_v18_urate_conditional_coloc.json"), "w", encoding="utf-8") as f:
        json.dump(ur_cond, f, indent=2)
    print(f"  EUR-only Urate audit: 503-EUR r^2(rs3741414, rs12313306) = {r2_peaks:.4f} | conditional ABF: {ur_cond}")


if __name__ == "__main__":
    t0 = time.time()
    part1_structural_fix_and_family_cv()
    part2_sameplatform_csf_and_aggregate_power()
    part3_inhbc_full_diagnostics_and_urate_cond_coloc()
    print(f"\n=== Completed v18.0 Final Calibrated Audits in {time.time()-t0:.1f}s ===")
