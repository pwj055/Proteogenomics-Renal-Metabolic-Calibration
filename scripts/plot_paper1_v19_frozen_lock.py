"""
v19.0 Frozen Pre-Submission Lock Figure Suite (4 Main + 1 Supp, 300 DPI)
Applies all final pre-submission visual and interpretive calibrations:
- Fig 1: Clean 767->751->731->727 soluble cohort; replaces "noise ceiling" with "concordance benchmark",
         "synthesis organ" with "expression-proxy organ", "IDR" with "low-pLDDT (<50) fraction";
         notes trans-only (+/-1 Mb cis excluded) & 222-IV SNP-block bootstrap robustness.
- Fig 2: Matched-protein human CSF comparator explicitly distinguishing CSF internal simulation sensitivity
         from cross-cohort plasma-vs-CSF difference tests (3-test Bonf alpha=0.017; BMI P=0.011-0.014).
- Fig 3: Reframes 187-SNP panel strictly as "F-Matched Sensitivity (187)" (sensitivity to panel/F, not biological ratio).
- Fig 4: Removes +/-50 kb window-excised Urate H4=0.988 from Fig 4b, showing honest primary all-SNP H3=1.0
         (lead r^2=0.994; unresolved under external 503-EUR LD); frames 14-SNP series strictly as 12q13.3 locus-level.
- Fig S1: Hypothesis-generating Activin C kidney receptor niche (unchanged clean copy).
Writes strictly to: 04_figures/Paper1_v19_Frozen_Lock/ (preserves v13-v18 untouched!)
"""
import os, json, shutil, warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

BASE    = os.environ.get("PROJECT_ROOT", ".")
RES_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports")
V12_DIR = os.path.join(RES_DIR, "v12_proteome_wide")
V13_DIR = os.path.join(RES_DIR, "v13_tier1_upgrade")
V14_DIR = os.path.join(RES_DIR, "v14_audited_upgrade")
V15_DIR = os.path.join(RES_DIR, "v15_submission_ready")
V16_DIR = os.path.join(RES_DIR, "v16_commsbio_edition")
V17_DIR = os.path.join(RES_DIR, "v17_commsbio_focused")
V18_DIR = os.path.join(RES_DIR, "v18_final_calibrated")
V19_DIR = os.path.join(RES_DIR, "v19_frozen_lock")
OUT_DIR = os.path.join(BASE, "04_figures", "Paper1_v19_Frozen_Lock")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COL_SOL  = "#0072B2"
COL_MEM  = "#E69F00"
COL_INT  = "#7F7F7F"
COL_RED  = "#D55E00"
COL_TEAL = "#009E73"
COL_PURP = "#CC79A7"
COL_NAVY = "#1B365D"
COL_SLAT = "#64748B"


def panel_label(ax, txt, x=-0.14, y=1.08):
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=13.0, fontweight="bold",
            va="top", ha="left", color="#111111")


# ==============================================================================
# FIGURE 1: Compartmental Gradient + Clean n=727 Molecular Features & Tissue Proxies
# ==============================================================================
def fig1():
    df_m    = pd.read_csv(os.path.join(V18_DIR, "table_v18_alphafold_model_proxies_master.csv"))
    df_val  = pd.read_csv(os.path.join(V18_DIR, "table_v18_model_proxies_cv_oos_ceiling.csv")).set_index("model")
    df_cf   = pd.read_csv(os.path.join(V18_DIR, "table_v18_m6_coefficients_clustered_logSE.csv")).set_index("predictor")
    df_sens = pd.read_csv(os.path.join(V18_DIR, "table_v18_confounding_sensitivities_727.csv")).set_index("sensitivity")
    df_t3d  = pd.read_csv(os.path.join(V18_DIR, "table_v18_sub65_charge_tost_exploratory.csv"))
    df_org  = pd.read_csv(os.path.join(V17_DIR, "table_v17_gtex_organ_summary.csv"))
    df_t1d  = pd.read_csv(os.path.join(V15_DIR, "table_v15_pi_tost_and_kw_audit.csv"))
    s_dr    = json.load(open(os.path.join(V18_DIR, "summary_v18_nested_cv_and_oos_dr.json"), encoding="utf-8"))
    s_v19   = json.load(open(os.path.join(V19_DIR, "summary_v19_frozen_diagnostics.json"), encoding="utf-8"))

    bg  = df_m[(df_m["is_bg"] == True) & df_m["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"])].copy()
    sol = bg[bg["bio_class"] == "Soluble_Secreted"]
    mem = bg[bg["bio_class"] == "Membrane_Ectodomain"]
    inr = bg[bg["bio_class"] == "Intracellular"]

    fig = plt.figure(figsize=(15.4, 9.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.0], width_ratios=[1.04, 1.24], hspace=0.40, wspace=0.35)

    # Panel a: 3-Class Compartmental Gradient
    axA = fig.add_subplot(gs[0, 0])
    groups = [sol["egfr_sf_b"].values, mem["egfr_sf_b"].values, inr["egfr_sf_b"].values]
    cols = [COL_SOL, COL_MEM, COL_INT]
    labels = [
        f"Soluble Secreted\n(n={len(sol)})\n{(sol['egfr_fdr_proteome']<0.05).mean()*100:.1f}% sig.",
        f"Membrane Ecto.\n(n={len(mem)})\n{(mem['egfr_fdr_proteome']<0.05).mean()*100:.1f}% sig.",
        f"Intracellular Ctrl\n(n={len(inr)})\n{(inr['egfr_fdr_proteome']<0.05).mean()*100:.1f}% sig."
    ]
    parts = axA.violinplot(groups, positions=[0, 1, 2], widths=0.66, showmeans=False, showmedians=False, showextrema=False)
    for pc, c in zip(parts["bodies"], cols):
        pc.set_facecolor(c); pc.set_alpha(0.28); pc.set_edgecolor(c); pc.set_linewidth(0.8)
    bp = axA.boxplot(groups, positions=[0, 1, 2], widths=0.22, patch_artist=True, showfliers=False,
                     medianprops=dict(color="#111111", lw=1.6),
                     whiskerprops=dict(color="#333333", lw=0.9), capprops=dict(color="#333333", lw=0.9))
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.76); patch.set_edgecolor("#222222")
    axA.axhline(0, ls="--", lw=0.8, color="#444444", zorder=0)
    for i, g in enumerate(groups):
        med = float(np.median(g))
        axA.text(i, med + 0.20 if i == 2 else med - 0.16, f"{med:+.2f}", ha="center",
                 va="bottom" if i == 2 else "top", fontsize=7.5, fontweight="bold", color="#111111",
                 bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.75))
    axA.set_xticks([0, 1, 2]); axA.set_xticklabels(labels, fontsize=7.3)
    axA.set_ylim(-2.15, 1.48)
    axA.set_ylabel(r"0%-UKB eGFRcrea Reverse-MR $\beta$ (SD / ln-eGFR)")
    axA.set_title("Proteome-Wide Compartmental Gradient\n(N = 2,863 Background Proteins)")
    tr_r = s_v19["trans_only_reverse_mr"]["pearson_r_primary_vs_trans_egfr_2905"]
    axA.text(0.03, 0.96, r"Slope Kruskal–Wallis $P = 3.2\times 10^{-95}$" + "\n" +
             r"0%-UKB BUN mirror: ext. $r = -0.824$" + "\n" +
             f"Trans-only (±1 Mb cis excl.): r = {tr_r:.4f}",
             transform=axA.transAxes, fontsize=6.7, va="top",
             bbox=dict(boxstyle="round,pad=0.25", fc="#F7F9FC", ec="#CCCCCC", lw=0.6))
    panel_label(axA, "a", x=-0.15, y=1.08)

    # Panel b: Clean n=727 Molecular Features & Tissue-Expression Proxies + Confounding Matrix
    subB = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], width_ratios=[1.18, 1.0], wspace=0.42)
    axB1 = fig.add_subplot(subB[0])
    b1_items = [
        ("log10_rh_eff",                "Model Radius Proxy Rh",   COL_SOL),
        ("nglyc_sasa_dens",             "Annot. N-Glyc / SASA",    COL_TEAL),
        ("gtex_liver_log2tpm",          "GTEx Liver Proxy",        COL_NAVY),
        ("af_surf_q_density_per1000A2", "Model Naked Surf. Q",     COL_SLAT),
        ("af_asphericity",              "Model Asphericity",       COL_MEM),
        ("af_idr50_frac",               "Low-pLDDT (<50) Frac.",   COL_RED),
        ("gtex_adipose_log2tpm",        "GTEx Adipose/Stromal",    COL_RED),
    ]
    yb1 = np.arange(len(b1_items))[::-1]
    axB1.axvline(0, color="#222222", lw=0.8, ls="--")
    for yi, (pk, plbl, col) in zip(yb1, b1_items):
        r = df_cf.loc[pk]
        bv, sv, pcl = float(r["beta_std"]), float(r["se_std_wls"]), float(r["p_fam_cluster"])
        sig = pcl < 0.05
        axB1.errorbar([bv], [yi], xerr=[1.96 * sv], fmt="o", color=col, ecolor=col,
                      ms=5.6 if sig else 4.6, lw=1.7 if sig else 1.0, capsize=3, alpha=0.92 if sig else 0.65)
        p_txt = f"P={pcl:.1e}" if pcl < 0.001 else f"P={pcl:.3f}"
        if pk == "gtex_adipose_log2tpm":
            axB1.text(0.015, yi, f"cl.{p_txt}", va="center", ha="left", fontsize=5.8, fontweight="bold", color="#111111")
        elif bv >= 0:
            axB1.text(bv + 1.96 * sv + 0.010, yi, f"cl.{p_txt}", va="center", ha="left", fontsize=5.8,
                      fontweight="bold" if sig else "normal", color="#111111")
        else:
            axB1.text(bv - 1.96 * sv - 0.010, yi, f"cl.{p_txt}", va="center", ha="right", fontsize=5.8,
                      fontweight="bold" if sig else "normal", color="#111111")
    axB1.set_yticks(yb1); axB1.set_yticklabels([x[1] for x in b1_items], fontsize=6.7)
    axB1.set_xlim(-0.34, 0.36); axB1.set_ylim(-0.65, len(b1_items) - 0.35)
    axB1.set_xlabel(r"Std. WLS $\beta$ (Family-Clustered $P$ Labeled)")
    axB1.set_title("Molecular Features & Tissue Proxies\n(767→731→727 Soluble; 357 Families)", fontsize=8.1)
    panel_label(axB1, "b", x=-0.36, y=1.08)

    axB2 = fig.add_subplot(subB[1])
    s_cols = ["Primary_eGFRcrea_Clean727", "BUN_0UKB_Clean727", "MVMR3_Adj_eGFR_Clean727", "SignalPeptide_Only_eGFR"]
    s_lbls = ["eGFRcrea\n(n=727)", "-BUN\n(No Crea)", "MVMR3\n(Adj BMI)", "SigPep\n(n=677)"]
    p_keys = [x[0] for x in b1_items]
    t_mat = np.zeros((len(p_keys), len(s_cols)))
    for i, pk in enumerate(p_keys):
        for j, sk in enumerate(s_cols):
            tv = float(df_sens.loc[sk, f"{pk}_t"])
            t_mat[i, j] = -tv if sk == "BUN_0UKB_Clean727" else tv
    im_s = axB2.imshow(np.clip(t_mat, -6, 6), cmap=plt.cm.RdBu_r, vmin=-6, vmax=6, aspect="auto")
    for i in range(len(p_keys)):
        for j in range(len(s_cols)):
            v = t_mat[i, j]
            tc = "#FFFFFF" if abs(v) > 3.2 else "#111111"
            axB2.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.4,
                      fontweight="bold" if abs(v) >= 1.96 else "normal", color=tc)
    axB2.set_xticks(range(len(s_cols))); axB2.set_xticklabels(s_lbls, fontsize=6.5)
    axB2.set_yticks(range(len(p_keys))); axB2.set_yticklabels(["" for _ in p_keys])
    axB2.set_title("Confounding Sensitivity Audit\n(Aligned WLS t; 222-IV Boot Verified)", fontsize=8.1)
    cb_s = fig.colorbar(im_s, ax=axB2, fraction=0.045, pad=0.03)
    cb_s.set_label("Aligned t", fontsize=6.6); cb_s.ax.tick_params(labelsize=6.2)

    # Panel c: 10x10 Random CV vs Family-Grouped CV + Disjoint OOS vs Concordance Benchmark
    subC = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.15, 1.0], wspace=0.38)
    axC1 = fig.add_subplot(subC[0])
    m_pick = [
        ("M0_1D_Monomer_MW",              "1D Monomer\nMW"),
        ("M1_1D_Oligomer_MW",             "1D Oligomer\nMW (Base)"),
        ("M4_3D_Geom_Rh_Asph_IDR",        "AF Geom.\n(Rh+pLDDT)"),
        ("M5_3D_Geom_SASA_Charge_NGlyc",  "+ Annot.\nN-Glyc/Q"),
        ("M6_Full_3D_NGlyc_GTEx_Origin",  "+ GTEx Tissue\nProxies (M6)"),
        ("M7_OligoMW_3D_NGlyc_GTEx_Full", "Full Comb.\n(M7, +Oligo)"),
    ]
    ym = np.arange(len(m_pick))[::-1]
    cv_r2  = [float(df_val.loc[k, "cv10x10_r2_mean"]) * 100.0 for k, _ in m_pick]
    fam_r2 = [float(df_val.loc[k, "fam_group_cv_r2"]) * 100.0 for k, _ in m_pick]
    h_b = 0.34
    axC1.barh(ym + h_b / 2, cv_r2, height=h_b, color=COL_SOL, alpha=0.85, edgecolor="#222222", lw=0.45, label="10x10 Random CV R²")
    axC1.barh(ym - h_b / 2, fam_r2, height=h_b, color=COL_TEAL, alpha=0.88, edgecolor="#222222", lw=0.45, label="Family-Grouped CV R²")
    for yi, ri, rf in zip(ym, cv_r2, fam_r2):
        axC1.text(ri + 0.25, yi + h_b / 2, f"{ri:.1f}%", va="center", fontsize=6.0, color="#222222")
        axC1.text(rf + 0.25, yi - h_b / 2, f"{rf:.1f}%", va="center", fontsize=6.0, fontweight="bold", color=COL_TEAL)
    axC1.set_yticks(ym); axC1.set_yticklabels([x[1] for x in m_pick], fontsize=6.4)
    axC1.set_xlim(0, max(cv_r2) * 1.48)
    axC1.set_xlabel(r"Cross-Validated WLS $R^2$ (%)")
    axC1.set_title("Random vs. Family-Grouped CV\n(Nested Fam. CV=10.1%; ~2.2x vs Oligo)", fontsize=7.9)
    axC1.legend(loc="upper right", fontsize=5.6, frameon=True, framealpha=0.94)
    panel_label(axC1, "c", x=-0.34, y=1.08)

    axC2 = fig.add_subplot(subC[1])
    oos_mods = ["M0_1D_Monomer_MW", "M1_1D_Oligomer_MW", "M4_3D_Geom_Rh_Asph_IDR", "M6_Full_3D_NGlyc_GTEx_Origin", "M7_OligoMW_3D_NGlyc_GTEx_Full"]
    oos_lbls = ["1D\nMono", "1D\nOligo", "AF\nGeom", "M6\n+GTEx", "M7\nFull"]
    xo = np.arange(len(oos_mods))
    ry = [float(df_val.loc[k, "yang_disjoint_r"]) for k in oos_mods]
    py = [float(df_val.loc[k, "yang_disjoint_p"]) for k in oos_mods]
    rs = [float(df_val.loc[k, "suhre_disjoint_r"]) for k in oos_mods]
    ps = [float(df_val.loc[k, "suhre_disjoint_p"]) for k in oos_mods]
    w2 = 0.35
    axC2.bar(xo - w2 / 2, ry, width=w2, color=COL_SOL, alpha=0.82, edgecolor="#222222", lw=0.45, label=f"Yang Soma (n={int(df_val.loc['M6_Full_3D_NGlyc_GTEx_Origin','yang_n'])})")
    axC2.bar(xo + w2 / 2, rs, width=w2, color=COL_TEAL, alpha=0.82, edgecolor="#222222", lw=0.45, label=f"Suhre MS (n={int(df_val.loc['M6_Full_3D_NGlyc_GTEx_Origin','suhre_n'])})")
    for xi, r1, p1, r2, p2 in zip(xo, ry, py, rs, ps):
        if p1 < 0.05: axC2.text(xi - w2 / 2, r1 + 0.006, "*", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COL_SOL)
        if p2 < 0.05: axC2.text(xi + w2 / 2, r2 + 0.006, "*", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COL_TEAL)
    axC2.axhline(s_dr["yang_empirical_ceiling_r"], color=COL_SOL, ls="--", lw=0.85, alpha=0.75)
    axC2.axhline(s_dr["suhre_empirical_ceiling_r"], color=COL_TEAL, ls=":", lw=0.95, alpha=0.85)
    axC2.text(4.45, s_dr["yang_empirical_ceiling_r"] + 0.008, f"Yang bench. r={s_dr['yang_empirical_ceiling_r']:.2f}", ha="right", fontsize=5.4, color=COL_SOL)
    axC2.text(4.45, s_dr["suhre_empirical_ceiling_r"] - 0.022, f"Suhre bench. r={s_dr['suhre_empirical_ceiling_r']:.2f}", ha="right", fontsize=5.4, color=COL_TEAL)
    axC2.axhline(0, color="#333333", lw=0.7)
    axC2.set_xticks(xo); axC2.set_xticklabels(oos_lbls, fontsize=6.4)
    axC2.set_ylim(0, 0.468)
    axC2.set_ylabel("Disjoint-Protein OOS Pearson r")
    axC2.set_title("Disjoint OOS vs. Concordance Bench.\n(Modest r=0.13-0.16; Δr vs M1 n.s.)", fontsize=7.8)
    axC2.legend(loc="upper left", fontsize=5.6, frameon=True)

    # Panel d: Exploratory Charge Bounds + GTEx Expression-Proxy Organ
    subD = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.02, 1.15], wspace=0.46)
    axD1 = fig.add_subplot(subD[0])
    r1d = df_t1d[df_t1d["delta"] == 0.10].iloc[0]
    rsn = df_t3d[(df_t3d["metric"] == "3D_SASA_NetCharge_NegVsPos_CleanSub65") & (df_t3d["delta"] == 0.10)].iloc[0]
    rtr = df_t3d[(df_t3d["metric"] == "3D_SASA_Density_T1vsT3_CleanSub65") & (df_t3d["delta"] == 0.10)].iloc[0]
    tost_items = [
        ("1D Seq. pI\n(<6 vs >8)",        float(r1d["diff"]), float(r1d["ci90_lo"]), float(r1d["ci90_hi"]), float(r1d["tost_p"]), "±0.10", COL_NAVY),
        ("Model SASA Q\n(<0 vs >0)",      float(rsn["diff"]), float(rsn["ci90_lo"]), float(rsn["ci90_hi"]), float(rsn["tost_p"]), "±0.10", COL_TEAL),
        ("Model Q Dens.\n(T1 vs T3)",     float(rtr["diff"]), float(rtr["ci90_lo"]), float(rtr["ci90_hi"]), float(rtr["tost_p"]), "±0.10", COL_SOL),
    ]
    yt = np.arange(len(tost_items))[::-1]
    axD1.axvspan(-0.12, 0.12, color=COL_TEAL, alpha=0.10, label=r"$\pm 0.12$ bound")
    axD1.axvspan(-0.10, 0.10, color=COL_TEAL, alpha=0.20, label=r"$\pm 0.10$ bound")
    axD1.axvline(0, color="#444444", ls=":", lw=0.8)
    for yi, (lbl, d_v, lo, hi, tp, mlbl, col) in zip(yt, tost_items):
        axD1.errorbar([d_v], [yi], xerr=[[d_v - lo], [hi - d_v]], fmt="o", color=col, ecolor=col, ms=5.5, lw=1.8, capsize=3.5)
        axD1.text(0.0, yi - 0.27, f"Diff={d_v:+.3f} (TOST {mlbl} P={tp:.3f})", ha="center", va="top", fontsize=5.7, color="#222222")
    axD1.set_yticks(yt); axD1.set_yticklabels([x[0] for x in tost_items], fontsize=6.6)
    axD1.set_xlim(-0.21, 0.21); axD1.set_ylim(-0.66, len(tost_items) + 0.12)
    axD1.set_xlabel(r"Anionic $-$ Cationic $\beta$ (90% CI)")
    axD1.set_title("Sub-65 kDa Exploratory Naked\nCharge Bounds (Clean n=533)", fontsize=8.1)
    axD1.legend(loc="upper right", fontsize=5.4, frameon=True, framealpha=0.92)
    panel_label(axD1, "d", x=-0.34, y=1.08)

    axD2 = fig.add_subplot(subD[1])
    org_s = df_org.sort_values("med_egfr_b", ascending=True).reset_index(drop=True)
    yo = np.arange(len(org_s))
    axD2.axvline(0, color="#222222", lw=0.8)
    for yi, r in zip(yo, org_s.itertuples()):
        c_o = COL_RED if r.organ == "Liver" else COL_SOL
        axD2.barh(yi, r.med_egfr_b, height=0.60, color=c_o, alpha=0.82, edgecolor="#222222", lw=0.45)
        axD2.text(r.med_egfr_b - 0.02, yi, f"{r.med_egfr_b:+.2f} (n={int(r.n)})", va="center", ha="right", fontsize=6.0, color="#111111")
    axD2.set_yticks(yo); axD2.set_yticklabels([s.replace("_", "/") for s in org_s["organ"]], fontsize=6.8)
    axD2.set_xlim(min(-0.85, float(org_s["med_egfr_b"].min()) - 0.30), 0.06)
    axD2.set_xlabel(r"Median eGFRcrea $\beta$ (Soluble BG)")
    axD2.set_title("GTEx v8 54-Tissue\nExpression-Proxy Organ", fontsize=8.3)

    fig.savefig(os.path.join(OUT_DIR, "Fig1_Proteome_MolecularFeatures_FamilyCV_OOS.png"), bbox_inches="tight")
    plt.close(fig)
    print("  Saved Fig1")


# ==============================================================================
# FIGURE 2: Multi-Platform Plasma Replication, Matched CSF Comparator, & PAV Audit
# ==============================================================================
def fig2():
    df_yg  = pd.read_csv(os.path.join(V13_DIR, "table_v13_yang2025_soma_replication.csv"))
    df_su  = pd.read_csv(os.path.join(V13_DIR, "table_v13_suhre2025_ms_replication.csv"))
    df_res = pd.read_csv(os.path.join(V13_DIR, "table_v13_proteome_2905_calibration_resource.csv"))
    df_ci  = pd.read_csv(os.path.join(V14_DIR, "table_v14_triplatform_ci_heterogeneity.csv"))
    df_loo = pd.read_csv(os.path.join(V17_DIR, "table_v17_csf_782_umod_loo_and_egger.csv"))
    csf_au = json.load(open(os.path.join(V17_DIR, "summary_v17_csf_offset_power_audit.json"), encoding="utf-8"))
    s_v19  = json.load(open(os.path.join(V19_DIR, "summary_v19_frozen_diagnostics.json"), encoding="utf-8"))
    df_pav = pd.read_csv(os.path.join(V13_DIR, "table_v13_triplatform_massspec_somascan_pav_adjudication.csv"))
    df_12q = pd.read_csv(os.path.join(V16_DIR, "table_v16_12q13_multitrait_coloc_and_pleiotropy.csv")).set_index("tag")

    fig = plt.figure(figsize=(15.4, 9.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.22, 1.08], hspace=0.40, wspace=0.35)

    subA = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], wspace=0.30)
    axA1 = fig.add_subplot(subA[0]); axA2 = fig.add_subplot(subA[1])
    for ax, dfx, ttl, ylab, ci_row, col_pt in [
        (axA1, df_yg, "Yang 2025 Plasma SomaScan\n(Knight ADRC EUR; n=834)", r"Plasma SomaScan $\beta$ ($\log_{10}$-RFU)",
         df_ci[(df_ci["cohort"] == "Yang2025_SomaScan_N2338") & (df_ci["subset"] == "All_eGFR")].iloc[0], COL_SOL),
        (axA2, df_su, "Suhre 2025 NP-LC-MS/MS\n(Multi-Ancestry; n=601)", r"Plasma LC-MS/MS $\beta$ (SD/ln-eGFR)",
         df_ci[(df_ci["cohort"] == "Suhre2025_LCMS_N1258") & (df_ci["subset"] == "All_eGFR")].iloc[0], COL_TEAL),
    ]:
        sig = dfx["olink_egfr_fdr"] < 0.05
        ax.scatter(dfx.loc[~sig, "olink_egfr_b"], dfx.loc[~sig, "ext_egfr_b"], s=7, color="#CBD5E1", alpha=0.55, edgecolors="none", rasterized=True)
        ax.scatter(dfx.loc[sig, "olink_egfr_b"], dfx.loc[sig, "ext_egfr_b"], s=11, color=col_pt, alpha=0.72, edgecolors="none", rasterized=True)
        slp, icp = np.polyfit(dfx["olink_egfr_b"], dfx["ext_egfr_b"], 1)
        xx = np.linspace(-1.8, 0.9, 50)
        ax.plot(xx, icp + slp * xx, color="#111111", lw=1.2)
        ax.axhline(0, ls=":", lw=0.7, color="#666666"); ax.axvline(0, ls=":", lw=0.7, color="#666666")
        ax.set_xlim(-2.0, 1.0)
        if "Soma" in ttl:
            ax.set_ylim(-0.65, 0.58); extra = "FDR<0.05 sign: 60.8%\nBMI r=+0.503 (70.2%)"
        else:
            ax.set_ylim(-3.5, 3.3); extra = "FDR<0.05 sign: 64.9%\nMed. SE = 0.94 SD"
        ax.set_xlabel(r"UKB-PPP Olink eGFRcrea $\beta$", fontsize=7.8)
        ax.set_ylabel(ylab, fontsize=7.5)
        ax.set_title(ttl, fontsize=8.2, fontweight="bold")
        ax.text(0.04, 0.96, f"r = +{ci_row['pearson_r']:.3f}\n95% CI [{ci_row['r_95ci_lo']:.2f}, {ci_row['r_95ci_hi']:.2f}]\nP = {ci_row['pearson_p']:.1e}\n{extra}",
                transform=ax.transAxes, fontsize=6.4, va="top", bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CCCCCC", lw=0.5))
    panel_label(axA1, "a", x=-0.30, y=1.08)

    axB = fig.add_subplot(gs[0, 1])
    sig_c = df_loo["olink_egfr_fdr"] < 0.05
    axB.scatter(df_loo.loc[~sig_c, "olink_egfr_b"], df_loo.loc[~sig_c, "csf_egfr_noUMOD_b"], s=8, color="#CBD5E1", alpha=0.55, edgecolors="none", rasterized=True, label=f"Olink null (n={(~sig_c).sum()})")
    axB.scatter(df_loo.loc[sig_c, "olink_egfr_b"], df_loo.loc[sig_c, "csf_egfr_noUMOD_b"], s=14, color=COL_PURP, alpha=0.78, edgecolors="none", rasterized=True, label=f"Olink FDR<0.05 (n={sig_c.sum()})")
    slp_c, icp_c = np.polyfit(df_loo["olink_egfr_b"], df_loo["csf_egfr_noUMOD_b"], 1)
    xx = np.linspace(-1.8, 0.9, 50)
    axB.plot(xx, icp_c + slp_c * xx, color="#111111", lw=1.3)
    axB.axhline(0, ls=":", lw=0.7, color="#666666"); axB.axvline(0, ls=":", lw=0.7, color="#666666")
    axB.set_xlim(-2.0, 1.0); axB.set_ylim(-2.2, 2.2)
    axB.set_xlabel(r"UKB-PPP Plasma Olink eGFRcrea $\beta$ (SD / ln-eGFR)")
    axB.set_ylabel(r"Western CSF SomaScan $\beta$ (Excl. rs77924615)")
    axB.set_title("Matched-Protein Human CSF Comparator\n(Western 2024 SomaScan 7k, N=3,506; n=782 Matched)", fontsize=8.5)
    axB.legend(loc="lower right", fontsize=6.5, frameon=True)
    p25 = s_v19["csf_agg_power_cov_calibrated"]["scenarios"]["25pct_plasma_effect"]["power_cov_calibrated_pct"]
    p50 = s_v19["csf_agg_power_cov_calibrated"]["scenarios"]["50pct_plasma_effect"]["power_cov_calibrated_pct"]
    axB.text(0.03, 0.96,
             f"CSF eGFR r = +0.069 (excl. rs77924615: +0.070; med +0.21->+0.05)\n"
             f"Within-CSF sim sensitivity (cov-calib.): {p50:.0f}% (50%), {p25:.0f}% (25%)\n"
             f"Galwey N_eff: CSF 120 (PC1 16.9%) vs Yang Plasma 154 (6.2%)\n"
             f"Exploratory same-platform eGFR diff: Δr P=0.16 | SD P=0.49-0.71\n"
             f"Same-platform BMI diff (3-test α=0.017): P=0.011 (all) / 0.014 (sig)",
             transform=axB.transAxes, fontsize=5.7, va="top",
             bbox=dict(boxstyle="round,pad=0.24", fc="#FDF7FA", ec="#D8A7C8", lw=0.6))
    panel_label(axB, "b", x=-0.16, y=1.08)

    axC = fig.add_subplot(gs[1, 0])
    bg = df_res[(df_res["is_bg"] == True) & df_res["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"])]
    classes = ["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"]
    cls_cols = [COL_SOL, COL_MEM, COL_INT]; cls_lbls = ["Soluble", "Membrane", "Intracellular"]
    csf_bg = df_loo[(df_loo["is_bg"] == True) & df_loo["bio_class"].isin(classes)].copy()
    plats = [
        ("UKB-PPP Olink\nPlasma (n=2,863)", bg, "egfr_sf_b"),
        ("Yang SomaScan\nPlasma (n=824)", df_yg[df_yg["bio_class"].isin(classes)], "ext_egfr_b"),
        ("Suhre NP-LCMS\nPlasma (n=594)", df_su[df_su["bio_class"].isin(classes)], "ext_egfr_b"),
        (f"Western CSF\nAll 222 (n={len(csf_bg)})", csf_bg, "csf_egfr_b"),
        (f"Western CSF\nNo rs77924615", csf_bg, "csf_egfr_noUMOD_b"),
    ]
    x_base = np.arange(len(plats)); w_bar = 0.24
    for ci, (cls, col, clbl) in enumerate(zip(classes, cls_cols, cls_lbls)):
        vals_norm, raw_meds = [], []
        for _, dpx, bcol in plats:
            sub = dpx[dpx["bio_class"] == cls][bcol].dropna().values
            med = float(np.median(sub))
            iqr = float(np.percentile(dpx[bcol].dropna().values, 75) - np.percentile(dpx[bcol].dropna().values, 25))
            vals_norm.append(med / max(iqr, 1e-6)); raw_meds.append(med)
        axC.bar(x_base + (ci - 1) * w_bar, vals_norm, width=w_bar, color=col, alpha=0.86, edgecolor="#222222", lw=0.45, label=clbl)
        for bx, vn, rm in zip(x_base + (ci - 1) * w_bar, vals_norm, raw_meds):
            axC.text(bx, vn + (0.025 if vn >= 0 else -0.025), f"{rm:+.2f}", ha="center", va="bottom" if vn >= 0 else "top", fontsize=5.8, fontweight="bold")
    axC.axhline(0, color="#222222", lw=0.8); axC.axvline(2.5, color="#888888", ls="--", lw=0.9)
    axC.set_xticks(x_base); axC.set_xticklabels([p[0] for p in plats], fontsize=6.6)
    axC.set_ylim(-0.68, 0.65)
    axC.set_ylabel(r"Class Median $\beta$ / Cohort IQR (Raw Labeled)")
    axC.set_title("Compartmental Medians Across Plasma Platforms vs. CSF\n(Same-Platform Yang–CSF P=0.49–0.71; Cross-Plat. Olink–CSF P=0.001)", fontsize=8.1)
    axC.legend(loc="upper left", frameon=True, fontsize=6.5)
    axC.text(0.98, 0.96, f"CSF all-222 med +0.21:\nrand-sign null P = {csf_au['rand_sign_null_med_p']:.2f}\n(driven by rs77924615 PC1)",
             transform=axC.transAxes, ha="right", va="top", fontsize=6.0,
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF5", ec="#D8C89B", lw=0.6))
    panel_label(axC, "c", x=-0.13, y=1.08)

    axD = fig.add_subplot(gs[1, 1])
    def get_pav_z(cohort, gene, rsid, flip=1.0):
        sub = df_pav[(df_pav["cohort"] == cohort) & (df_pav["gene"] == gene) & (df_pav["rsid"] == rsid)]
        return float(sub.iloc[0]["z"]) * flip

    z_csf_inc = float(df_12q.loc["western_INHBC_15686", "z_per_INHBC_inc_allele"])
    z_liv_inc = float(df_12q.loc["hartley_liver_INHBC", "z_per_INHBC_inc_allele"])
    z_afr_inc = float(df_12q.loc["soremekun_afr_INHBC", "z_per_INHBC_inc_allele"])
    z_ms_inc  = float(df_12q.loc["suhre_INHBC_ms", "z_per_INHBC_inc_allele"])

    pav_entries = [
        ("ICAM1 | Olink Plasma (EA=G)",        +55.6,                                                 COL_SOL),
        ("ICAM1 | Niu Ped. Neat MS",           get_pav_z("Niu2025_LCMS", "ICAM1", "rs5498", +1.0),    COL_SOL),
        ("ICAM1 | INTERVAL SomaScan",          -98.7,                                                 COL_RED),
        ("ICAM1 | Hirohama Kid. Soma",         -20.1,                                                 COL_RED),
        ("ICAM1 | Suhre NP-MS",                get_pav_z("Suhre2025_LCMS", "ICAM1", "rs5498", +1.0),  COL_RED),
        ("INHBC | Olink Plasma (inc. C)",      +81.4,                                                 COL_TEAL),
        ("INHBC | Yang Plasma Soma",           get_pav_z("Yang2025_Soma", "INHBC", "rs3741414", -1.0), COL_TEAL),
        ("INHBC | Western CSF Soma",           z_csf_inc,                                             COL_TEAL),
        ("INHBC | Hirohama Kid. Soma",         +11.45,                                                COL_NAVY),
        ("INHBC | Niu Ped. Neat MS",           get_pav_z("Niu2025_LCMS", "INHBC", "rs3741414", -1.0), COL_TEAL),
        ("INHBC | Suhre NP-MS",                z_ms_inc,                                              COL_TEAL),
        ("INHBC | Soremekun Afr. (P=0.01)",    z_afr_inc,                                             COL_TEAL),
        ("INHBC | Hartley Liver (P=0.01)",     z_liv_inc,                                             COL_NAVY),
        ("UMOD | Olink Plasma (EA=G)",        -102.6,                                                 COL_PURP),
        ("UMOD | Niu Ped. Neat MS",            get_pav_z("Niu2025_LCMS", "UMOD", "rs4293393", +1.0),  COL_PURP),
    ]
    yp = np.arange(len(pav_entries))[::-1]
    axD.axvline(0, color="#222222", lw=0.8)
    for yv, (lbl, raw_z, col) in zip(yp, pav_entries):
        disp_z = float(np.clip(raw_z, -25.0, 25.0))
        ztxt = f"{raw_z:+.1f}"
        axD.barh(yv, disp_z, height=0.62, color=col, alpha=0.85, edgecolor="#222222", lw=0.4)
        if abs(disp_z) >= 19.5:
            axD.text(disp_z * 0.5, yv, f"Z = {ztxt}", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#FFFFFF")
        else:
            axD.text(disp_z + (0.9 if disp_z > 0 else -0.9), yv, f"Z = {ztxt}",
                     ha="left" if disp_z > 0 else "right", va="center", fontsize=6.2, fontweight="bold", color="#111111")
    axD.axhline(9.5, color="#AAAAAA", ls="--", lw=0.8); axD.axhline(1.5, color="#AAAAAA", ls="--", lw=0.8)
    axD.set_yticks(yp); axD.set_yticklabels([e[0] for e in pav_entries], fontsize=6.4)
    axD.set_xlim(-28, 28)
    axD.set_xlabel(r"Allele-Aligned cis-pQTL Z-Statistic (capped $\pm 25$; INHBC = inc. C allele)")
    axD.set_title("Multi-Platform & Multi-Tissue PAV Audit\n(6 Strong + 2 Nominal INHBC vs. Discordant ICAM1)")
    axD.text(0.03, 0.24, "Tryptic caveats:\nICAM1 p.K469E: 1/24 ecto.\nINHBC p.R322Q: 1/6 mature\n(non-coding series: Fig. 4c)",
             transform=axD.transAxes, ha="left", va="bottom", fontsize=5.8,
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF5", ec="#D8C89B", lw=0.5))
    panel_label(axD, "d", x=-0.35, y=1.08)

    fig.savefig(os.path.join(OUT_DIR, "Fig2_MultiPlatform_MatchedCSF_PAV.png"), bbox_inches="tight")
    plt.close(fig)
    print("  Saved Fig2")


# ==============================================================================
# FIGURE 3: Clinical DKD-23 Calibration & Conditional-F Sensitivity MVMR3
# ==============================================================================
def fig3():
    df_res   = pd.read_csv(os.path.join(V13_DIR, "table_v13_proteome_2905_calibration_resource.csv"))
    dkd      = pd.read_csv(os.path.join(V12_DIR, "table_v12_dkd23_proteome_wide_percentiles.csv"))
    df_prog  = pd.read_csv(os.path.join(V13_DIR, "table_v13_mvmr_matched179_progression_2905.csv"))
    df_sub39 = pd.read_csv(os.path.join(V14_DIR, "table_v14_mvmr_equal_ivcount_39snp_subsampling.csv"))
    df_c20   = pd.read_csv(os.path.join(V14_DIR, "table_v14_t2d20_egfrcys_noCST3_sensitivity.csv"))
    df_t20   = pd.read_csv(os.path.join(V13_DIR, "table_v13_t2d20_integrated_closure.csv"))
    df_187   = pd.read_csv(os.path.join(V15_DIR, "table_v15_mvmr3_true_fullT2D_ldpruned_sensitivity.csv"))

    fig = plt.figure(figsize=(15.4, 9.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.05, 1.15], hspace=0.40, wspace=0.35)

    axA = fig.add_subplot(gs[0, 0])
    bg = df_res[(df_res["is_bg"] == True) & df_res["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain"])]
    ext_bg = bg["egfr_sf_b"].values
    p10_ext = float(np.percentile(ext_bg, 10))
    axA.hist(ext_bg, bins=np.linspace(-2.0, 1.0, 34), density=True, color="#CBD5E1", edgecolor="#FFFFFF", lw=0.4, alpha=0.85, label="Extracellular BG (n=1,602)")
    axA.axvline(p10_ext, color=COL_RED, ls="--", lw=1.1, label=f"Ext. p10 tail ({p10_ext:.2f})")
    axA.axvline(0, color="#444444", ls=":", lw=0.8)
    for _, r in dkd.sort_values("egfr_sf_b").iterrows():
        c = COL_RED if r["egfr_sf_b"] <= p10_ext else (COL_TEAL if r["egfr_sf_b"] > 0.1 else COL_SOL)
        axA.plot([r["egfr_sf_b"], r["egfr_sf_b"]], [0, 0.16], color=c, lw=1.2, alpha=0.85)
        axA.scatter([r["egfr_sf_b"]], [0.16], color=c, s=18, zorder=4)
    for gname, xv, tx, ty in [("TNFRSF1A", -1.538, -1.74, 0.90), ("CST3", -1.493, -1.58, 0.68),
                               ("WFDC2", -1.409, -1.32, 0.48), ("TNFRSF1B", -1.323, -1.02, 0.34),
                               ("GDF15", -1.203, -0.90, 0.85), ("HAVCR1", 0.134, 0.24, 0.78), ("UMOD", 0.353, 0.56, 0.54)]:
        col_t = COL_RED if xv <= p10_ext else (COL_TEAL if xv > 0.1 else COL_NAVY)
        axA.annotate(gname, xy=(xv, 0.17), xytext=(tx, ty), fontsize=7.0, fontweight="bold", color=col_t, ha="center",
                     arrowprops=dict(arrowstyle="-", color=col_t, lw=0.75, alpha=0.78))
    axA.set_xlim(-2.05, 0.95); axA.set_ylim(0, 1.28)
    axA.set_xlabel(r"0%-UKB eGFRcrea Reverse-MR $\beta$ (SD / ln-eGFR)")
    axA.set_ylabel("Background Density")
    axA.set_title("Clinical DKD-23 Calibration Against\n1,602-Protein Extracellular Background")
    axA.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.7)
    axA.text(0.03, 0.96, "DKD-23 eGFR FDR<0.05:\n14/23 (60.9%) vs 46.6% (P=0.21)\nExt. p10 tail: 5/23 (P=0.077)\nBMI enrichment: P = 0.047",
             transform=axA.transAxes, fontsize=6.6, va="top",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF8F5", ec="#E2B4A0", lw=0.6))
    panel_label(axA, "a", x=-0.14, y=1.08)

    axB = fig.add_subplot(gs[0, 1])
    m2_sig = df_prog["m2_t2d_fdr"] < 0.05; m3_sig = df_prog["m3_t2d_fdr"] < 0.05
    axB.scatter(df_prog.loc[~m2_sig & ~m3_sig, "m2_t2d_b"], df_prog.loc[~m2_sig & ~m3_sig, "m3_t2d_b"], s=7, color="#D1D5DB", alpha=0.45, edgecolors="none", rasterized=True, label="Null (n=2,532)")
    axB.scatter(df_prog.loc[m2_sig & ~m3_sig, "m2_t2d_b"], df_prog.loc[m2_sig & ~m3_sig, "m3_t2d_b"], s=14, color=COL_MEM, alpha=0.72, edgecolors="none", label="M2 only (n=353)")
    axB.scatter(df_prog.loc[m3_sig, "m2_t2d_b"], df_prog.loc[m3_sig, "m3_t2d_b"], s=28, color=COL_RED, alpha=0.95, edgecolors="#111111", lw=0.45, zorder=5, label="Primary 179 core (n=20)")
    axB.plot([-0.15, 0.16], [-0.15, 0.16], ls="--", lw=0.9, color="#444444")
    axB.axhline(0, ls=":", lw=0.7, color="#888888"); axB.axvline(0, ls=":", lw=0.7, color="#888888")
    p_idx = df_prog.set_index("protein")
    for g, tx, ty in [("PLXNB2", 0.105, 0.150), ("GCG", 0.068, 0.145), ("GDF15", 0.130, 0.095),
                      ("INHBC", 0.128, 0.042), ("CHAD", -0.095, -0.132), ("SOD3", -0.120, -0.092), ("HSD11B1", -0.115, -0.022)]:
        xv = p_idx.loc[g, "m2_t2d_b"]; yv = p_idx.loc[g, "m3_t2d_b"]
        axB.annotate(g, xy=(xv, yv), xytext=(tx, ty), fontsize=6.8, fontweight="bold", color=COL_NAVY, ha="center",
                     arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6))
    axB.set_xlim(-0.155, 0.168); axB.set_ylim(-0.155, 0.168)
    axB.set_xlabel(r"M2 (eGFR + T2D) $\beta_{\mathrm{T2D}}$ (SD / log-OR)")
    axB.set_ylabel(r"M3 (eGFR + T2D + BMI) $\beta_{\mathrm{T2D}}$ (SD / log-OR)")
    axB.set_title(r"Primary Common-179 MVMR Attenuation" + "\n" + r"(371 $\rightarrow$ 20 Core; F-Matched Sens. 187: 130 Hits)")
    axB.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)
    axB.text(0.97, 0.04, r"Median $|\beta_{\mathrm{T2D}}|$ drop: 44.8%" + "\n" + "F-matched sens. 187 (F=23.4/23.5):\n20/20 robust (INHBC FDR=0.0008)",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.24", fc="#F7F9FC", ec="#CCCCCC", lw=0.6))
    panel_label(axB, "b", x=-0.14, y=1.08)

    axC = fig.add_subplot(gs[1, 0])
    hi_f = df_sub39["sw_F_bmi"] >= 10.0; lo_f = ~hi_f
    n187_t2d = int((df_187["fullT2D_t2d_fdr"] < 0.05).sum())
    n187_bmi = int((df_187["fullT2D_bmi_fdr"] < 0.05).sum())
    axC.bar([0.0, 0.72], [469, 20], width=0.58, color=[COL_SOL, COL_RED], alpha=0.82, edgecolor="#222222", lw=0.6)
    axC.text(0.0, 480, "469", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axC.text(0.72, 31, "20", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axC.bar([1.95, 2.67], [n187_bmi, n187_t2d], width=0.58, color=[COL_SOL, COL_RED], alpha=0.82, edgecolor="#222222", lw=0.6)
    axC.text(1.95, n187_bmi + 11, str(n187_bmi), ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axC.text(2.67, n187_t2d + 11, str(n187_t2d), ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    data_b = [df_sub39.loc[hi_f, "n_bmi_fdr05"].values, df_sub39.loc[hi_f, "n_t2d_fdr05"].values,
              df_sub39.loc[lo_f, "n_bmi_fdr05"].values, df_sub39.loc[lo_f, "n_t2d_fdr05"].values]
    pos_b = [3.95, 4.67, 5.90, 6.62]; cols_b = [COL_SOL, COL_RED, COL_SOL, COL_RED]
    bp2 = axC.boxplot(data_b, positions=pos_b, widths=0.52, patch_artist=True, showfliers=False,
                      medianprops=dict(color="#111111", lw=1.5), whiskerprops=dict(color="#444444", lw=0.8), capprops=dict(color="#444444", lw=0.8))
    rng = np.random.default_rng(7)
    for p, vals, box, c in zip(pos_b, data_b, bp2["boxes"], cols_b):
        box.set_facecolor(c); box.set_alpha(0.55); box.set_edgecolor("#222222")
        axC.scatter(p + rng.uniform(-0.14, 0.14, size=len(vals)), vals, s=7, color=c, alpha=0.65, edgecolors="none")
        axC.text(p, float(np.max(vals)) + 12, f"med={np.median(vals):.0f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    for xv in [1.34, 3.31, 5.29]:
        axC.axvline(xv, color="#CCCCCC", ls="--", lw=0.7)
    axC.set_xticks([0.36, 2.31, 4.31, 6.26])
    axC.set_xticklabels(["Primary 179\n" + r"$F_{\mathrm{T2D}}$=12, $F_{\mathrm{BMI}}$=17" + "\n(23.5x hits)",
                         "F-Matched Sens. 187\n" + r"$F_{\mathrm{T2D}}$=23.4, $F_{\mathrm{BMI}}$=23.5" + "\n(3.8x hits)",
                         "39-SNP High-F\n" + r"$F_{\mathrm{BMI}}\approx 16$ (n=24)",
                         "39-SNP Low-F\n" + r"$F_{\mathrm{BMI}}\approx 5$ (n=26)"], fontsize=6.3)
    axC.set_ylabel("Proteome-Wide FDR < 0.05 Hits (of 2,905)")
    axC.set_ylim(-15, 560)
    axC.set_title("Instrument-Panel & Conditional-F Sensitivity\n(BMI:T2D Hit Ratio 23.5x -> 3.8x Across Panels)")
    axC.legend(handles=[Patch(facecolor=COL_SOL, alpha=0.78, edgecolor="#222222", label="BMI FDR<0.05"),
                        Patch(facecolor=COL_RED, alpha=0.78, edgecolor="#222222", label="T2D FDR<0.05")],
               loc="upper right", frameon=True, fontsize=6.6)
    panel_label(axC, "c", x=-0.14, y=1.08)

    sub_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.14, width_ratios=[1.05, 1.0])
    axD1 = fig.add_subplot(sub_gs[0]); axD2 = fig.add_subplot(sub_gs[1], sharey=axD1)
    m20 = df_t20.merge(df_c20[["protein", "egfrcys_noCST3_b"]], on="protein").merge(df_187[["protein", "fullT2D_t2d_b"]], on="protein")
    m20 = m20.sort_values("mvmr3_t2d_ivw_b", ascending=True).reset_index(drop=True)
    ypos = np.arange(len(m20))
    axD1.axvline(0, ls="--", lw=0.7, color="#666666")
    axD1.scatter(m20["mvmr3_t2d_ivw_b"], ypos, color=COL_RED, s=26, zorder=4, label="Primary 179 T2D")
    axD1.scatter(m20["fullT2D_t2d_b"], ypos, facecolors="none", edgecolors="#111111", s=34, lw=0.9, zorder=5, label="F-Matched Sens. 187")
    axD1.scatter(m20["mvmr3_bmi_b"], ypos, color=COL_SOL, marker="^", s=21, alpha=0.85, zorder=3, label="Primary 179 BMI")
    axD1.set_yticks(ypos); axD1.set_yticklabels(m20["protein"], fontsize=6.9)
    for tl in axD1.get_yticklabels():
        if tl.get_text() in ("INHBC", "SOD3", "GDF15"):
            tl.set_fontweight("bold"); tl.set_color(COL_RED if tl.get_text() == "INHBC" else COL_NAVY)
    axD1.set_xlim(-0.20, 0.17); axD1.set_ylim(-3.6, len(m20) - 0.3); axD1.set_xlabel(r"$\beta$ (T2D / BMI)", fontsize=7.8)
    axD1.set_title("20 Primary Core T2D\n179 vs. Sens. 187", fontsize=8.0, fontweight="bold")
    axD1.legend(loc="lower left", fontsize=5.7, frameon=True, framealpha=0.95, handletextpad=0.3, borderpad=0.22)
    axD2.axvline(0, ls="--", lw=0.7, color="#666666")
    axD2.scatter(m20["egfr_sf_b"], ypos, color=COL_TEAL, s=26, zorder=4, label="eGFRcrea (0% UKB)")
    axD2.scatter(m20["egfrcys_noCST3_b"], ypos, color=COL_PURP, marker="s", s=20, alpha=0.88, zorder=3, label="eGFRcys (~36% UKB)")
    plt.setp(axD2.get_yticklabels(), visible=False)
    axD2.set_xlim(-1.45, 0.45); axD2.set_ylim(-3.6, len(m20) - 0.3); axD2.set_xlabel(r"$\beta$ (eGFR, $r=0.883$)", fontsize=7.8)
    axD2.set_title("Renal-Function Sensitivity\ncrea vs. cys (-CST3)", fontsize=8.0, fontweight="bold")
    axD2.legend(loc="lower left", fontsize=5.7, frameon=True, framealpha=0.95, handletextpad=0.3, borderpad=0.22)
    for yv in ypos:
        axD1.axhline(yv, color="#F0F0F0", lw=0.5, zorder=0); axD2.axhline(yv, color="#F0F0F0", lw=0.5, zorder=0)
    panel_label(axD1, "d", x=-0.30, y=1.08)

    fig.savefig(os.path.join(OUT_DIR, "Fig3_DKD23_Calibration_and_MVMR3_Sensitivity.png"), bbox_inches="tight")
    plt.close(fig)
    print("  Saved Fig3")


# ==============================================================================
# FIGURE 4: Complete 288-Pair Forward cis-MR, 12q13.3 EUR-Only Coloc (Honest Urate H3=1.0!),
#           & 14-SNP Non-Coding 12q13.3 Locus Allelic Series
# ==============================================================================
def fig4():
    df_288  = pd.read_csv(os.path.join(V15_DIR, "table_v15_complete_288_forward_cismr_matrix.csv"))
    df_su16 = pd.read_csv(os.path.join(V16_DIR, "table_v16_12q13_susie_pairwise_coloc_matrix.csv"))
    df_mt16 = pd.read_csv(os.path.join(V16_DIR, "table_v16_12q13_multitrait_coloc_and_pleiotropy.csv")).set_index("tag")
    df_pr14 = pd.read_csv(os.path.join(V14_DIR, "table_v14_coloc_prior_sensitivity.csv"))
    df_cad  = pd.read_csv(os.path.join(V14_DIR, "table_v14_prereg_nikpay2015_cad_0ukb_gate.csv"))
    df_nc18 = pd.read_csv(os.path.join(V18_DIR, "table_v18_inhbc_noncoding_full_diagnostics.csv")).set_index("outcome")
    df_snp  = pd.read_csv(os.path.join(V16_DIR, "table_v16_inhbc_noncoding_multicis_mr_persnp.csv"))
    df_rver = pd.read_csv(os.path.join(V19_DIR, "table_v19_independent_R_cross_verification.csv")).set_index("item")

    fig = plt.figure(figsize=(15.4, 10.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.18, 1.12], hspace=0.40, wspace=0.38)

    axA = fig.add_subplot(gs[0, 0])
    ep_order = ["Winkler2022_nonDM_eGFR", "Stanzick2021_eGFRcrea", "Stanzick2021_eGFRcys",
                "Wuttke2019_eGFRcrea_noUKB", "Wuttke2019_BUN_noUKB", "Winkler2022_DM_eGFR",
                "Teumer2019_UACR_EA", "Teumer2019_UACR_DM", "Gorski2021_Rapid3",
                "FinnGen_T2D", "FinnGen_N14_CHRONKIDNEYDIS", "FinnGen_N14_RENFAIL",
                "FinnGen_DM_NEPHROPATHY_EXMORE", "FinnGen_N14_GLOMERULAR", "FinnGen_I9_CHD", "FinnGen_I9_HEARTFAIL"]
    ep_short = ["nonDM eGFR", "eGFRcrea", "eGFRcys", "0%UKB eGFR", "0%UKB BUN", "DM eGFR",
                "UACR", "DM UACR", "Rapid3", "FG T2D", "FG CKD", "FG RenFail", "FG DN", "FG Glom", "FG CHD", "FG HF"]
    g_order = df_288.groupby("gene")["mr_z"].apply(lambda s: np.nanmax(np.abs(s))).sort_values(ascending=False).index.tolist()
    mat = np.full((len(g_order), len(ep_order)), np.nan)
    fdr_s = np.full_like(mat, np.nan); fdr_g = np.full_like(mat, np.nan); h4_m = np.full_like(mat, np.nan)
    for _, r in df_288.iterrows():
        i = g_order.index(r["gene"]); j = ep_order.index(r["endpoint"])
        mat[i, j] = r["mr_z"]; fdr_s[i, j] = r["fdr_by_source"]; fdr_g[i, j] = r["fdr_global_288"]; h4_m[i, j] = r["PP_H4"]
    im = axA.imshow(np.clip(mat, -6, 6), cmap=plt.cm.RdBu_r, vmin=-6, vmax=6, aspect="auto")
    axA.axvline(8.5, color="#111111", lw=1.5)
    for i in range(len(g_order)):
        for j in range(len(ep_order)):
            tcol = "#FFFFFF" if abs(mat[i, j]) > 3.5 else "#111111"
            if fdr_s[i, j] < 0.05:
                if np.isfinite(h4_m[i, j]) and h4_m[i, j] >= 0.75:
                    axA.scatter([j], [i], marker="D", s=26, facecolors="none", edgecolors=tcol, lw=1.0, zorder=5)
                else:
                    axA.text(j, i, "*", ha="center", va="center", fontsize=8.5, fontweight="bold", color=tcol)
            elif fdr_g[i, j] < 0.05:
                axA.text(j, i, "+", ha="center", va="center", fontsize=7.8, fontweight="bold", color=tcol)
    axA.set_xticks(range(len(ep_order))); axA.set_xticklabels(ep_short, rotation=48, ha="right", fontsize=6.9)
    axA.set_yticks(range(len(g_order))); axA.set_yticklabels(g_order, fontsize=7.1)
    for tl in axA.get_yticklabels():
        if tl.get_text() in ("INHBC", "SOD3"):
            tl.set_fontweight("bold"); tl.set_color(COL_RED if tl.get_text() == "INHBC" else COL_SOL)
    cbar = fig.colorbar(im, ax=axA, fraction=0.030, pad=0.02)
    cbar.set_label("Wald Z (clipped ±6)", fontsize=7.4); cbar.ax.tick_params(labelsize=6.8)
    axA.set_title("Complete 288/288 Forward cis-MR Matrix\n(162 CKDGen | 126 Unfiltered FinnGen; 0 Missing)", fontsize=9.0)
    axA.text(0.0, -0.25, "* Source-family FDR<0.05  |  + Global-288 FDR<0.05 only (NFASC CHD)  |  Diamond = ABF PP.H4 >= 0.75",
             transform=axA.transAxes, fontsize=6.3, color="#333333")
    panel_label(axA, "a", x=-0.13, y=1.09)

    axB = fig.add_subplot(gs[0, 1])
    def get_susie(t2):
        sub = df_su16[(df_su16["trait1"] == "INHBC_Olink") & (df_su16["trait2"] == t2)]
        return float(sub.iloc[0]["susie_max_PP_H4"]) if len(sub) > 0 else np.nan
    def get_abf_pr14(ep):
        sub = df_pr14[(df_pr14["gene"] == "INHBC") & (df_pr14["endpoint"] == ep)]
        return float(sub.iloc[0]["H4_p12_1e5"]) if len(sub) > 0 else np.nan
    def get_z_288(ep):
        sub = df_288[(df_288["gene"] == "INHBC") & (df_288["endpoint"] == ep)]
        return float(sub.iloc[0]["mr_z"]) if len(sub) > 0 else np.nan

    r_cad = df_cad[df_cad["gene"] == "INHBC"].iloc[0]
    gout_p = df_snp[(df_snp["outcome"] == "Gout_MVP_0UKB") & (df_snp["is_primary_R322Q"] == True)].iloc[0]
    z_gout_inc = float(gout_p["wald_beta"]) / float(gout_p["wald_se"])
    r_su_csf  = float(df_rver.loc["coloc_susie_R_INHBC_CSF_Soma_maxH4", "r_independent"])
    r_su_hdl  = float(df_rver.loc["coloc_susie_R_HDL_1320k_maxH4", "r_independent"])
    r_su_gout = float(df_rver.loc["coloc_susie_R_Gout_MVP_0UKB_maxH4", "r_independent"])
    r_su_tg   = float(df_rver.loc["coloc_susie_R_TG_1320k_maxH4", "r_independent"])
    r_su_ndm  = float(df_rver.loc["coloc_susie_R_nonDM_eGFR_maxH4", "r_independent"])
    r_su_bun  = float(df_rver.loc["coloc_susie_R_BUN_0UKB_maxH4", "r_independent"])

    # HONEST primary Urate all-SNP PP.H4 = 0.000 (H3=1.0; unresolved under external 503-EUR LD!)
    b_rows = [
        ("INHBC CSF Soma (0% UKB, EUR)",    get_susie("INHBC_CSF_Soma"), float(df_mt16.loc["western_INHBC_15686", "PP_H4_p12_1e5"]),
         COL_TEAL, f"Z={df_mt16.loc['western_INHBC_15686','z_per_INHBC_inc_allele']:+.1f} (R SuSiE={r_su_csf:.3f})"),
        ("GLGC HDL-C (EUR 1.32M; +UKB)",    get_susie("HDL_1320k"),      float(df_mt16.loc["graham_HDL_1320k", "PP_H4_p12_1e5"]),
         COL_SOL,  f"Z={df_mt16.loc['graham_HDL_1320k','z_per_INHBC_inc_allele']:+.1f} (R SuSiE={r_su_hdl:.3f})"),
        ("MVP Gout (0% UKB, EUR 440k)",     get_susie("Gout_MVP_0UKB"),  np.nan,
         COL_SOL,  f"Z={z_gout_inc:+.1f} (R SuSiE={r_su_gout:.3f})"),
        ("GLGC TG (EUR 1.32M; +UKB)",       get_susie("TG_1320k"),       float(df_mt16.loc["graham_TG_1320k", "PP_H4_p12_1e5"]),
         COL_SOL,  f"Z={df_mt16.loc['graham_TG_1320k','z_per_INHBC_inc_allele']:+.1f} (R SuSiE={r_su_tg:.3f})"),
        ("Winkler nonDM-eGFR (+UKB)",       get_susie("nonDM_eGFR"),     get_abf_pr14("Winkler2022_nonDM_eGFR"),
         COL_RED,  f"Z={get_z_288('Winkler2022_nonDM_eGFR'):+.1f} (R SuSiE={r_su_ndm:.3f})"),
        ("Stanzick eGFRcys (+UKB)",         get_susie("eGFRcys"),        get_abf_pr14("Stanzick2021_eGFRcys"),
         COL_RED,  f"Z={get_z_288('Stanzick2021_eGFRcys'):+.1f}"),
        ("0%-UKB Wuttke eGFRcrea",          get_susie("eGFRcrea_0UKB"),  get_abf_pr14("Wuttke2019_eGFRcrea_noUKB"),
         COL_RED,  f"Z={get_z_288('Wuttke2019_eGFRcrea_noUKB'):+.1f}"),
        ("0%-UKB Wuttke BUN",               get_susie("BUN_0UKB"),       get_abf_pr14("Wuttke2019_BUN_noUKB"),
         COL_RED,  f"Z={get_z_288('Wuttke2019_BUN_noUKB'):+.1f} (R SuSiE={r_su_bun:.3f})"),
        ("Suhre INHBC MS (0% UKB)",         np.nan,                      float(df_mt16.loc["suhre_INHBC_ms", "PP_H4_p12_1e5"]),
         COL_TEAL, f"Z={df_mt16.loc['suhre_INHBC_ms','z_per_INHBC_inc_allele']:+.2f} (ABF={df_mt16.loc['suhre_INHBC_ms','PP_H4_p12_1e5']:.3f})"),
        ("Urate (EUR 677k; +UKB, Unres.)",  0.0,                         0.0,
         COL_MEM,  "All-SNP H3=1.0 (lead r²=0.994; unresolved)"),
        ("Suhre INHBE MS (0% UKB)",         np.nan,                      float(df_mt16.loc["suhre_INHBE_ms", "PP_H4_p12_1e5"]),
         "#6B7280", f"Z={df_mt16.loc['suhre_INHBE_ms','z_per_INHBC_inc_allele']:+.2f}, P=0.979 (Null in MS)"),
        ("Nikpay CAD (0% UKB, EUR)",        np.nan,                      float(r_cad["PP_H4"]),
         "#6B7280", f"Z={float(r_cad['mr_z']):+.2f}, P={float(r_cad['mr_p']):.3f} (Null)"),
    ]
    yb = np.arange(len(b_rows))[::-1]
    for yi, (lbl, su_v, abf_v, col, txt) in zip(yb, b_rows):
        if np.isfinite(su_v) and su_v > 0:
            axB.barh(yi, su_v, height=0.58, color=col, alpha=0.84, edgecolor="#222222", lw=0.45)
        if np.isfinite(abf_v):
            axB.scatter([abf_v], [yi], marker="D", s=26, color="#111111", facecolors="#FFFFFF" if (np.isfinite(su_v) and su_v > 0) else col, lw=1.1, zorder=6)
        x_end = max(su_v if np.isfinite(su_v) else 0.0, abf_v if np.isfinite(abf_v) else 0.0)
        axB.text(x_end + 0.04, yi, txt, va="center", ha="left", fontsize=5.8, color="#111111")
    axB.axvline(0.75, ls="--", lw=0.9, color="#444444")
    axB.axhline(2.5, ls=":", lw=0.9, color="#888888")
    axB.set_yticks(yb); axB.set_yticklabels([x[0] for x in b_rows], fontsize=6.4)
    axB.set_xlim(0, 2.18); axB.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axB.set_xlabel("PP.H4 with Plasma INHBC (Bars: 503-EUR SuSiE; Diamonds: ABF)")
    axB.set_title("12q13.3 EUR-Only Multi-Trait Colocalization\n(Lipid/Gout Primary; Urate H3=1.0 Unresolved)", fontsize=8.3)
    axB.legend(handles=[Patch(facecolor=COL_SOL, alpha=0.84, edgecolor="#222222", label="503-EUR SuSiE (Bar)"),
                        Line2D([0], [0], marker="D", color="#111111", mfc="#FFFFFF", lw=0, ms=5, label="Wakefield ABF (Diamond)")],
               loc="lower right", fontsize=5.8, frameon=True)
    panel_label(axB, "b", x=-0.34, y=1.09)

    axC = fig.add_subplot(gs[1, 0])
    c_order = [
        ("INHBC_CSF_Soma",  "CSF INHBC (Affinity Check)",    COL_TEAL),
        ("TG_1320k",        "GLGC TG (EUR 1.32M; +UKB)",     COL_SOL),
        ("HDL_1320k",       "GLGC HDL-C (EUR 1.32M; +UKB)",  COL_SOL),
        ("Urate_677k",      "Serum Urate (EUR 677k; +UKB)",  COL_SOL),
        ("Gout_MVP_0UKB",   "MVP Gout (0% UKB, EUR 440k)",   COL_SOL),
        ("eGFRcys",         "Stanzick eGFRcys (+UKB)",       COL_RED),
        ("BUN_0UKB",        "0%-UKB Wuttke BUN",             COL_RED),
        ("nonDM_eGFR",      "Winkler nonDM-eGFR (+UKB)",     COL_MEM),
        ("eGFRcrea_0UKB",   "0%-UKB Wuttke eGFRcrea",        COL_MEM),
        ("WHRadjBMI_342k",  "WHRadjBMI (+UKB, spec. check)", COL_SLAT),
        ("INHBE_MS_0UKB",   "INHBE MS (0% UKB, n=3 SNPs)",   COL_SLAT),
        ("CAD_Nikpay_0UKB", "Nikpay CAD (0% UKB, spec.)",    COL_SLAT),
    ]
    yc = np.arange(len(c_order))[::-1]
    z_bonf = stats.norm.isf(0.05 / 22.0)
    axC.axvspan(-1.96, 1.96, color="#E5E7EB", alpha=0.55)
    axC.axvline(-z_bonf, color=COL_RED, ls=":", lw=0.8); axC.axvline(z_bonf, color=COL_RED, ls=":", lw=0.8)
    axC.axvline(0, color="#222222", lw=0.8)
    axC.axhline(10.5, color="#222222", ls="--", lw=0.9); axC.axhline(2.5, color="#888888", ls="--", lw=0.8)
    for yi, (key, lbl, col) in zip(yc, c_order):
        r = df_nc18.loc[key]
        z_nc = float(r["b_noncoding_RE"]) / float(r["se_noncoding_RE"])
        ss = str(r["same_sign"]); pval = float(r["p_noncoding_RE"]); i2 = float(r["I2_pct"])
        pbonf = float(r["p_bonf_11"]) if pd.notna(r["p_bonf_11"]) else np.nan
        is_b = pd.notna(pbonf) and pbonf < 0.05
        axC.barh(yi, z_nc, height=0.58, color=col, alpha=0.86 if (is_b or key == "INHBC_CSF_Soma") else 0.72, edgecolor="#222222", lw=0.45)
        if key == "INHBC_CSF_Soma":
            note = f"{ss} (P={pval:.1e}; I²={i2:.0f}%)"
        elif is_b:
            pstr = f"{pbonf:.1e}" if pbonf < 0.001 else f"{pbonf:.3f}"
            note = f"{ss} (Bonf P={pstr}; I²={i2:.0f}%)"
        elif pd.notna(r["fdr_11"]) and float(r["fdr_11"]) < 0.05:
            note = f"{ss} (FDR={float(r['fdr_11']):.3f}; I²={i2:.0f}%)"
        else:
            note = f"{ss} (P={pval:.3f}, null; I²={i2:.0f}%)"
        axC.text((z_nc + 0.30) if z_nc >= 0 else 0.30, yi, note, ha="left", va="center", fontsize=5.8,
                 fontweight="bold" if (is_b or key == "INHBC_CSF_Soma") else "normal", color="#111111")
    axC.set_yticks(yc); axC.set_yticklabels([x[1] for x in c_order], fontsize=6.5)
    axC.set_xlim(-6.2, 16.0)
    axC.set_xlabel(r"Non-Coding LD-Aware IVW-RE Z (Excl. p.R322Q; max $r^2=0.009$; Bonf. $|Z|=2.84$)")
    axC.set_title("14-SNP Non-Coding 12q13.3 Locus Allelic Series (11 Outcomes)\n(Locus-Level Assoc.: Lipids/Urate/Gout > Renal; I² & Egger Audited)", fontsize=8.0)
    panel_label(axC, "c", x=-0.27, y=1.08)

    subD = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.34)
    for idx_d, (out_key, ttl_d, ylab_d, col_d) in enumerate([
        ("eGFRcys", "Dose-Response: eGFRcys\n(9/10; I²=0%; Egger P=0.76)", r"Outcome $\beta_{\mathrm{eGFRcys}}$", COL_RED),
        ("Gout_MVP_0UKB", "Dose-Response: 0%-UKB MVP Gout\n(12/14; I²=33%; Egger P=0.004)", r"Outcome $\beta_{\mathrm{Gout}}$ (log-OR)", COL_SOL),
    ]):
        axD = fig.add_subplot(subD[idx_d])
        sub = df_snp[df_snp["outcome"] == out_key].copy()
        sgn = np.where(sub["bx_olink"] < 0, -1.0, 1.0)
        bx = sub["bx_olink"].values * sgn; by = sub["by_out"].values * sgn
        sey = sub["wald_se"].values * np.abs(sub["bx_olink"].values)
        is_p = sub["is_primary_R322Q"].values.astype(bool)
        axD.axhline(0, ls=":", lw=0.7, color="#888888")
        axD.errorbar(bx[~is_p], by[~is_p], yerr=1.96 * sey[~is_p], fmt="o", color=col_d, ecolor=col_d,
                     alpha=0.80, ms=4.5, elinewidth=0.9, capsize=2, label=f"Non-coding (n={np.sum(~is_p)})", zorder=4)
        axD.errorbar(bx[is_p], by[is_p], yerr=1.96 * sey[is_p], fmt="D", color="#111111", mfc="#FFD700",
                     ecolor="#111111", ms=6.2, elinewidth=1.2, capsize=2.5, label="Excluded p.R322Q", zorder=6)
        r_sum = df_nc18.loc[out_key]
        xx = np.linspace(0, 0.56, 50)
        axD.plot(xx, float(r_sum["b_noncoding_RE"]) * xx, color=col_d, lw=1.8, label=f"Non-coding ({r_sum['b_noncoding_RE']:+.4f})")
        b_p = float(sub[is_p]["wald_beta"].iloc[0])
        axD.plot(xx, b_p * xx, color="#222222", ls="--", lw=1.1, label=f"Primary ({b_p:+.4f})")
        axD.set_xlim(0, 0.56)
        axD.set_xlabel(r"Plasma INHBC $\beta$ (SD, inc. allele)", fontsize=7.5)
        axD.set_ylabel(ylab_d, fontsize=7.5)
        axD.set_title(ttl_d, fontsize=7.6, fontweight="bold")
        axD.legend(loc="lower left" if out_key == "eGFRcys" else "upper left", fontsize=5.6, frameon=True, framealpha=0.93)
        if idx_d == 0:
            panel_label(axD, "d", x=-0.34, y=1.08)

    fig.savefig(os.path.join(OUT_DIR, "Fig4_Forward288_12q13_INHBC_Locus.png"), bbox_inches="tight")
    plt.close(fig)
    print("  Saved Fig4")


if __name__ == "__main__":
    print("=== Rendering v19.0 Frozen Pre-Submission Lock Figure Suite (4 Main + 1 Supp, 300 DPI) ===")
    fig1(); fig2(); fig3(); fig4()
    shutil.copy2(os.path.join(BASE, "04_figures", "Paper1_v17_CommsBio_Focused", "FigS1_Human_Kidney_ActivinC_Receptor_Hypothesis.png"),
                 os.path.join(OUT_DIR, "FigS1_Human_Kidney_ActivinC_Receptor_Hypothesis.png"))
    print("  Copied FigS1")
    print(f"=== All 5 v19.0 Figures Saved -> {OUT_DIR} ===")
