"""
Paper 1 (v19.0 Frozen Lock) — Scientific Figure Craft Edition
=============================================================
Redesigns all 4 Main Figures + 1 Supplementary Figure strictly following the
`scientific-figure-craft` skill for Nature Portfolio / Communications Biology:
  - True Nature double-column width: 7.20 in (183 mm), 600 DPI PNG + vector PDF
  - Arial typography (pdf.fonttype=42, ps.fonttype=42, svg.fonttype="none")
  - Restrained muted journal palette (Steel Blue, Brick Red, Sage Teal, Ochre, Plum, Charcoal/Gray)
  - Zero AI-scripted dashboard tells (no verbose bold subplot titles, no boxed summary paragraphs,
    no raw code identifiers, underscores, pipes, or ASCII arrows)
  - Diversified publication idioms: raincloud plots, forest plots, paired dumbbells,
    Cleveland lollipops, aligned dot-strips, KDE+rug, clean diverging heatmaps, and dose-response scatters
  - Dual deliverables: assembled 600 DPI PNG + vector PDF AND standalone per-panel SVG/PDF vectors
    in `panels_vector/` for optional Inkscape / Illustrator manual polish.

Preserves original `04_figures/Paper1_v19_Frozen_Lock/` 100% untouched for side-by-side comparison.
Writes strictly to: `04_figures/Paper1_v19_Crafted/`
"""
import os, json, warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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

OUT_DIR = os.path.join(BASE, "04_figures", "Paper1_v19_Crafted")
VEC_DIR = os.path.join(OUT_DIR, "panels_vector")
os.makedirs(VEC_DIR, exist_ok=True)

# ------------------------------------------------------------------------------
# Nature / Communications Biology Clean rcParams (Arial, TrueType/Editable SVG)
# ------------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.unicode_minus": False,
    "font.size": 6.8,
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.0,
    "axes.titleweight": "normal",
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.72,
    "axes.edgecolor": "#222222",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.70,
    "ytick.major.width": 0.70,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 300,
    "savefig.dpi": 600,
})

# Restrained Muted Scientific Palette (from scientific-figure-craft recipes)
C_CHAR  = "#222222"   # Charcoal
C_GRAY  = "#767676"   # Mid-Gray
C_LGRAY = "#C8CDD2"   # Light-Gray
C_BLUE  = "#2B5C8F"   # Steel Blue
C_RED   = "#B83A2D"   # Brick Red
C_TEAL  = "#2A7B6F"   # Sage Teal
C_OCHRE = "#C57B27"   # Muted Ochre
C_PLUM  = "#6B4C8A"   # Muted Plum


def panel_tag(ax, letter, x=-0.16, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="top", ha="left", color=C_CHAR)


def save_composite(fig, stem):
    png_p = os.path.join(OUT_DIR, f"{stem}.png")
    pdf_p = os.path.join(OUT_DIR, f"{stem}.pdf")
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"  [Composite] {stem}.png (600 DPI) + .pdf")


def export_standalone(draw_fn, figsize, stem, *args, **kwargs):
    fig = plt.figure(figsize=figsize, facecolor="white")
    draw_fn(fig, *args, **kwargs)
    fig.savefig(os.path.join(VEC_DIR, f"{stem}.svg"), bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(os.path.join(VEC_DIR, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def draw_raincloud(ax, groups, positions, colors, y_grid=None, width=0.34, seed=42):
    """Authentic publication raincloud: right half-KDE + left jittered strip + median/IQR."""
    rng = np.random.default_rng(seed)
    for pos, vals, col in zip(positions, groups, colors):
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        # Clip extreme display tails gently for clean KDE envelope
        lo, hi = np.percentile(vals, [0.3, 99.7])
        grid = np.linspace(lo, hi, 180) if y_grid is None else y_grid
        kde = stats.gaussian_kde(vals, bw_method="scott")
        dens = kde(grid)
        dens = dens / max(dens.max(), 1e-9) * width

        # Right half-violin
        ax.fill_betweenx(grid, pos + 0.03, pos + 0.03 + dens,
                         facecolor=col, alpha=0.28, edgecolor="none", zorder=2)
        ax.plot(pos + 0.03 + dens, grid, color=col, lw=0.85, alpha=0.90, zorder=3)

        # Left jittered individual points (subsampled slightly only if huge? Keep all, rasterized!)
        jx = pos - 0.05 - rng.uniform(0.01, 0.24, size=len(vals))
        ax.scatter(jx, vals, s=2.2, color=col, alpha=0.24, edgecolors="none", rasterized=True, zorder=1)

        # Crisp IQR bar + white-centered median dot right on axis spine
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([pos, pos], [q25, q75], color=C_CHAR, lw=1.7, solid_capstyle="round", zorder=4)
        ax.scatter([pos], [med], s=18, facecolor="white", edgecolor=C_CHAR, lw=1.1, zorder=5)


def format_p(p):
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return rf"$P = {mant:.1f}\times 10^{{{exp}}}$"
    return rf"$P = {p:.3f}$"


# ==============================================================================
# FIGURE 1: Compartmental Gradient, Molecular/Tissue Proxies, Family CV & OOS
# ==============================================================================
def load_fig1_data():
    df_m    = pd.read_csv(os.path.join(V18_DIR, "table_v18_alphafold_model_proxies_master.csv"))
    df_val  = pd.read_csv(os.path.join(V18_DIR, "table_v18_model_proxies_cv_oos_ceiling.csv")).set_index("model")
    df_cf   = pd.read_csv(os.path.join(V18_DIR, "table_v18_m6_coefficients_clustered_logSE.csv")).set_index("predictor")
    df_sens = pd.read_csv(os.path.join(V18_DIR, "table_v18_confounding_sensitivities_727.csv")).set_index("sensitivity")
    df_t3d  = pd.read_csv(os.path.join(V18_DIR, "table_v18_sub65_charge_tost_exploratory.csv"))
    df_org  = pd.read_csv(os.path.join(V17_DIR, "table_v17_gtex_organ_summary.csv"))
    df_t1d  = pd.read_csv(os.path.join(V15_DIR, "table_v15_pi_tost_and_kw_audit.csv"))
    s_dr    = json.load(open(os.path.join(V18_DIR, "summary_v18_nested_cv_and_oos_dr.json"), encoding="utf-8"))
    return dict(df_m=df_m, df_val=df_val, df_cf=df_cf, df_sens=df_sens,
                df_t3d=df_t3d, df_org=df_org, df_t1d=df_t1d, s_dr=s_dr)


def fig1_panel_a(ax, d, show_tag=True):
    df_m = d["df_m"]
    bg  = df_m[(df_m["is_bg"] == True) & df_m["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"])]
    sol = bg[bg["bio_class"] == "Soluble_Secreted"]
    mem = bg[bg["bio_class"] == "Membrane_Ectodomain"]
    inr = bg[bg["bio_class"] == "Intracellular"]

    groups = [sol["egfr_sf_b"].values, mem["egfr_sf_b"].values, inr["egfr_sf_b"].values]
    cols   = [C_BLUE, C_OCHRE, C_GRAY]
    ax.axhline(0, ls="--", lw=0.65, color=C_GRAY, zorder=0)
    draw_raincloud(ax, groups, [0, 1, 2], cols, width=0.33, seed=19)

    for pos, g in zip([0, 1, 2], groups):
        med = float(np.median(g))
        ax.text(pos + (0.14 if pos == 2 else 0.10), med + (0.16 if pos == 2 else -0.15),
                f"{med:+.2f}", ha="left", va="center", fontsize=6.0, color=C_CHAR)

    labels = [
        f"Soluble\n(n = {len(sol):,}; 46.7%)",
        f"Membrane\n(n = {len(mem):,}; 46.5%)",
        f"Intracellular\n(n = {len(inr):,}; 11.9%)",
    ]
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labels, fontsize=6.0)
    ax.set_xlim(-0.48, 2.52); ax.set_ylim(-2.05, 1.25)
    ax.set_ylabel(r"eGFRcrea reverse-MR $\beta$ (SD / ln-eGFR)")
    ax.text(0.03, 0.96, r"Kruskal–Wallis $P = 3.2\times 10^{-95}$",
            transform=ax.transAxes, fontsize=6.0, va="top", color=C_CHAR)
    ax.text(0.03, 0.88, r"BUN mirror $r = -0.82$; trans-only $r = 0.9999$",
            transform=ax.transAxes, fontsize=5.6, va="top", color=C_GRAY)
    if show_tag:
        panel_tag(ax, "a", x=-0.22, y=1.07)


def fig1_panel_b(fig, gs_slot, d, show_tag=True):
    df_cf, df_sens = d["df_cf"], d["df_sens"]
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, width_ratios=[1.25, 1.0], wspace=0.18)
    ax1 = fig.add_subplot(sub[0])
    ax2 = fig.add_subplot(sub[1])

    items = [
        ("log10_rh_eff",                r"Hydrodynamic radius ($R_h$)", C_BLUE),
        ("nglyc_sasa_dens",             "N-glycosylation density",      C_BLUE),
        ("gtex_liver_log2tpm",          "Liver expression",             C_BLUE),
        ("af_surf_q_density_per1000A2", "Naked surface charge",         C_GRAY),
        ("af_asphericity",              "Shape asphericity",            C_GRAY),
        ("af_idr50_frac",               "Low-pLDDT (<50) fraction",     C_RED),
        ("gtex_adipose_log2tpm",        "Adipose / stromal expr.",      C_RED),
    ]
    y = np.arange(len(items))[::-1]
    ax1.axvline(0, color=C_GRAY, lw=0.65, ls="--", zorder=0)
    for yi, (pk, plbl, col) in zip(y, items):
        r = df_cf.loc[pk]
        bv, sv, pcl = float(r["beta_std"]), float(r["se_std_wls"]), float(r["p_fam_cluster"])
        sig = pcl < 0.05
        ax1.plot([bv - 1.96 * sv, bv + 1.96 * sv], [yi, yi], color=col, lw=1.15 if sig else 0.85, zorder=2)
        ax1.scatter([bv], [yi], s=22 if sig else 18,
                    facecolor=col if sig else "white", edgecolor=col, lw=1.0, zorder=4)
        ptxt = format_p(pcl)
        if pk == "gtex_adipose_log2tpm":
            ax1.text(0.015, yi, ptxt, va="center", ha="left", fontsize=5.3, color=C_CHAR)
        elif bv >= 0:
            ax1.text(bv + 1.96 * sv + 0.012, yi, ptxt, va="center", ha="left", fontsize=5.3,
                     color=C_CHAR if sig else C_GRAY)
        else:
            ax1.text(bv - 1.96 * sv - 0.012, yi, ptxt, va="center", ha="right", fontsize=5.3,
                     color=C_CHAR if sig else C_GRAY)
    ax1.set_yticks(y); ax1.set_yticklabels([x[1] for x in items], fontsize=5.9)
    ax1.set_xlim(-0.34, 0.36); ax1.set_ylim(-0.6, len(items) - 0.4)
    ax1.set_xlabel(r"Standardized WLS $\beta$ (95% CI)")
    ax1.text(0.0, 1.03, "Model M6 (n = 727)", transform=ax1.transAxes, fontsize=6.2, color=C_GRAY)
    if show_tag:
        panel_tag(ax1, "b", x=-0.56, y=1.08)

    s_cols = ["Primary_eGFRcrea_Clean727", "BUN_0UKB_Clean727", "MVMR3_Adj_eGFR_Clean727", "SignalPeptide_Only_eGFR"]
    s_lbls = ["eGFR", "−BUN", "MVMR3", "SP-only"]
    p_keys = [x[0] for x in items]
    t_mat = np.zeros((len(p_keys), len(s_cols)))
    for i, pk in enumerate(p_keys):
        for j, sk in enumerate(s_cols):
            tv = float(df_sens.loc[sk, f"{pk}_t"])
            t_mat[i, j] = -tv if sk == "BUN_0UKB_Clean727" else tv

    im = ax2.imshow(np.clip(t_mat, -6, 6), cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
    # Crisp white cell grid
    ax2.set_xticks(np.arange(len(s_cols) + 1) - 0.5, minor=True)
    ax2.set_yticks(np.arange(len(p_keys) + 1) - 0.5, minor=True)
    ax2.grid(which="minor", color="white", linestyle="-", linewidth=0.9)
    ax2.tick_params(which="minor", bottom=False, left=False)
    for sp in ax2.spines.values():
        sp.set_visible(False)

    for i in range(len(p_keys)):
        for j in range(len(s_cols)):
            v = t_mat[i, j]
            ax2.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=5.6,
                     fontweight="bold" if abs(v) >= 1.96 else "normal",
                     color="white" if abs(v) > 3.2 else C_CHAR)
    ax2.set_xticks(range(len(s_cols))); ax2.set_xticklabels(s_lbls, fontsize=5.7, rotation=28, ha="right")
    ax2.set_yticks(range(len(p_keys))); ax2.set_yticklabels([])
    ax2.tick_params(axis="y", length=0)
    ax2.text(0.0, 1.03, "Sensitivity (aligned t)", transform=ax2.transAxes, fontsize=6.2, color=C_GRAY)
    cb = fig.colorbar(im, ax=ax2, fraction=0.055, pad=0.04, shrink=0.82)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=5.4, width=0.5, length=2)
    cb.set_ticks([-6, -3, 0, 3, 6])


def fig1_panel_c(fig, gs_slot, d, show_tag=True):
    df_val, s_dr = d["df_val"], d["s_dr"]
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, width_ratios=[1.22, 1.0], wspace=0.58)
    ax1 = fig.add_subplot(sub[0])
    ax2 = fig.add_subplot(sub[1])

    # Left: Paired Dumbbell (Random 10x10 CV vs Family-Grouped CV)
    m_pick = [
        ("M0_1D_Monomer_MW",              "Monomer MW"),
        ("M1_1D_Oligomer_MW",             "Oligomer MW"),
        ("M4_3D_Geom_Rh_Asph_IDR",        "AF geometry"),
        ("M5_3D_Geom_SASA_Charge_NGlyc",  "+ N-glyc. & Q"),
        ("M6_Full_3D_NGlyc_GTEx_Origin",  "+ Tissue (M6)"),
        ("M7_OligoMW_3D_NGlyc_GTEx_Full", "Full (M7)"),
    ]
    y = np.arange(len(m_pick))[::-1]
    for yi, (k, lbl) in zip(y, m_pick):
        r_ran = float(df_val.loc[k, "cv10x10_r2_mean"]) * 100.0
        r_fam = float(df_val.loc[k, "fam_group_cv_r2"]) * 100.0
        ax1.plot([0, max(r_ran, r_fam)], [yi, yi], color="#ECEFF1", lw=1.0, zorder=0)
        ax1.plot([r_fam, r_ran], [yi, yi], color=C_CHAR, lw=1.1, zorder=2)
        ax1.scatter([r_fam], [yi], s=20, facecolor=C_TEAL, edgecolor=C_TEAL, lw=0.8, zorder=4)
        ax1.scatter([r_ran], [yi], s=20, facecolor="white", edgecolor=C_BLUE, lw=1.05, zorder=5)
        ax1.text(max(r_ran, r_fam) + 1.55, yi, f"{r_fam:.1f} / {r_ran:.1f}%", va="center", ha="left",
                 fontsize=5.0, color=C_CHAR)
    ax1.set_yticks(y); ax1.set_yticklabels([x[1] for x in m_pick], fontsize=5.8)
    ax1.set_xlim(0, 23.0); ax1.set_ylim(-0.6, len(m_pick) + 0.15)
    ax1.set_xticks([0, 5, 10, 15, 20])
    ax1.set_xlabel(r"Cross-validated WLS $R^2$ (%)")
    ax1.legend(handles=[
        Line2D([0], [0], marker="o", color="none", mfc=C_TEAL, mec=C_TEAL, ms=3.5, label="Family CV"),
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=C_BLUE, mew=1.0, ms=3.5, label="10×10 CV"),
    ], loc="upper left", bbox_to_anchor=(0.01, 1.01), ncol=2, fontsize=4.7, handletextpad=0.1, columnspacing=0.45, borderaxespad=0.05)
    ax1.text(0.0, 1.03, "Internal CV (nested 10.1%)", transform=ax1.transAxes, fontsize=5.9, color=C_GRAY)
    if show_tag:
        panel_tag(ax1, "c", x=-0.42, y=1.09)

    # Right: Disjoint-Protein OOS Lollipop vs Cross-Platform Benchmarks
    oos_mods = ["M0_1D_Monomer_MW", "M1_1D_Oligomer_MW", "M4_3D_Geom_Rh_Asph_IDR",
                "M6_Full_3D_NGlyc_GTEx_Origin", "M7_OligoMW_3D_NGlyc_GTEx_Full"]
    oos_lbls = ["M0", "M1", "M4", "M6", "M7"]
    x = np.arange(len(oos_mods))
    ry = [float(df_val.loc[k, "yang_disjoint_r"]) for k in oos_mods]
    py = [float(df_val.loc[k, "yang_disjoint_p"]) for k in oos_mods]
    rs = [float(df_val.loc[k, "suhre_disjoint_r"]) for k in oos_mods]
    ps = [float(df_val.loc[k, "suhre_disjoint_p"]) for k in oos_mods]

    ax2.axhline(s_dr["yang_empirical_ceiling_r"], color=C_BLUE, ls="--", lw=0.75, alpha=0.8)
    ax2.axhline(s_dr["suhre_empirical_ceiling_r"], color=C_TEAL, ls=":", lw=0.9, alpha=0.9)
    ax2.text(4.42, s_dr["yang_empirical_ceiling_r"] + 0.008, f"Yang bench. ({s_dr['yang_empirical_ceiling_r']:.2f})",
             ha="right", fontsize=5.0, color=C_BLUE)
    ax2.text(4.42, s_dr["suhre_empirical_ceiling_r"] - 0.025, f"Suhre bench. ({s_dr['suhre_empirical_ceiling_r']:.2f})",
             ha="right", fontsize=5.0, color=C_TEAL)

    off = 0.14
    for xi, r1, p1, r2, p2 in zip(x, ry, py, rs, ps):
        ax2.plot([xi - off, xi - off], [0, r1], color=C_BLUE, lw=0.95, alpha=0.75)
        ax2.scatter([xi - off], [r1], s=21, facecolor=C_BLUE if p1 < 0.05 else "white",
                    edgecolor=C_BLUE, lw=1.0, zorder=4)
        ax2.plot([xi + off, xi + off], [0, r2], color=C_TEAL, lw=0.95, alpha=0.75)
        ax2.scatter([xi + off], [r2], s=19, marker="D", facecolor=C_TEAL if p2 < 0.05 else "white",
                    edgecolor=C_TEAL, lw=1.0, zorder=4)
    ax2.set_xticks(x); ax2.set_xticklabels(oos_lbls, fontsize=5.8)
    ax2.set_xlim(-0.55, 4.55); ax2.set_ylim(0, 0.465)
    ax2.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax2.set_ylabel("Disjoint-protein OOS r")
    ax2.text(0.0, 1.03, "External OOS (filled: P < 0.05)", transform=ax2.transAxes, fontsize=5.7, color=C_GRAY)
    ax2.legend(handles=[
        Line2D([0], [0], marker="o", color="none", mfc=C_BLUE, mec=C_BLUE, ms=4.0, label="Yang (n = 196)"),
        Line2D([0], [0], marker="D", color="none", mfc=C_TEAL, mec=C_TEAL, ms=3.6, label="Suhre (n = 247)"),
    ], loc="upper left", fontsize=5.2, handletextpad=0.25, borderaxespad=0.15)


def fig1_panel_d(fig, gs_slot, d, show_tag=True):
    df_t3d, df_t1d, df_org = d["df_t3d"], d["df_t1d"], d["df_org"]
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, width_ratios=[0.95, 1.15], wspace=0.72)
    ax1 = fig.add_subplot(sub[0])
    ax2 = fig.add_subplot(sub[1])

    # Left: Equivalence Forest Plot
    r1d = df_t1d[df_t1d["delta"] == 0.10].iloc[0]
    rsn = df_t3d[(df_t3d["metric"] == "3D_SASA_NetCharge_NegVsPos_CleanSub65") & (df_t3d["delta"] == 0.10)].iloc[0]
    rtr = df_t3d[(df_t3d["metric"] == "3D_SASA_Density_T1vsT3_CleanSub65") & (df_t3d["delta"] == 0.10)].iloc[0]
    items = [
        ("Sequence pI\n(<6 vs. >8)",   float(r1d["diff"]), float(r1d["ci90_lo"]), float(r1d["ci90_hi"]), float(r1d["tost_p"])),
        ("SASA net Q\n(<0 vs. >0)",    float(rsn["diff"]), float(rsn["ci90_lo"]), float(rsn["ci90_hi"]), float(rsn["tost_p"])),
        ("SASA Q dens.\n(T1 vs. T3)",  float(rtr["diff"]), float(rtr["ci90_lo"]), float(rtr["ci90_hi"]), float(rtr["tost_p"])),
    ]
    yt = np.arange(len(items))[::-1]
    ax1.axvspan(-0.12, 0.12, color=C_TEAL, alpha=0.09, zorder=0)
    ax1.axvspan(-0.10, 0.10, color=C_TEAL, alpha=0.17, zorder=0)
    ax1.axvline(0, color=C_GRAY, ls=":", lw=0.7)
    for yi, (lbl, dv, lo, hi, tp) in zip(yt, items):
        sig = tp < 0.05
        ax1.plot([lo, hi], [yi, yi], color=C_BLUE, lw=1.3, zorder=3)
        ax1.scatter([dv], [yi], s=22, facecolor=C_BLUE if sig else "white", edgecolor=C_BLUE, lw=1.0, zorder=4)
        ax1.text(0.0, yi - 0.28, rf"$P_{{\pm 0.10}} = {tp:.3f}$", ha="center", va="top",
                 fontsize=5.3, color=C_CHAR if sig else C_GRAY)
    ax1.set_yticks(yt); ax1.set_yticklabels([x[0] for x in items], fontsize=5.7)
    ax1.set_xlim(-0.18, 0.18); ax1.set_ylim(-0.62, 2.55)
    ax1.set_xticks([-0.10, 0.0, 0.10])
    ax1.set_xlabel(r"Anionic $-$ cationic $\beta$ (90% CI)")
    ax1.text(0.0, 1.03, "Sub-65 kDa charge (n = 533)", transform=ax1.transAxes, fontsize=5.8, color=C_GRAY)
    if show_tag:
        panel_tag(ax1, "d", x=-0.46, y=1.09)

    # Right: Cleveland Lollipop for GTEx Organs
    org_s = df_org.sort_values("med_egfr_b", ascending=True).reset_index(drop=True)
    yo = np.arange(len(org_s))
    ax2.axvline(0, color=C_CHAR, lw=0.7)
    org_rename = {
        "GI_Pancreas": "GI / pancreas", "Vascular": "Vascular", "Adipose": "Adipose",
        "Brain_Neural": "Brain / neural", "Other_Tissue": "Other tissue",
        "Blood_Immune": "Blood / immune", "Liver": "Liver", "Ubiquitous": "Ubiquitous",
    }
    ylbls = []
    for yi, r in zip(yo, org_s.itertuples()):
        col = C_RED if r.organ == "Liver" else C_BLUE
        ax2.plot([0, r.med_egfr_b], [yi, yi], color=col, lw=1.15, alpha=0.85, zorder=2)
        ax2.scatter([r.med_egfr_b], [yi], s=21, facecolor=col, edgecolor=col, zorder=4)
        ax2.text(r.med_egfr_b - 0.048, yi, f"{r.med_egfr_b:+.2f}", va="center", ha="right",
                 fontsize=5.4, color=C_CHAR)
        ylbls.append(f"{org_rename.get(r.organ, r.organ)} ({int(r.n)})")
    ax2.set_yticks(yo); ax2.set_yticklabels(ylbls, fontsize=5.7)
    ax2.set_xlim(-0.80, 0.05); ax2.set_ylim(-0.6, len(org_s) - 0.4)
    ax2.set_xlabel(r"Median eGFRcrea $\beta$")
    ax2.text(0.0, 1.03, "GTEx expression group", transform=ax2.transAxes, fontsize=5.9, color=C_GRAY)


def build_fig1():
    d = load_fig1_data()
    fig = plt.figure(figsize=(7.20, 6.20), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.0, 1.28], hspace=0.42, wspace=0.44)
    axA = fig.add_subplot(gs[0, 0])
    fig1_panel_a(axA, d, True)
    fig1_panel_b(fig, gs[0, 1], d, True)
    fig1_panel_c(fig, gs[1, 0], d, True)
    fig1_panel_d(fig, gs[1, 1], d, True)
    save_composite(fig, "Fig1_Proteome_MolecularFeatures_Crafted")

    # Standalone editable panel vectors
    export_standalone(lambda f: fig1_panel_a(f.add_subplot(111), d, False), (3.4, 3.0), "Fig1_panel_a")
    export_standalone(lambda f: fig1_panel_b(f, gridspec.GridSpec(1, 1)[0], d, False), (4.2, 3.0), "Fig1_panel_b")
    export_standalone(lambda f: fig1_panel_c(f, gridspec.GridSpec(1, 1)[0], d, False), (4.2, 2.8), "Fig1_panel_c")
    export_standalone(lambda f: fig1_panel_d(f, gridspec.GridSpec(1, 1)[0], d, False), (4.2, 2.8), "Fig1_panel_d")


# ==============================================================================
# FIGURE 2: Multi-Platform Replication, Matched Human CSF Comparator & PAV Audit
# ==============================================================================
def load_fig2_data():
    return dict(
        df_yg  = pd.read_csv(os.path.join(V13_DIR, "table_v13_yang2025_soma_replication.csv")),
        df_su  = pd.read_csv(os.path.join(V13_DIR, "table_v13_suhre2025_ms_replication.csv")),
        df_res = pd.read_csv(os.path.join(V13_DIR, "table_v13_proteome_2905_calibration_resource.csv")),
        df_ci  = pd.read_csv(os.path.join(V14_DIR, "table_v14_triplatform_ci_heterogeneity.csv")),
        df_loo = pd.read_csv(os.path.join(V17_DIR, "table_v17_csf_782_umod_loo_and_egger.csv")),
        df_pav = pd.read_csv(os.path.join(V13_DIR, "table_v13_triplatform_massspec_somascan_pav_adjudication.csv")),
        df_12q = pd.read_csv(os.path.join(V16_DIR, "table_v16_12q13_multitrait_coloc_and_pleiotropy.csv")).set_index("tag"),
    )


def plot_reg_with_ci(ax, x, y, col=C_CHAR):
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    slp, icp = np.polyfit(xv, yv, 1)
    xx = np.linspace(np.percentile(xv, 1), np.percentile(xv, 99), 80)
    yy = icp + slp * xx
    # 95% CI band for mean line
    n = len(xv)
    s_err = np.sqrt(np.sum((yv - (icp + slp * xv)) ** 2) / max(n - 2, 1))
    xbar = np.mean(xv); sxx = np.sum((xv - xbar) ** 2)
    ci = 1.96 * s_err * np.sqrt(1.0 / n + ((xx - xbar) ** 2) / max(sxx, 1e-12))
    ax.fill_between(xx, yy - ci, yy + ci, color=col, alpha=0.14, edgecolor="none", zorder=3)
    ax.plot(xx, yy, color=col, lw=1.05, zorder=4)


def fig2_panel_a(fig, gs_slot, d, show_tag=True):
    df_yg, df_su, df_ci = d["df_yg"], d["df_su"], d["df_ci"]
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.38)
    ax1, ax2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])

    specs = [
        (ax1, df_yg, "Yang SomaScan (n = 834)", r"SomaScan $\beta$ ($\log_{10}$-RFU)",
         df_ci[(df_ci["cohort"] == "Yang2025_SomaScan_N2338") & (df_ci["subset"] == "All_eGFR")].iloc[0],
         C_BLUE, (-0.58, 0.50)),
        (ax2, df_su, "Suhre LC-MS/MS (n = 601)", r"LC-MS/MS $\beta$ (SD / ln-eGFR)",
         df_ci[(df_ci["cohort"] == "Suhre2025_LCMS_N1258") & (df_ci["subset"] == "All_eGFR")].iloc[0],
         C_TEAL, (-3.2, 3.0)),
    ]
    for ax, dfx, tag, ylab, ci_r, col, ylim in specs:
        sig = dfx["olink_egfr_fdr"] < 0.05
        ax.axhline(0, ls=":", lw=0.6, color=C_LGRAY, zorder=0)
        ax.axvline(0, ls=":", lw=0.6, color=C_LGRAY, zorder=0)
        ax.scatter(dfx.loc[~sig, "olink_egfr_b"], dfx.loc[~sig, "ext_egfr_b"],
                   s=4.5, color=C_LGRAY, alpha=0.55, edgecolors="none", rasterized=True, zorder=1)
        ax.scatter(dfx.loc[sig, "olink_egfr_b"], dfx.loc[sig, "ext_egfr_b"],
                   s=6.5, color=col, alpha=0.68, edgecolors="none", rasterized=True, zorder=2)
        plot_reg_with_ci(ax, dfx["olink_egfr_b"].values, dfx["ext_egfr_b"].values, C_CHAR)
        ax.set_xlim(-1.95, 0.95); ax.set_ylim(*ylim)
        ax.set_xlabel(r"Olink plasma $\beta$")
        ax.set_ylabel(ylab)
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, fontsize=6.1, color=C_GRAY)
        ax.text(0.04, 0.95, rf"$r = {ci_r['pearson_r']:.2f}$" + "\n" + format_p(float(ci_r["pearson_p"])),
                transform=ax.transAxes, fontsize=5.6, va="top", color=C_CHAR)
    if show_tag:
        panel_tag(ax1, "a", x=-0.36, y=1.10)


def fig2_panel_b(ax, d, show_tag=True):
    df_loo = d["df_loo"]
    sig = df_loo["olink_egfr_fdr"] < 0.05
    ax.axhline(0, ls=":", lw=0.6, color=C_LGRAY, zorder=0)
    ax.axvline(0, ls=":", lw=0.6, color=C_LGRAY, zorder=0)
    ax.scatter(df_loo.loc[~sig, "olink_egfr_b"], df_loo.loc[~sig, "csf_egfr_noUMOD_b"],
               s=5.0, color=C_LGRAY, alpha=0.55, edgecolors="none", rasterized=True, label=f"Olink null (n = {(~sig).sum()})")
    ax.scatter(df_loo.loc[sig, "olink_egfr_b"], df_loo.loc[sig, "csf_egfr_noUMOD_b"],
               s=7.5, color=C_PLUM, alpha=0.72, edgecolors="none", rasterized=True, label=f"Olink FDR < 0.05 (n = {sig.sum()})")
    plot_reg_with_ci(ax, df_loo["olink_egfr_b"].values, df_loo["csf_egfr_noUMOD_b"].values, C_CHAR)
    ax.set_xlim(-1.95, 0.95); ax.set_ylim(-2.15, 2.30)
    ax.set_xlabel(r"Olink plasma eGFRcrea $\beta$ (SD / ln-eGFR)")
    ax.set_ylabel(r"Western CSF SomaScan $\beta$")
    ax.text(0.0, 1.03, "Matched human CSF (n = 782; excl. rs77924615)", transform=ax.transAxes, fontsize=6.0, color=C_GRAY)
    ax.text(0.04, 0.95, r"CSF eGFR $r = 0.070$" + "\n" + r"Plasma vs. CSF: eGFR $P = 0.16$, BMI $P = 0.014$",
            transform=ax.transAxes, fontsize=5.6, va="top", color=C_CHAR)
    ax.legend(loc="lower right", fontsize=5.5, handletextpad=0.25)
    if show_tag:
        panel_tag(ax, "b", x=-0.18, y=1.10)


def fig2_panel_c(ax, d, show_tag=True):
    """Dot-range profile across 3 plasma platforms vs CSF (eliminates 15-bar chart wall!)."""
    df_res, df_yg, df_su, df_loo = d["df_res"], d["df_yg"], d["df_su"], d["df_loo"]
    classes = ["Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"]
    bg = df_res[(df_res["is_bg"] == True) & df_res["bio_class"].isin(classes)]
    csf_bg = df_loo[(df_loo["is_bg"] == True) & df_loo["bio_class"].isin(classes)]
    plats = [
        ("Olink\nplasma",         bg, "egfr_sf_b"),
        ("Yang\nplasma",          df_yg[df_yg["bio_class"].isin(classes)], "ext_egfr_b"),
        ("Suhre\nplasma",         df_su[df_su["bio_class"].isin(classes)], "ext_egfr_b"),
        ("CSF\n(all 222)",        csf_bg, "csf_egfr_b"),
        ("CSF\n(−rs77924615)",    csf_bg, "csf_egfr_noUMOD_b"),
    ]
    x = np.arange(len(plats))
    ax.axhline(0, color=C_GRAY, lw=0.65, ls="--", zorder=0)
    ax.axvline(2.5, color=C_LGRAY, ls=":", lw=0.9, zorder=0)

    sol_y, mem_y, int_y = [], [], []
    for xi, (plbl, dpx, bcol) in enumerate(plats):
        iqr = float(np.percentile(dpx[bcol].dropna().values, 75) - np.percentile(dpx[bcol].dropna().values, 25))
        vals = {}
        for cls in classes:
            vals[cls] = float(np.median(dpx[dpx["bio_class"] == cls][bcol].dropna().values)) / max(iqr, 1e-6)
        sol_y.append(vals["Soluble_Secreted"])
        mem_y.append(vals["Membrane_Ectodomain"])
        int_y.append(vals["Intracellular"])
        # Vertical span bar connecting min to max class within each cohort
        ax.plot([xi, xi], [min(vals.values()), max(vals.values())], color=C_LGRAY, lw=2.4, solid_capstyle="round", zorder=1)

    ax.scatter(x - 0.06, sol_y, s=30, marker="o", facecolor=C_BLUE, edgecolor=C_BLUE, zorder=4, label="Soluble")
    ax.scatter(x + 0.06, mem_y, s=28, marker="^", facecolor=C_OCHRE, edgecolor=C_OCHRE, zorder=4, label="Membrane")
    ax.scatter(x,        int_y, s=26, marker="s", facecolor="white", edgecolor=C_CHAR, lw=1.0, zorder=5, label="Intracellular")

    # Subtle group labels at top
    ax.text(1.0, 0.43, "Plasma", ha="center", fontsize=6.0, color=C_GRAY)
    ax.text(3.5, 0.43, "CSF", ha="center", fontsize=6.0, color=C_GRAY)
    ax.set_xticks(x); ax.set_xticklabels([p[0] for p in plats], fontsize=5.8)
    ax.set_xlim(-0.55, 4.55); ax.set_ylim(-0.62, 0.49)
    ax.set_ylabel(r"Compartment median $\beta$ / IQR")
    ax.legend(loc="lower right", ncol=3, fontsize=5.5, handletextpad=0.2, columnspacing=0.7)
    if show_tag:
        panel_tag(ax, "c", x=-0.18, y=1.08)


def fig2_panel_d(ax, d, show_tag=True):
    """Diverging Cleveland Lollipop for Multi-Cohort PAV Audit (2 muted direction colors only!)."""
    df_pav, df_12q = d["df_pav"], d["df_12q"]
    def get_pav_z(cohort, gene, rsid, flip=1.0):
        sub = df_pav[(df_pav["cohort"] == cohort) & (df_pav["gene"] == gene) & (df_pav["rsid"] == rsid)]
        return float(sub.iloc[0]["z"]) * flip

    entries = [
        (r"$\it{ICAM1}$  Olink plasma",      +55.6),
        (r"$\it{ICAM1}$  Niu neat MS",       get_pav_z("Niu2025_LCMS", "ICAM1", "rs5498", +1.0)),
        (r"$\it{ICAM1}$  INTERVAL Soma",     -98.7),
        (r"$\it{ICAM1}$  Hirohama kidney",   -20.1),
        (r"$\it{ICAM1}$  Suhre NP-MS",       get_pav_z("Suhre2025_LCMS", "ICAM1", "rs5498", +1.0)),
        (r"$\it{INHBC}$  Olink plasma",      +81.4),
        (r"$\it{INHBC}$  Yang plasma Soma",  get_pav_z("Yang2025_Soma", "INHBC", "rs3741414", -1.0)),
        (r"$\it{INHBC}$  Western CSF Soma",  float(df_12q.loc["western_INHBC_15686", "z_per_INHBC_inc_allele"])),
        (r"$\it{INHBC}$  Hirohama kidney",   +11.45),
        (r"$\it{INHBC}$  Niu neat MS",       get_pav_z("Niu2025_LCMS", "INHBC", "rs3741414", -1.0)),
        (r"$\it{INHBC}$  Suhre NP-MS",       float(df_12q.loc["suhre_INHBC_ms", "z_per_INHBC_inc_allele"])),
        (r"$\it{INHBC}$  Soremekun Afr.",    float(df_12q.loc["soremekun_afr_INHBC", "z_per_INHBC_inc_allele"])),
        (r"$\it{INHBC}$  Hartley liver",     float(df_12q.loc["hartley_liver_INHBC", "z_per_INHBC_inc_allele"])),
        (r"$\it{UMOD}$   Olink plasma",     -102.6),
        (r"$\it{UMOD}$   Niu neat MS",       get_pav_z("Niu2025_LCMS", "UMOD", "rs4293393", +1.0)),
    ]
    yp = np.arange(len(entries))[::-1]
    ax.axvline(0, color=C_CHAR, lw=0.7)
    ax.axhline(9.5, color=C_LGRAY, ls="--", lw=0.65)
    ax.axhline(1.5, color=C_LGRAY, ls="--", lw=0.65)

    CAP = 24.0
    for yv, (lbl, raw_z) in zip(yp, entries):
        col = C_BLUE if raw_z >= 0 else C_RED
        capped = abs(raw_z) > CAP
        dz = float(np.clip(raw_z, -CAP, CAP))
        ax.plot([0, dz], [yv, yv], color=col, lw=1.15, alpha=0.85, zorder=2)
        mk = ">" if (capped and dz > 0) else ("<" if (capped and dz < 0) else "o")
        ax.scatter([dz], [yv], s=20, marker=mk, facecolor=col, edgecolor=col, zorder=4)
        ax.text(dz + (1.1 if dz >= 0 else -1.1), yv, f"{raw_z:+.1f}",
                ha="left" if dz >= 0 else "right", va="center", fontsize=5.3, color=C_CHAR)

    ax.set_yticks(yp); ax.set_yticklabels([e[0] for e in entries], fontsize=5.5)
    ax.set_xlim(-35.0, 35.0); ax.set_ylim(-0.7, len(entries) - 0.3)
    ax.set_xticks([-20, -10, 0, 10, 20])
    ax.set_xlabel(r"Allele-aligned cis-pQTL $Z$ (capped $\pm 24$)")
    ax.text(0.0, 1.03, "Multi-cohort PAV audit", transform=ax.transAxes, fontsize=6.0, color=C_GRAY)
    if show_tag:
        panel_tag(ax, "d", x=-0.46, y=1.08)


def build_fig2():
    d = load_fig2_data()
    fig = plt.figure(figsize=(7.20, 6.00), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.12], width_ratios=[1.04, 1.0], hspace=0.40, wspace=0.60)
    fig2_panel_a(fig, gs[0, 0], d, True)
    axB = fig.add_subplot(gs[0, 1]); fig2_panel_b(axB, d, True)
    axC = fig.add_subplot(gs[1, 0]); fig2_panel_c(axC, d, True)
    axD = fig.add_subplot(gs[1, 1]); fig2_panel_d(axD, d, True)
    save_composite(fig, "Fig2_MultiPlatform_CSF_PAV_Crafted")

    export_standalone(lambda f: fig2_panel_a(f, gridspec.GridSpec(1, 1)[0], d, False), (4.4, 2.7), "Fig2_panel_a")
    export_standalone(lambda f: fig2_panel_b(f.add_subplot(111), d, False), (3.5, 2.8), "Fig2_panel_b")
    export_standalone(lambda f: fig2_panel_c(f.add_subplot(111), d, False), (3.6, 2.8), "Fig2_panel_c")
    export_standalone(lambda f: fig2_panel_d(f.add_subplot(111), d, False), (3.8, 3.3), "Fig2_panel_d")


# ==============================================================================
# FIGURE 3: DKD-23 Calibration & MVMR3 Instrument-Panel Sensitivity
# ==============================================================================
def load_fig3_data():
    return dict(
        df_res   = pd.read_csv(os.path.join(V13_DIR, "table_v13_proteome_2905_calibration_resource.csv")),
        dkd      = pd.read_csv(os.path.join(V12_DIR, "table_v12_dkd23_proteome_wide_percentiles.csv")),
        df_prog  = pd.read_csv(os.path.join(V13_DIR, "table_v13_mvmr_matched179_progression_2905.csv")),
        df_sub39 = pd.read_csv(os.path.join(V14_DIR, "table_v14_mvmr_equal_ivcount_39snp_subsampling.csv")),
        df_c20   = pd.read_csv(os.path.join(V14_DIR, "table_v14_t2d20_egfrcys_noCST3_sensitivity.csv")),
        df_t20   = pd.read_csv(os.path.join(V13_DIR, "table_v13_t2d20_integrated_closure.csv")),
        df_187   = pd.read_csv(os.path.join(V15_DIR, "table_v15_mvmr3_true_fullT2D_ldpruned_sensitivity.csv")),
    )


def fig3_panel_a(ax, d, show_tag=True):
    """Smooth KDE density curve + baseline DKD-23 lollipop pins (replaces histogram + stat box!)."""
    df_res, dkd = d["df_res"], d["dkd"]
    bg = df_res[(df_res["is_bg"] == True) & df_res["bio_class"].isin(["Soluble_Secreted", "Membrane_Ectodomain"])]
    ext = bg["egfr_sf_b"].values
    p10 = float(np.percentile(ext, 10))

    xx = np.linspace(-2.05, 0.95, 260)
    kde = stats.gaussian_kde(ext, bw_method=0.22)
    yy = kde(xx)
    ax.fill_between(xx, 0, yy, facecolor="#E2E6EA", alpha=0.85, edgecolor="none", zorder=1)
    ax.plot(xx, yy, color=C_GRAY, lw=0.95, zorder=2)
    ax.axvline(p10, color=C_RED, ls="--", lw=0.85, zorder=2)
    ax.axvline(0, color=C_LGRAY, ls=":", lw=0.75, zorder=1)

    for _, r in dkd.sort_values("egfr_sf_b").iterrows():
        xv = float(r["egfr_sf_b"])
        c = C_RED if xv <= p10 else (C_TEAL if xv > 0.08 else C_BLUE)
        ax.plot([xv, xv], [0, 0.14], color=c, lw=0.95, alpha=0.9, zorder=3)
        ax.scatter([xv], [0.14], color=c, s=13, edgecolors="white", lw=0.35, zorder=4)

    annots = [
        ("TNFRSF1A", -1.538, -1.78, 0.80),
        ("CST3",     -1.493, -1.62, 0.56),
        ("WFDC2",    -1.409, -1.42, 0.38),
        ("TNFRSF1B", -1.323, -1.03, 0.54),
        ("GDF15",    -1.203, -0.82, 0.86),
        ("HAVCR1",    0.134,  0.34, 0.74),
        ("UMOD",      0.353,  0.62, 0.46),
    ]
    for gname, xv, tx, ty in annots:
        c = C_RED if xv <= p10 else (C_TEAL if xv > 0.08 else C_CHAR)
        ax.annotate(rf"$\it{{{gname}}}$", xy=(xv, 0.16), xytext=(tx, ty), fontsize=5.7, color=c, ha="center",
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.6, alpha=0.75))

    ax.text(p10 - 0.04, 1.15, f"10th pct.\n({p10:.2f})", ha="right", va="top", fontsize=5.3, color=C_RED)
    ax.set_xlim(-2.05, 0.92); ax.set_ylim(0, 1.24)
    ax.set_xlabel(r"eGFRcrea reverse-MR $\beta$ (SD / ln-eGFR)")
    ax.set_ylabel("Background density")
    ax.text(0.0, 1.03, "DKD-23 vs. 1,602 extracellular proteins", transform=ax.transAxes, fontsize=6.0, color=C_GRAY)
    if show_tag:
        panel_tag(ax, "a", x=-0.18, y=1.08)


def fig3_panel_b(ax, d, show_tag=True):
    df_prog = d["df_prog"]
    m2 = df_prog["m2_t2d_fdr"] < 0.05
    m3 = df_prog["m3_t2d_fdr"] < 0.05
    ax.plot([-0.15, 0.16], [-0.15, 0.16], ls="--", lw=0.75, color=C_GRAY, zorder=0)
    ax.axhline(0, ls=":", lw=0.6, color=C_LGRAY, zorder=0)
    ax.axvline(0, ls=":", lw=0.6, color=C_LGRAY, zorder=0)
    ax.scatter(df_prog.loc[~m2 & ~m3, "m2_t2d_b"], df_prog.loc[~m2 & ~m3, "m3_t2d_b"],
               s=4.5, color=C_LGRAY, alpha=0.45, edgecolors="none", rasterized=True, label="Null (n = 2,532)")
    ax.scatter(df_prog.loc[m2 & ~m3, "m2_t2d_b"], df_prog.loc[m2 & ~m3, "m3_t2d_b"],
               s=7.5, color=C_OCHRE, alpha=0.65, edgecolors="none", label="M2 only (n = 353)")
    ax.scatter(df_prog.loc[m3, "m2_t2d_b"], df_prog.loc[m3, "m3_t2d_b"],
               s=18, color=C_RED, edgecolors=C_CHAR, lw=0.45, zorder=5, label="Core M3 (n = 20)")

    p_idx = df_prog.set_index("protein")
    for g, tx, ty in [("PLXNB2", 0.105, 0.152), ("GCG", 0.055, 0.142), ("GDF15", 0.132, 0.092),
                      ("INHBC", 0.130, 0.036), ("CHAD", -0.092, -0.135), ("SOD3", -0.125, -0.092), ("HSD11B1", -0.115, -0.020)]:
        xv, yv = float(p_idx.loc[g, "m2_t2d_b"]), float(p_idx.loc[g, "m3_t2d_b"])
        ax.annotate(rf"$\it{{{g}}}$", xy=(xv, yv), xytext=(tx, ty), fontsize=5.6,
                    fontweight="bold" if g == "INHBC" else "normal",
                    color=C_RED if g == "INHBC" else C_CHAR, ha="center",
                    arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.5))
    ax.set_xlim(-0.155, 0.165); ax.set_ylim(-0.155, 0.165)
    ax.set_xlabel(r"M2 (eGFR + T2D) $\beta_{\mathrm{T2D}}$")
    ax.set_ylabel(r"M3 (eGFR + T2D + BMI) $\beta_{\mathrm{T2D}}$")
    ax.legend(loc="upper left", fontsize=5.5, handletextpad=0.25)
    ax.text(0.97, 0.05, r"Median $|\beta_{\mathrm{T2D}}|$ drop: 44.8%", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.6, color=C_CHAR)
    ax.text(0.0, 1.03, "Primary 179-variant MVMR", transform=ax.transAxes, fontsize=6.0, color=C_GRAY)
    if show_tag:
        panel_tag(ax, "b", x=-0.18, y=1.08)


def fig3_panel_c(ax, d, show_tag=True):
    """Vertical stem-lollipops (fixed panels) + sleek replicate strip-boxes (subsampling)."""
    df_sub39, df_187 = d["df_sub39"], d["df_187"]
    hi_f = df_sub39["sw_F_bmi"] >= 10.0; lo_f = ~hi_f
    n187_t2d = int((df_187["fullT2D_t2d_fdr"] < 0.05).sum())
    n187_bmi = int((df_187["fullT2D_bmi_fdr"] < 0.05).sum())

    # Fixed panels: clean vertical lollipops
    for px, val, col in [(0.0, 469, C_BLUE), (0.65, 20, C_RED), (1.85, n187_bmi, C_BLUE), (2.50, n187_t2d, C_RED)]:
        ax.plot([px, px], [0, val], color=col, lw=2.2, solid_capstyle="round", alpha=0.88, zorder=2)
        ax.scatter([px], [val], s=32, facecolor=col, edgecolor="white", lw=0.6, zorder=4)
        ax.text(px, val + 16, str(val), ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=col)

    # Subsampling replicates: sleek box + jittered points
    data_b = [df_sub39.loc[hi_f, "n_bmi_fdr05"].values, df_sub39.loc[hi_f, "n_t2d_fdr05"].values,
              df_sub39.loc[lo_f, "n_bmi_fdr05"].values, df_sub39.loc[lo_f, "n_t2d_fdr05"].values]
    pos_b  = [3.70, 4.35, 5.55, 6.20]
    cols_b = [C_BLUE, C_RED, C_BLUE, C_RED]
    bp = ax.boxplot(data_b, positions=pos_b, widths=0.38, patch_artist=True, showfliers=False,
                    medianprops=dict(color=C_CHAR, lw=1.2), whiskerprops=dict(color=C_GRAY, lw=0.7),
                    capprops=dict(color=C_GRAY, lw=0.7))
    rng = np.random.default_rng(7)
    for p, vals, box, col in zip(pos_b, data_b, bp["boxes"], cols_b):
        box.set_facecolor(col); box.set_alpha(0.32); box.set_edgecolor(col); box.set_linewidth(0.8)
        ax.scatter(p + rng.uniform(-0.12, 0.12, size=len(vals)), vals, s=5, color=col, alpha=0.62, edgecolors="none", zorder=3)
        ax.text(p, float(np.max(vals)) + 16, f"{np.median(vals):.0f}", ha="center", va="bottom", fontsize=5.5, color=C_CHAR)

    for xv in [1.25, 3.10, 4.95]:
        ax.axvline(xv, color=C_LGRAY, ls=":", lw=0.75)

    ax.set_xticks([0.325, 2.175, 4.025, 5.875])
    ax.set_xticklabels([
        "Primary 179\n(23.5×)",
        "F-matched 187\n(3.8×)",
        "39-SNP high-F\n(n = 24)",
        "39-SNP low-F\n(n = 26)",
    ], fontsize=5.6)
    ax.set_xlim(-0.55, 6.75); ax.set_ylim(-15, 555)
    ax.set_ylabel("Proteome-wide FDR < 0.05 hits")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", mfc=C_BLUE, mec=C_BLUE, ms=4.5, label="BMI"),
        Line2D([0], [0], marker="o", color="none", mfc=C_RED, mec=C_RED, ms=4.5, label="T2D"),
    ], loc="upper right", ncol=2, fontsize=5.6, handletextpad=0.25)
    ax.text(0.0, 1.03, "Instrument-panel sensitivity", transform=ax.transAxes, fontsize=6.0, color=C_GRAY)
    if show_tag:
        panel_tag(ax, "c", x=-0.18, y=1.08)


def fig3_panel_d(fig, gs_slot, d, show_tag=True):
    df_t20, df_c20, df_187 = d["df_t20"], d["df_c20"], d["df_187"]
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.14, width_ratios=[1.05, 1.0])
    ax1 = fig.add_subplot(sub[0])
    ax2 = fig.add_subplot(sub[1], sharey=ax1)

    m20 = df_t20.merge(df_c20[["protein", "egfrcys_noCST3_b"]], on="protein").merge(df_187[["protein", "fullT2D_t2d_b"]], on="protein")
    m20 = m20.sort_values("mvmr3_t2d_ivw_b", ascending=True).reset_index(drop=True)
    y = np.arange(len(m20))

    for ax in (ax1, ax2):
        ax.axvline(0, ls="--", lw=0.65, color=C_GRAY, zorder=0)
        for yv in y:
            ax.axhline(yv, color="#F2F4F6", lw=0.55, zorder=0)

    ax1.scatter(m20["mvmr3_t2d_ivw_b"], y, color=C_RED, s=15, zorder=4, label="179 T2D")
    ax1.scatter(m20["fullT2D_t2d_b"], y, facecolors="white", edgecolors=C_CHAR, s=19, lw=0.75, zorder=5, label="187 T2D")
    ax1.scatter(m20["mvmr3_bmi_b"], y, color=C_BLUE, marker="^", s=13, alpha=0.82, zorder=3, label="179 BMI")
    ax1.set_yticks(y); ax1.set_yticklabels([rf"$\it{{{g}}}$" for g in m20["protein"]], fontsize=5.4)
    for tl, g in zip(ax1.get_yticklabels(), m20["protein"]):
        if g in ("INHBC", "SOD3", "GDF15"):
            tl.set_fontweight("bold"); tl.set_color(C_RED if g == "INHBC" else C_BLUE)
    ax1.set_xlim(-0.20, 0.17); ax1.set_ylim(-4.3, len(m20) - 0.3)
    ax1.set_xlabel(r"$\beta$ (T2D or BMI)")
    ax1.legend(loc="lower left", fontsize=5.0, handletextpad=0.2, borderaxespad=0.15)
    ax1.text(0.0, 1.03, "20 core T2D proteins", transform=ax1.transAxes, fontsize=5.8, color=C_GRAY)
    if show_tag:
        panel_tag(ax1, "d", x=-0.38, y=1.08)

    ax2.scatter(m20["egfr_sf_b"], y, color=C_TEAL, s=15, zorder=4, label="eGFRcrea")
    ax2.scatter(m20["egfrcys_noCST3_b"], y, facecolors="white", edgecolors=C_PLUM, marker="s", s=13, lw=0.8, zorder=3, label="eGFRcys")
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlim(-1.48, 0.48); ax2.set_ylim(-4.3, len(m20) - 0.3)
    ax2.set_xlabel(r"$\beta$ (eGFR; $r = 0.88$)")
    ax2.legend(loc="lower left", fontsize=5.0, handletextpad=0.2, borderaxespad=0.2)
    ax2.text(0.0, 1.03, "Renal sensitivity", transform=ax2.transAxes, fontsize=5.8, color=C_GRAY)


def build_fig3():
    d = load_fig3_data()
    fig = plt.figure(figsize=(7.20, 6.10), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.12], width_ratios=[1.04, 1.12], hspace=0.40, wspace=0.38)
    axA = fig.add_subplot(gs[0, 0]); fig3_panel_a(axA, d, True)
    axB = fig.add_subplot(gs[0, 1]); fig3_panel_b(axB, d, True)
    axC = fig.add_subplot(gs[1, 0]); fig3_panel_c(axC, d, True)
    fig3_panel_d(fig, gs[1, 1], d, True)
    save_composite(fig, "Fig3_DKD23_Calibration_MVMR3_Crafted")

    export_standalone(lambda f: fig3_panel_a(f.add_subplot(111), d, False), (3.5, 2.8), "Fig3_panel_a")
    export_standalone(lambda f: fig3_panel_b(f.add_subplot(111), d, False), (3.5, 2.8), "Fig3_panel_b")
    export_standalone(lambda f: fig3_panel_c(f.add_subplot(111), d, False), (3.6, 2.9), "Fig3_panel_c")
    export_standalone(lambda f: fig3_panel_d(f, gridspec.GridSpec(1, 1)[0], d, False), (3.8, 3.2), "Fig3_panel_d")


# ==============================================================================
# FIGURE 4: Forward cis-MR (288), 12q13.3 Colocalization (Dot-Paired),
#           14-SNP Non-Coding Series (Lollipop), & Dose-Response Scatters
# ==============================================================================
def load_fig4_data():
    return dict(
        df_288  = pd.read_csv(os.path.join(V15_DIR, "table_v15_complete_288_forward_cismr_matrix.csv")),
        df_su16 = pd.read_csv(os.path.join(V16_DIR, "table_v16_12q13_susie_pairwise_coloc_matrix.csv")),
        df_mt16 = pd.read_csv(os.path.join(V16_DIR, "table_v16_12q13_multitrait_coloc_and_pleiotropy.csv")).set_index("tag"),
        df_pr14 = pd.read_csv(os.path.join(V14_DIR, "table_v14_coloc_prior_sensitivity.csv")),
        df_cad  = pd.read_csv(os.path.join(V14_DIR, "table_v14_prereg_nikpay2015_cad_0ukb_gate.csv")),
        df_nc18 = pd.read_csv(os.path.join(V18_DIR, "table_v18_inhbc_noncoding_full_diagnostics.csv")).set_index("outcome"),
        df_snp  = pd.read_csv(os.path.join(V16_DIR, "table_v16_inhbc_noncoding_multicis_mr_persnp.csv")),
    )


def fig4_panel_a(fig, ax, d, show_tag=True):
    df_288 = d["df_288"]
    ep_order = ["Winkler2022_nonDM_eGFR", "Stanzick2021_eGFRcrea", "Stanzick2021_eGFRcys",
                "Wuttke2019_eGFRcrea_noUKB", "Wuttke2019_BUN_noUKB", "Winkler2022_DM_eGFR",
                "Teumer2019_UACR_EA", "Teumer2019_UACR_DM", "Gorski2021_Rapid3",
                "FinnGen_T2D", "FinnGen_N14_CHRONKIDNEYDIS", "FinnGen_N14_RENFAIL",
                "FinnGen_DM_NEPHROPATHY_EXMORE", "FinnGen_N14_GLOMERULAR", "FinnGen_I9_CHD", "FinnGen_I9_HEARTFAIL"]
    ep_short = ["nonDM eGFR", "eGFRcrea", "eGFRcys", "no-UKB eGFR", "no-UKB BUN", "DM eGFR",
                "UACR", "DM UACR", "Rapid3", "T2D", "CKD", "Renal failure", "DN", "Glomerular", "CHD", "Heart failure"]
    g_order = df_288.groupby("gene")["mr_z"].apply(lambda s: np.nanmax(np.abs(s))).sort_values(ascending=False).index.tolist()
    mat = np.full((len(g_order), len(ep_order)), np.nan)
    fdr_s = np.full_like(mat, np.nan); fdr_g = np.full_like(mat, np.nan); h4_m = np.full_like(mat, np.nan)
    for _, r in df_288.iterrows():
        i = g_order.index(r["gene"]); j = ep_order.index(r["endpoint"])
        mat[i, j] = r["mr_z"]; fdr_s[i, j] = r["fdr_by_source"]; fdr_g[i, j] = r["fdr_global_288"]; h4_m[i, j] = r["PP_H4"]

    im = ax.imshow(np.clip(mat, -6, 6), cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
    ax.set_xticks(np.arange(len(ep_order) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(g_order) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axvline(8.5, color=C_CHAR, lw=1.15)

    for i in range(len(g_order)):
        for j in range(len(ep_order)):
            tc = "white" if abs(mat[i, j]) > 3.4 else C_CHAR
            if fdr_s[i, j] < 0.05:
                if np.isfinite(h4_m[i, j]) and h4_m[i, j] >= 0.75:
                    ax.scatter([j], [i], marker="D", s=13, facecolors="none", edgecolors=tc, lw=0.85, zorder=5)
                else:
                    ax.text(j, i, "*", ha="center", va="center", fontsize=6.5, fontweight="bold", color=tc)
            elif fdr_g[i, j] < 0.05:
                ax.text(j, i, "+", ha="center", va="center", fontsize=6.0, fontweight="bold", color=tc)

    ax.set_xticks(range(len(ep_order))); ax.set_xticklabels(ep_short, rotation=48, ha="right", fontsize=5.3)
    ax.set_yticks(range(len(g_order))); ax.set_yticklabels([rf"$\it{{{g}}}$" for g in g_order], fontsize=5.4)
    for tl, g in zip(ax.get_yticklabels(), g_order):
        if g in ("INHBC", "SOD3"):
            tl.set_fontweight("bold"); tl.set_color(C_RED if g == "INHBC" else C_BLUE)

    ax.text(4.0, -1.05, "CKDGen (162)", ha="center", va="bottom", fontsize=5.7, color=C_GRAY)
    ax.text(12.0, -1.05, "FinnGen R12 (126)", ha="center", va="bottom", fontsize=5.7, color=C_GRAY)
    cb = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.03, shrink=0.82)
    cb.outline.set_linewidth(0.5); cb.set_ticks([-6, -3, 0, 3, 6])
    cb.set_label(r"Wald $Z$ (clipped $\pm 6$)", fontsize=5.8); cb.ax.tick_params(labelsize=5.4, width=0.5, length=2)
    if show_tag:
        panel_tag(ax, "a", x=-0.20, y=1.11)


def fig4_panel_b(ax, d, show_tag=True):
    """Paired Dot-Diamond Colocalization Plot (SuSiE filled circle + LD-free ABF hollow diamond)."""
    df_su16, df_mt16, df_pr14, df_cad, df_288, df_snp = (
        d["df_su16"], d["df_mt16"], d["df_pr14"], d["df_cad"], d["df_288"], d["df_snp"]
    )
    def get_su(t2):
        s = df_su16[(df_su16["trait1"] == "INHBC_Olink") & (df_su16["trait2"] == t2)]
        return float(s.iloc[0]["susie_max_PP_H4"]) if len(s) else np.nan
    def get_abf(ep):
        s = df_pr14[(df_pr14["gene"] == "INHBC") & (df_pr14["endpoint"] == ep)]
        return float(s.iloc[0]["H4_p12_1e5"]) if len(s) else np.nan
    def get_z(ep):
        s = df_288[(df_288["gene"] == "INHBC") & (df_288["endpoint"] == ep)]
        return float(s.iloc[0]["mr_z"]) if len(s) else np.nan

    r_cad = df_cad[df_cad["gene"] == "INHBC"].iloc[0]
    gout_p = df_snp[(df_snp["outcome"] == "Gout_MVP_0UKB") & (df_snp["is_primary_R322Q"] == True)].iloc[0]
    z_gout = float(gout_p["wald_beta"]) / float(gout_p["wald_se"])

    rows = [
        ("CSF INHBC",          get_su("INHBC_CSF_Soma"), float(df_mt16.loc["western_INHBC_15686", "PP_H4_p12_1e5"]), C_TEAL,  f"Z = {df_mt16.loc['western_INHBC_15686','z_per_INHBC_inc_allele']:+.1f}"),
        ("GLGC HDL-C",         get_su("HDL_1320k"),      float(df_mt16.loc["graham_HDL_1320k", "PP_H4_p12_1e5"]),    C_BLUE,  f"Z = {df_mt16.loc['graham_HDL_1320k','z_per_INHBC_inc_allele']:+.1f}"),
        ("MVP gout",           get_su("Gout_MVP_0UKB"),  np.nan,                                                     C_BLUE,  f"Z = {z_gout:+.1f}"),
        ("GLGC triglycerides", get_su("TG_1320k"),       float(df_mt16.loc["graham_TG_1320k", "PP_H4_p12_1e5"]),     C_BLUE,  f"Z = {df_mt16.loc['graham_TG_1320k','z_per_INHBC_inc_allele']:+.1f}"),
        ("nonDM-eGFR",         get_su("nonDM_eGFR"),     get_abf("Winkler2022_nonDM_eGFR"),                          C_RED,   f"Z = {get_z('Winkler2022_nonDM_eGFR'):+.1f}"),
        ("eGFRcys",            get_su("eGFRcys"),        get_abf("Stanzick2021_eGFRcys"),                            C_RED,   f"Z = {get_z('Stanzick2021_eGFRcys'):+.1f}"),
        ("eGFRcrea (no-UKB)",  get_su("eGFRcrea_0UKB"),  get_abf("Wuttke2019_eGFRcrea_noUKB"),                       C_RED,   f"Z = {get_z('Wuttke2019_eGFRcrea_noUKB'):+.1f}"),
        ("BUN (no-UKB)",       get_su("BUN_0UKB"),       get_abf("Wuttke2019_BUN_noUKB"),                            C_RED,   f"Z = {get_z('Wuttke2019_BUN_noUKB'):+.1f}"),
        ("Suhre INHBC MS",     np.nan,                   float(df_mt16.loc["suhre_INHBC_ms", "PP_H4_p12_1e5"]),      C_TEAL,  f"Z = {df_mt16.loc['suhre_INHBC_ms','z_per_INHBC_inc_allele']:+.2f}"),
        ("Serum urate",        0.0,                      0.0,                                                        C_OCHRE, r"All-SNP H3 = 1.0 ($r^2=0.994$)"),
        ("Suhre INHBE MS",     np.nan,                   float(df_mt16.loc["suhre_INHBE_ms", "PP_H4_p12_1e5"]),      C_GRAY,  r"$P = 0.98$ (null)"),
        ("Nikpay CAD",         np.nan,                   float(r_cad["PP_H4"]),                                      C_GRAY,  r"$P = 0.32$ (null)"),
    ]
    yb = np.arange(len(rows))[::-1]
    ax.axvline(0.75, ls="--", lw=0.75, color=C_GRAY, zorder=0)
    ax.axhline(2.5, ls=":", lw=0.75, color=C_LGRAY, zorder=0)

    for yi, (lbl, su_v, abf_v, col, txt) in zip(yb, rows):
        x_hi = max(su_v if np.isfinite(su_v) else 0.0, abf_v if np.isfinite(abf_v) else 0.0)
        ax.plot([0, 1.0], [yi, yi], color="#F2F4F6", lw=0.8, zorder=0)
        if x_hi > 0.02:
            ax.plot([0, x_hi], [yi, yi], color=col, lw=1.2, alpha=0.85, zorder=2)
        if np.isfinite(su_v):
            ax.scatter([su_v], [yi], s=26, facecolor=col, edgecolor=col, zorder=4)
        if np.isfinite(abf_v):
            ax.scatter([abf_v], [yi], s=22, marker="D", facecolor="white", edgecolor=C_CHAR, lw=0.9, zorder=5)
        ax.text(1.06, yi, txt, va="center", ha="left", fontsize=5.2,
                color=C_GRAY if col == C_GRAY else C_CHAR)

    ax.set_yticks(yb); ax.set_yticklabels([x[0] for x in rows], fontsize=5.5)
    ax.set_xlim(-0.04, 1.88); ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r"$\mathrm{PP.H}_4$ with plasma $\it{INHBC}$")
    ax.text(0.0, 1.03, r"12q13.3 ($\it{INHBC}$)", transform=ax.transAxes, fontsize=5.8, color=C_GRAY)
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", mfc=C_BLUE, mec=C_BLUE, ms=4.2, label="SuSiE"),
        Line2D([0], [0], marker="D", color="none", mfc="white", mec=C_CHAR, mew=0.9, ms=4.0, label="LD-free ABF"),
    ], loc="lower right", bbox_to_anchor=(1.02, 1.005), ncol=2, fontsize=5.1, handletextpad=0.2, columnspacing=0.6)
    if show_tag:
        panel_tag(ax, "b", x=-0.42, y=1.11)


def fig4_panel_c(ax, d, show_tag=True):
    """Diverging Lollipop for 14-SNP Non-Coding 12q13.3 Allelic Series (replaces bar wall!)."""
    df_nc18 = d["df_nc18"]
    c_order = [
        ("INHBC_CSF_Soma",  "CSF INHBC (check)",  C_TEAL),
        ("TG_1320k",        "GLGC triglycerides", C_BLUE),
        ("HDL_1320k",       "GLGC HDL-C",         C_BLUE),
        ("Urate_677k",      "Serum urate",        C_BLUE),
        ("Gout_MVP_0UKB",   "MVP gout (no-UKB)",  C_BLUE),
        ("eGFRcys",         "eGFRcys",            C_RED),
        ("BUN_0UKB",        "BUN (no-UKB)",       C_RED),
        ("nonDM_eGFR",      "nonDM-eGFR",         C_OCHRE),
        ("eGFRcrea_0UKB",   "eGFRcrea (no-UKB)",  C_OCHRE),
        ("WHRadjBMI_342k",  "WHRadjBMI",          C_GRAY),
        ("INHBE_MS_0UKB",   "INHBE MS",           C_GRAY),
        ("CAD_Nikpay_0UKB", "Nikpay CAD",         C_GRAY),
    ]
    yc = np.arange(len(c_order))[::-1]
    z_bonf = stats.norm.isf(0.05 / 22.0)
    ax.axvspan(-1.96, 1.96, color="#ECEFF1", alpha=0.8, zorder=0)
    ax.axvline(-z_bonf, color=C_RED, ls=":", lw=0.75, zorder=1)
    ax.axvline(z_bonf, color=C_RED, ls=":", lw=0.75, zorder=1)
    ax.axvline(0, color=C_CHAR, lw=0.7, zorder=1)
    ax.axhline(10.5, color=C_GRAY, ls="--", lw=0.65)
    ax.axhline(2.5, color=C_LGRAY, ls="--", lw=0.65)

    for yi, (key, lbl, col) in zip(yc, c_order):
        r = df_nc18.loc[key]
        z_nc = float(r["b_noncoding_RE"]) / float(r["se_noncoding_RE"])
        i2 = float(r["I2_pct"])
        pbonf = float(r["p_bonf_11"]) if pd.notna(r["p_bonf_11"]) else np.nan
        is_b = (pd.notna(pbonf) and pbonf < 0.05) or (key == "INHBC_CSF_Soma")
        ax.plot([0, z_nc], [yi, yi], color=col, lw=1.25 if is_b else 0.9, alpha=0.9, zorder=2)
        ax.scatter([z_nc], [yi], s=24 if is_b else 18,
                   facecolor=col if is_b else "white", edgecolor=col, lw=1.0, zorder=4)
        # Concise right-side annotation
        if key == "INHBC_CSF_Soma":
            note = rf"$I^2 = {i2:.0f}\%$"
        elif key == "HDL_1320k":
            note = rf"Bonf., $I^2 = {i2:.0f}\%$"
        elif key == "Gout_MVP_0UKB":
            note = rf"Bonf., Egger $P = 0.004$"
        elif is_b:
            note = rf"Bonf., $I^2 = {i2:.0f}\%$"
        elif pd.notna(r["fdr_11"]) and float(r["fdr_11"]) < 0.05:
            note = rf"FDR = {float(r['fdr_11']):.2f}"
        else:
            note = "Null"
        x_txt = (z_nc + 0.45) if z_nc >= 0 else 0.45
        ax.text(x_txt, yi, note, ha="left", va="center", fontsize=5.1,
                color=C_CHAR if is_b else C_GRAY)

    ax.set_yticks(yc); ax.set_yticklabels([x[1] for x in c_order], fontsize=5.6)
    ax.set_xlim(-6.2, 13.8); ax.set_ylim(-0.65, len(c_order) - 0.35)
    ax.set_xticks([-5, 0, 5, 10])
    ax.set_xlabel(r"Non-coding LD-aware IVW-RE $Z$ (excl. p.R322Q)")
    ax.text(0.0, 1.03, "14-SNP non-coding 12q13.3 series", transform=ax.transAxes, fontsize=6.0, color=C_GRAY)
    if show_tag:
        panel_tag(ax, "c", x=-0.34, y=1.09)


def fig4_panel_d(fig, gs_slot, d, show_tag=True):
    df_snp, df_nc18 = d["df_snp"], d["df_nc18"]
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.42)
    specs = [
        (0, "eGFRcys",       "eGFRcys (9/10)",      r"$\beta_{\mathrm{eGFRcys}}$", C_RED,  "lower left"),
        (1, "Gout_MVP_0UKB", "MVP gout (12/14)",    r"$\beta_{\mathrm{gout}}$ (log-OR)", C_BLUE, "upper left"),
    ]
    for idx_d, key, tag, ylab, col, leg_loc in specs:
        ax = fig.add_subplot(sub[idx_d])
        s = df_snp[df_snp["outcome"] == key].copy()
        sgn = np.where(s["bx_olink"] < 0, -1.0, 1.0)
        bx = s["bx_olink"].values * sgn
        by = s["by_out"].values * sgn
        sey = s["wald_se"].values * np.abs(s["bx_olink"].values)
        is_p = s["is_primary_R322Q"].values.astype(bool)

        ax.axhline(0, ls=":", lw=0.6, color=C_LGRAY, zorder=0)
        ax.errorbar(bx[~is_p], by[~is_p], yerr=1.96 * sey[~is_p], fmt="o", color=col, ecolor=col,
                    alpha=0.82, ms=3.4, elinewidth=0.75, capsize=1.5, label="Non-coding", zorder=4)
        ax.errorbar(bx[is_p], by[is_p], yerr=1.96 * sey[is_p], fmt="D", color=C_CHAR, mfc=C_OCHRE,
                    ecolor=C_CHAR, ms=4.5, elinewidth=0.95, capsize=1.8, label="p.R322Q", zorder=6)

        r_sum = df_nc18.loc[key]
        xx = np.linspace(0, 0.56, 50)
        ax.plot(xx, float(r_sum["b_noncoding_RE"]) * xx, color=col, lw=1.25, zorder=3)
        b_p = float(s[is_p]["wald_beta"].iloc[0])
        ax.plot(xx, b_p * xx, color=C_CHAR, ls="--", lw=0.85, zorder=3)
        ax.set_xlim(0, 0.57)
        ax.set_xlabel(r"Plasma $\it{INHBC}$ $\beta$ (SD)")
        ax.set_ylabel(ylab)
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, fontsize=5.9, color=C_GRAY)
        ax.legend(loc=leg_loc, fontsize=5.1, handletextpad=0.25)
        if idx_d == 0 and show_tag:
            panel_tag(ax, "d", x=-0.46, y=1.09)


def build_fig4():
    d = load_fig4_data()
    fig = plt.figure(figsize=(7.20, 6.45), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.10, 1.06], hspace=0.45, wspace=0.64)
    axA = fig.add_subplot(gs[0, 0]); fig4_panel_a(fig, axA, d, True)
    axB = fig.add_subplot(gs[0, 1]); fig4_panel_b(axB, d, True)
    axC = fig.add_subplot(gs[1, 0]); fig4_panel_c(axC, d, True)
    fig4_panel_d(fig, gs[1, 1], d, True)
    save_composite(fig, "Fig4_Forward288_12q13_INHBC_Crafted")

    export_standalone(lambda f: fig4_panel_a(f, f.add_subplot(111), d, False), (4.0, 3.3), "Fig4_panel_a")
    export_standalone(lambda f: fig4_panel_b(f.add_subplot(111), d, False), (3.8, 3.2), "Fig4_panel_b")
    export_standalone(lambda f: fig4_panel_c(f.add_subplot(111), d, False), (3.9, 3.1), "Fig4_panel_c")
    export_standalone(lambda f: fig4_panel_d(f, gridspec.GridSpec(1, 1)[0], d, False), (4.2, 2.7), "Fig4_panel_d")


# ==============================================================================
# SUPPLEMENTARY FIGURE S1: Human Kidney Activin C Receptor Microenvironment
# ==============================================================================
def load_figs1_data():
    return dict(
        df_sub  = pd.read_csv(os.path.join(V16_DIR, "table_v16_kpmp_activin_axis_subclass_l2.csv")),
        df_coex = pd.read_csv(os.path.join(V16_DIR, "table_v16_kpmp_activin_receptor_coexpression.csv")),
        df_de   = pd.read_csv(os.path.join(V16_DIR, "table_v16_kpmp_activin_axis_exact_donor_de.csv")),
        df_gse  = pd.read_csv(os.path.join(V16_DIR, "table_v16_gse142025_dn_activin_axis.csv")),
    )


def figs1_panel_a(fig, ax, d, show_tag=True):
    df_sub = d["df_sub"]
    genes = ["INHBC", "INHBE", "INHBA", "ACVR1C", "ACVR1B", "ACVR2A", "ACVR2B", "FST", "FSTL3", "SMAD2", "SMAD3"]
    subclasses = [s for s in ["DCT1", "CCD-IC-A", "CCD-PC", "C-TAL", "aTAL2", "PT-S1", "aPT", "POD", "EC-GC", "aFIB", "MYOF", "MAC-M2"]
                  if s in set(df_sub["subclass_l2"].unique())]
    piv_pct = df_sub.pivot(index="subclass_l2", columns="gene", values="pct_detected").loc[subclasses, genes]
    piv_exp = df_sub.pivot(index="subclass_l2", columns="gene", values="mean_log2_cpm1").loc[subclasses, genes]

    xs, ys, ss, cs = [], [], [], []
    for yi, sc in enumerate(subclasses):
        for xi, gn in enumerate(genes):
            xs.append(xi); ys.append(len(subclasses) - 1 - yi)
            ss.append(max(3.5, min(95.0, float(piv_pct.loc[sc, gn]) * 1.45)))
            cs.append(float(piv_exp.loc[sc, gn]))
    sc_plot = ax.scatter(xs, ys, s=ss, c=cs, cmap="cividis", vmin=0, vmax=5.0, edgecolors=C_CHAR, lw=0.35, zorder=3)
    for xv in [2.5, 6.5, 8.5]:
        ax.axvline(xv, color=C_LGRAY, ls="--", lw=0.65, zorder=1)
    ax.set_xticks(range(len(genes))); ax.set_xticklabels([rf"$\it{{{g}}}$" for g in genes], rotation=42, ha="right", fontsize=5.6)
    ax.set_yticks(range(len(subclasses))); ax.set_yticklabels(subclasses[::-1], fontsize=5.6)
    ax.set_xlim(-0.6, len(genes) - 0.4); ax.set_ylim(-0.65, len(subclasses) - 0.35)

    for tx, grp in [(1.0, "Ligands"), (4.5, "Receptors"), (7.5, "Antag."), (9.5, "SMADs")]:
        ax.text(tx, len(subclasses) - 0.1, grp, ha="center", va="bottom", fontsize=5.3, color=C_GRAY)
    cb = fig.colorbar(sc_plot, ax=ax, fraction=0.036, pad=0.03, shrink=0.82)
    cb.outline.set_linewidth(0.5); cb.set_label(r"Mean $\log_2(\mathrm{CPM}+1)$", fontsize=5.7)
    cb.ax.tick_params(labelsize=5.3, width=0.5, length=2)
    for pr in [5, 20, 50]:
        ax.scatter([], [], s=pr * 1.45, c=C_GRAY, edgecolors=C_CHAR, lw=0.35, label=f"{pr}%")
    ax.legend(title="% nuclei", title_fontsize=5.3, loc="upper center", bbox_to_anchor=(0.48, -0.22),
              ncol=3, fontsize=5.3, handletextpad=0.25, columnspacing=0.8)
    if show_tag:
        panel_tag(ax, "a", x=-0.22, y=1.10)


def figs1_panel_b(ax, d, show_tag=True):
    co = d["df_coex"].sort_values("pct_ACVR1C_and_2Aor2B", ascending=True).reset_index(drop=True)
    y = np.arange(len(co))
    for yi, r in zip(y, co.itertuples()):
        col = C_TEAL if r.lineage == "Distal_CD" else (C_BLUE if r.lineage in ("TAL", "Proximal_Tubule") else C_GRAY)
        ax.plot([0, r.pct_ACVR1C_and_2Aor2B], [yi, yi], color=col, lw=1.2, alpha=0.85, zorder=2)
        ax.scatter([r.pct_ACVR1C_and_2Aor2B], [yi], s=22, facecolor=col, edgecolor=col, zorder=4)
        ax.text(r.pct_ACVR1C_and_2Aor2B + 0.06, yi, f"{r.pct_ACVR1C_and_2Aor2B:.2f}%",
                va="center", fontsize=5.5, fontweight="bold" if r.lineage == "Distal_CD" else "normal", color=C_CHAR)
    ax.set_yticks(y); ax.set_yticklabels([s.replace("_", " ") for s in co["lineage"]], fontsize=5.7)
    ax.set_xlim(0, 2.35); ax.set_ylim(-0.6, len(co) - 0.4)
    ax.set_xlabel(r"$\it{ACVR1C}$ + $\it{ACVR2A/2B}$ co-expression (%)")
    ax.text(0.0, 1.03, "KPMP lineage co-expression", transform=ax.transAxes, fontsize=5.9, color=C_GRAY)
    if show_tag:
        panel_tag(ax, "b", x=-0.34, y=1.10)


def figs1_panel_c(ax, d, show_tag=True):
    df_de = d["df_de"]
    entries = [
        (r"Endothelial $\it{ACVR1B}$ (DKD)",  "Endothelial",     "DKD_vs_Healthy_Ref", "ACVR1B", C_RED),
        (r"Endothelial $\it{ACVR1}$ (DKD)",   "Endothelial",     "DKD_vs_Healthy_Ref", "ACVR1",  C_RED),
        (r"Endothelial $\it{ACVR1B}$ (AKI)",  "Endothelial",     "AKI_vs_Healthy_Ref", "ACVR1B", C_OCHRE),
        (r"Podocyte/PEC $\it{ACVR1B}$ (DKD)", "Podocyte_PEC",    "DKD_vs_Healthy_Ref", "ACVR1B", C_RED),
        (r"Prox. tubule $\it{FST}$ (DKD)",    "Proximal_Tubule", "DKD_vs_Healthy_Ref", "FST",    C_BLUE),
        (r"Distal/CD $\it{ACVR2B}$ (AKI)",    "Distal_CD",       "AKI_vs_Healthy_Ref", "ACVR2B", C_OCHRE),
        (r"Whole kidney $\it{INHBC}$ (DKD)",  "Whole_Kidney",    "DKD_vs_Healthy_Ref", "INHBC",  C_GRAY),
        (r"Distal/CD $\it{ACVR1C}$ (DKD)",    "Distal_CD",       "DKD_vs_Healthy_Ref", "ACVR1C", C_TEAL),
        (r"TAL $\it{ACVR1C}$ (DKD)",          "TAL",             "DKD_vs_Healthy_Ref", "ACVR1C", C_TEAL),
    ]
    y = np.arange(len(entries))[::-1]
    ax.axvline(0, color=C_CHAR, lw=0.7)
    for yi, (lbl, comp, ctr, gn, col) in zip(y, entries):
        r = df_de[(df_de["compartment"] == comp) & (df_de["contrast"] == ctr) & (df_de["gene"] == gn)].iloc[0]
        lfc, fdr = float(r["log2fc"]), float(r["exact_perm_fdr"])
        sig = fdr < 0.05
        ax.plot([0, lfc], [yi, yi], color=col, lw=1.25 if sig else 0.85, alpha=0.9 if sig else 0.6, zorder=2)
        ax.scatter([lfc], [yi], s=24 if sig else 19, facecolor=col if sig else "white", edgecolor=col, lw=1.0, zorder=4)
        tag = f"FDR = {fdr:.3f}" if sig else f"FDR = {fdr:.2f} (n.s.)"
        ax.text((lfc + 0.08) if lfc >= 0 else 0.08, yi, tag, ha="left", va="center", fontsize=5.3,
                fontweight="bold" if sig else "normal", color=C_CHAR if sig else C_GRAY)
    ax.set_yticks(y); ax.set_yticklabels([x[0] for x in entries], fontsize=5.5)
    ax.set_xlim(-1.45, 2.05); ax.set_ylim(-0.6, len(entries) - 0.4)
    ax.set_xlabel(r"Donor-level pseudobulk $\log_2\mathrm{FC}$")
    ax.text(0.0, 1.03, "KPMP exact donor permutation", transform=ax.transAxes, fontsize=5.9, color=C_GRAY)
    if show_tag:
        panel_tag(ax, "c", x=-0.46, y=1.08)


def figs1_panel_d(ax, d, show_tag=True):
    df_gse = d["df_gse"]
    order = ["INHBA", "FST", "FSTL3", "SMAD2", "SMAD4", "SMAD3", "ACVR2B", "ACVR2A",
             "ACVR1B", "SMAD7", "ACVR1", "INHBB", "ACVR1C", "INHBC", "INHBE"]
    df_g = df_gse.set_index("gene").loc[order].reset_index()
    y = np.arange(len(df_g))[::-1]
    ax.axvline(0, color=C_CHAR, lw=0.7)
    ax.axhline(1.5, color=C_LGRAY, ls="--", lw=0.7)

    for yi, r in zip(y, df_g.itertuples()):
        if r.gene in ("INHBC", "INHBE"):
            ax.text(0.015, yi, "Absent in all 36 biopsies", va="center", ha="left", fontsize=5.3, style="italic", color=C_GRAY)
            continue
        lfc, fdr = float(r.adn_vs_ctrl_lfc), float(r.adn_vs_ctrl_fdr)
        sig = np.isfinite(fdr) and fdr < 0.05
        col = C_RED if (sig and lfc > 0) else (C_BLUE if (sig and lfc < 0) else C_GRAY)
        ax.plot([0, lfc], [yi, yi], color=col, lw=1.2 if sig else 0.85, alpha=0.9 if sig else 0.55, zorder=2)
        ax.scatter([lfc], [yi], s=21 if sig else 15, facecolor=col if sig else "white", edgecolor=col, lw=0.9, zorder=4)
        if sig:
            ax.text(lfc + (0.015 if lfc >= 0 else -0.015), yi, f"FDR = {fdr:.3f}",
                    ha="left" if lfc >= 0 else "right", va="center", fontsize=5.2, fontweight="bold", color=C_CHAR)
        elif r.gene == "ACVR1C":
            ax.text(lfc - 0.015, yi, "n.s.", ha="right", va="center", fontsize=5.1, color=C_GRAY)

    ax.set_yticks(y); ax.set_yticklabels([rf"$\it{{{g}}}$" for g in df_g["gene"]], fontsize=5.6)
    ax.set_xlim(-0.26, 0.44); ax.set_ylim(-0.7, len(df_g) - 0.3)
    ax.set_xlabel(r"Advanced DN vs. control $\log_2\mathrm{FC}$")
    ax.text(0.0, 1.03, "GSE142025 biopsies (n = 36)", transform=ax.transAxes, fontsize=5.9, color=C_GRAY)
    if show_tag:
        panel_tag(ax, "d", x=-0.24, y=1.08)


def build_figs1():
    d = load_figs1_data()
    fig = plt.figure(figsize=(7.20, 6.20), facecolor="white")
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.08, 1.0], hspace=0.48, wspace=0.46)
    axA = fig.add_subplot(gs[0, 0]); figs1_panel_a(fig, axA, d, True)
    axB = fig.add_subplot(gs[0, 1]); figs1_panel_b(axB, d, True)
    axC = fig.add_subplot(gs[1, 0]); figs1_panel_c(axC, d, True)
    axD = fig.add_subplot(gs[1, 1]); figs1_panel_d(axD, d, True)
    save_composite(fig, "FigS1_Kidney_Activin_Niche_Crafted")

    export_standalone(lambda f: figs1_panel_a(f, f.add_subplot(111), d, False), (4.0, 3.2), "FigS1_panel_a")
    export_standalone(lambda f: figs1_panel_b(f.add_subplot(111), d, False), (3.4, 2.9), "FigS1_panel_b")
    export_standalone(lambda f: figs1_panel_c(f.add_subplot(111), d, False), (3.8, 3.0), "FigS1_panel_c")
    export_standalone(lambda f: figs1_panel_d(f.add_subplot(111), d, False), (3.4, 3.2), "FigS1_panel_d")


# ==============================================================================
# OPTIONAL 3D ALPHAFOLD STRUCTURE RENDER SCRIPTS (PyMOL & ChimeraX, Real Coords)
# ==============================================================================
def write_3d_render_recipes():
    pml = """# Reproducible matte-shaded AlphaFold DB v6 3D render script (PyMOL)
# Real coordinates from local alphafold_v16/: CST3 (P01034, compact), HAVCR1 (Q96D42, glycosylated ectodomain), INHBC (P55103, p.R322Q)
bg_color white
set ray_opaque_background, 0
set antialias, 2
set ray_trace_mode, 1
set ray_shadow, 0
set ambient, 0.45
set direct, 0.55
set specular, 0.15
set shininess, 15
set cartoon_fancy_helices, 1
set cartoon_smooth_loops, 1
set depth_cue, 0

# Example: Mature INHBC (residues 237-352) highlighting missense p.R322Q (residue 322)
load ../../01_raw_data_intake/PlanB_KIReports/alphafold_v16/AF-P55103-F1.pdb.gz, inhbc_full
create inhbc_mature, inhbc_full and resi 237-352
hide everything
show cartoon, inhbc_mature
color 0x2A7B6F, inhbc_mature
show sticks, inhbc_mature and resi 322
color 0xB83A2D, inhbc_mature and resi 322
orient inhbc_mature
zoom inhbc_mature, 4
ray 2400, 1800
png panels_vector/Render3D_INHBC_mature_R322.png, dpi=600
"""
    cxc = """# Reproducible matte-shaded AlphaFold DB v6 3D render script (UCSF ChimeraX)
set bgColor white
lighting soft
graphics silhouettes true width 1.5
open ../../01_raw_data_intake/PlanB_KIReports/alphafold_v16/AF-P55103-F1.pdb.gz
hide atoms
hide #1:1-236 cartoons
show #1:237-352 cartoons
color #1:237-352 #2A7B6F
show #1:322 atoms
style #1:322 stick
color #1:322 #B83A2D
view #1:237-352
save panels_vector/Render3D_INHBC_mature_R322_chimerax.png width 2400 height 1800 supersample 4 transparentBackground true
"""
    with open(os.path.join(OUT_DIR, "render_3d_inhbc_alphafold.pml"), "w", encoding="utf-8") as f:
        f.write(pml)
    with open(os.path.join(OUT_DIR, "render_3d_inhbc_alphafold.cxc"), "w", encoding="utf-8") as f:
        f.write(cxc)
    print("  [3D Scripts] render_3d_inhbc_alphafold.pml + .cxc")


if __name__ == "__main__":
    print("=== Rendering v19.0 Scientific-Figure-Craft Suite (7.20 in, Arial, 600 DPI + Editable Vectors) ===")
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_figs1()
    write_3d_render_recipes()
    print(f"=== Done! Originals preserved in Paper1_v19_Frozen_Lock/; crafted suite in {OUT_DIR} ===")
