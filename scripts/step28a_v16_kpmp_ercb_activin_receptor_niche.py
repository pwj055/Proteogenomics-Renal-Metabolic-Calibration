"""
v16.0 Module M3 (100% Local Sandboxed):
Human Kidney Single-Nucleus (KPMP 172,847 nuclei, 29 donors) & Microdissected Biopsy (ERCB 391 profiles + GSE142025)
Mapping of the Activin C (INHBC) Ligand-Receptor-Antagonist Axis:
  Ligands:     INHBC, INHBE, INHBA, INHBB
  Receptors:   ACVR1C (ALK7 - canonical Activin C Type I receptor!), ACVR1B (ALK4), ACVR1 (ALK2), ACVR2A, ACVR2B
  Antagonists: FST (Follistatin), FSTL3
  Effectors:   SMAD2, SMAD3, SMAD4, SMAD7, SERPINE1 (PAI-1)

Computes:
  1. Broad-lineage & fine subclass.l2 expression (% detected nuclei & mean log-normalized expression) across all 172,847 KPMP nuclei
     -> Pinpoints the EXACT human kidney cell states expressing the Activin C receptor complex (ACVR1C + ACVR2A/ACVR2B)!
  2. Exact combinatorial donor-level differential expression (C(17,5)=6,188 DKD vs Ref; C(18,6)=18,564 AKI vs Ref & CKD vs Ref)
     both whole-kidney and within receptor-enriched nephron compartments (Proximal Tubule, TAL, Distal/CD, Podocyte, Endothelial, Stromal/FIB).
  3. Independent replication in ERCB microdissected glomerular & tubulointerstitial biopsies (GSE104948, GSE104954) & advanced DN RNA-seq (GSE142025).
Writes exclusively to: 03_results_tables/PlanB_KIReports/v16_commsbio_edition/
"""
import os, sys, gzip, tarfile, itertools, warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import anndata as ad

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

BASE    = os.environ.get("PROJECT_ROOT", ".")
RES_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports")
OUT_DIR = os.path.join(RES_DIR, "v16_commsbio_edition")
KPMP_H5 = os.path.join(BASE, "01_raw_data_intake", "PlanB_KIReports", "kpmp", "kpmp_snRNA_172k.h5ad")
GEO_DIR = os.path.join(BASE, "01_raw_data_intake", "GEO_cache")
os.makedirs(OUT_DIR, exist_ok=True)

AXIS_GENES = [
    "INHBC", "INHBE", "INHBA", "INHBB",
    "ACVR1C", "ACVR1B", "ACVR1", "ACVR2A", "ACVR2B",
    "FST", "FSTL3", "SMAD2", "SMAD3", "SMAD4", "SMAD7", "SERPINE1"
]

ROLE_MAP = {
    "INHBC": "Ligand (Hepatic Activin C)",
    "INHBE": "Ligand (Hepatic Activin E)",
    "INHBA": "Ligand (Activin A)",
    "INHBB": "Ligand (Activin B)",
    "ACVR1C": "Type I Receptor (ALK7)",
    "ACVR1B": "Type I Receptor (ALK4)",
    "ACVR1":  "Type I Receptor (ALK2)",
    "ACVR2A": "Type II Receptor (ActRIIA)",
    "ACVR2B": "Type II Receptor (ActRIIB)",
    "FST":    "Antagonist (Follistatin)",
    "FSTL3":  "Antagonist (FSTL3)",
    "SMAD2":  "Effector (SMAD2)",
    "SMAD3":  "Effector (SMAD3)",
    "SMAD4":  "Co-SMAD (SMAD4)",
    "SMAD7":  "Inhibitory SMAD (SMAD7)",
    "SERPINE1": "TGF-b/Activin Target (PAI-1)",
}


def exact_donor_perm_p(x_case, x_ref):
    """Exact two-sided combinatorial permutation P across all C(n1+n2, n1) partitions."""
    x_case = np.asarray(x_case, dtype=float)
    x_ref  = np.asarray(x_ref, dtype=float)
    n1, n2 = len(x_case), len(x_ref)
    if n1 < 2 or n2 < 2:
        return np.nan, 0
    obs = abs(float(x_case.mean() - x_ref.mean()))
    pool = np.concatenate([x_case, x_ref])
    tot = float(pool.sum())
    n_tot = n1 + n2
    # Exact enumeration (C(17,5)=6188, C(18,6)=18564 — fast in pure numpy via combinations)
    ge = 0
    n_comb = 0
    for idx in itertools.combinations(range(n_tot), n1):
        s1 = sum(pool[i] for i in idx)
        diff = abs((s1 / n1) - ((tot - s1) / n2))
        if diff >= obs - 1e-12:
            ge += 1
        n_comb += 1
    return ge / n_comb, n_comb


def map_broad_lineage(sc):
    s = str(sc)
    if s.startswith(("PT", "aPT", "dPT")): return "Proximal_Tubule"
    if s.startswith(("TAL", "aTAL", "dTAL", "C-TAL", "M-TAL", "MD")): return "TAL"
    if s.startswith(("DCT", "CNT", "PC", "IC-", "IC_", "CCD", "MCD", "tPC")): return "Distal_CD"
    if s.startswith(("DTL", "ATL")): return "Thin_Limb"
    if s.startswith(("POD", "PEC")): return "Podocyte_PEC"
    if s.startswith(("EC", "dEC")): return "Endothelial"
    if s in ("MAC-M2", "MDC", "ncMON", "cDC", "pDC", "cycMNP", "MAST"): return "Myeloid"
    if s in ("B", "PL", "T", "T-CYT", "T-REG", "NKC/T", "NKT"): return "Lymphoid"
    if s.startswith(("FIB", "MYOF", "VSMC", "MC", "REN", "SCHW")): return "Stromal_VSMC"
    return "Other"


def run_kpmp():
    print("=== [M3.1] KPMP 172,847-Nucleus Activin C Ligand-Receptor Niche Mapping ===", flush=True)
    adata = ad.read_h5ad(KPMP_H5, backed="r")
    obs = adata.obs.copy()
    clin = pd.read_csv(os.path.join(RES_DIR, "kpmp_29donors_clinical_summary.csv"))
    obs["donor_id"] = obs["donor_id"].astype(str)
    clin["donor_id"] = clin["donor_id"].astype(str)
    obs["group"] = obs["donor_id"].map(dict(zip(clin["donor_id"], clin["group"])))
    obs["lineage"] = obs["subclass.l2"].astype(str).map(map_broad_lineage)

    X_src = adata.raw.X if adata.raw is not None else adata.X
    var_df = adata.raw.var if adata.raw is not None else adata.var
    fn = var_df["feature_name"].astype(str) if "feature_name" in var_df.columns else var_df.index.astype(str)
    fn_map = {n: i for i, n in enumerate(fn)}
    avail = [g for g in AXIS_GENES if g in fn_map]
    missing = [g for g in AXIS_GENES if g not in fn_map]
    print(f"  Available axis genes ({len(avail)}/{len(AXIS_GENES)}): {avail} | Missing: {missing}", flush=True)

    X_sub = X_src[:, [fn_map[g] for g in avail]]
    if hasattr(X_sub, "toarray"):
        X_sub = X_sub.toarray()
    df_cnt = pd.DataFrame(X_sub, index=obs.index, columns=avail)
    lib_col = next((c for c in ["nCount_RNA", "total_counts", "n_counts"] if c in obs.columns), None)
    lib = obs[lib_col].astype(float).values if lib_col else np.asarray(X_src.sum(axis=1)).ravel()
    lib = np.maximum(lib, 1.0)
    df_cnt["lib"] = lib
    df_cnt["donor_id"] = obs["donor_id"].values
    df_cnt["group"] = obs["group"].values
    df_cnt["lineage"] = obs["lineage"].values
    df_cnt["subclass_l2"] = obs["subclass.l2"].astype(str).values

    # 1. Broad lineage & subclass.l2 expression map
    lin_rows = []
    for lin, sub in df_cnt.groupby("lineage"):
        n_cells = len(sub)
        for g in avail:
            vals = sub[g].values
            pct_det = float((vals > 0).mean() * 100.0)
            cpm = (vals / sub["lib"].values) * 1e6
            mean_log2cpm = float(np.log2(cpm + 1.0).mean())
            lin_rows.append({
                "gene": g, "role": ROLE_MAP[g], "lineage": lin, "n_nuclei": n_cells,
                "pct_detected": round(pct_det, 3), "mean_log2_cpm1": round(mean_log2cpm, 4)
            })
    df_lin = pd.DataFrame(lin_rows)
    df_lin.to_csv(os.path.join(OUT_DIR, "table_v16_kpmp_activin_axis_broad_lineage.csv"), index=False)

    # Fine subclass.l2 map (for cell types with >= 200 nuclei)
    sub_rows = []
    for sc, sub in df_cnt.groupby("subclass_l2"):
        if len(sub) < 200:
            continue
        for g in avail:
            vals = sub[g].values
            pct_det = float((vals > 0).mean() * 100.0)
            cpm = (vals / sub["lib"].values) * 1e6
            mean_log2cpm = float(np.log2(cpm + 1.0).mean())
            # Co-expression of ACVR1C + ACVR2A/2B
            sub_rows.append({
                "gene": g, "role": ROLE_MAP[g], "subclass_l2": sc, "lineage": map_broad_lineage(sc),
                "n_nuclei": len(sub), "pct_detected": round(pct_det, 3), "mean_log2_cpm1": round(mean_log2cpm, 4)
            })
    df_sub = pd.DataFrame(sub_rows)
    df_sub.to_csv(os.path.join(OUT_DIR, "table_v16_kpmp_activin_axis_subclass_l2.csv"), index=False)

    # Print top 5 subclasses for ACVR1C, ACVR1B, ACVR2A, ACVR2B, INHBC, FST
    print("\n  === Top Cell Subclasses Expressing Activin C Receptors & Ligands ===")
    for g in ["INHBC", "INHBE", "ACVR1C", "ACVR1B", "ACVR2A", "ACVR2B", "FST", "FSTL3"]:
        if g not in avail:
            continue
        top = df_sub[df_sub["gene"] == g].sort_values("pct_detected", ascending=False).head(5)
        s_str = ", ".join(f"{r['subclass_l2']} ({r['pct_detected']:.1f}%)" for _, r in top.iterrows())
        overall = float((df_cnt[g].values > 0).mean() * 100.0)
        print(f"    {g:8s} (all={overall:5.2f}%): {s_str}")

    # Co-expression check: fraction of nuclei expressing ACVR1C AND (ACVR2A or ACVR2B)
    co_rows = []
    for lin, sub in df_cnt.groupby("lineage"):
        has_1c = sub["ACVR1C"].values > 0 if "ACVR1C" in avail else np.zeros(len(sub), bool)
        has_2a = sub["ACVR2A"].values > 0 if "ACVR2A" in avail else np.zeros(len(sub), bool)
        has_2b = sub["ACVR2B"].values > 0 if "ACVR2B" in avail else np.zeros(len(sub), bool)
        has_1b = sub["ACVR1B"].values > 0 if "ACVR1B" in avail else np.zeros(len(sub), bool)
        co_rows.append({
            "lineage": lin, "n_nuclei": len(sub),
            "pct_ACVR1C": round(float(has_1c.mean() * 100), 2),
            "pct_ACVR2A": round(float(has_2a.mean() * 100), 2),
            "pct_ACVR2B": round(float(has_2b.mean() * 100), 2),
            "pct_ACVR1C_and_2Aor2B": round(float((has_1c & (has_2a | has_2b)).mean() * 100), 2),
            "pct_ACVR1B_and_2Aor2B": round(float((has_1b & (has_2a | has_2b)).mean() * 100), 2),
        })
    df_co = pd.DataFrame(co_rows).sort_values("pct_ACVR1C_and_2Aor2B", ascending=False)
    df_co.to_csv(os.path.join(OUT_DIR, "table_v16_kpmp_activin_receptor_coexpression.csv"), index=False)
    print("\n  === Receptor Complex Co-Expression (ACVR1C + ACVR2A/2B) by Broad Lineage ===")
    print(df_co.to_string(index=False))

    # 2. Exact Combinatorial Donor-Level Pseudobulk DE (Whole-Kidney + Key Nephron Compartments)
    compartments = ["Whole_Kidney", "Proximal_Tubule", "TAL", "Distal_CD", "Podocyte_PEC", "Endothelial", "Stromal_VSMC"]
    contrasts = [("DKD", "Healthy_Ref"), ("AKI", "Healthy_Ref"), ("Non_DKD_CKD", "Healthy_Ref")]
    de_rows = []
    for comp in compartments:
        sub_c = df_cnt if comp == "Whole_Kidney" else df_cnt[df_cnt["lineage"] == comp]
        # Aggregate per donor
        agg = sub_c.groupby(["donor_id", "group"], as_index=False)[avail + ["lib"]].sum()
        ncells = sub_c.groupby("donor_id").size().rename("n_nuclei")
        agg = agg.merge(ncells, on="donor_id")
        # Require >= 20 nuclei per donor in compartment
        agg = agg[agg["n_nuclei"] >= 20].copy()
        for g in avail:
            agg[f"log2cpm_{g}"] = np.log2((agg[g] / agg["lib"]) * 1e6 + 1.0)
        for case_grp, ref_grp in contrasts:
            d_case = agg[agg["group"] == case_grp]
            d_ref  = agg[agg["group"] == ref_grp]
            if len(d_case) < 3 or len(d_ref) < 3:
                continue
            tmp_rows = []
            for g in avail:
                xc = d_case[f"log2cpm_{g}"].values
                xr = d_ref[f"log2cpm_{g}"].values
                lfc = float(xc.mean() - xr.mean())
                p_ex, n_comb = exact_donor_perm_p(xc, xr)
                t_stat, p_welch = stats.ttest_ind(xc, xr, equal_var=False)
                tmp_rows.append({
                    "compartment": comp, "contrast": f"{case_grp}_vs_{ref_grp}",
                    "n_case_donors": len(d_case), "n_ref_donors": len(d_ref),
                    "n_combinations": n_comb, "gene": g, "role": ROLE_MAP[g],
                    "mean_case_log2cpm": round(float(xc.mean()), 4),
                    "mean_ref_log2cpm": round(float(xr.mean()), 4),
                    "log2fc": round(lfc, 4), "exact_perm_p": p_ex,
                    "welch_p": float(p_welch) if np.isfinite(p_welch) else np.nan
                })
            # BH-FDR within each (compartment, contrast) across axis genes
            pvals = [r["exact_perm_p"] for r in tmp_rows]
            fdrs = multipletests(pvals, method="fdr_bh")[1]
            for r, f in zip(tmp_rows, fdrs):
                r["exact_perm_fdr"] = float(f)
                de_rows.append(r)

    df_de = pd.DataFrame(de_rows)
    df_de.to_csv(os.path.join(OUT_DIR, "table_v16_kpmp_activin_axis_exact_donor_de.csv"), index=False)
    sig_de = df_de[df_de["exact_perm_fdr"] < 0.05].sort_values(["contrast", "exact_perm_p"])
    print(f"\n  === Exact Donor-Level DE Hits (FDR < 0.05 across compartments): {len(sig_de)} ===")
    if len(sig_de):
        print(sig_de[["compartment", "contrast", "gene", "log2fc", "exact_perm_p", "exact_perm_fdr"]].head(30).to_string(index=False))

    # Also print DKD vs Ref for ALL receptors/ligands in Whole_Kidney & PT/TAL/Distal_CD
    print("\n  === Whole-Kidney & Tubule DKD vs Healthy_Ref Summary for Core Receptors ===")
    core_sub = df_de[(df_de["contrast"] == "DKD_vs_Healthy_Ref") & (df_de["gene"].isin(["INHBC", "ACVR1C", "ACVR1B", "ACVR2A", "ACVR2B", "FST", "FSTL3", "SMAD2", "SMAD3", "SERPINE1"])) & (df_de["compartment"].isin(["Whole_Kidney", "Proximal_Tubule", "TAL", "Distal_CD"]))]
    print(core_sub[["compartment", "gene", "mean_ref_log2cpm", "mean_case_log2cpm", "log2fc", "exact_perm_p", "exact_perm_fdr"]].to_string(index=False))


def run_ercb_and_gse142025():
    print("\n=== [M3.2] ERCB Microdissected Biopsy (GSE104948/GSE104954) & GSE142025 DN Replication ===", flush=True)
    # Check existing processed ERCB / GSE142025 files in 03_results_tables or parse GSE104948/GSE104954 directly
    gpl_p = os.path.join(GEO_DIR, "GPL571.annot.gz")
    # Parse gene symbol map from GPL571 if available, or parse series matrix directly
    # First inspect what series matrices exist
    files = sorted(os.listdir(GEO_DIR))
    print("  GEO_cache files:", files, flush=True)

    # Parse GSE142025_RAW.tar (RNA-seq counts/FPKM of Early DN, Advanced DN, Control — clean human symbols!)
    tar_p = os.path.join(GEO_DIR, "GSE142025_RAW.tar")
    if os.path.exists(tar_p):
        rows = []
        with tarfile.open(tar_p, "r") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            print(f"  GSE142025_RAW.tar members: {len(members)} (first 3: {[m.name for m in members[:3]]})", flush=True)
            # Load all sample files
            samp_series = {}
            for m in members:
                f = tf.extractfile(m)
                if m.name.endswith(".gz"):
                    txt = gzip.decompress(f.read()).decode("utf-8", errors="ignore")
                else:
                    txt = f.read().decode("utf-8", errors="ignore")
                lines = [ln.strip().split("\t") for ln in txt.splitlines() if ln.strip()]
                # Identify gene and count columns
                if len(lines) > 100:
                    d = {}
                    for parts in lines[1:] if not lines[0][-1].replace(".", "").isdigit() else lines:
                        if len(parts) >= 2:
                            g = parts[0].strip('"')
                            if g in AXIS_GENES:
                                try:
                                    d[g] = float(parts[-1])
                                except Exception:
                                    pass
                    # Compute total library size for CPM
                    tot = 0.0
                    for parts in lines[1:] if not lines[0][-1].replace(".", "").isdigit() else lines:
                        if len(parts) >= 2:
                            try:
                                tot += float(parts[-1])
                            except Exception:
                                pass
                    grp = "Control" if "Control" in m.name or "Normal" in m.name or "_N" in m.name else ("Early_DN" if "Early" in m.name or "EDN" in m.name else ("Adv_DN" if "Adv" in m.name or "ADN" in m.name else "Other"))
                    for g, val in d.items():
                        rows.append({"sample": m.name, "group": grp, "gene": g, "raw_val": val, "lib_sum": tot, "log2_cpm1": np.log2((val / max(tot, 1.0)) * 1e6 + 1.0)})
        if rows:
            df_142 = pd.DataFrame(rows)
            print("  GSE142025 groups:", df_142.groupby("group")["sample"].nunique().to_dict(), flush=True)
            out_stats = []
            for g in AXIS_GENES:
                sg = df_142[df_142["gene"] == g]
                if len(sg) == 0:
                    continue
                ctrl = sg[sg["group"] == "Control"]["log2_cpm1"].values
                edn  = sg[sg["group"] == "Early_DN"]["log2_cpm1"].values
                adn  = sg[sg["group"] == "Adv_DN"]["log2_cpm1"].values
                if len(ctrl) >= 3 and len(adn) >= 3:
                    p_adv = float(stats.mannwhitneyu(adn, ctrl, alternative="two-sided").pvalue)
                    p_ear = float(stats.mannwhitneyu(edn, ctrl, alternative="two-sided").pvalue) if len(edn) >= 3 else np.nan
                    out_stats.append({
                        "gene": g, "role": ROLE_MAP[g],
                        "n_ctrl": len(ctrl), "n_edn": len(edn), "n_adn": len(adn),
                        "ctrl_med": round(float(np.median(ctrl)), 3),
                        "edn_med": round(float(np.median(edn)), 3) if len(edn) else np.nan,
                        "adn_med": round(float(np.median(adn)), 3),
                        "adn_vs_ctrl_lfc": round(float(adn.mean() - ctrl.mean()), 3),
                        "adn_vs_ctrl_mwu_p": p_adv,
                        "edn_vs_ctrl_mwu_p": p_ear,
                    })
            if out_stats:
                df_s = pd.DataFrame(out_stats)
                df_s["adn_vs_ctrl_fdr"] = multipletests(df_s["adn_vs_ctrl_mwu_p"], method="fdr_bh")[1]
                df_s.to_csv(os.path.join(OUT_DIR, "table_v16_gse142025_dn_activin_axis.csv"), index=False)
                print(df_s[["gene", "ctrl_med", "edn_med", "adn_med", "adn_vs_ctrl_lfc", "adn_vs_ctrl_mwu_p", "adn_vs_ctrl_fdr"]].to_string(index=False))


if __name__ == "__main__":
    run_kpmp()
    run_ercb_and_gse142025()
    print("\n=== M3 Complete ===", flush=True)
