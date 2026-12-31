"""
v16.0 Module M1 Part B (100% Local Sandboxed — Pure NumPy + SciPy cKDTree):
Computes True 3D Structural Biophysics from AlphaFold DB Human Structures + GTEx v8 54-Tissue Synthesis Origin
across ALL 2,905 UKB-PPP Olink Plasma Proteins:
  1. 3D Gyration Tensor on circulating/mature chain (trimmed signal peptide where annotated):
     - Full-chain Radius of Gyration (Rg_all, Angstroms) & Folded-core Rg (pLDDT >= 70, Rg_core)
     - Oligomer-adjusted effective hydrodynamic radius Rh_eff = Rg_all * 1.29 * (oligo_mult ** (1/3))
     - 3D Shape Asphericity Delta in [0, 1] (0 = sphere, 1 = rigid rod) from gyration tensor eigenvalues
     - Intrinsically Disordered Region (IDR) fraction (pLDDT < 50 & pLDDT < 70)
  2. Exact Shrake-Rupley 3D Solvent-Accessible Surface Area (SASA, probe=1.4 A, Fibonacci n=42 sphere points):
     - Total SASA (A^2), Surface-to-Volume ratio, Compactness
     - Per-residue Relative Solvent Accessibility (RSA = SASA / Tien-2013 MaxASA)
     - True 3D Solvent-Exposed Net Surface Charge at pH 7.4 (RSA-weighted Q_surf_pH74 & binary RSA>0.25 Q_exp25)
     - 3D Surface Charge Density (e / 1,000 A^2) & Surface Charge Dipole Moment (e * A)
     - Contrast vs buried core charge & 1D sequence theoretical pI!
  3. GTEx v8 54-Tissue Synthesis Origin:
     - Yanai tissue specificity index (tau), primary synthesis organ (Liver, Kidney, Blood/Immune, Adipose,
       Vascular, Brain, GI/Pancreas, Ubiquitous), log2(TPM+1) in Liver, Kidney Cortex, Adipose, Whole Blood.
  4. Hierarchical WLS & OLS Variance Decomposition (1D Monomer -> 1D Oligomer -> 3D AlphaFold Geometry ->
     + 3D SASA Surface Charge -> + GTEx Tissue Origin) + Formal Welch TOST Equivalence on 3D Surface Charge!
Writes strictly to: 03_results_tables/PlanB_KIReports/v16_commsbio_edition/
"""
import os, sys, gzip, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

BASE     = os.environ.get("PROJECT_ROOT", ".")
V13_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v13_tier1_upgrade")
AF_DIR   = os.path.join(BASE, "01_raw_data_intake", "PlanB_KIReports", "alphafold_v16")
GTEX_DIR = os.path.join(BASE, "01_raw_data_intake", "PlanB_KIReports", "gtex_v8")
OUT_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v16_commsbio_edition")
os.makedirs(OUT_DIR, exist_ok=True)

# Standard van der Waals radii (Bondi, Angstroms) + water probe 1.4 A
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90}
PROBE = 1.40

# Tien et al. (2013) theoretical MaxASA (A^2) per 3-letter amino acid
MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

# Henderson-Hasselbalch sidechain charge at physiological pH 7.4 (EMBOSS pKa)
PH = 7.4
RES_Q74 = {
    "LYS": +1.0 / (1.0 + 10.0 ** (PH - 10.8)),
    "ARG": +1.0 / (1.0 + 10.0 ** (PH - 12.5)),
    "HIS": +1.0 / (1.0 + 10.0 ** (PH - 6.5)),
    "ASP": -1.0 / (1.0 + 10.0 ** (3.9 - PH)),
    "GLU": -1.0 / (1.0 + 10.0 ** (4.1 - PH)),
    "CYS": -1.0 / (1.0 + 10.0 ** (8.5 - PH)),
    "TYR": -1.0 / (1.0 + 10.0 ** (10.1 - PH)),
}


def fibonacci_sphere(n=42):
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


SPHERE_PTS = fibonacci_sphere(42)


def analyze_single_pdb(args):
    acc, pdb_gz_path, has_sp = args
    if not os.path.exists(pdb_gz_path):
        return (acc, None)
    coords = []
    radii = []
    res_ids = []
    res_names = []
    plddts = []
    is_ca = []
    try:
        with gzip.open(pdb_gz_path, "rt", encoding="ascii", errors="ignore") as f:
            for ln in f:
                if not ln.startswith("ATOM  "):
                    continue
                atom = ln[12:16].strip()
                elem = ln[76:78].strip().upper()
                if not elem:
                    elem = atom[0].upper()
                if elem == "H":
                    continue
                resn = ln[17:20].strip().upper()
                resi = int(ln[22:26].strip())
                x = float(ln[30:38]); y = float(ln[38:46]); z = float(ln[46:54])
                bfac = float(ln[60:66])
                coords.append((x, y, z))
                radii.append(VDW.get(elem, 1.70) + PROBE)
                res_ids.append(resi)
                res_names.append(resn)
                plddts.append(bfac)
                is_ca.append(atom == "CA")
    except Exception:
        return (acc, None)

    if len(coords) < 30:
        return (acc, None)

    coords = np.asarray(coords, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    res_ids = np.asarray(res_ids, dtype=np.int32)
    plddts = np.asarray(plddts, dtype=np.float64)
    is_ca = np.asarray(is_ca, dtype=bool)
    res_names = np.asarray(res_names)

    # Trim N-terminal signal peptide (~22 residues) for secreted/membrane proteins to represent circulating form
    if has_sp and res_ids.max() > 45:
        keep = res_ids > 22
        if keep.sum() >= 30:
            coords = coords[keep]; radii = radii[keep]; res_ids = res_ids[keep]
            plddts = plddts[keep]; is_ca = is_ca[keep]; res_names = res_names[keep]

    ca_coords = coords[is_ca]
    ca_plddt = plddts[is_ca]
    n_res = len(ca_coords)
    if n_res < 15:
        return (acc, None)

    # 1. Gyration tensor & shape asphericity on C-alpha (all & folded core pLDDT >= 70)
    def gyration_stats(pts):
        com = pts.mean(axis=0)
        d = pts - com
        T = (d.T @ d) / len(pts)
        evals = np.maximum(np.linalg.eigvalsh(T), 0.0)
        tr = float(evals.sum())
        rg = float(np.sqrt(tr))
        if tr > 1e-8:
            lam_bar = tr / 3.0
            asph = float(1.5 * np.sum((evals - lam_bar) ** 2) / (tr ** 2))
            prolate_ratio = float(np.sqrt(evals[2] / max(evals[0], 1e-6)))
        else:
            asph, prolate_ratio = 0.0, 1.0
        return rg, asph, prolate_ratio, com

    rg_all, asph_all, elong_all, com_all = gyration_stats(ca_coords)
    idr50_frac = float((ca_plddt < 50.0).mean())
    idr70_frac = float((ca_plddt < 70.0).mean())
    mean_plddt = float(ca_plddt.mean())

    core_pts = ca_coords[ca_plddt >= 70.0]
    if len(core_pts) >= 15:
        rg_core, asph_core, elong_core, _ = gyration_stats(core_pts)
    else:
        rg_core, asph_core, elong_core = rg_all, asph_all, elong_all

    # 2. Vectorized Shrake-Rupley SASA via cKDTree
    tree = cKDTree(coords)
    max_r = float(radii.max())
    # Query neighbors within 2*max_r
    nbrs = tree.query_ball_point(coords, r=2.0 * max_r)
    n_atoms = len(coords)
    atom_sasa = np.zeros(n_atoms, dtype=np.float64)
    n_sp = len(SPHERE_PTS)
    pref = 4.0 * np.pi / n_sp

    for i in range(n_atoms):
        ni = nbrs[i]
        ri = radii[i]
        if len(ni) <= 1:
            atom_sasa[i] = 4.0 * np.pi * ri * ri
            continue
        # Remove self
        other = [j for j in ni if j != i]
        pts = coords[i] + ri * SPHERE_PTS  # (n_sp, 3)
        oc = coords[other]                 # (m, 3)
        or2 = radii[other] ** 2            # (m,)
        # Squared distances (n_sp, m)
        diff = pts[:, None, :] - oc[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        buried = np.any(d2 < or2[None, :], axis=1)
        exposed = n_sp - int(buried.sum())
        atom_sasa[i] = pref * (ri * ri) * exposed

    total_sasa = float(atom_sasa.sum())

    # 3. Aggregate SASA per residue -> RSA -> 3D Solvent-Exposed Net Surface Charge at pH 7.4
    uniq_res, inv_idx = np.unique(res_ids, return_inverse=True)
    res_sasa = np.bincount(inv_idx, weights=atom_sasa)
    # Representative resname & CA coord per residue
    first_idx = np.zeros(len(uniq_res), dtype=np.int32)
    for idx_pos in range(n_atoms - 1, -1, -1):
        first_idx[inv_idx[idx_pos]] = idx_pos
    ca_map = {}
    for k in np.where(is_ca)[0]:
        ca_map[res_ids[k]] = coords[k]

    q_total_seq = 0.0
    q_surf_rsa = 0.0
    q_exp25 = 0.0
    q_buried = 0.0
    pos_sasa = 0.0
    neg_sasa = 0.0
    dipole_vec = np.zeros(3, dtype=np.float64)

    for r_idx, rid in enumerate(uniq_res):
        rn = res_names[first_idx[r_idx]]
        q = RES_Q74.get(rn, 0.0)
        if q == 0.0:
            continue
        rsa = min(res_sasa[r_idx] / MAX_ASA.get(rn, 200.0), 1.0)
        q_total_seq += q
        q_surf_rsa += q * rsa
        if rsa >= 0.25:
            q_exp25 += q
            if q > 0:
                pos_sasa += res_sasa[r_idx]
            else:
                neg_sasa += res_sasa[r_idx]
            if rid in ca_map:
                dipole_vec += q * (ca_map[rid] - com_all)
        else:
            q_buried += q

    # Add N- and C-termini exposed charges (+0.94 and -1.00)
    q_surf_rsa += (1.0 / (1.0 + 10.0 ** (PH - 8.6))) - (1.0 / (1.0 + 10.0 ** (3.6 - PH)))
    q_exp25    += (1.0 / (1.0 + 10.0 ** (PH - 8.6))) - (1.0 / (1.0 + 10.0 ** (3.6 - PH)))
    surf_q_density = q_surf_rsa / max(total_sasa / 1000.0, 0.1)  # e per 1,000 A^2
    dipole_mag = float(np.linalg.norm(dipole_vec))
    # Approximate packing ratio: SASA / (4*pi*Rg^2) (higher = more extended/disordered)
    sasa_to_sphere = total_sasa / max(4.0 * np.pi * rg_all * rg_all, 1.0)

    return (acc, {
        "af_n_res": n_res,
        "af_mean_plddt": round(mean_plddt, 2),
        "af_idr50_frac": round(idr50_frac, 4),
        "af_idr70_frac": round(idr70_frac, 4),
        "af_rg_all_A": round(rg_all, 3),
        "af_rg_core_A": round(rg_core, 3),
        "af_asphericity": round(asph_all, 4),
        "af_asph_core": round(asph_core, 4),
        "af_elongation": round(elong_all, 3),
        "af_total_sasa_A2": round(total_sasa, 1),
        "af_sasa_to_sphere": round(sasa_to_sphere, 4),
        "af_q_surf_rsa_pH74": round(q_surf_rsa, 3),
        "af_q_exp25_pH74": round(q_exp25, 3),
        "af_q_buried_pH74": round(q_buried, 3),
        "af_surf_q_density_per1000A2": round(surf_q_density, 4),
        "af_pos_sasa_A2": round(pos_sasa, 1),
        "af_neg_sasa_A2": round(neg_sasa, 1),
        "af_dipole_eA": round(dipole_mag, 1),
    })


def load_gtex_origin(genes):
    gtex_p = os.path.join(GTEX_DIR, "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz")
    if not os.path.exists(gtex_p):
        print("  [WARN] GTEx median TPM file missing!", flush=True)
        return pd.DataFrame({"protein": list(genes)})
    print(f"=== Loading GTEx v8 54-Tissue Median TPM ({os.path.getsize(gtex_p)/1e6:.1f} MB) ===", flush=True)
    df_g = pd.read_csv(gtex_p, sep="\t", skiprows=2)
    tiss_cols = [c for c in df_g.columns if c not in ("Name", "Description")]
    sub = df_g[df_g["Description"].isin(genes)].copy()
    # Keep max-expressed entry if duplicated gene symbol
    sub["max_tpm"] = sub[tiss_cols].max(axis=1)
    sub = sub.sort_values("max_tpm", ascending=False).drop_duplicates("Description")

    liver_col = [c for c in tiss_cols if "Liver" in c][0]
    kid_cols  = [c for c in tiss_cols if "Kidney" in c]
    blood_col = [c for c in tiss_cols if "Whole Blood" in c][0]
    adip_cols = [c for c in tiss_cols if "Adipose" in c]
    vasc_cols = [c for c in tiss_cols if "Artery" in c]
    brain_cols= [c for c in tiss_cols if "Brain" in c]
    gi_cols   = [c for c in tiss_cols if any(k in c for k in ("Pancreas", "Stomach", "Small Intestine", "Colon"))]

    rows = []
    for _, r in sub.iterrows():
        vals = np.maximum(r[tiss_cols].values.astype(float), 0.0)
        lv = np.log2(vals + 1.0)
        mx = float(lv.max())
        tau = float(np.sum(1.0 - lv / mx) / (len(lv) - 1)) if mx > 0.1 else np.nan
        top_t = tiss_cols[int(np.argmax(vals))] if vals.max() > 0 else "None"
        # Broad synthesis organ category
        if tau is not np.nan and tau < 0.45:
            organ = "Ubiquitous"
        elif top_t == liver_col:
            organ = "Liver"
        elif top_t in kid_cols:
            organ = "Kidney"
        elif top_t == blood_col or "Spleen" in top_t or "EBV" in top_t:
            organ = "Blood_Immune"
        elif top_t in adip_cols:
            organ = "Adipose"
        elif top_t in vasc_cols:
            organ = "Vascular"
        elif top_t in brain_cols:
            organ = "Brain_Neural"
        elif top_t in gi_cols:
            organ = "GI_Pancreas"
        else:
            organ = "Other_Tissue"
        rows.append({
            "protein": r["Description"],
            "gtex_tau": round(tau, 4) if np.isfinite(tau) else np.nan,
            "gtex_top_tissue": top_t,
            "gtex_organ_group": organ,
            "gtex_max_log2tpm": round(mx, 3),
            "gtex_liver_log2tpm": round(float(np.log2(max(r[liver_col], 0.0) + 1.0)), 3),
            "gtex_kidney_log2tpm": round(float(np.log2(max(r[kid_cols].max(), 0.0) + 1.0)), 3),
            "gtex_blood_log2tpm": round(float(np.log2(max(r[blood_col], 0.0) + 1.0)), 3),
            "gtex_adipose_log2tpm": round(float(np.log2(max(r[adip_cols].max(), 0.0) + 1.0)), 3),
        })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    df_res = pd.read_csv(os.path.join(V13_DIR, "table_v13_proteome_2905_calibration_resource.csv"))
    df_res["acc_clean"] = df_res["uniprot_acc"].astype(str).str.strip().str.split("-").str[0]

    # Unique (acc_clean, has_sp) jobs
    jobs_map = {}
    for _, r in df_res.iterrows():
        acc = r["acc_clean"]
        if acc and acc != "nan" and acc not in jobs_map:
            has_sp = bool(r["has_signal_peptide"] == 1.0)
            jobs_map[acc] = (acc, os.path.join(AF_DIR, f"AF-{acc}-F1.pdb.gz"), has_sp)
    jobs = list(jobs_map.values())
    print(f"=== [M1.2] Computing AlphaFold 3D Gyration + Shrake-Rupley SASA Charge ({len(jobs)} structures) ===", flush=True)

    af_dict = {}
    workers = max(1, min(os.cpu_count() or 4, 12))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, (acc, res) in enumerate(ex.map(analyze_single_pdb, jobs, chunksize=16), 1):
            if res is not None:
                af_dict[acc] = res
            if idx % 500 == 0 or idx == len(jobs):
                print(f"  Processed {idx}/{len(jobs)} | valid 3D={len(af_dict)} ({time.time()-t0:.1f}s)", flush=True)

    df_af = pd.DataFrame.from_dict(af_dict, orient="index").reset_index().rename(columns={"index": "acc_clean"})
    df_gtex = load_gtex_origin(set(df_res["protein"].tolist()))

    m = df_res.merge(df_af, on="acc_clean", how="left").merge(df_gtex, on="protein", how="left")
    # Effective hydrodynamic Stokes radius combining AlphaFold 3D Rg + oligomer mult + N-glycan shell (+1.5 A per glycan approx)
    m["af_rh_mono_A"] = m["af_rg_all_A"] * 1.29
    m["af_rh_oligo_A"] = m["af_rh_mono_A"] * (m["oligo_mult"].fillna(1.0) ** (1.0 / 3.0))
    m["af_rh_glyc_oligo_A"] = m["af_rh_oligo_A"] * ((m["glyc_circ_mw_kda"] / m["circ_ectodomain_mw_kda"].clip(lower=1.0)).clip(lower=1.0) ** (1.0 / 3.0))
    # Sialic-acid adjusted 3D surface charge (-1.5e per exposed N-glycan added to RSA-exposed surface charge)
    m["af_q_surf_sialic_pH74"] = m["af_q_surf_rsa_pH74"] - 1.5 * m["n_nglyc_circ"].fillna(0.0)
    m["af_surf_sialic_density"] = m["af_q_surf_sialic_pH74"] / (m["af_total_sasa_A2"].clip(lower=100.0) / 1000.0)

    m.to_csv(os.path.join(OUT_DIR, "table_v16_proteome_2905_alphafold3d_gtex_master.csv"), index=False)
    print(f"  Saved master 3D table ({len(m)} rows, {m['af_rg_all_A'].notna().sum()} with AlphaFold 3D, {m['gtex_tau'].notna().sum()} with GTEx v8)", flush=True)

    # Hierarchical WLS Regression on Soluble Secreted background proteins (n ~ 760)
    sol = m[(m["is_bg"] == True) & (m["bio_class"] == "Soluble_Secreted")].dropna(
        subset=["egfr_sf_b", "egfr_sf_se", "glyc_circ_mw_kda", "oligo_eff_mw_kda",
                "af_rg_all_A", "af_rh_glyc_oligo_A", "af_asphericity", "af_idr50_frac",
                "af_surf_q_density_per1000A2", "af_surf_sialic_density", "gtex_tau", "gtex_liver_log2tpm"]
    ).copy()
    sol["w"] = 1.0 / (sol["egfr_sf_se"].values ** 2)
    sol["log10_mono_mw"]  = np.log10(sol["glyc_circ_mw_kda"])
    sol["log10_oligo_mw"] = np.log10(sol["oligo_eff_mw_kda"])
    sol["log10_rg_all"]   = np.log10(sol["af_rg_all_A"])
    sol["log10_rg_core"]  = np.log10(sol["af_rg_core_A"])
    sol["log10_rh_eff"]   = np.log10(sol["af_rh_glyc_oligo_A"])
    sol["log10_sasa"]     = np.log10(sol["af_total_sasa_A2"])
    sol["is_liver_dom"]   = (sol["gtex_organ_group"] == "Liver").astype(float)
    sol["is_kidney_dom"]  = (sol["gtex_organ_group"] == "Kidney").astype(float)
    sol["is_blood_dom"]   = (sol["gtex_organ_group"] == "Blood_Immune").astype(float)

    print(f"\n=== [M1.3] Hierarchical WLS Size/3D-Geometry/3D-Charge/Tissue-Origin Models (Soluble BG n={len(sol)}) ===", flush=True)
    y = sol["egfr_sf_b"].values
    w = sol["w"].values

    specs = [
        ("M0_1D_Monomer_MW",            ["log10_mono_mw"]),
        ("M1_1D_Oligomer_MW",           ["log10_oligo_mw"]),
        ("M2_3D_AlphaFold_Rg_only",     ["log10_rg_all"]),
        ("M3_3D_Effective_Rh_Oligo",    ["log10_rh_eff"]),
        ("M4_3D_Geom_Rh_Asph_IDR",      ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_sasa_to_sphere"]),
        ("M5_3D_Geom_plus_SASA_Charge", ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "af_surf_sialic_density"]),
        ("M6_Full_3D_plus_GTEx_Origin", ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "gtex_tau", "gtex_liver_log2tpm", "gtex_kidney_log2tpm", "gtex_blood_log2tpm", "gtex_adipose_log2tpm"]),
        ("M7_OligoMW_plus_3D_plus_GTEx",["log10_oligo_mw", "log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "gtex_tau", "gtex_liver_log2tpm", "gtex_kidney_log2tpm", "gtex_blood_log2tpm", "gtex_adipose_log2tpm"]),
    ]
    mod_rows = []
    coef_rows = []
    for name, cols in specs:
        X = sm.add_constant(sol[cols])
        fit = sm.WLS(y, X, weights=w).fit()
        mod_rows.append({
            "model": name, "n": len(sol), "k_predictors": len(cols),
            "wls_r2": round(float(fit.rsquared), 4),
            "wls_adj_r2": round(float(fit.rsquared_adj), 4),
            "aic": round(float(fit.aic), 2),
            "f_pval": float(fit.f_pvalue),
        })
        if name in ("M4_3D_Geom_Rh_Asph_IDR", "M5_3D_Geom_plus_SASA_Charge", "M6_Full_3D_plus_GTEx_Origin", "M7_OligoMW_plus_3D_plus_GTEx"):
            for c in cols:
                coef_rows.append({
                    "model": name, "predictor": c,
                    "beta": round(float(fit.params[c]), 4),
                    "se": round(float(fit.bse[c]), 4),
                    "t": round(float(fit.tvalues[c]), 3),
                    "p": float(fit.pvalues[c]),
                })
    df_mod = pd.DataFrame(mod_rows)
    df_coef = pd.DataFrame(coef_rows)
    df_mod.to_csv(os.path.join(OUT_DIR, "table_v16_alphafold3d_wls_model_comparison.csv"), index=False)
    df_coef.to_csv(os.path.join(OUT_DIR, "table_v16_alphafold3d_wls_coefficients.csv"), index=False)
    print(df_mod.to_string(index=False))
    print("\n--- Key Individual Predictor Effects (Full 3D + GTEx Model) ---")
    print(df_coef[df_coef["model"] == "M6_Full_3D_plus_GTEx_Origin"].to_string(index=False))

    # Spearman bivariate correlations across soluble secreted BG
    print("\n--- Bivariate Spearman Correlations with 0%-UKB eGFRcrea & BUN (Soluble BG) ---")
    biv_rows = []
    for col in ["glyc_circ_mw_kda", "oligo_eff_mw_kda", "af_rg_all_A", "af_rg_core_A", "af_rh_glyc_oligo_A",
                "af_asphericity", "af_idr50_frac", "af_total_sasa_A2", "af_q_surf_rsa_pH74",
                "af_surf_q_density_per1000A2", "af_surf_sialic_density", "af_dipole_eA",
                "gtex_tau", "gtex_liver_log2tpm", "gtex_kidney_log2tpm", "gtex_blood_log2tpm"]:
        sub_b = sol.dropna(subset=[col, "egfr_sf_b", "bun_sf_b"])
        re_, pe_ = stats.spearmanr(sub_b[col], sub_b["egfr_sf_b"])
        rb_, pb_ = stats.spearmanr(sub_b[col], sub_b["bun_sf_b"])
        biv_rows.append({"feature": col, "n": len(sub_b), "rho_egfr": round(re_, 4), "p_egfr": pe_, "rho_bun": round(rb_, 4), "p_bun": pb_})
    df_biv = pd.DataFrame(biv_rows)
    df_biv.to_csv(os.path.join(OUT_DIR, "table_v16_alphafold3d_bivariate_spearman.csv"), index=False)
    print(df_biv.to_string(index=False))

    # 3D SASA-Exposed Surface Charge TOST Equivalence Test (Sub-65 kDa Soluble BG: raw & sialic-acid adjusted!)
    sub65 = sol[sol["oligo_eff_mw_kda"] < 65.0].copy()
    tost_rows = []
    for m_lbl, col_q, lo_thr, hi_thr in [
        ("3D_SASA_SurfaceChargeDensity_pH74", "af_surf_q_density_per1000A2", -0.5, 0.5),
        ("3D_SASA_SialicAdjChargeDensity_pH74", "af_surf_sialic_density", -0.75, 0.25),
    ]:
        anionic = sub65[sub65[col_q] < lo_thr]["egfr_sf_b"].values
        neutral = sub65[(sub65[col_q] >= lo_thr) & (sub65[col_q] <= hi_thr)]["egfr_sf_b"].values
        cationic = sub65[sub65[col_q] > hi_thr]["egfr_sf_b"].values
        if len(anionic) < 10 or len(cationic) < 10:
            continue
        kw_h, kw_p = stats.kruskal(anionic, neutral, cationic)
        diff = float(anionic.mean() - cationic.mean())
        se = float(np.sqrt(anionic.var(ddof=1) / len(anionic) + cationic.var(ddof=1) / len(cationic)))
        df_w = ((anionic.var(ddof=1)/len(anionic) + cationic.var(ddof=1)/len(cationic))**2) / (
            (anionic.var(ddof=1)/len(anionic))**2/(len(anionic)-1) + (cationic.var(ddof=1)/len(cationic))**2/(len(cationic)-1)
        )
        tcrit = stats.t.ppf(0.95, df_w)
        ci90_lo, ci90_hi = diff - tcrit * se, diff + tcrit * se
        for delta in [0.10, 0.12, 0.15, 0.20]:
            p1 = float(1.0 - stats.t.cdf((diff + delta) / se, df_w))
            p2 = float(stats.t.cdf((diff - delta) / se, df_w))
            tost_rows.append({
                "metric": m_lbl,
                "n_anionic": len(anionic), "n_neutral": len(neutral), "n_cationic": len(cationic),
                "kw_H": round(float(kw_h), 4), "kw_p": float(kw_p),
                "delta": delta, "diff_anionic_minus_cationic": round(diff, 4), "se": round(se, 4),
                "ci90_lo": round(ci90_lo, 4), "ci90_hi": round(ci90_hi, 4), "tost_p": round(max(p1, p2), 5)
            })
    df_tost3d = pd.DataFrame(tost_rows)
    df_tost3d.to_csv(os.path.join(OUT_DIR, "table_v16_3d_sasa_charge_tost_audit.csv"), index=False)
    print("\n=== [M1.4] True 3D SASA-Exposed Surface Charge Audit (Sub-65 kDa Soluble BG) ===")
    print(df_tost3d.to_string(index=False))

    # Organ-of-origin breakdown for Soluble Secreted BG!
    print("\n=== [M1.5] GTEx Primary Synthesis Organ vs. eGFRcrea Slope (Soluble BG) ===")
    org_rows = []
    for org, sub_o in sol.groupby("gtex_organ_group"):
        if len(sub_o) >= 10:
            org_rows.append({
                "organ": org, "n": len(sub_o),
                "med_egfr_b": round(float(sub_o["egfr_sf_b"].median()), 4),
                "pct_egfr_fdr05": round(float((sub_o["egfr_fdr_proteome"] < 0.05).mean() * 100), 1),
                "med_rh_A": round(float(sub_o["af_rh_glyc_oligo_A"].median()), 1),
                "med_oligo_mw": round(float(sub_o["oligo_eff_mw_kda"].median()), 1),
                "med_bmi_b": round(float(sub_o["mvmr3_bmi_b"].median()), 4),
            })
    df_org = pd.DataFrame(org_rows).sort_values("med_egfr_b")
    df_org.to_csv(os.path.join(OUT_DIR, "table_v16_gtex_organ_origin_egfr_summary.csv"), index=False)
    print(df_org.to_string(index=False))


if __name__ == "__main__":
    main()
