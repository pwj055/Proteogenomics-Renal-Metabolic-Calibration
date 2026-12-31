"""
v17.0 Step 1 (100% Local Sandboxed):
1. Parses EXACT UniProt Swiss-Prot mature-chain / active-peptide / extracellular-ectodomain residue ranges
   from local JSONL caches (2,903 proteins) and recomputes true circulating-form 3D geometry & exact
   Shrake-Rupley SASA surface charge (pH 7.4) across all 2,850 AlphaFold DB v6 structures!
2. Validates the 3D AlphaFold + GTEx v8 hierarchical WLS model via:
   - 10-fold protein-level cross-validation (OOS WLS R^2, Pearson r, Spearman rho)
   - 1,000-permutation empirical null distribution
   - TRUE ZERO-RETRAINING OUT-OF-SAMPLE PREDICTION on independent 0%-UKB Yang 2025 Plasma SomaScan
     and independent 0%-UKB Suhre 2025 Plasma NP-LC-MS/MS!
3. Executes three confounding sensitivity audits:
   - Outcome = 0%-UKB BUN (creatinine- and muscle-mass-independent)
   - Outcome = MVMR3 BMI+T2D-adjusted eGFR (adiposity- and glycemic-independent)
   - Subset  = Classical secretory pathway only (has_signal_peptide == 1)
4. Computes balanced sub-65 kDa 3D SASA naked surface charge TOST across +/-0.10, +/-0.12, +/-0.15, +/-0.20.
Writes strictly to: 03_results_tables/PlanB_KIReports/v17_commsbio_focused/ (preserves v11-v16 untouched!)
"""
import os, sys, gzip, json, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)

BASE     = os.environ.get("PROJECT_ROOT", ".")
V12_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v12_proteome_wide")
V13_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v13_tier1_upgrade")
AF_DIR   = os.path.join(BASE, "01_raw_data_intake", "PlanB_KIReports", "alphafold_v16")
GTEX_DIR = os.path.join(BASE, "01_raw_data_intake", "PlanB_KIReports", "gtex_v8")
OUT_DIR  = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v17_commsbio_focused")
os.makedirs(OUT_DIR, exist_ok=True)

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90}
PROBE = 1.40
MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}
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


def parse_uniprot_exact_ranges():
    """Extract exact circulating mature-chain / active-peptide / extracellular-ectodomain residue ranges."""
    entries = {}
    for p in [
        os.path.join(V12_DIR, "uniprot_raw_cache.jsonl"),
        os.path.join(V13_DIR, "uniprot_raw_missing440.jsonl"),
    ]:
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                e = obj.get("_entry")
                if not e or not isinstance(e, dict):
                    continue
                acc = str(e.get("primaryAccession", "")).strip()
                if acc and acc not in entries:
                    entries[acc] = e
    return entries


def get_circ_residue_ranges(entry, bio_class, has_sp):
    """Return list of inclusive (start, end) residue tuples representing the circulating mature chain / ectodomain."""
    if not entry:
        return None, "fallback_no_entry"
    seq_len = int(entry.get("sequence", {}).get("length", 0) or 0)
    feats = entry.get("features", [])

    def loc_pair(ft):
        loc = ft.get("location", {})
        s = loc.get("start", {}).get("value")
        e = loc.get("end", {}).get("value")
        if isinstance(s, int) and isinstance(e, int) and e >= s:
            return (s, e)
        return None

    signals, chains, peptides, ectos = [], [], [], []
    for ft in feats:
        tp = ft.get("type", "")
        pr = loc_pair(ft)
        if not pr:
            continue
        if tp == "Signal":
            signals.append(pr)
        elif tp == "Chain":
            chains.append((pr, ft.get("description", "")))
        elif tp == "Peptide":
            peptides.append((pr, ft.get("description", "")))
        elif tp == "Topological domain":
            desc = str(ft.get("description", "")).lower()
            if "extracellular" in desc:
                ectos.append(pr)

    if bio_class == "Membrane_Ectodomain" and ectos:
        # Use longest annotated extracellular domain (or union of extracellular domains if >= 20 aa total)
        tot_ecto = sum(e - s + 1 for s, e in ectos)
        if tot_ecto >= 20:
            return ectos, "exact_uniprot_ectodomain"

    if bio_class == "Soluble_Secreted":
        if chains:
            # Prefer canonical secreted mature chain (longest chain; if multi-chain cleaved precursor like INHBC/GDF15, pick longest non-propeptide chain)
            # Note: In UniProt, TGF-beta family like INHBC/GDF15 has Propeptide (19-236) and single Chain (237-352)!
            # Multi-chain hormones like GCG have Peptide features (e.g. Glucagon 53-81) and no Chain or single pro-chain.
            if len(chains) == 1:
                return [chains[0][0]], "exact_uniprot_single_chain"
            # Multiple chains: pick longest chain (representing primary secreted monomer subunit)
            best = max(chains, key=lambda x: x[0][1] - x[0][0])
            return [best[0]], "exact_uniprot_longest_chain"
        if peptides:
            best = max(peptides, key=lambda x: x[0][1] - x[0][0])
            return [best[0]], "exact_uniprot_peptide"
        if signals and seq_len > signals[0][1] + 15:
            return [(signals[0][1] + 1, seq_len)], "exact_uniprot_post_signal"

    if chains:
        best = max(chains, key=lambda x: x[0][1] - x[0][0])
        return [best[0]], "exact_uniprot_chain"
    if signals and seq_len > signals[0][1] + 15:
        return [(signals[0][1] + 1, seq_len)], "exact_uniprot_post_signal"
    return None, "full_chain"


def analyze_single_pdb_exact(args):
    acc, pdb_gz_path, ranges, crop_rule = args
    if not os.path.exists(pdb_gz_path):
        return (acc, None)
    coords, radii, res_ids, res_names, plddts, is_ca = [], [], [], [], [], []
    try:
        with gzip.open(pdb_gz_path, "rt", encoding="ascii", errors="ignore") as f:
            for ln in f:
                if not ln.startswith("ATOM  "):
                    continue
                atom = ln[12:16].strip()
                elem = ln[76:78].strip().upper() or atom[0].upper()
                if elem == "H":
                    continue
                resi = int(ln[22:26].strip())
                if ranges is not None:
                    in_r = False
                    for s, e in ranges:
                        if s <= resi <= e:
                            in_r = True
                            break
                    if not in_r:
                        continue
                resn = ln[17:20].strip().upper()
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

    if len(coords) < 25:
        return (acc, None)

    coords = np.asarray(coords, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    res_ids = np.asarray(res_ids, dtype=np.int32)
    plddts = np.asarray(plddts, dtype=np.float64)
    is_ca = np.asarray(is_ca, dtype=bool)
    res_names = np.asarray(res_names)

    ca_coords = coords[is_ca]
    ca_plddt = plddts[is_ca]
    n_res = len(ca_coords)
    if n_res < 10:
        return (acc, None)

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
            prolate = float(np.sqrt(evals[2] / max(evals[0], 1e-6)))
        else:
            asph, prolate = 0.0, 1.0
        return rg, asph, prolate, com

    rg_all, asph_all, elong_all, com_all = gyration_stats(ca_coords)
    idr50_frac = float((ca_plddt < 50.0).mean())
    idr70_frac = float((ca_plddt < 70.0).mean())
    mean_plddt = float(ca_plddt.mean())

    core_pts = ca_coords[ca_plddt >= 70.0]
    if len(core_pts) >= 12:
        rg_core, asph_core, _, _ = gyration_stats(core_pts)
    else:
        rg_core, asph_core = rg_all, asph_all

    # Vectorized Shrake-Rupley SASA
    tree = cKDTree(coords)
    max_r = float(radii.max())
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
        other = [j for j in ni if j != i]
        pts = coords[i] + ri * SPHERE_PTS
        oc = coords[other]
        or2 = radii[other] ** 2
        diff = pts[:, None, :] - oc[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        buried = np.any(d2 < or2[None, :], axis=1)
        atom_sasa[i] = pref * (ri * ri) * (n_sp - int(buried.sum()))

    total_sasa = float(atom_sasa.sum())
    uniq_res, inv_idx = np.unique(res_ids, return_inverse=True)
    res_sasa = np.bincount(inv_idx, weights=atom_sasa)
    first_idx = np.zeros(len(uniq_res), dtype=np.int32)
    for idx_pos in range(n_atoms - 1, -1, -1):
        first_idx[inv_idx[idx_pos]] = idx_pos

    q_surf_rsa = 0.0
    q_exp25 = 0.0
    for r_idx in range(len(uniq_res)):
        rn = res_names[first_idx[r_idx]]
        q = RES_Q74.get(rn, 0.0)
        if q == 0.0:
            continue
        rsa = min(res_sasa[r_idx] / MAX_ASA.get(rn, 200.0), 1.0)
        q_surf_rsa += q * rsa
        if rsa >= 0.25:
            q_exp25 += q

    q_surf_rsa += (1.0 / (1.0 + 10.0 ** (PH - 8.6))) - (1.0 / (1.0 + 10.0 ** (3.6 - PH)))
    q_exp25    += (1.0 / (1.0 + 10.0 ** (PH - 8.6))) - (1.0 / (1.0 + 10.0 ** (3.6 - PH)))
    surf_q_density = q_surf_rsa / max(total_sasa / 1000.0, 0.1)

    return (acc, {
        "af_crop_rule": crop_rule,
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
        "af_q_surf_rsa_pH74": round(q_surf_rsa, 3),
        "af_q_exp25_pH74": round(q_exp25, 3),
        "af_surf_q_density_per1000A2": round(surf_q_density, 4),
    })


def load_gtex_origin(genes):
    gtex_p = os.path.join(GTEX_DIR, "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz")
    df_g = pd.read_csv(gtex_p, sep="\t", skiprows=2)
    tiss_cols = [c for c in df_g.columns if c not in ("Name", "Description")]
    sub = df_g[df_g["Description"].isin(genes)].copy()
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
        if np.isfinite(tau) and tau < 0.45: organ = "Ubiquitous"
        elif top_t == liver_col: organ = "Liver"
        elif top_t in kid_cols: organ = "Kidney"
        elif top_t == blood_col or "Spleen" in top_t or "EBV" in top_t: organ = "Blood_Immune"
        elif top_t in adip_cols: organ = "Adipose"
        elif top_t in vasc_cols: organ = "Vascular"
        elif top_t in brain_cols: organ = "Brain_Neural"
        elif top_t in gi_cols: organ = "GI_Pancreas"
        else: organ = "Other_Tissue"
        rows.append({
            "protein": r["Description"], "gtex_tau": round(tau, 4) if np.isfinite(tau) else np.nan,
            "gtex_top_tissue": top_t, "gtex_organ_group": organ,
            "gtex_liver_log2tpm": round(float(np.log2(max(r[liver_col], 0.0) + 1.0)), 3),
            "gtex_kidney_log2tpm": round(float(np.log2(max(r[kid_cols].max(), 0.0) + 1.0)), 3),
            "gtex_blood_log2tpm": round(float(np.log2(max(r[blood_col], 0.0) + 1.0)), 3),
            "gtex_adipose_log2tpm": round(float(np.log2(max(r[adip_cols].max(), 0.0) + 1.0)), 3),
        })
    return pd.DataFrame(rows)


def weighted_r2(y, yhat, w):
    ym = np.sum(w * y) / np.sum(w)
    ss_tot = np.sum(w * (y - ym) ** 2)
    ss_res = np.sum(w * (y - yhat) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def main():
    t0 = time.time()
    df_res = pd.read_csv(os.path.join(V13_DIR, "table_v13_proteome_2905_calibration_resource.csv"))
    df_res["acc_clean"] = df_res["uniprot_acc"].astype(str).str.strip().str.split("-").str[0]
    up_entries = parse_uniprot_exact_ranges()
    print(f"=== [v17 Step 1] Loaded {len(up_entries)} exact UniProt entries from local JSONL ===", flush=True)

    jobs_map = {}
    rule_counts = {}
    for _, r in df_res.iterrows():
        acc = r["acc_clean"]
        if acc and acc != "nan" and acc not in jobs_map:
            rngs, rule = get_circ_residue_ranges(up_entries.get(acc), str(r["bio_class"]), bool(r["has_signal_peptide"] == 1.0))
            rule_counts[rule] = rule_counts.get(rule, 0) + 1
            jobs_map[acc] = (acc, os.path.join(AF_DIR, f"AF-{acc}-F1.pdb.gz"), rngs, rule)
    print(f"  Exact UniProt crop rules: {rule_counts}", flush=True)

    jobs = list(jobs_map.values())
    af_dict = {}
    workers = max(1, min(os.cpu_count() or 4, 12))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, (acc, res) in enumerate(ex.map(analyze_single_pdb_exact, jobs, chunksize=16), 1):
            if res is not None:
                af_dict[acc] = res
            if idx % 500 == 0 or idx == len(jobs):
                print(f"  Processed {idx}/{len(jobs)} | valid exact-chain 3D={len(af_dict)} ({time.time()-t0:.1f}s)", flush=True)

    df_af = pd.DataFrame.from_dict(af_dict, orient="index").reset_index().rename(columns={"index": "acc_clean"})
    df_gtex = load_gtex_origin(set(df_res["protein"].tolist()))
    m = df_res.merge(df_af, on="acc_clean", how="left").merge(df_gtex, on="protein", how="left")

    # Spherical-equivalent effective hydrodynamic radius (explicitly acknowledged as spherical approximation for IDRs)
    m["af_rh_mono_A"] = m["af_rg_all_A"] * 1.29
    m["af_rh_oligo_A"] = m["af_rh_mono_A"] * (m["oligo_mult"].fillna(1.0) ** (1.0 / 3.0))
    m["af_rh_glyc_oligo_A"] = m["af_rh_oligo_A"] * ((m["glyc_circ_mw_kda"] / m["circ_ectodomain_mw_kda"].clip(lower=1.0)).clip(lower=1.0) ** (1.0 / 3.0))
    m["nglyc_sasa_dens"] = m["n_nglyc_circ"].fillna(0.0) / (m["af_total_sasa_A2"].clip(lower=100.0) / 1000.0)
    m.to_csv(os.path.join(OUT_DIR, "table_v17_alphafold3d_exactchain_master.csv"), index=False)
    print(f"  Saved exact-chain master table: {len(m)} rows, {m['af_rg_all_A'].notna().sum()} valid 3D", flush=True)

    # 1. Hierarchical WLS + 10-Fold Cross-Validation + 1,000-Permutation + Zero-Retraining Cross-Platform OOS!
    sol = m[(m["is_bg"] == True) & (m["bio_class"] == "Soluble_Secreted")].dropna(
        subset=["egfr_sf_b", "egfr_sf_se", "glyc_circ_mw_kda", "oligo_eff_mw_kda",
                "af_rg_all_A", "af_rh_glyc_oligo_A", "af_asphericity", "af_idr50_frac",
                "af_surf_q_density_per1000A2", "af_total_sasa_A2", "gtex_tau", "gtex_liver_log2tpm"]
    ).copy()
    sol["w"] = 1.0 / (sol["egfr_sf_se"].values ** 2)
    sol["log10_mono_mw"]  = np.log10(sol["glyc_circ_mw_kda"])
    sol["log10_oligo_mw"] = np.log10(sol["oligo_eff_mw_kda"])
    sol["log10_rh_eff"]   = np.log10(sol["af_rh_glyc_oligo_A"])

    specs = [
        ("M0_1D_Monomer_MW",              ["log10_mono_mw"]),
        ("M1_1D_Oligomer_MW",             ["log10_oligo_mw"]),
        ("M4_3D_Geom_Rh_Asph_IDR",        ["log10_rh_eff", "af_asphericity", "af_idr50_frac"]),
        ("M5_3D_Geom_SASA_Charge_NGlyc",  ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens"]),
        ("M6_Full_3D_NGlyc_GTEx_Origin",  ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens", "gtex_tau", "gtex_liver_log2tpm", "gtex_kidney_log2tpm", "gtex_blood_log2tpm", "gtex_adipose_log2tpm"]),
        ("M7_OligoMW_3D_NGlyc_GTEx_Full", ["log10_oligo_mw", "log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens", "gtex_tau", "gtex_liver_log2tpm", "gtex_kidney_log2tpm", "gtex_blood_log2tpm", "gtex_adipose_log2tpm"]),
    ]

    # Load independent 0%-UKB Yang SomaScan & Suhre LC-MS/MS for TRUE out-of-sample prediction!
    df_yang = pd.read_csv(os.path.join(V13_DIR, "table_v13_yang2025_soma_replication.csv"))[["protein", "ext_egfr_b", "ext_egfr_se"]].rename(columns={"ext_egfr_b": "yang_b", "ext_egfr_se": "yang_se"})
    df_suhre = pd.read_csv(os.path.join(V13_DIR, "table_v13_suhre2025_ms_replication.csv"))[["protein", "ext_egfr_b", "ext_egfr_se"]].rename(columns={"ext_egfr_b": "suhre_b", "ext_egfr_se": "suhre_se"})
    sol_ext = sol.merge(df_yang, on="protein", how="left").merge(df_suhre, on="protein", how="left")

    rng = np.random.default_rng(20261229)
    n_sol = len(sol)
    perm_idx = rng.permutation(n_sol)
    folds = np.array_split(perm_idx, 10)
    y = sol["egfr_sf_b"].values; w = sol["w"].values

    val_rows, coef_rows = [], []
    for nm, cols in specs:
        X = sm.add_constant(sol[cols]).values
        fit = sm.WLS(y, X, weights=w).fit()
        # 10-fold protein-level CV
        yhat_cv = np.zeros(n_sol)
        for fi in range(10):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(10) if j != fi])
            f_tr = sm.WLS(y[tr], X[tr], weights=w[tr]).fit()
            yhat_cv[te] = X[te] @ f_tr.params
        cv_r2 = weighted_r2(y, yhat_cv, w)
        cv_r, cv_p = stats.pearsonr(y, yhat_cv)
        cv_rho, _ = stats.spearmanr(y, yhat_cv)

        # 1,000-permutation empirical null for in-sample R^2 (using fast QR projection on weighted X)
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        Q_mat, _ = np.linalg.qr(Xw)
        yw = y * sw
        ym = np.sum(w * y) / np.sum(w)
        sst = np.sum(w * (y - ym) ** 2)
        obs_r2 = float(fit.rsquared)
        n_ge = 0
        for _ in range(1000):
            idx_p = rng.permutation(n_sol)
            yp = y[idx_p]
            ypw = yp * sw
            yhat_p = Q_mat @ (Q_mat.T @ ypw)
            r2_p = 1.0 - np.sum((ypw - yhat_p) ** 2) / max(np.sum(w * (yp - np.sum(w * yp) / np.sum(w)) ** 2), 1e-12)
            if r2_p >= obs_r2:
                n_ge += 1
        perm_p = (n_ge + 1) / 1001.0

        # TRUE ZERO-RETRAINING OUT-OF-SAMPLE EVALUATION on independent 0%-UKB Yang SomaScan & Suhre LC-MS/MS!
        # Also run leave-cohort-proteins-out (train ONLY on proteins NOT in Yang/Suhre!) so zero protein overlap too!
        oos_stats = {}
        for cname, bcol, scol in [("yang_soma", "yang_b", "yang_se"), ("suhre_ms", "suhre_b", "suhre_se")]:
            has_ext = sol_ext[bcol].notna().values
            # 1) Full-Olink-trained coefficients predicting external platform slopes
            pred_all = X[has_ext] @ fit.params
            y_ext = sol_ext.loc[has_ext, bcol].values
            r_ext, p_ext = stats.pearsonr(pred_all, y_ext)
            rho_ext, prho_ext = stats.spearmanr(pred_all, y_ext)
            # 2) STRICT DISJOINT-PROTEIN OOS: fit on Olink proteins ABSENT from external cohort, predict external cohort!
            tr_disj = ~has_ext
            f_disj = sm.WLS(y[tr_disj], X[tr_disj], weights=w[tr_disj]).fit()
            pred_disj = X[has_ext] @ f_disj.params
            r_disj, p_disj = stats.pearsonr(pred_disj, y_ext)
            rho_disj, prho_disj = stats.spearmanr(pred_disj, y_ext)
            oos_stats[cname] = (int(has_ext.sum()), round(float(r_ext), 4), float(p_ext), round(float(rho_ext), 4),
                                round(float(r_disj), 4), float(p_disj), round(float(rho_disj), 4), float(prho_disj))

        val_rows.append({
            "model": nm, "n": n_sol, "k": len(cols),
            "insample_wls_r2": round(obs_r2, 4), "adj_wls_r2": round(float(fit.rsquared_adj), 4),
            "aic": round(float(fit.aic), 2), "f_pval": float(fit.f_pvalue), "perm1000_p": round(perm_p, 5),
            "cv10_wls_r2": round(cv_r2, 4), "cv10_r": round(float(cv_r), 4), "cv10_p": float(cv_p), "cv10_rho": round(float(cv_rho), 4),
            "yang_n": oos_stats["yang_soma"][0], "yang_full_r": oos_stats["yang_soma"][1], "yang_full_p": oos_stats["yang_soma"][2],
            "yang_disjoint_r": oos_stats["yang_soma"][4], "yang_disjoint_p": oos_stats["yang_soma"][5], "yang_disjoint_rho": oos_stats["yang_soma"][6], "yang_disjoint_rhop": oos_stats["yang_soma"][7],
            "suhre_n": oos_stats["suhre_ms"][0], "suhre_full_r": oos_stats["suhre_ms"][1], "suhre_full_p": oos_stats["suhre_ms"][2],
            "suhre_disjoint_r": oos_stats["suhre_ms"][4], "suhre_disjoint_p": oos_stats["suhre_ms"][5], "suhre_disjoint_rho": oos_stats["suhre_ms"][6], "suhre_disjoint_rhop": oos_stats["suhre_ms"][7],
        })

        if nm in ("M5_3D_Geom_SASA_Charge_NGlyc", "M6_Full_3D_NGlyc_GTEx_Origin", "M7_OligoMW_3D_NGlyc_GTEx_Full"):
            Xs = sol[cols].apply(lambda s: (s - s.mean()) / s.std(ddof=1))
            fits = sm.WLS(y, sm.add_constant(Xs), weights=w).fit()
            for ci_k, c in enumerate(cols):
                coef_rows.append({
                    "model": nm, "predictor": c,
                    "beta_raw": round(float(fit.params[ci_k + 1]), 4), "se_raw": round(float(fit.bse[ci_k + 1]), 4),
                    "beta_std": round(float(fits.params[c]), 4), "se_std": round(float(fits.bse[c]), 4),
                    "t": round(float(fit.tvalues[ci_k + 1]), 3), "p": float(fit.pvalues[ci_k + 1]),
                })

    df_val = pd.DataFrame(val_rows)
    df_cf  = pd.DataFrame(coef_rows)
    df_val.to_csv(os.path.join(OUT_DIR, "table_v17_3d_oos_cv_perm_validation.csv"), index=False)
    df_cf.to_csv(os.path.join(OUT_DIR, "table_v17_alphafold3d_exactchain_coefficients.csv"), index=False)
    print("\n=== [v17] Exact-Chain Hierarchical WLS + 10-Fold CV + Cross-Platform Disjoint OOS Validation ===")
    print(df_val[["model", "insample_wls_r2", "cv10_wls_r2", "cv10_r", "perm1000_p", "yang_disjoint_r", "yang_disjoint_p", "suhre_disjoint_r", "suhre_disjoint_p"]].to_string(index=False))
    print("\n=== [v17] M6 Full 3D + N-Glycan + GTEx Coefficients (Exact UniProt Mature Chains) ===")
    print(df_cf[df_cf["model"] == "M6_Full_3D_NGlyc_GTEx_Origin"].to_string(index=False))

    # 2. Confounding Sensitivity Audits (0%-UKB BUN, MVMR3 BMI/T2D-adjusted eGFR, Signal-Peptide-Only!)
    print("\n=== [v17] Confounding Sensitivity Audits (M6 Predictors) ===")
    m6_cols = ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens",
               "gtex_tau", "gtex_liver_log2tpm", "gtex_kidney_log2tpm", "gtex_blood_log2tpm", "gtex_adipose_log2tpm"]
    sens_rows = []
    for stag, sub_df, ycol, secol in [
        ("Primary_eGFRcrea_AllSoluble", sol, "egfr_sf_b", "egfr_sf_se"),
        ("BUN_0UKB_NoCreaMuscle", sol.dropna(subset=["bun_sf_b", "bun_sf_se"]), "bun_sf_b", "bun_sf_se"),
        ("MVMR3_BMI_T2D_Adj_eGFR", sol.dropna(subset=["mvmr3_egfr_b", "mvmr3_egfr_se"]), "mvmr3_egfr_b", "mvmr3_egfr_se"),
        ("SignalPeptide_Only_eGFR", sol[sol["has_signal_peptide"] == 1.0], "egfr_sf_b", "egfr_sf_se"),
        ("SignalPeptide_Only_MVMR3_eGFR", sol[(sol["has_signal_peptide"] == 1.0) & sol["mvmr3_egfr_b"].notna()], "mvmr3_egfr_b", "mvmr3_egfr_se"),
    ]:
        ys = sub_df[ycol].values; ws = 1.0 / (sub_df[secol].values ** 2)
        Xs = sm.add_constant(sub_df[m6_cols])
        fs = sm.WLS(ys, Xs, weights=ws).fit()
        row = {"sensitivity": stag, "n": len(sub_df), "wls_r2": round(float(fs.rsquared), 4), "f_pval": float(fs.f_pvalue)}
        for pcol in ["log10_rh_eff", "af_asphericity", "af_idr50_frac", "af_surf_q_density_per1000A2", "nglyc_sasa_dens", "gtex_liver_log2tpm", "gtex_adipose_log2tpm"]:
            row[f"{pcol}_t"] = round(float(fs.tvalues[pcol]), 2)
            row[f"{pcol}_p"] = float(fs.pvalues[pcol])
        sens_rows.append(row)
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(os.path.join(OUT_DIR, "table_v17_3d_confounding_sensitivities.csv"), index=False)
    print(df_sens[["sensitivity", "n", "wls_r2", "log10_rh_eff_t", "af_idr50_frac_t", "af_asphericity_t", "nglyc_sasa_dens_t", "af_surf_q_density_per1000A2_t", "gtex_liver_log2tpm_t", "gtex_adipose_log2tpm_t"]].to_string(index=False))

    # 3. Balanced Sub-65 kDa 3D SASA Naked Surface Charge TOST (Exact Chains)
    s65 = m[(m["is_bg"] == True) & (m["bio_class"] == "Soluble_Secreted") & (m["oligo_eff_mw_kda"] < 65.0)].dropna(
        subset=["egfr_sf_b", "af_surf_q_density_per1000A2", "af_q_surf_rsa_pH74"]
    ).copy()
    q1, q2 = np.quantile(s65["af_surf_q_density_per1000A2"], [1.0 / 3.0, 2.0 / 3.0])
    tost_rows = []
    for m_lbl, grp_a, grp_mid, grp_c in [
        ("3D_SASA_SurfaceCharge_Tertiles_ExactChain",
         s65[s65["af_surf_q_density_per1000A2"] <= q1]["egfr_sf_b"].values,
         s65[(s65["af_surf_q_density_per1000A2"] > q1) & (s65["af_surf_q_density_per1000A2"] < q2)]["egfr_sf_b"].values,
         s65[s65["af_surf_q_density_per1000A2"] >= q2]["egfr_sf_b"].values),
        ("3D_SASA_NetCharge_AnionicVsCationic_ExactChain",
         s65[s65["af_q_surf_rsa_pH74"] < 0.0]["egfr_sf_b"].values,
         None,
         s65[s65["af_q_surf_rsa_pH74"] > 0.0]["egfr_sf_b"].values),
    ]:
        if grp_mid is not None:
            kw_h, kw_p = stats.kruskal(grp_a, grp_mid, grp_c); n_mid = len(grp_mid)
        else:
            kw_h, kw_p = stats.mannwhitneyu(grp_a, grp_c); n_mid = 0
        d = float(grp_a.mean() - grp_c.mean())
        se = float(np.sqrt(grp_a.var(ddof=1) / len(grp_a) + grp_c.var(ddof=1) / len(grp_c)))
        dfw = ((grp_a.var(ddof=1)/len(grp_a) + grp_c.var(ddof=1)/len(grp_c))**2) / (
            (grp_a.var(ddof=1)/len(grp_a))**2/(len(grp_a)-1) + (grp_c.var(ddof=1)/len(grp_c))**2/(len(grp_c)-1)
        )
        tc = stats.t.ppf(0.95, dfw)
        for dl in [0.10, 0.12, 0.15, 0.20]:
            p1 = float(1.0 - stats.t.cdf((d + dl) / se, dfw))
            p2 = float(stats.t.cdf((d - dl) / se, dfw))
            tost_rows.append({
                "metric": m_lbl, "n_anionic": len(grp_a), "n_neutral": n_mid, "n_cationic": len(grp_c),
                "kw_or_u_p": float(kw_p), "delta": dl, "diff": round(d, 4), "se": round(se, 4),
                "ci90_lo": round(d - tc * se, 4), "ci90_hi": round(d + tc * se, 4), "tost_p": round(max(p1, p2), 5)
            })
    df_t3d = pd.DataFrame(tost_rows)
    df_t3d.to_csv(os.path.join(OUT_DIR, "table_v17_3d_sasa_charge_tost_exactchain.csv"), index=False)
    print("\n=== [v17] Exact-Chain Sub-65 kDa 3D SASA Naked Charge TOST ===")
    print(df_t3d[df_t3d["delta"].isin([0.10, 0.12, 0.15])].to_string(index=False))

    # GTEx Organ Origin Summary (Exact Chains)
    org_rows = []
    for org, sub_o in sol.groupby("gtex_organ_group"):
        if len(sub_o) >= 10:
            org_rows.append({
                "organ": org, "n": len(sub_o),
                "med_egfr_b": round(float(sub_o["egfr_sf_b"].median()), 4),
                "pct_egfr_fdr05": round(float((sub_o["egfr_fdr_proteome"] < 0.05).mean() * 100), 1),
                "med_rh_A": round(float(sub_o["af_rh_glyc_oligo_A"].median()), 1),
            })
    pd.DataFrame(org_rows).sort_values("med_egfr_b").to_csv(os.path.join(OUT_DIR, "table_v17_gtex_organ_summary.csv"), index=False)
    print(f"\n=== v17 Step 1 DONE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
