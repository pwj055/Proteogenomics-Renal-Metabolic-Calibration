"""
Step 33a0 (v19.0 Frozen Pre-Submission Lock — Tiny Metadata Fetch Only):
1. Fetches GRCh38 genomic coordinates (chr, start, end) for all 2,905 UKB-PPP proteins via MyGene.info / Ensembl
   so step33a can run exact per-protein +/-1 Mb cis-window excluded (trans-only) reverse MR sensitivity locally.
2. Fetches 1000 Genomes Phase 3 EUR LD (r^2, D') between TLR3 original rank-#1 lead rs3775291 and rank-#2
   exposure lead rs35103715 via Ensembl REST API.
Writes strictly to: 03_results_tables/PlanB_KIReports/v19_frozen_lock/
"""
import os, json, time, requests
import pandas as pd

BASE    = os.environ.get("PROJECT_ROOT", ".")
V12_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v12_proteome_wide")
V13_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v13_tier1_upgrade")
OUT_DIR = os.path.join(BASE, "03_results_tables", "PlanB_KIReports", "v19_frozen_lock")
os.makedirs(OUT_DIR, exist_ok=True)


def fetch_grch38_coords():
    df = pd.read_csv(os.path.join(V13_DIR, "table_v13_proteome_2905_calibration_resource.csv"))
    genes = df["protein"].astype(str).tolist()
    # Extract Ensembl IDs from local uniprot_raw_cache.jsonl as high-precision backup
    ensg_map = {}
    cache_p = os.path.join(V12_DIR, "uniprot_raw_cache.jsonl")
    if os.path.exists(cache_p):
        with open(cache_p, encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip(): continue
                obj = json.loads(ln)
                g = obj.get("_gene", "")
                ent = obj.get("_entry", {})
                for xr in ent.get("uniProtKBCrossReferences", []):
                    if xr.get("database") == "Ensembl":
                        for prop in xr.get("properties", []):
                            if prop.get("key") == "GeneId":
                                val = str(prop.get("value", "")).split(".")[0]
                                if val.startswith("ENSG"):
                                    ensg_map[g] = val
                                    break
                    if g in ensg_map:
                        break

    sess = requests.Session()
    sess.headers.update({"User-Agent": "ProteogenomicsV19/1.0"})
    coords = {}

    # Batch query MyGene.info by symbol + alias
    for i in range(0, len(genes), 500):
        chunk = genes[i:i+500]
        r = sess.post(
            "https://mygene.info/v3/query",
            data={"q": ",".join(chunk), "scopes": "symbol,alias", "species": "human",
                  "fields": "symbol,genomic_pos"},
            timeout=45,
        )
        r.raise_for_status()
        for hit in r.json():
            q = hit.get("query", "")
            gp = hit.get("genomic_pos")
            if not gp: continue
            if isinstance(gp, list):
                # Prefer primary chromosome 1-22, X, Y
                prim = [x for x in gp if str(x.get("chr", "")) in [str(k) for k in range(1, 23)] + ["X", "Y"]]
                gp = prim[0] if prim else gp[0]
            ch = str(gp.get("chr", ""))
            st = gp.get("start"); en = gp.get("end")
            if ch and st is not None and en is not None:
                is_exact = (str(hit.get("symbol", "")).upper() == q.upper())
                if q not in coords or is_exact:
                    coords[q] = {"protein": q, "chr": ch, "start38": int(st), "end38": int(en), "source": "MyGene_symbol"}

    # Fill any misses via Ensembl Gene ID from UniProt cache
    missing = [g for g in genes if g not in coords and g in ensg_map]
    if missing:
        ensgs = [ensg_map[g] for g in missing]
        inv = {ensg_map[g]: g for g in missing}
        for i in range(0, len(ensgs), 200):
            chunk = ensgs[i:i+200]
            r = sess.post(
                "https://mygene.info/v3/gene",
                data={"ids": ",".join(chunk), "fields": "symbol,genomic_pos"},
                timeout=45,
            )
            if r.status_code == 200:
                for hit in r.json():
                    q_id = hit.get("query", "")
                    gp = hit.get("genomic_pos")
                    if not gp: continue
                    if isinstance(gp, list):
                        prim = [x for x in gp if str(x.get("chr", "")) in [str(k) for k in range(1, 23)] + ["X", "Y"]]
                        gp = prim[0] if prim else gp[0]
                    ch = str(gp.get("chr", ""))
                    st = gp.get("start"); en = gp.get("end")
                    if ch and st is not None and en is not None and q_id in inv:
                        g = inv[q_id]
                        coords[g] = {"protein": g, "chr": ch, "start38": int(st), "end38": int(en), "source": "MyGene_ENSG"}

    out_df = pd.DataFrame([coords[g] for g in genes if g in coords])
    out_p = os.path.join(OUT_DIR, "proteome_2905_grch38_gene_coords.csv")
    out_df.to_csv(out_p, index=False)
    print(f"[1] Mapped GRCh38 coords for {len(out_df)}/{len(genes)} proteins -> {out_p}")
    still = [g for g in genes if g not in coords]
    if still:
        print(f"    Still unmapped ({len(still)}): {still[:20]}")


def fetch_tlr3_ld():
    sess = requests.Session()
    sess.headers.update({"Accept": "application/json", "User-Agent": "ProteogenomicsV19/1.0"})
    url = "https://rest.ensembl.org/ld/human/pairwise/rs3775291/rs35103715?population_name=1000GENOMES:phase_3:EUR"
    r = sess.get(url, timeout=30)
    r.raise_for_status()
    arr = r.json()
    res = {"rs1": "rs3775291", "rs2": "rs35103715", "population": "1000GENOMES:phase_3:EUR", "raw": arr}
    if arr:
        res["r2"] = float(arr[0].get("r2", "nan"))
        res["d_prime"] = float(arr[0].get("d_prime", "nan"))
    out_p = os.path.join(OUT_DIR, "tlr3_rs3775291_vs_rs35103715_eur_ld.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[2] TLR3 503-EUR LD rs3775291 vs rs35103715: r^2={res.get('r2')}, D'={res.get('d_prime')} -> {out_p}")


if __name__ == "__main__":
    fetch_grch38_coords()
    fetch_tlr3_ld()
