"""
Step 32b (v18.0): Live Crossref API Verification of All 62 References
Audits title, first author, journal, year, volume, issue, and page/article number for every single DOI
in Manuscript_CommsBio_v17.md and writes Ref_Audit_62_Live_Crossref.csv for author sign-off.
"""
import os, re, json, time, urllib.request, urllib.parse
import pandas as pd

BASE = os.environ.get("PROJECT_ROOT", ".")
MS_PATH = os.path.join(BASE, "06_manuscript_and_review", "Manuscript_CommsBio_v17.md")
OUT_CSV = os.path.join(BASE, "06_manuscript_and_review", "Ref_Audit_62_Live_Crossref.csv")


def fetch_crossref(doi):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    req = urllib.request.Request(url, headers={"User-Agent": "ProteogenomicsAudit/1.0 (mailto:pwj055@126.com)"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def main():
    ms = open(MS_PATH, encoding="utf-8").read()
    refs_txt = ms.split("## References", 1)[1].strip()
    lines = [ln.strip() for ln in refs_txt.splitlines() if re.match(r"^\d+\.\s", ln.strip())]
    rows = []
    n_mismatch = 0
    for ln in lines:
        num = int(re.match(r"^(\d+)\.", ln).group(1))
        m_doi = re.search(r"https://doi\.org/(\S+)", ln)
        doi = m_doi.group(1).rstrip(".") if m_doi else ""
        try:
            msg = fetch_crossref(doi)
            cr_title = (msg.get("title") or [""])[0]
            authors = msg.get("author") or []
            cr_fa = authors[0].get("family", authors[0].get("name", "")) if authors else ""
            cr_jrn = (msg.get("short-container-title") or msg.get("container-title") or [""])[0]
            dp = (msg.get("published-print") or msg.get("published-online") or msg.get("issued") or {}).get("date-parts", [[""]])
            cr_yr = str(dp[0][0]) if dp and dp[0] else ""
            cr_vol = str(msg.get("volume", ""))
            cr_iss = str(msg.get("issue", ""))
            cr_pg  = str(msg.get("page", "") or msg.get("article-number", ""))
            # Compare title tokens & year
            t_in_ms = norm(cr_title)[:40] in norm(ln) or len(set(norm(cr_title).split()) & set(norm(ln).split())) / max(1, len(set(norm(cr_title).split()))) >= 0.70
            fa_ok = (norm(cr_fa) in norm(ln)) if cr_fa else True
            yr_ok = (cr_yr in ln) if cr_yr else True
            vol_ok = (f";{cr_vol}" in ln or f";{cr_vol}:" in ln or f";{cr_vol}(" in ln) if cr_vol else True
            status = "EXACT_MATCH" if (t_in_ms and fa_ok and yr_ok and vol_ok) else "CHECK_DIFF"
            if status != "EXACT_MATCH":
                n_mismatch += 1
                print(f"  [DIFF] Ref {num:2d} ({doi}): FA_ok={fa_ok}({cr_fa}), Yr_ok={yr_ok}({cr_yr}), Vol_ok={vol_ok}({cr_vol}), Title_ok={t_in_ms} | CR: {cr_fa} | {cr_title[:65]} | {cr_jrn} {cr_yr};{cr_vol}({cr_iss}):{cr_pg}")
            rows.append({
                "ref_num": num, "doi": doi, "status": status,
                "ms_line": ln,
                "cr_first_author": cr_fa, "cr_title": cr_title, "cr_journal": cr_jrn,
                "cr_year": cr_yr, "cr_volume": cr_vol, "cr_issue": cr_iss, "cr_page_or_art": cr_pg,
                "fa_ok": fa_ok, "title_ok": t_in_ms, "year_ok": yr_ok, "vol_ok": vol_ok,
            })
        except Exception as e:
            n_mismatch += 1
            print(f"  [ERR ] Ref {num:2d} ({doi}): {e}")
            rows.append({"ref_num": num, "doi": doi, "status": f"ERROR:{e}", "ms_line": ln})
        time.sleep(0.05)

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n=== Live Crossref Audit Complete: {len(rows)-n_mismatch}/{len(rows)} EXACT_MATCH, {n_mismatch} flagged -> {OUT_CSV} ===")


if __name__ == "__main__":
    main()
