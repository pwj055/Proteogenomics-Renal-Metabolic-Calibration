# Proteome-Wide Genetic Calibration of Kidney-Function and Adiposity Gradients Across Biofluids, Molecular Features, and the 12q13.3 *INHBC* Locus

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25840503.svg)](https://doi.org/10.5281/zenodo.25840503)

Open data, 2,905-protein genetic and molecular calibration tables, `trans-only` (±1 Mb cis-excluded) reverse MR sensitivities, matched-protein plasma-versus-CSF biofluid comparator audits, 14-variant non-coding `12q13.3` locus Mendelian randomization diagnostics, Zou 2022 `estimate_s_rss` LD-consistency diagnostics, and cross-language Python 3.14 / CRAN R 4.6.1 verification scripts accompanying:

> **Zhou L†, Xu Y†, Jiang P*.** *Proteome-Wide Genetic Calibration of Kidney-Function and Adiposity Gradients Across Biofluids, Molecular Features, and the 12q13.3 INHBC Locus.* (2027; *Communications Biology* submission).  
> Correspondence: Peiwu Jiang, MD (`pwj055@126.com`; ORCID: `0000-0002-5262-3424`).

## Repository Structure

- `docs/` — Submission manuscript (`Manuscript_CommsBio_v20.md`), Supplementary Information (`Supplementary_Information_CommsBio_v20.md`, Tables S0–S0b, Notes S1–S2), STROBE-MR Checklist, Nature Portfolio Reporting Summary, and live Crossref citation audit (`Ref_Audit_70_Live_Crossref.csv`).
- `figures/` — Publication-ready 600 DPI PNG and vector PDF figures (`Fig1`–`Fig4` main calibration-funnel figures; `FigS1` hypothesis-generating kidney receptor microenvironment), plus standalone editable per-panel SVG/PDF vectors (`panels_vector/`) and AlphaFold 3D render recipes (`.pml`/`.cxc`).
- `results/` — All open CSV/JSON summary tables indexed in Supplementary Tables S1–S14, including strict `trans-only` (±1 Mb cis excluded) reverse MR (`table_v19_proteome_2905_trans_only_cis1mb_excl.csv`), reverse-MR weighted median / MR-Egger / $R_h$ formula-sensitivity / *INHBE* MS 95% CI audit (`summary_v20_reviewer_audit_metrics.json`), the 40-protein soluble exclusion ledger (`table_v19_soluble_767_to_727_exclusion_ledger.csv`), synchronous 222-IV SNP-block bootstrap (`table_v19_m6_222iv_snpblock_bootstrap.csv`), exact stepwise IV flow (`table_v19_iv_stepwise_flow.csv`), Zou 2022 `12q13.3` `estimate_s_rss` LD-consistency table (`table_v19_12q13_susie_ld_consistency_s.csv`), covariance-calibrated CSF simulation diagnostics (`summary_v19_frozen_diagnostics.json`), complete 288-pair forward cis-MR matrix (`table_v15_complete_288_forward_cismr_matrix.csv`), 14-SNP non-coding `12q13.3` diagnostics (`table_v18_inhbc_noncoding_full_diagnostics.csv`), and CRAN R 4.6.1 cross-language verification (`table_v19_independent_R_cross_verification.csv`, **56/56 passed: 40 statistical-engine replications + 16 summary checks**).
- `scripts/` — Reproducible Python 3.14 and CRAN R 4.6.1 (`MendelianRandomization`, `coloc`, `susieR`, `stats`) pipelines (including standalone `step34_v20_reviewer_metrics_audit.py`; set `PROJECT_ROOT` environment variable when executing full legacy scripts outside the repo root).

## Reproducibility & Requirements

- **Python >= 3.11** (`pip install -r requirements.txt`)
- **R >= 4.4** with CRAN packages `MendelianRandomization`, `coloc`, `susieR`, and base `stats`.

## Funding & License

Supported by the Zhejiang Provincial Administration of Traditional Chinese Medicine Science and Technology Plan Project (Grant No. `2027ZL0467`). Released under the MIT License.
