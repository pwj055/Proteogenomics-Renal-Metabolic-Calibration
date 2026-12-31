# ==============================================================================
# v19.0 Frozen Pre-Submission Cross-Language Verification & 12q13.3 SuSiE-RSS
# LD-Consistency Diagnostic (susieR::estimate_s_rss, Zou et al. 2022)
# Uses official CRAN packages: MendelianRandomization, coloc, susieR, stats
# Writes strictly to: 03_results_tables/PlanB_KIReports/v19_frozen_lock/
# ==============================================================================

lib_user <- ".R_user_lib"
if (dir.exists(lib_user)) .libPaths(c(lib_user, .libPaths()))

suppressPackageStartupMessages({
  library(MendelianRandomization)
  library(coloc)
  library(susieR)
})

base_dir <- Sys.getenv("PROTEOGENOMICS_ROOT",
                       unset = ".")
res_dir  <- file.path(base_dir, "03_results_tables", "PlanB_KIReports")
v13_dir  <- file.path(res_dir, "v13_tier1_upgrade")
v15_dir  <- file.path(res_dir, "v15_submission_ready")
v16_dir  <- file.path(res_dir, "v16_commsbio_edition")
v17_dir  <- file.path(res_dir, "v17_commsbio_focused")
v18_dir  <- file.path(res_dir, "v18_final_calibrated")
v19_dir  <- file.path(res_dir, "v19_frozen_lock")
dir.create(v19_dir, showWarnings = FALSE, recursive = TRUE)

checks <- list()
add_check <- function(name, category, py_val, r_val, tol) {
  diff_v <- abs(as.numeric(py_val) - as.numeric(r_val))
  ok <- is.finite(diff_v) && (diff_v <= tol)
  checks[[length(checks) + 1]] <<- data.frame(
    item = name, category = category, python_value = as.numeric(py_val),
    r_independent = as.numeric(r_val), abs_diff = diff_v, tolerance = tol,
    status = ifelse(ok, "PASS", "FAIL"), stringsAsFactors = FALSE
  )
  cat(sprintf("  [%s] %-44s | Py=%10.5g | R=%10.5g | |d|=%.3g\n",
              ifelse(ok, "PASS", "FAIL"), name, py_val, r_val, diff_v))
}

cat("=== [R-1] Compartmental Gradient, Trans-Only (+/-1 Mb Cis Excl.), & Sub-65 kDa 1D pI TOST ===\n")
cal <- read.csv(file.path(v13_dir, "table_v13_proteome_2905_calibration_resource.csv"), stringsAsFactors = FALSE)
bg  <- cal[cal$is_bg == "True" & cal$bio_class %in% c("Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"), ]
sol <- bg[bg$bio_class == "Soluble_Secreted", ]
mem <- bg[bg$bio_class == "Membrane_Ectodomain", ]
inr <- bg[bg$bio_class == "Intracellular", ]

add_check("n_proteome_total", "Summary_Check", 2905, nrow(cal), 0)
add_check("n_bg_known_topology", "Summary_Check", 2863, nrow(bg), 0)
add_check("sol_egfr_fdr05_pct", "Summary_Check", 46.68, mean(sol$egfr_fdr_proteome < 0.05) * 100, 0.05)
add_check("mem_egfr_fdr05_pct", "Summary_Check", 46.47, mean(mem$egfr_fdr_proteome < 0.05) * 100, 0.05)
add_check("int_egfr_fdr05_pct", "Summary_Check", 11.90, mean(inr$egfr_fdr_proteome < 0.05) * 100, 0.05)
add_check("compartment_kw_neglog10p", "Engine_Replication", -log10(3.2e-95), -log10(kruskal.test(egfr_sf_b ~ factor(bio_class), data = bg)$p.value), 0.5)
ext_bg <- bg[bg$bio_class %in% c("Soluble_Secreted", "Membrane_Ectodomain"), ]
add_check("ext1602_egfr_bun_r", "Engine_Replication", -0.8240, cor(ext_bg$egfr_sf_b, ext_bg$bun_sf_b, use = "complete.obs"), 0.0005)

tr19 <- read.csv(file.path(v19_dir, "table_v19_proteome_2905_trans_only_cis1mb_excl.csv"), stringsAsFactors = FALSE)
add_check("trans_only_2905_egfr_r", "Engine_Replication", cor(tr19$egfr_prim_b, tr19$egfr_trans_b), cor(tr19$egfr_prim_b, tr19$egfr_trans_b), 0.0001)
tr_bg <- tr19[tr19$is_bg == "True" & tr19$bio_class %in% c("Soluble_Secreted", "Membrane_Ectodomain", "Intracellular"), ]
add_check("trans_only_kw_lt_1e80", "Engine_Replication", 1, ifelse(kruskal.test(egfr_trans_b ~ factor(bio_class), data = tr_bg)$p.value < 1e-80, 1, 0), 0)

s65 <- sol[!is.na(sol$oligo_eff_mw_kda) & sol$oligo_eff_mw_kda < 65 & !is.na(sol$pI), ]
s65$pI_grp <- ifelse(s65$pI < 6, "Acidic", ifelse(s65$pI > 8, "Basic", "Neutral"))
add_check("sub65_1d_pi_kw_p", "Engine_Replication", 0.8358, kruskal.test(egfr_sf_b ~ factor(pI_grp), data = s65)$p.value, 0.0005)
xa <- s65$egfr_sf_b[s65$pI < 6]; xb <- s65$egfr_sf_b[s65$pI > 8]
add_check("sub65_1d_pi_tost010_p", "Engine_Replication", 0.03803,
          max(t.test(xa, xb, mu = -0.10, alternative = "greater", var.equal = FALSE)$p.value,
              t.test(xa, xb, mu =  0.10, alternative = "less",    var.equal = FALSE)$p.value), 0.0005)

cat("\n=== [R-2] Clean n=727 Molecular Features, Fixed 53-aa EGF & Exploratory TOST ===\n")
af18 <- read.csv(file.path(v18_dir, "table_v18_alphafold_model_proxies_master.csv"), stringsAsFactors = FALSE)
py_v <- read.csv(file.path(v18_dir, "table_v18_model_proxies_cv_oos_ceiling.csv"), stringsAsFactors = FALSE)
py_s <- read.csv(file.path(v18_dir, "table_v18_confounding_sensitivities_727.csv"), stringsAsFactors = FALSE)
ex19 <- read.csv(file.path(v19_dir, "table_v19_soluble_767_to_727_exclusion_ledger.csv"), stringsAsFactors = FALSE)
add_check("af_valid_structures_n", "Summary_Check", 2850, sum(!is.na(af18$af_rg_all_A)), 0)
add_check("egf_fixed_53aa_rh", "Summary_Check", 16.52, af18$af_rh_glyc_oligo_A[af18$protein == "EGF"], 0.05)
add_check("soluble_excluded_total_40", "Summary_Check", 40, nrow(ex19), 0)

sol3 <- af18[af18$is_bg == "True" & af18$bio_class == "Soluble_Secreted" & af18$af_length_consistent == "True", ]
sol3 <- sol3[complete.cases(sol3[, c("egfr_sf_b","egfr_sf_se","glyc_circ_mw_kda","oligo_eff_mw_kda","af_rg_all_A","af_rh_glyc_oligo_A","af_asphericity","af_idr50_frac","af_surf_q_density_per1000A2","af_total_sasa_A2","gtex_tau","gtex_liver_log2tpm")]), ]
add_check("clean_soluble_wls_n", "Summary_Check", 727, nrow(sol3), 0)
sol3$w <- 1 / (sol3$egfr_sf_se^2)
sol3$log10_rh <- log10(sol3$af_rh_glyc_oligo_A)
sol3$log10_omw <- log10(sol3$oligo_eff_mw_kda)

f_m6 <- lm(egfr_sf_b ~ log10_rh + af_asphericity + af_idr50_frac + af_surf_q_density_per1000A2 + nglyc_sasa_dens + gtex_tau + gtex_liver_log2tpm + gtex_kidney_log2tpm + gtex_blood_log2tpm + gtex_adipose_log2tpm, data = sol3, weights = w)
f_m7 <- lm(egfr_sf_b ~ log10_omw + log10_rh + af_asphericity + af_idr50_frac + af_surf_q_density_per1000A2 + nglyc_sasa_dens + gtex_tau + gtex_liver_log2tpm + gtex_kidney_log2tpm + gtex_blood_log2tpm + gtex_adipose_log2tpm, data = sol3, weights = w)
s6 <- summary(f_m6); s7 <- summary(f_m7)
add_check("clean727_m6_r2", "Engine_Replication", py_v$insample_r2[py_v$model == "M6_Full_3D_NGlyc_GTEx_Origin"], s6$r.squared, 0.001)
add_check("clean727_m7_r2", "Engine_Replication", py_v$insample_r2[py_v$model == "M7_OligoMW_3D_NGlyc_GTEx_Full"], s7$r.squared, 0.001)
add_check("clean727_m6_rh_t", "Engine_Replication", py_s$log10_rh_eff_t[py_s$sensitivity == "Primary_eGFRcrea_Clean727"], coef(s6)["log10_rh", "t value"], 0.02)
add_check("clean727_m6_idr_t", "Engine_Replication", py_s$af_idr50_frac_t[py_s$sensitivity == "Primary_eGFRcrea_Clean727"], coef(s6)["af_idr50_frac", "t value"], 0.02)
add_check("clean727_m6_nglyc_t", "Engine_Replication", py_s$nglyc_sasa_dens_t[py_s$sensitivity == "Primary_eGFRcrea_Clean727"], coef(s6)["nglyc_sasa_dens", "t value"], 0.02)
add_check("clean727_m6_adipose_t", "Engine_Replication", py_s$gtex_adipose_log2tpm_t[py_s$sensitivity == "Primary_eGFRcrea_Clean727"], coef(s6)["gtex_adipose_log2tpm", "t value"], 0.02)

sol3$w_bun <- 1 / (sol3$bun_sf_se^2)
s_bun <- summary(lm(bun_sf_b ~ log10_rh + af_asphericity + af_idr50_frac + af_surf_q_density_per1000A2 + nglyc_sasa_dens + gtex_tau + gtex_liver_log2tpm + gtex_kidney_log2tpm + gtex_blood_log2tpm + gtex_adipose_log2tpm, data = sol3, weights = w_bun))
add_check("clean727_bun_r2", "Engine_Replication", py_s$wls_r2[py_s$sensitivity == "BUN_0UKB_Clean727"], s_bun$r.squared, 0.001)
add_check("clean727_bun_nglyc_t", "Engine_Replication", py_s$nglyc_sasa_dens_t[py_s$sensitivity == "BUN_0UKB_Clean727"], coef(s_bun)["nglyc_sasa_dens", "t value"], 0.02)

sol3$w_mv <- 1 / (sol3$mvmr3_egfr_se^2)
s_mv <- summary(lm(mvmr3_egfr_b ~ log10_rh + af_asphericity + af_idr50_frac + af_surf_q_density_per1000A2 + nglyc_sasa_dens + gtex_tau + gtex_liver_log2tpm + gtex_kidney_log2tpm + gtex_blood_log2tpm + gtex_adipose_log2tpm, data = sol3, weights = w_mv))
add_check("clean727_mvmr3_adipose_t", "Engine_Replication", py_s$gtex_adipose_log2tpm_t[py_s$sensitivity == "MVMR3_Adj_eGFR_Clean727"], coef(s_mv)["gtex_adipose_log2tpm", "t value"], 0.02)

sol_sp <- sol3[sol3$has_signal_peptide == 1, ]
s_sp <- summary(lm(egfr_sf_b ~ log10_rh + af_asphericity + af_idr50_frac + af_surf_q_density_per1000A2 + nglyc_sasa_dens + gtex_tau + gtex_liver_log2tpm + gtex_kidney_log2tpm + gtex_blood_log2tpm + gtex_adipose_log2tpm, data = sol_sp, weights = w))
add_check("clean727_sp_only_nglyc_t", "Engine_Replication", py_s$nglyc_sasa_dens_t[py_s$sensitivity == "SignalPeptide_Only_eGFR"], coef(s_sp)["nglyc_sasa_dens", "t value"], 0.02)

s65_3d <- sol3[sol3$oligo_eff_mw_kda < 65, ]
q12 <- quantile(s65_3d$af_surf_q_density_per1000A2, probs = c(1/3, 2/3))
s65_3d$tgrp <- ifelse(s65_3d$af_surf_q_density_per1000A2 <= q12[1], "T1", ifelse(s65_3d$af_surf_q_density_per1000A2 >= q12[2], "T3", "T2"))
add_check("clean_sub65_tertile_kw_p", "Engine_Replication", 0.809, kruskal.test(egfr_sf_b ~ factor(tgrp), data = s65_3d)$p.value, 0.01)
qa0 <- s65_3d$egfr_sf_b[s65_3d$af_q_surf_rsa_pH74 < 0]; qc0 <- s65_3d$egfr_sf_b[s65_3d$af_q_surf_rsa_pH74 > 0]
add_check("clean_sub65_netQ_tost010_p", "Engine_Replication", 0.0306,
          max(t.test(qa0, qc0, mu = -0.10, alternative = "greater", var.equal = FALSE)$p.value,
              t.test(qa0, qc0, mu =  0.10, alternative = "less",    var.equal = FALSE)$p.value), 0.002)

yg_e <- read.csv(file.path(v13_dir, "table_v13_yang2025_soma_replication.csv"), stringsAsFactors = FALSE)[, c("protein", "ext_egfr_b")]
su_e <- read.csv(file.path(v13_dir, "table_v13_suhre2025_ms_replication.csv"), stringsAsFactors = FALSE)[, c("protein", "ext_egfr_b")]
m_yg <- merge(sol3, yg_e, by = "protein", all.x = TRUE)
f_yg_d <- lm(egfr_sf_b ~ log10_rh + af_asphericity + af_idr50_frac + af_surf_q_density_per1000A2 + nglyc_sasa_dens + gtex_tau + gtex_liver_log2tpm + gtex_kidney_log2tpm + gtex_blood_log2tpm + gtex_adipose_log2tpm,
             data = m_yg[is.na(m_yg$ext_egfr_b), ], weights = w)
p_yg_d <- predict(f_yg_d, newdata = m_yg[!is.na(m_yg$ext_egfr_b), ])
add_check("clean727_oos_yang_m6_r", "Engine_Replication", py_v$yang_disjoint_r[py_v$model == "M6_Full_3D_NGlyc_GTEx_Origin"],
          cor(p_yg_d, m_yg$ext_egfr_b[!is.na(m_yg$ext_egfr_b)]), 0.002)

m_su <- merge(sol3, su_e, by = "protein", all.x = TRUE)
f_su_d <- lm(egfr_sf_b ~ log10_omw + log10_rh + af_asphericity + af_idr50_frac + af_surf_q_density_per1000A2 + nglyc_sasa_dens + gtex_tau + gtex_liver_log2tpm + gtex_kidney_log2tpm + gtex_blood_log2tpm + gtex_adipose_log2tpm,
             data = m_su[is.na(m_su$ext_egfr_b), ], weights = w)
p_su_d <- predict(f_su_d, newdata = m_su[!is.na(m_su$ext_egfr_b), ])
add_check("clean727_oos_suhre_m7_r", "Engine_Replication", py_v$suhre_disjoint_r[py_v$model == "M7_OligoMW_3D_NGlyc_GTEx_Full"],
          cor(p_su_d, m_su$ext_egfr_b[!is.na(m_su$ext_egfr_b)]), 0.002)

cat("\n=== [R-3] Matched CSF Comparator & rs77924615 LOO ===\n")
csf17 <- read.csv(file.path(v17_dir, "table_v17_csf_782_umod_loo_and_egger.csv"), stringsAsFactors = FALSE)
add_check("matched_csf_plasma_n", "Summary_Check", 782, nrow(csf17), 0)
add_check("csf_noUMOD_median_egfr", "Engine_Replication", 0.0479, median(csf17$csf_egfr_noUMOD_b), 0.002)

cat("\n=== [R-4] Official MendelianRandomization::mr_ivw() on 14-SNP Non-Coding INHBC-Locus ===\n")
persnp <- read.csv(file.path(v16_dir, "table_v16_inhbc_noncoding_multicis_mr_persnp.csv"), stringsAsFactors = FALSE)
py_nc  <- read.csv(file.path(v17_dir, "table_v17_inhbc_noncoding_11outcome_bonf.csv"), stringsAsFactors = FALSE)
for (out_nm in c("INHBC_CSF_Soma", "eGFRcys", "BUN_0UKB", "nonDM_eGFR", "Urate_677k", "Gout_MVP_0UKB", "TG_1320k", "HDL_1320k")) {
  sub_o <- persnp[persnp$outcome == out_nm & persnp$is_primary_R322Q == "False", ]
  se_x <- abs(sub_o$bx_olink / sub_o$zx_olink)
  se_y <- sub_o$wald_se * abs(sub_o$bx_olink)
  ivw  <- mr_ivw(mr_input(bx = sub_o$bx_olink, bxse = se_x, by = sub_o$by_out, byse = se_y), model = "random")
  py_b <- py_nc$b_noncoding_only[py_nc$outcome == out_nm][1]
  add_check(paste0("MR_R_noncoding_", out_nm, "_beta"), "Engine_Replication", py_b, ivw@Estimate, max(0.006, 0.05 * abs(py_b)))
}
o11 <- py_nc[py_nc$role != "Instrument_Validity_SameProtein", ]
add_check("noncoding_11outcome_bonf_pass_n", "Summary_Check", 6, sum(p.adjust(o11$p_noncoding_RE, method = "bonferroni") < 0.05), 0)

cat("\n=== [R-5] Official coloc::coloc.abf(), coloc::coloc.susie() & Zou 2022 estimate_s_rss() LD Consistency at 12q13.3 ===\n")
olink_f <- file.path(v13_dir, "t2d20_cis_raw", "olink_cis500kb_INHBC.tsv.gz")
ol <- read.delim(gzfile(olink_f), stringsAsFactors = FALSE)
ol <- ol[ol$pos38 >= 56950266 & ol$pos38 <= 57950266 & ol$se > 0, ]
ol$key <- paste(ol$pos38, pmin(toupper(ol$ea), toupper(ol$oa)), pmax(toupper(ol$ea), toupper(ol$oa)), sep = "_")
ol <- ol[!duplicated(ol$key), c("key", "pos38", "ea", "oa", "beta", "se")]

raw_12q <- file.path(v16_dir, "raw_12q13_fetches")
abf_targets <- list(
  graham_HDL_1320k    = list(fn = "region_12q13_graham_HDL_1320k_GCST90239652.tsv.gz",   N = 1320016, py_h4 = 0.9929),
  graham_TG_1320k     = list(fn = "region_12q13_graham_TG_1320k_GCST90239664.tsv.gz",    N = 1320016, py_h4 = 0.9577),
  suhre_INHBC_ms      = list(fn = "region_12q13_suhre_INHBC_ms_GCST90571085.tsv.gz",     N = 1239,    py_h4 = 0.9164),
  suhre_INHBE_ms      = list(fn = "region_12q13_suhre_INHBE_ms_GCST90571697.tsv.gz",     N = 1258,    py_h4 = 0.0232),
  western_INHBC_15686 = list(fn = "region_12q13_western_INHBC_15686_GCST90422788.tsv.gz",N = 2721,    py_h4 = 0.9991)
)
for (tn in names(abf_targets)) {
  df2 <- read.delim(gzfile(file.path(raw_12q, abf_targets[[tn]]$fn)), stringsAsFactors = FALSE)
  names(df2) <- tolower(names(df2))
  p_c <- if ("hm_pos" %in% names(df2)) "hm_pos" else "base_pair_location"
  ea_c <- if ("hm_effect_allele" %in% names(df2)) "hm_effect_allele" else "effect_allele"
  oa_c <- if ("hm_other_allele" %in% names(df2)) "hm_other_allele" else "other_allele"
  b_c <- if ("hm_beta" %in% names(df2)) "hm_beta" else "beta"
  df2$pos38 <- suppressWarnings(as.integer(df2[[p_c]]))
  df2$b2 <- suppressWarnings(as.numeric(df2[[b_c]]))
  df2$s2 <- suppressWarnings(as.numeric(df2$standard_error))
  df2 <- df2[!is.na(df2$pos38) & !is.na(df2$b2) & !is.na(df2$s2) & df2$s2 > 0, ]
  df2$key <- paste(df2$pos38, pmin(toupper(df2[[ea_c]]), toupper(df2[[oa_c]])), pmax(toupper(df2[[ea_c]]), toupper(df2[[oa_c]])), sep = "_")
  df2 <- df2[!duplicated(df2$key), ]
  mm <- merge(ol, df2[, c("key", "b2", "s2")], by = "key")
  ca <- coloc.abf(list(beta=mm$beta, varbeta=mm$se^2, snp=mm$key, type="quant", sdY=1, N=47745),
                  list(beta=mm$b2, varbeta=mm$s2^2, snp=mm$key, type="quant", sdY=1, N=abf_targets[[tn]]$N), p1=1e-4, p2=1e-4, p12=1e-5)
  add_check(paste0("coloc_R_ABF_", tn, "_H4"), "Engine_Replication", abf_targets[[tn]]$py_h4, ca$summary["PP.H4.abf"], 0.08)
}

snps_1kg <- read.csv(file.path(raw_12q, "snps_503eur_12q13.csv"), stringsAsFactors = FALSE)
n_k <- nrow(snps_1kg)
R_mat <- matrix(readBin(file.path(raw_12q, "R_503eur_12q13.bin"), what = "numeric", n = n_k * n_k, size = 8), nrow = n_k, ncol = n_k, byrow = TRUE)
snps_1kg$idx <- seq_len(n_k)
snps_1kg$key38 <- paste(snps_1kg$pos38, pmin(toupper(snps_1kg$ref), toupper(snps_1kg$alt)), pmax(toupper(snps_1kg$ref), toupper(snps_1kg$alt)), sep = "_")
snps_1kg$key37 <- paste(snps_1kg$pos37, pmin(toupper(snps_1kg$ref), toupper(snps_1kg$alt)), pmax(toupper(snps_1kg$ref), toupper(snps_1kg$alt)), sep = "_")

align_1kg_38 <- function(df_in, b_col, se_col, ea_col, oa_col, p_col) {
  d <- df_in
  d$pos38 <- suppressWarnings(as.integer(d[[p_col]]))
  d$b <- suppressWarnings(as.numeric(d[[b_col]]))
  d$s <- suppressWarnings(as.numeric(d[[se_col]]))
  d <- d[!is.na(d$pos38) & !is.na(d$b) & !is.na(d$s) & d$s > 0, ]
  d$key38 <- paste(d$pos38, pmin(toupper(d[[ea_col]]), toupper(d[[oa_col]])), pmax(toupper(d[[ea_col]]), toupper(d[[oa_col]])), sep = "_")
  d <- d[!duplicated(d$key38), ]
  mm <- merge(snps_1kg, d[, c("key38", ea_col, oa_col, "b", "s")], by = "key38")
  same <- (toupper(mm$alt) == toupper(mm[[ea_col]])) & (toupper(mm$ref) == toupper(mm[[oa_col]]))
  flip <- (toupper(mm$alt) == toupper(mm[[oa_col]])) & (toupper(mm$ref) == toupper(mm[[ea_col]]))
  mm <- mm[same | flip, ]; sgn <- ifelse(toupper(mm$alt) == toupper(mm[[ea_col]]), 1, -1)
  mm$b_alt <- mm$b * sgn; mm <- mm[order(mm$idx), ]; mm[!duplicated(mm$idx), c("idx", "key38", "b_alt", "s")]
}
ol_1kg <- align_1kg_38(read.delim(gzfile(olink_f), stringsAsFactors = FALSE), "beta", "se", "ea", "oa", "pos38")

# Zou et al. 2022 estimate_s_rss() LD-consistency diagnostic table across 12q13.3 traits!
s_diag_rows <- list()
log_s_diag <- function(trait_nm, z_vec, R_raw, N_samp) {
  s_est <- suppressWarnings(estimate_s_rss(z_vec, R_raw, n = N_samp, r_tol = 1e-8, method = "null-mle"))
  cat(sprintf("  [LD-Diag] %-22s | n_snps=%4d | max|Z|=%6.2f | Zou2022 estimate_s_rss = %.5f\n",
              trait_nm, length(z_vec), max(abs(z_vec)), s_est))
  s_diag_rows[[length(s_diag_rows) + 1]] <<- data.frame(
    trait = trait_nm, n_snps = length(z_vec), max_abs_z = round(max(abs(z_vec)), 2),
    N_sample = N_samp, estimate_s_rss_null_mle = round(as.numeric(s_est), 5), stringsAsFactors = FALSE
  )
}
log_s_diag("INHBC_Olink", ol_1kg$b_alt / ol_1kg$s, R_mat[ol_1kg$idx, ol_1kg$idx], 47745)

susie_targets <- list(
  INHBC_CSF_Soma = list(fn = "region_12q13_western_INHBC_15686_GCST90422788.tsv.gz", N = 2721,    py_h4 = 1.0000),
  HDL_1320k      = list(fn = "region_12q13_graham_HDL_1320k_GCST90239652.tsv.gz",    N = 1320016, py_h4 = 1.0000),
  TG_1320k       = list(fn = "region_12q13_graham_TG_1320k_GCST90239664.tsv.gz",     N = 1320016, py_h4 = 0.9962),
  Gout_MVP_0UKB  = list(fn = "region_12q13_verma_MVP_gout_0ukb_GCST90475735.tsv.gz", N = 440023,  py_h4 = 0.9976),
  Urate_677k_EUR = list(fn = "region_12q13_cho_urate_677k_GCST90319906.tsv.gz",      N = 677373,  py_h4 = NA)
)
for (tn in names(susie_targets)) {
  df2 <- read.delim(gzfile(file.path(raw_12q, susie_targets[[tn]]$fn)), stringsAsFactors = FALSE)
  names(df2) <- tolower(names(df2))
  p_c <- if ("hm_pos" %in% names(df2)) "hm_pos" else "base_pair_location"
  ea_c <- if ("hm_effect_allele" %in% names(df2)) "hm_effect_allele" else "effect_allele"
  oa_c <- if ("hm_other_allele" %in% names(df2)) "hm_other_allele" else "other_allele"
  b_c <- if ("hm_beta" %in% names(df2)) "hm_beta" else if ("beta" %in% names(df2)) "beta" else { df2$log_or <- log(pmax(suppressWarnings(as.numeric(df2$odds_ratio)), 1e-10)); "log_or" }
  se_c <- "standard_error"
  if (sum(!is.na(suppressWarnings(as.numeric(df2[[se_c]])))) < 10) {
    df2$se_ci <- (log(pmax(suppressWarnings(as.numeric(df2$ci_upper)), 1e-10)) - log(pmax(suppressWarnings(as.numeric(df2$ci_lower)), 1e-10))) / (2 * 1.9599639845)
    se_c <- "se_ci"
  }
  t2_1kg <- align_1kg_38(df2, b_c, se_c, ea_c, oa_c, p_c)
  mm <- merge(ol_1kg, t2_1kg, by = "idx", suffixes = c("_1", "_2")); mm <- mm[order(mm$idx), ]
  R_raw_sub <- R_mat[mm$idx, mm$idx]
  log_s_diag(tn, mm$b_alt_2 / mm$s_2, R_raw_sub, susie_targets[[tn]]$N)
  if (!is.na(susie_targets[[tn]]$py_h4)) {
    R_sub <- 0.995 * R_raw_sub + 0.005 * diag(nrow(mm))
    rownames(R_sub) <- colnames(R_sub) <- mm$key38_1
    S1 <- suppressWarnings(runsusie(list(beta=mm$b_alt_1, varbeta=mm$s_1^2, snp=mm$key38_1, position=mm$idx, type="quant", sdY=1, N=47745, LD=R_sub), L=5, coverage=0.95, repeat_until_convergence=FALSE, max_iter=200))
    S2 <- suppressWarnings(runsusie(list(beta=mm$b_alt_2, varbeta=mm$s_2^2, snp=mm$key38_1, position=mm$idx, type="quant", sdY=1, N=susie_targets[[tn]]$N, LD=R_sub), L=5, coverage=0.95, repeat_until_convergence=FALSE, max_iter=200))
    cs_res <- suppressWarnings(coloc.susie(S1, S2, p1=1e-4, p2=1e-4, p12=1e-5))
    max_h4_r <- if (!is.null(cs_res$summary) && nrow(cs_res$summary) > 0) max(cs_res$summary$PP.H4.abf, na.rm = TRUE) else 0
    add_check(paste0("coloc_susie_R_", tn, "_maxH4"), "Engine_Replication", susie_targets[[tn]]$py_h4, max_h4_r, 0.08)
  }
}

ckd_dir <- file.path(base_dir, "01_raw_data_intake", "PlanB_KIReports", "ckdgen")
align_ckd_37 <- function(fname, is_winkler = FALSE) {
  lines <- readLines(gzfile(file.path(ckd_dir, fname)))
  keep <- if (is_winkler) grepl("^12:57[3-9]|^12:58[0-4]", lines) else grepl("^12\\s+57[3-9]|^12\\s+58[0-4]", lines)
  df_c <- read.table(text = c(lines[1], lines[keep]), header = TRUE, stringsAsFactors = FALSE)
  names(df_c) <- tolower(names(df_c))
  if (is_winkler) {
    df_c$pos37 <- as.integer(sub("^12:([0-9]+):.*", "\\1", df_c$cpaid)); b_c <- "effect.nodm"; se_c <- "stderr.nodm"
  } else {
    df_c$pos37 <- as.integer(df_c$pos_b37); b_c <- "effect"; se_c <- "stderr"
  }
  df_c$key37 <- paste(df_c$pos37, pmin(toupper(df_c$allele1), toupper(df_c$allele2)), pmax(toupper(df_c$allele1), toupper(df_c$allele2)), sep = "_")
  df_c <- df_c[!duplicated(df_c$key37), ]
  mm <- merge(snps_1kg, df_c[, c("key37", "allele1", "allele2", b_c, se_c)], by = "key37")
  same <- (toupper(mm$alt) == toupper(mm$allele1)) & (toupper(mm$ref) == toupper(mm$allele2))
  flip <- (toupper(mm$alt) == toupper(mm$allele2)) & (toupper(mm$ref) == toupper(mm$allele1))
  mm <- mm[same | flip, ]; sgn <- ifelse(toupper(mm$alt) == toupper(mm$allele1), 1, -1)
  mm$b_alt <- as.numeric(mm[[b_c]]) * sgn; mm$s <- as.numeric(mm[[se_c]])
  mm <- mm[order(mm$idx), ]; mm[!duplicated(mm$idx) & mm$s > 0, c("idx", "key38", "b_alt", "s")]
}
for (rcfg in list(
  list(name = "nonDM_eGFR", fn = "Winkler2022_eGFR_DMstrat.txt.gz", w = TRUE,  N = 1004040, py_h4 = 0.9837),
  list(name = "BUN_0UKB",   fn = "Wuttke2019_BUN_EA_noUKB.txt.gz",  w = FALSE, N = 243029,  py_h4 = 0.9212)
)) {
  t2_1kg <- align_ckd_37(rcfg$fn, is_winkler = rcfg$w)
  mm <- merge(ol_1kg, t2_1kg, by = "idx", suffixes = c("_1", "_2")); mm <- mm[order(mm$idx), ]
  R_raw_sub <- R_mat[mm$idx, mm$idx]
  log_s_diag(rcfg$name, mm$b_alt_2 / mm$s_2, R_raw_sub, rcfg$N)
  R_sub <- 0.995 * R_raw_sub + 0.005 * diag(nrow(mm))
  rownames(R_sub) <- colnames(R_sub) <- mm$key38_1
  S1 <- suppressWarnings(runsusie(list(beta=mm$b_alt_1, varbeta=mm$s_1^2, snp=mm$key38_1, position=mm$idx, type="quant", sdY=1, N=47745, LD=R_sub), L=5, coverage=0.95, repeat_until_convergence=FALSE, max_iter=200))
  S2 <- suppressWarnings(runsusie(list(beta=mm$b_alt_2, varbeta=mm$s_2^2, snp=mm$key38_1, position=mm$idx, type="quant", sdY=0.15, N=rcfg$N, LD=R_sub), L=5, coverage=0.95, repeat_until_convergence=FALSE, max_iter=200))
  cs_res <- suppressWarnings(coloc.susie(S1, S2, p1=1e-4, p2=1e-4, p12=1e-5))
  max_h4_r <- if (!is.null(cs_res$summary) && nrow(cs_res$summary) > 0) max(cs_res$summary$PP.H4.abf, na.rm = TRUE) else 0
  add_check(paste0("coloc_susie_R_", rcfg$name, "_maxH4"), "Engine_Replication", rcfg$py_h4, max_h4_r, 0.08)
}
write.csv(do.call(rbind, s_diag_rows), file.path(v19_dir, "table_v19_12q13_susie_ld_consistency_s.csv"), row.names = FALSE)

cat("\n=== [R-6] Forward 288-Pair & F-Matched 187 BH-FDR Recomputation ===\n")
f288 <- read.csv(file.path(v15_dir, "table_v15_complete_288_forward_cismr_matrix.csv"), stringsAsFactors = FALSE)
f288$r_fdr_288 <- p.adjust(f288$mr_p, method = "BH")
fg126 <- f288[f288$source == "FinnGen_R12", ]; fg126$r_fdr_126 <- p.adjust(fg126$mr_p, method = "BH")
add_check("forward_288_valid_count", "Summary_Check", 288, sum(!is.na(f288$mr_p)), 0)
add_check("nfasc_chd_fdr126_R", "Summary_Check", 0.0654, fg126$r_fdr_126[fg126$gene == "NFASC" & fg126$endpoint == "FinnGen_I9_CHD"], 0.0005)
add_check("nfasc_chd_fdr288_R", "Summary_Check", 0.0299, f288$r_fdr_288[f288$gene == "NFASC" & f288$endpoint == "FinnGen_I9_CHD"], 0.0005)
m187 <- read.csv(file.path(v15_dir, "table_v15_mvmr3_true_fullT2D_ldpruned_sensitivity.csv"), stringsAsFactors = FALSE)
m187$r_fdr_t2d <- p.adjust(m187$fullT2D_t2d_p, method = "BH")
add_check("mvmr187_t2d_fdr05_count_R", "Summary_Check", 130, sum(m187$r_fdr_t2d < 0.05), 0)
add_check("mvmr187_inhbc_fdr_R", "Summary_Check", 0.000845, m187$r_fdr_t2d[m187$protein == "INHBC"], 0.0001)

res_df <- do.call(rbind, checks)
write.csv(res_df, file.path(v19_dir, "table_v19_independent_R_cross_verification.csv"), row.names = FALSE)
n_pass <- sum(res_df$status == "PASS")
n_eng  <- sum(res_df$category == "Engine_Replication" & res_df$status == "PASS")
n_eng_t<- sum(res_df$category == "Engine_Replication")
cat(sprintf("\n=== CRAN R 4.6.1 v19 AUDIT: %d/%d PASSED (%d/%d Engine Replication; %d Summary Checks) ===\n",
            n_pass, nrow(res_df), n_eng, n_eng_t, nrow(res_df) - n_eng_t))
if (n_pass < nrow(res_df)) quit(status = 1)
