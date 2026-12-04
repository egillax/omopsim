#!/usr/bin/env Rscript
# Pillar 1 (LEGEND-Style Multi-Site CohortMethod + EmpiricalCalibration + Meta-Analysis)
# & Pillar 2 (Multi-Task PatientLevelPrediction + 4x4 External Transportability + Agniel Lab Check)
#
# Consumes the 4 generated Parquet site datasets from export_network.py (zero duplicate
# simulation), binds instant zero-copy DuckDB views (materialize = FALSE), and checkpoints
# incremental JSON outputs per site so scripts/sync_results_to_github.sh streams live status.
#
# Usage:
#   Rscript benchmarks/replications/legend_audit/run_legend_and_plp.R \
#     --network-dir /path/to/network_parquet \
#     --manifest    /path/to/audit_manifest.json \
#     --work-dir    /path/to/scratch_work \
#     --out-dir     /path/to/out_run \
#     --cli-path    /path/to/omopsim-cli \
#     --threads     24

suppressPackageStartupMessages({
  library(omopsimR)
  library(DBI)
  library(duckdb)
  library(dplyr)
  library(jsonlite)
  library(DatabaseConnector)
  library(FeatureExtraction)
  library(Cyclops)
  library(CohortMethod)
  library(EmpiricalCalibration)
  library(PatientLevelPrediction)
})

pkg_remote_sha <- function(pkg) {
  desc <- tryCatch(packageDescription(pkg), error = function(e) NULL)
  if (is.null(desc) || is.null(desc$RemoteSha) || !nzchar(desc$RemoteSha)) {
    NA_character_
  } else {
    as.character(desc$RemoteSha)
  }
}

parse_cli_args <- function(args) {
  out <- list(
    network_dir = NULL,
    manifest = NULL,
    work_dir = NULL,
    out_dir = NULL,
    cli_path = NULL,
    threads = 24L,
    pillars = c("legend", "plp"),
    max_oracle_test = 20000L,
    max_ps_fit = 100000L
  )
  i <- 1L
  while (i <= length(args)) {
    flag <- args[[i]]
    if (flag %in% c(
      "--network-dir", "--manifest", "--work-dir", "--out-dir",
      "--cli-path", "--threads", "--pillars", "--max-oracle-test", "--max-ps-fit"
    )) {
      if (i == length(args)) stop("Missing value for ", flag)
      val <- args[[i + 1L]]
      if (flag == "--network-dir") out$network_dir <- val
      if (flag == "--manifest") out$manifest <- val
      if (flag == "--work-dir") out$work_dir <- val
      if (flag == "--out-dir") out$out_dir <- val
      if (flag == "--cli-path") out$cli_path <- val
      if (flag == "--threads") out$threads <- as.integer(val)
      if (flag == "--pillars") out$pillars <- tolower(trimws(strsplit(val, ",", fixed = TRUE)[[1L]]))
      if (flag == "--max-oracle-test") out$max_oracle_test <- as.integer(val)
      if (flag == "--max-ps-fit") out$max_ps_fit <- as.integer(val)
      i <- i + 2L
    } else {
      stop("Unknown argument: ", flag)
    }
  }
  if (is.null(out$network_dir) || is.null(out$manifest) || is.null(out$work_dir) || is.null(out$out_dir)) {
    stop("--network-dir, --manifest, --work-dir, and --out-dir are required.")
  }
  out
}

write_json_atomic <- function(obj, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  tmp <- paste0(path, ".tmp")
  jsonlite::write_json(obj, tmp, auto_unbox = TRUE, pretty = TRUE, na = "null", digits = 6)
  file.rename(tmp, path)
}

# ==============================================================================
# Statistical Helpers: Metrics & DerSimonian-Laird Random-Effects Meta-Analysis
# ==============================================================================
calc_auroc <- function(y, p) {
  y <- as.numeric(y > 0.5)
  p <- as.numeric(p)
  ok <- is.finite(y) & is.finite(p)
  y <- y[ok]; p <- p[ok]
  n1 <- sum(y == 1); n0 <- sum(y == 0)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  r <- rank(p, ties.method = "average")
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

calc_brier <- function(y, p) {
  ok <- is.finite(y) & is.finite(p)
  if (!any(ok)) return(NA_real_)
  mean((as.numeric(y[ok]) - as.numeric(p[ok]))^2)
}

calc_cal_metrics <- function(y, p) {
  ok <- is.finite(y) & is.finite(p)
  y <- as.numeric(y[ok] > 0.5)
  p <- pmin(pmax(as.numeric(p[ok]), 1e-6), 1 - 1e-6)
  if (sum(y == 1) < 2 || sum(y == 0) < 2 || stats::sd(p) < 1e-12) {
    return(list(intercept = NA_real_, slope = NA_real_, citl = NA_real_))
  }
  lp <- qlogis(p)
  fit <- tryCatch(suppressWarnings(stats::glm(y ~ lp, family = stats::binomial())), error = function(e) NULL)
  fit_citl <- tryCatch(suppressWarnings(stats::glm(y ~ 1 + offset(lp), family = stats::binomial())), error = function(e) NULL)
  list(
    intercept = if (is.null(fit)) NA_real_ else unname(as.numeric(stats::coef(fit)[1L])),
    slope = if (is.null(fit)) NA_real_ else unname(as.numeric(stats::coef(fit)[2L])),
    citl = if (is.null(fit_citl)) NA_real_ else unname(as.numeric(stats::coef(fit_citl)[1L]))
  )
}

evaluate_plp_preds <- function(y_true, y_cdm, p_hat, p_oracle = NULL) {
  cal_true <- calc_cal_metrics(y_true, p_hat)
  cal_cdm <- calc_cal_metrics(y_cdm, p_hat)
  mean_p <- mean(p_hat, na.rm = TRUE)
  mean_yt <- mean(y_true, na.rm = TRUE)
  mean_yc <- mean(y_cdm, na.rm = TRUE)
  res <- list(
    n = length(y_true),
    true_events = as.integer(sum(y_true > 0.5, na.rm = TRUE)),
    cdm_events = as.integer(sum(y_cdm > 0.5, na.rm = TRUE)),
    mean_pred = mean_p,
    mean_true_outcome = mean_yt,
    mean_cdm_outcome = mean_yc,
    auroc_true = calc_auroc(y_true, p_hat),
    auroc_cdm = calc_auroc(y_cdm, p_hat),
    brier_true = calc_brier(y_true, p_hat),
    brier_cdm = calc_brier(y_cdm, p_hat),
    eo_true = if (is.finite(mean_yt) && mean_yt > 0) mean_p / mean_yt else NA_real_,
    eo_cdm = if (is.finite(mean_yc) && mean_yc > 0) mean_p / mean_yc else NA_real_,
    cal_intercept_true = cal_true$intercept,
    cal_slope_true = cal_true$slope,
    citl_true = cal_true$citl,
    cal_slope_cdm = cal_cdm$slope
  )
  if (!is.null(p_oracle)) {
    ok <- is.finite(p_oracle) & is.finite(p_hat) & is.finite(y_true)
    if (sum(ok) >= 10L) {
      orc_auc <- calc_auroc(y_true[ok], p_oracle[ok])
      orc_brier <- calc_brier(y_true[ok], p_oracle[ok])
      mean_orc <- mean(p_oracle[ok])
      res$n_oracle_evaluated <- as.integer(sum(ok))
      res$oracle_auroc_true <- orc_auc
      res$oracle_brier_true <- orc_brier
      res$mean_oracle_risk <- mean_orc
      res$auroc_regret <- if (is.finite(orc_auc) && is.finite(res$auroc_true)) orc_auc - res$auroc_true else NA_real_
      res$eo_vs_oracle <- if (is.finite(mean_orc) && mean_orc > 0) mean(p_hat[ok]) / mean_orc else NA_real_
      res$mean_abs_risk_error <- mean(abs(p_hat[ok] - p_oracle[ok]))
    }
  }
  res
}

dl_random_effects_meta <- function(yi, sei, true_log_hr = NA_real_) {
  ok <- is.finite(yi) & is.finite(sei) & sei > 0
  yi <- as.numeric(yi[ok])
  sei <- as.numeric(sei[ok])
  k <- length(yi)
  if (k == 0L) {
    return(list(k_sites = 0L, pooled_log_hr = NA_real_, pooled_se = NA_real_,
                hr = NA_real_, ci_95_low = NA_real_, ci_95_high = NA_real_,
                Q = NA_real_, I2 = NA_real_, tau2 = NA_real_, covered = NA))
  }
  if (k == 1L) {
    ci_lo <- yi[1L] - 1.959964 * sei[1L]
    ci_hi <- yi[1L] + 1.959964 * sei[1L]
    return(list(
      k_sites = 1L, pooled_log_hr = yi[1L], pooled_se = sei[1L],
      hr = exp(yi[1L]), ci_95_low = exp(ci_lo), ci_95_high = exp(ci_hi),
      Q = 0.0, I2 = 0.0, tau2 = 0.0,
      covered = if (is.finite(true_log_hr)) isTRUE(ci_lo <= true_log_hr && true_log_hr <= ci_hi) else NA
    ))
  }
  vi <- sei^2
  wi <- 1.0 / vi
  mu_fe <- sum(wi * yi) / sum(wi)
  Q <- sum(wi * (yi - mu_fe)^2)
  df <- k - 1.0
  c_denom <- sum(wi) - sum(wi^2) / sum(wi)
  tau2 <- if (c_denom > 0) max(0.0, (Q - df) / c_denom) else 0.0
  I2 <- if (Q > 0) max(0.0, (Q - df) / Q) else 0.0
  w_re <- 1.0 / (vi + tau2)
  mu_re <- sum(w_re * yi) / sum(w_re)
  se_re <- sqrt(1.0 / sum(w_re))
  ci_lo <- mu_re - 1.959964 * se_re
  ci_hi <- mu_re + 1.959964 * se_re
  list(
    k_sites = as.integer(k),
    pooled_log_hr = mu_re,
    pooled_se = se_re,
    hr = exp(mu_re),
    ci_95_low = exp(ci_lo),
    ci_95_high = exp(ci_hi),
    Q = Q,
    I2 = I2,
    tau2 = tau2,
    fixed_effect_log_hr = mu_fe,
    covered = if (is.finite(true_log_hr)) isTRUE(ci_lo <= true_log_hr && true_log_hr <= ci_hi) else NA
  )
}

extract_cm_row <- function(om, true_log_hr) {
  est <- om$outcomeModelTreatmentEstimate
  if (is.null(est) || is.null(est$logRr) || !is.finite(est$logRr) || !is.finite(est$seLogRr)) {
    return(list(
      status = if (is.null(om$outcomeModelStatus)) "ERROR" else as.character(om$outcomeModelStatus),
      log_hr = NA_real_, se_log_hr = NA_real_, hr = NA_real_,
      ci_95_low = NA_real_, ci_95_high = NA_real_,
      p_value = NA_real_, bias = NA_real_, covered = NA,
      target_subjects = as.integer(om$populationCounts$targetPersons),
      comparator_subjects = as.integer(om$populationCounts$comparatorPersons),
      target_outcomes = as.integer(om$outcomeCounts$targetOutcomes),
      comparator_outcomes = as.integer(om$outcomeCounts$comparatorOutcomes)
    ))
  }
  log_rr <- as.numeric(est$logRr)
  se_rr <- as.numeric(est$seLogRr)
  ci_lo <- as.numeric(est$logLb95)
  ci_hi <- as.numeric(est$logUb95)
  z <- abs(log_rr / se_rr)
  pval <- 2.0 * stats::pnorm(-z)
  list(
    status = as.character(om$outcomeModelStatus),
    log_hr = log_rr,
    se_log_hr = se_rr,
    hr = exp(log_rr),
    ci_95_low = exp(ci_lo),
    ci_95_high = exp(ci_hi),
    p_value = pval,
    bias = log_rr - true_log_hr,
    covered = isTRUE(ci_lo <= true_log_hr && true_log_hr <= ci_hi),
    target_subjects = as.integer(om$populationCounts$targetPersons),
    comparator_subjects = as.integer(om$populationCounts$comparatorPersons),
    target_outcomes = as.integer(om$outcomeCounts$targetOutcomes),
    comparator_outcomes = as.integer(om$outcomeCounts$comparatorOutcomes)
  )
}

# ==============================================================================
# Bind Zero-Copy DuckDB Views + Populate Cohort Tables (ATLAS Concept Ancestors)
# ==============================================================================
prepare_site_duckdb <- function(site_id, site_dir, work_dir) {
  db_path <- file.path(work_dir, sprintf("%s.duckdb", site_id))
  if (file.exists(db_path)) unlink(db_path)
  omopsimLoadParquetToDuckdb(
    site_dir,
    dbPath = db_path,
    materialize = FALSE,
    includeOracle = TRUE
  )
  db_path
}

populate_legend_cohorts <- function(db_path, tco_specs) {
  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = db_path)
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  nc_json <- DBI::dbGetQuery(con, "SELECT negative_control_concepts_json FROM oracle.oracle_metadata LIMIT 1")[[1L]][[1L]]
  nc_cids <- as.integer(jsonlite::fromJSON(nc_json))

  DBI::dbExecute(con, "DELETE FROM results.cohort")

  # Exposure cohort IDs: 10*i + 1 (target), 10*i + 2 (comparator)
  # Primary outcome cohort IDs: 100 + i
  # Negative control cohort IDs: 1000 + k (k = 1..K)
  tco_map <- list()
  for (i in seq_along(tco_specs)) {
    sp <- tco_specs[[i]]
    tid <- 10L * i + 1L
    cid <- 10L * i + 2L
    oid <- 100L + i
    t_ings <- paste(as.integer(sp$target_ingredients), collapse = ",")
    c_ings <- paste(as.integer(sp$comparator_ingredients), collapse = ",")
    out_cid <- as.integer(sp$outcome_concept_id)

    DBI::dbExecute(con, sprintf("
      INSERT INTO results.cohort (cohort_definition_id, subject_id, cohort_start_date, cohort_end_date)
      SELECT %d, person_id, drug_era_start_date, drug_era_end_date
      FROM main.drug_era WHERE drug_concept_id IN (%s)
      UNION ALL
      SELECT %d, person_id, drug_era_start_date, drug_era_end_date
      FROM main.drug_era WHERE drug_concept_id IN (%s)
      UNION ALL
      SELECT DISTINCT %d, co.person_id, co.condition_start_date, COALESCE(co.condition_end_date, co.condition_start_date)
      FROM main.condition_occurrence co
      JOIN main.concept_ancestor ca ON ca.descendant_concept_id = co.condition_concept_id
      WHERE ca.ancestor_concept_id = %d
    ", tid, t_ings, cid, c_ings, oid, out_cid))

    tco_map[[sp$name]] <- list(
      spec = sp, target_id = tid, comparator_id = cid, outcome_id = oid
    )
  }

  nc_cohort_ids <- integer(length(nc_cids))
  for (k in seq_along(nc_cids)) {
    nc_id <- 1000L + k
    nc_cohort_ids[[k]] <- nc_id
    DBI::dbExecute(con, sprintf("
      INSERT INTO results.cohort (cohort_definition_id, subject_id, cohort_start_date, cohort_end_date)
      SELECT DISTINCT %d, co.person_id, co.condition_start_date, COALESCE(co.condition_end_date, co.condition_start_date)
      FROM main.condition_occurrence co
      JOIN main.concept_ancestor ca ON ca.descendant_concept_id = co.condition_concept_id
      WHERE ca.ancestor_concept_id = %d
    ", nc_id, nc_cids[[k]]))
  }

  list(tco_map = tco_map, nc_cids = nc_cids, nc_cohort_ids = nc_cohort_ids)
}

# ==============================================================================
# Pillar 1 — LEGEND-Style Multi-Site CohortMethod + EmpiricalCalibration
# ==============================================================================
run_legend_one_site <- function(site_id, db_path, tco_specs, threads, max_ps_fit) {
  cat(sprintf("\n================ [Pillar 1: LEGEND] Site: %s ================\n", site_id))
  t_site <- proc.time()[["elapsed"]]
  coh_info <- populate_legend_cohorts(db_path, tco_specs)
  cd <- omopsimConnectionDetails(db_path)

  pop_args <- CohortMethod::createCreateStudyPopulationArgs(
    removeSubjectsWithPriorOutcome = TRUE,
    priorOutcomeLookback = 99999L,
    minDaysAtRisk = 1L,
    riskWindowStart = 1L,
    startAnchor = "cohort start",
    riskWindowEnd = 0L,
    endAnchor = "cohort end"
  )
  ps_args <- CohortMethod::createCreatePsArgs(
    maxCohortSizeForFitting = max_ps_fit,
    errorOnHighCorrelation = FALSE,
    control = Cyclops::createControl(
      cvType = "auto",
      seed = 42L,
      resetCoefficients = TRUE,
      startingVariance = 0.01,
      tolerance = 2e-7,
      cvRepetitions = 3L,
      noiseLevel = "quiet",
      threads = min(threads, 8L)
    )
  )
  match1_args <- CohortMethod::createMatchOnPsArgs(
    caliper = 0.2, caliperScale = "standardized logit", maxRatio = 1L
  )
  strat10_args <- CohortMethod::createStratifyByPsArgs(
    numberOfStrata = 10L, baseSelection = "all"
  )
  fit_unstrat_args <- CohortMethod::createFitOutcomeModelArgs(modelType = "cox", stratified = FALSE)
  fit_strat_args <- CohortMethod::createFitOutcomeModelArgs(modelType = "cox", stratified = TRUE)

  pair_results <- list()
  for (pair_name in names(coh_info$tco_map)) {
    entry <- coh_info$tco_map[[pair_name]]
    sp <- entry$spec
    t_pair <- proc.time()[["elapsed"]]
    cat(sprintf("\n  --- [%s] Pair: %s (%s vs %s -> %s, true_log_hr=%+.4f) ---\n",
                site_id, pair_name, sp$target_label, sp$comparator_label, sp$outcome_label, sp$true_log_hr))

    pair_res <- tryCatch({
      excl_ids <- as.integer(c(sp$target_ingredients, sp$comparator_ingredients))
      cov_settings <- FeatureExtraction::createDefaultCovariateSettings(
        excludedCovariateConceptIds = excl_ids,
        addDescendantsToExclude = TRUE
      )
      cm_data <- CohortMethod::getDbCohortMethodData(
        connectionDetails = cd$connectionDetails,
        cdmDatabaseSchema = cd$qualifiedCdmDatabaseSchema,
        tempEmulationSchema = cd$qualifiedResultsDatabaseSchema,
        targetId = entry$target_id,
        comparatorId = entry$comparator_id,
        outcomeIds = c(entry$outcome_id, coh_info$nc_cohort_ids),
        exposureDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
        exposureTable = "cohort",
        outcomeDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
        outcomeTable = "cohort",
        getDbCohortMethodDataArgs = CohortMethod::createGetDbCohortMethodDataArgs(
          removeDuplicateSubjects = "keep first, truncate to second",
          firstExposureOnly = TRUE,
          washoutPeriod = 0L,
          restrictToCommonPeriod = TRUE,
          covariateSettings = cov_settings
        )
      )

      base_pop <- CohortMethod::createStudyPopulation(
        cohortMethodData = cm_data,
        outcomeId = NULL,
        createStudyPopulationArgs = pop_args
      )
      ps <- CohortMethod::createPs(
        cohortMethodData = cm_data,
        population = base_pop,
        createPsArgs = ps_args
      )
      ps_auc <- as.numeric(CohortMethod::computePsAuc(ps))
      ps_eq <- as.numeric(CohortMethod::computeEquipoise(ps))

      pop_prim <- CohortMethod::createStudyPopulation(
        cohortMethodData = cm_data,
        population = ps,
        outcomeId = entry$outcome_id,
        createStudyPopulationArgs = pop_args
      )
      pop_m1 <- CohortMethod::matchOnPs(pop_prim, matchOnPsArgs = match1_args)
      pop_s10 <- CohortMethod::stratifyByPs(pop_prim, stratifyByPsArgs = strat10_args)

      bal_info <- tryCatch({
        bal_m1 <- CohortMethod::computeCovariateBalance(pop_m1, cm_data)
        bal_s10 <- CohortMethod::computeCovariateBalance(pop_s10, cm_data)
        list(
          n_covs = as.integer(nrow(bal_m1)),
          max_smd_before = max(abs(bal_m1$beforeMatchingStdDiff), na.rm = TRUE),
          max_smd_m1 = max(abs(bal_m1$afterMatchingStdDiff), na.rm = TRUE),
          max_smd_s10 = max(abs(bal_s10$afterMatchingStdDiff), na.rm = TRUE),
          frac_smd_gt01_before = mean(abs(bal_m1$beforeMatchingStdDiff) > 0.1, na.rm = TRUE),
          frac_smd_gt01_m1 = mean(abs(bal_m1$afterMatchingStdDiff) > 0.1, na.rm = TRUE),
          frac_smd_gt01_s10 = mean(abs(bal_s10$afterMatchingStdDiff) > 0.1, na.rm = TRUE),
          balance_error = NULL
        )
      }, error = function(e) {
        n_c <- tryCatch(
          as.integer(dplyr::pull(dplyr::summarise(cm_data$covariateRef, n = dplyr::n()), n)),
          error = function(e2) NA_integer_
        )
        list(
          n_covs = n_c,
          max_smd_before = NA_real_, max_smd_m1 = NA_real_, max_smd_s10 = NA_real_,
          frac_smd_gt01_before = NA_real_, frac_smd_gt01_m1 = NA_real_, frac_smd_gt01_s10 = NA_real_,
          balance_error = conditionMessage(e)
        )
      })
      n_covs <- bal_info$n_covs
      max_smd_before <- bal_info$max_smd_before
      max_smd_m1 <- bal_info$max_smd_m1
      max_smd_s10 <- bal_info$max_smd_s10
      frac_smd_gt01_before <- bal_info$frac_smd_gt01_before
      frac_smd_gt01_m1 <- bal_info$frac_smd_gt01_m1
      frac_smd_gt01_s10 <- bal_info$frac_smd_gt01_s10

      true_lhr <- as.numeric(sp$true_log_hr)
      res_crude <- extract_cm_row(
        CohortMethod::fitOutcomeModel(pop_prim, fitOutcomeModelArgs = fit_unstrat_args), true_lhr
      )
      res_m1 <- extract_cm_row(
        CohortMethod::fitOutcomeModel(pop_m1, fitOutcomeModelArgs = fit_unstrat_args), true_lhr
      )
      res_s10 <- extract_cm_row(
        CohortMethod::fitOutcomeModel(pop_s10, fitOutcomeModelArgs = fit_strat_args), true_lhr
      )

      # Evaluate all 25 Negative Controls in a single pass (sharing createStudyPopulation per NC)
      m1_logs <- numeric(); m1_ses <- numeric(); m1_pvals <- numeric(); m1_covs <- logical()
      s10_logs <- numeric(); s10_ses <- numeric(); s10_pvals <- numeric(); s10_covs <- logical()
      for (nc_oid in coh_info$nc_cohort_ids) {
        p_nc <- tryCatch(
          CohortMethod::createStudyPopulation(
            cohortMethodData = cm_data,
            population = ps,
            outcomeId = nc_oid,
            createStudyPopulationArgs = pop_args
          ),
          error = function(e) NULL
        )
        if (is.null(p_nc)) next
        r1 <- tryCatch({
          p_adj <- CohortMethod::matchOnPs(p_nc, matchOnPsArgs = match1_args)
          extract_cm_row(CohortMethod::fitOutcomeModel(p_adj, fitOutcomeModelArgs = fit_unstrat_args), 0.0)
        }, error = function(e) list(log_hr = NA_real_, se_log_hr = NA_real_))
        if (is.finite(r1$log_hr) && is.finite(r1$se_log_hr) && r1$se_log_hr > 0) {
          m1_logs <- c(m1_logs, r1$log_hr); m1_ses <- c(m1_ses, r1$se_log_hr)
          m1_pvals <- c(m1_pvals, r1$p_value); m1_covs <- c(m1_covs, r1$covered)
        }
        r2 <- tryCatch({
          p_adj <- CohortMethod::stratifyByPs(p_nc, stratifyByPsArgs = strat10_args)
          extract_cm_row(CohortMethod::fitOutcomeModel(p_adj, fitOutcomeModelArgs = fit_strat_args), 0.0)
        }, error = function(e) list(log_hr = NA_real_, se_log_hr = NA_real_))
        if (is.finite(r2$log_hr) && is.finite(r2$se_log_hr) && r2$se_log_hr > 0) {
          s10_logs <- c(s10_logs, r2$log_hr); s10_ses <- c(s10_ses, r2$se_log_hr)
          s10_pvals <- c(s10_pvals, r2$p_value); s10_covs <- c(s10_covs, r2$covered)
        }
      }
      summarize_nc_bank <- function(logs, ses, pvals, covs) {
        if (length(logs) >= 5L) {
          null_fit <- EmpiricalCalibration::fitNull(logs, ses)
          err_mod <- EmpiricalCalibration::convertNullToErrorModel(null_fit)
          cal_p <- EmpiricalCalibration::calibrateP(null = null_fit, logRr = logs, seLogRr = ses)
          cal_p_vec <- as.numeric(if (is.list(cal_p)) cal_p$p else cal_p)
          list(
            n_evaluated = length(logs),
            mean_log_hr = mean(logs),
            sd_log_hr = stats::sd(logs),
            type1_error_uncal = mean(pvals < 0.05, na.rm = TRUE),
            type1_error_cal = mean(cal_p_vec < 0.05, na.rm = TRUE),
            ci_95_coverage_uncal = mean(covs, na.rm = TRUE),
            null_mean = as.numeric(null_fit[["mean"]]),
            null_sd = as.numeric(null_fit[["sd"]]),
            null_obj = null_fit,
            err_mod = err_mod
          )
        } else {
          list(
            n_evaluated = length(logs),
            mean_log_hr = if (length(logs) > 0) mean(logs) else NA_real_,
            sd_log_hr = if (length(logs) > 1) stats::sd(logs) else NA_real_,
            type1_error_uncal = NA_real_, type1_error_cal = NA_real_,
            ci_95_coverage_uncal = NA_real_, null_mean = NA_real_, null_sd = NA_real_,
            null_obj = NULL, err_mod = NULL
          )
        }
      }

      nc_m1 <- summarize_nc_bank(m1_logs, m1_ses, m1_pvals, m1_covs)
      nc_s10 <- summarize_nc_bank(s10_logs, s10_ses, s10_pvals, s10_covs)

      calibrate_one <- function(res_row, nc_bank) {
        if (is.null(nc_bank$err_mod) || !is.finite(res_row$log_hr) || !is.finite(res_row$se_log_hr)) {
          return(list(log_hr = NA_real_, se_log_hr = NA_real_, hr = NA_real_,
                      ci_95_low = NA_real_, ci_95_high = NA_real_, p_value = NA_real_, covered = NA))
        }
        ci <- EmpiricalCalibration::calibrateConfidenceInterval(
          logRr = res_row$log_hr, seLogRr = res_row$se_log_hr, model = nc_bank$err_mod
        )
        cp <- EmpiricalCalibration::calibrateP(
          null = nc_bank$null_obj, logRr = res_row$log_hr, seLogRr = res_row$se_log_hr
        )
        cp_val <- as.numeric(if (is.list(cp)) cp$p else cp)
        list(
          log_hr = as.numeric(ci$logRr),
          se_log_hr = as.numeric(ci$seLogRr),
          hr = exp(as.numeric(ci$logRr)),
          ci_95_low = exp(as.numeric(ci$logLb95Rr)),
          ci_95_high = exp(as.numeric(ci$logUb95Rr)),
          p_value = cp_val,
          bias = as.numeric(ci$logRr) - true_lhr,
          covered = isTRUE(ci$logLb95Rr <= true_lhr && true_lhr <= ci$logUb95Rr)
        )
      }

      cal_m1 <- calibrate_one(res_m1, nc_m1)
      cal_s10 <- calibrate_one(res_s10, nc_s10)

      elapsed_p <- proc.time()[["elapsed"]] - t_pair
      cat(sprintf(
        "    [%s] %s (%.1fs) | covs=%d | PS AUC=%.3f Eq=%.3f | max|SMD|: %.3f->%.3f(m1)/%.3f(s10)\n",
        site_id, pair_name, elapsed_p, n_covs, ps_auc, ps_eq, max_smd_before, max_smd_m1, max_smd_s10
      ))
      cat(sprintf(
        "    Primary (true=%+.3f): Crude=%+.3f | Match1=%+.3f (cal=%+.3f) | Strat10=%+.3f (cal=%+.3f) | NCs m1: null=(%+.3f, sd=%.3f) T1E=%.1f%%->%.1f%%\n",
        true_lhr, res_crude$log_hr, res_m1$log_hr, cal_m1$log_hr, res_s10$log_hr, cal_s10$log_hr,
        nc_m1$null_mean, nc_m1$null_sd, 100 * nc_m1$type1_error_uncal, 100 * nc_m1$type1_error_cal
      ))

      # Strip non-JSON R objects before serialization
      nc_m1$null_obj <- NULL; nc_m1$err_mod <- NULL
      nc_s10$null_obj <- NULL; nc_s10$err_mod <- NULL

      list(
        source = sp$source,
        pathway = sp$pathway,
        true_log_hr = true_lhr,
        elapsed_seconds = round(elapsed_p, 2),
        n_fe_covariates = n_covs,
        ps_auc = ps_auc,
        ps_equipoise = ps_eq,
        max_abs_smd_before = max_smd_before,
        max_abs_smd_match1 = max_smd_m1,
        max_abs_smd_strat10 = max_smd_s10,
        frac_smd_gt01_before = frac_smd_gt01_before,
        frac_smd_gt01_match1 = frac_smd_gt01_m1,
        frac_smd_gt01_strat10 = frac_smd_gt01_s10,
        crude = res_crude,
        match_1to1 = res_m1,
        stratify_10 = res_s10,
        calibrated_match_1to1 = cal_m1,
        calibrated_stratify_10 = cal_s10,
        negative_controls = list(match_1to1 = nc_m1, stratify_10 = nc_s10)
      )
    }, error = function(e) {
      cat(sprintf("    ERROR in [%s] %s: %s\n", site_id, pair_name, conditionMessage(e)))
      list(source = sp$source, true_log_hr = as.numeric(sp$true_log_hr), error = conditionMessage(e))
    })

    pair_results[[pair_name]] <- pair_res
  }

  list(
    site_id = site_id,
    elapsed_seconds = round(proc.time()[["elapsed"]] - t_site, 2),
    pairs = pair_results
  )
}

run_legend_meta_analysis <- function(site_legend_list, tco_specs) {
  meta_out <- list()
  estimators <- c("crude", "match_1to1", "stratify_10", "calibrated_match_1to1", "calibrated_stratify_10")
  for (sp in tco_specs) {
    pname <- sp$name
    true_lhr <- as.numeric(sp$true_log_hr)
    per_est <- list()
    for (est in estimators) {
      yi <- numeric(); sei <- numeric(); sids <- character()
      for (sid in names(site_legend_list)) {
        pr <- site_legend_list[[sid]]$pairs[[pname]]
        if (!is.null(pr) && is.null(pr$error) && !is.null(pr[[est]])) {
          l <- pr[[est]]$log_hr; s <- pr[[est]]$se_log_hr
          if (!is.null(l) && !is.null(s) && is.finite(l) && is.finite(s) && s > 0) {
            yi <- c(yi, l); sei <- c(sei, s); sids <- c(sids, sid)
          }
        }
      }
      dl <- dl_random_effects_meta(yi, sei, true_log_hr = true_lhr)
      dl$sites_included <- sids
      per_est[[est]] <- dl
    }
    meta_out[[pname]] <- list(
      source = sp$source,
      true_log_hr = true_lhr,
      meta = per_est
    )
  }
  meta_out
}

# ==============================================================================
# Pillar 2 — Multi-Task PatientLevelPrediction + 4x4 External Transportability
# ==============================================================================
PLP_OUTCOMES <- list(
  list(name = "ami",      oid = 201L, cid = 312327L,   core_transport = TRUE),
  list(name = "stroke",   oid = 202L, cid = 443454L,   core_transport = TRUE),
  list(name = "gi_bleed", oid = 203L, cid = 192671L,   core_transport = TRUE),
  list(name = "chf",      oid = 204L, cid = 316139L,   core_transport = TRUE),
  list(name = "ckd",      oid = 205L, cid = 46271022L, core_transport = FALSE),
  list(name = "dementia", oid = 206L, cid = 4182210L,  core_transport = FALSE),
  list(name = "nausea",   oid = 207L, cid = 31967L,    core_transport = FALSE),
  list(name = "sepsis",   oid = 208L, cid = 132797L,   core_transport = FALSE)
)

populate_plp_cohorts <- function(db_path, landmark = "2019-01-01") {
  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = db_path)
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  DBI::dbExecute(con, "DELETE FROM results.cohort")
  DBI::dbExecute(con, sprintf("
    INSERT INTO results.cohort (cohort_definition_id, subject_id, cohort_start_date, cohort_end_date)
    SELECT DISTINCT 1, op.person_id, DATE '%s', DATE '%s'
    FROM main.observation_period op
    LEFT JOIN main.death d ON d.person_id = op.person_id
    WHERE op.observation_period_start_date <= DATE '%s'
      AND op.observation_period_end_date >= DATE '%s'
      AND (d.death_date IS NULL OR d.death_date > DATE '%s')
  ", landmark, landmark, landmark, landmark, landmark))

  for (sp in PLP_OUTCOMES) {
    DBI::dbExecute(con, sprintf("
      INSERT INTO results.cohort (cohort_definition_id, subject_id, cohort_start_date, cohort_end_date)
      SELECT DISTINCT %d, co.person_id, co.condition_start_date, COALESCE(co.condition_end_date, co.condition_start_date)
      FROM main.condition_occurrence co
      JOIN main.concept_ancestor ca ON ca.descendant_concept_id = co.condition_concept_id
      WHERE ca.ancestor_concept_id = %d
    ", sp$oid, sp$cid))
  }

  # Pull exact uncensored biological onset dates for all 8 outcomes
  ctes <- vapply(PLP_OUTCOMES, function(sp) {
    sprintf(
      "%s_o AS (SELECT person_id, MIN(true_onset_date) AS onset_%s FROM oracle.oracle_disease_onset WHERE condition_concept_id = %d GROUP BY person_id)",
      sp$name, sp$name, sp$cid
    )
  }, character(1))
  cols <- vapply(PLP_OUTCOMES, function(sp) sprintf("%s_o.onset_%s", sp$name, sp$name), character(1))
  joins <- vapply(PLP_OUTCOMES, function(sp) sprintf("LEFT JOIN %s_o ON %s_o.person_id = op.person_id", sp$name, sp$name), character(1))

  sql <- sprintf(
    "WITH %s SELECT op.person_id, op.true_death_date, %s FROM oracle.oracle_person op %s",
    paste(ctes, collapse = ", "),
    paste(cols, collapse = ", "),
    paste(joins, collapse = " ")
  )
  DBI::dbGetQuery(con, sql)
}

compute_true_y_vec <- function(subject_ids, truth_df, outcome_name, landmark, horizon_days) {
  lm_date <- as.Date(landmark)
  idx <- match(as.integer(subject_ids), as.integer(truth_df$person_id))
  onset <- as.Date(truth_df[[paste0("onset_", outcome_name)]][idx])
  death <- as.Date(truth_df$true_death_date[idx])
  alive_lm <- is.na(death) | death > lm_date
  in_win <- !is.na(onset) & onset > lm_date & onset <= (lm_date + horizon_days)
  before_death <- is.na(death) | onset <= death
  as.numeric(alive_lm & in_win & before_death)
}

run_plp_all_sites <- function(site_ids, site_dirs, db_paths, work_dir, out_dir, cli_path, threads, max_oracle_test) {
  cat("\n================ [Pillar 2: Multi-Task PLP & 4x4 External Validation] ================\n")
  landmark <- "2019-01-01"
  horizon_days <- 1095L
  all_oids <- vapply(PLP_OUTCOMES, function(x) x$oid, integer(1))

  cov_full <- FeatureExtraction::createCovariateSettings(
    useDemographicsGender = TRUE,
    useDemographicsAge = TRUE,
    useDemographicsAgeGroup = TRUE,
    useConditionOccurrenceAnyTimePrior = TRUE,
    useConditionGroupEraLongTerm = TRUE,
    useDrugEraLongTerm = TRUE,
    useDrugGroupEraLongTerm = TRUE,
    useMeasurementLongTerm = TRUE,
    useMeasurementValueLongTerm = TRUE,
    useMeasurementRangeGroupLongTerm = TRUE,
    useCharlsonIndex = TRUE
  )
  cov_no_labs <- FeatureExtraction::createCovariateSettings(
    useDemographicsGender = TRUE,
    useDemographicsAge = TRUE,
    useDemographicsAgeGroup = TRUE,
    useConditionOccurrenceAnyTimePrior = TRUE,
    useConditionGroupEraLongTerm = TRUE,
    useDrugEraLongTerm = TRUE,
    useDrugGroupEraLongTerm = TRUE,
    useCharlsonIndex = TRUE
  )
  cov_labs_presence_only <- FeatureExtraction::createCovariateSettings(
    useDemographicsGender = TRUE,
    useDemographicsAge = TRUE,
    useDemographicsAgeGroup = TRUE,
    useConditionOccurrenceAnyTimePrior = TRUE,
    useConditionGroupEraLongTerm = TRUE,
    useDrugEraLongTerm = TRUE,
    useDrugGroupEraLongTerm = TRUE,
    useMeasurementLongTerm = TRUE,
    useCharlsonIndex = TRUE
  )

  pop_bin <- PatientLevelPrediction::createStudyPopulationSettings(
    binary = TRUE, includeAllOutcomes = TRUE, removeSubjectsWithPriorOutcome = TRUE,
    priorOutcomeLookback = 99999L, requireTimeAtRisk = FALSE, minTimeAtRisk = 1L,
    riskWindowStart = 1L, startAnchor = "cohort start", riskWindowEnd = horizon_days, endAnchor = "cohort start"
  )
  pop_surv <- PatientLevelPrediction::createStudyPopulationSettings(
    binary = FALSE, includeAllOutcomes = TRUE, removeSubjectsWithPriorOutcome = TRUE,
    priorOutcomeLookback = 99999L, requireTimeAtRisk = FALSE, minTimeAtRisk = 1L,
    riskWindowStart = 1L, startAnchor = "cohort start", riskWindowEnd = horizon_days, endAnchor = "cohort start"
  )
  split_set <- PatientLevelPrediction::createDefaultSplitSetting(
    testFraction = 0.25, trainFraction = 0.75, splitSeed = 42L, nfold = 3L, type = "stratified"
  )
  prep_set <- PatientLevelPrediction::createPreprocessSettings(minFraction = 0.002, normalize = TRUE)
  log_set <- PatientLevelPrediction::createLogSettings(verbosity = "WARN")
  lasso_set <- PatientLevelPrediction::setLassoLogisticRegression(threads = min(threads, 16L), seed = 42L)
  cox_set <- PatientLevelPrediction::setCoxModel(threads = min(threads, 16L), seed = 42L)

  site_plp_paths <- list()
  site_truth_dfs <- list()
  site_test_ids <- list()
  site_oracle_cache <- list()
  site_models <- list()
  site_internal_results <- list()

  for (sid in site_ids) {
    t_s <- proc.time()[["elapsed"]]
    cat(sprintf("\n--- [Pillar 2] Extracting PLP data & training models for site: %s ---\n", sid))
    truth_df <- populate_plp_cohorts(db_paths[[sid]], landmark = landmark)
    site_truth_dfs[[sid]] <- truth_df

    cd <- omopsimConnectionDetails(db_paths[[sid]])
    db_det <- PatientLevelPrediction::createDatabaseDetails(
      connectionDetails = cd$connectionDetails,
      cdmDatabaseSchema = cd$qualifiedCdmDatabaseSchema,
      cdmDatabaseName = sid,
      cdmDatabaseId = sid,
      tempEmulationSchema = cd$qualifiedResultsDatabaseSchema,
      cohortDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
      cohortTable = "cohort",
      outcomeDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
      outcomeTable = "cohort",
      targetId = 1L,
      outcomeIds = all_oids
    )
    t_fe <- proc.time()[["elapsed"]]
    plp_data <- PatientLevelPrediction::getPlpData(databaseDetails = db_det, covariateSettings = cov_full)
    fe_sec <- proc.time()[["elapsed"]] - t_fe
    n_fe_covs <- as.integer(dplyr::pull(dplyr::summarise(plp_data$covariateData$covariateRef, n = dplyr::n()), n))
    cat(sprintf("  [%s] FeatureExtraction took %.1fs -> %d distinct covariates\n", sid, fe_sec, n_fe_covs))

    plp_dir <- file.path(work_dir, paste0("plp_data_", sid))
    if (dir.exists(plp_dir)) unlink(plp_dir, recursive = TRUE)
    PatientLevelPrediction::savePlpData(plp_data, plp_dir)
    site_plp_paths[[sid]] <- plp_dir

    site_models[[sid]] <- list()
    site_test_ids[[sid]] <- list()
    site_oracle_cache[[sid]] <- list()
    outcomes_out <- list()

    for (sp in PLP_OUTCOMES) {
      oname <- sp$name
      cat(sprintf("  [%s] Fitting LASSO LR%s for %s...\n",
                  sid, if (sp$core_transport) " + Cox" else "", oname))
      save_dir <- file.path(work_dir, sprintf("plp_fit_%s_%s", sid, oname))
      dir.create(save_dir, recursive = TRUE, showWarnings = FALSE)

      fit_lr <- tryCatch({
        res_lr <- PatientLevelPrediction::runPlp(
          plpData = plp_data, outcomeId = sp$oid, analysisId = paste0(oname, "_lr"),
          populationSettings = pop_bin, splitSettings = split_set,
          preprocessSettings = prep_set, modelSettings = lasso_set,
          logSettings = log_set, saveDirectory = save_dir
        )
        pred_te <- res_lr$prediction[res_lr$prediction$evaluationType == "Test", , drop = FALSE]
        sids_te <- as.integer(pred_te$subjectId)
        y_true <- compute_true_y_vec(sids_te, truth_df, oname, landmark, horizon_days)
        y_cdm <- as.numeric(pred_te$outcomeCount > 0)

        # Evaluate analytical Oracle risk on Test set for ALL 8 supported Oracle outcomes
        p_orc_vec <- rep(NA_real_, length(sids_te))
        if (oname %in% c("ami", "stroke", "gi_bleed", "chf", "ckd", "dementia", "nausea", "sepsis")) {
          orc_idx <- seq_along(sids_te)
          if (length(orc_idx) > max_oracle_test) {
            set.seed(42L)
            orc_idx <- sort(sample(orc_idx, max_oracle_test))
          }
          orc_df <- tryCatch({
            omopsimEvaluateOracleRisk(
              site_dirs[[sid]],
              cohort = data.frame(
                person_id = sids_te[orc_idx],
                cohort_start_date = as.Date(pred_te$cohortStartDate[orc_idx]),
                stringsAsFactors = FALSE
              ),
              outcome = oname,
              horizonDays = horizon_days,
              cliPath = cli_path
            )
          }, error = function(e) NULL)
          if (!is.null(orc_df)) {
            p_orc_vec[orc_idx] <- orc_df$true_risk[match(sids_te[orc_idx], as.integer(orc_df$person_id))]
          }
        }
        site_test_ids[[sid]][[oname]] <- sids_te
        site_oracle_cache[[sid]][[oname]] <- data.frame(
          subjectId = sids_te, p_oracle = p_orc_vec, stringsAsFactors = FALSE
        )
        if (isTRUE(sp$core_transport)) {
          model_path <- file.path(work_dir, sprintf("model_lr_%s_%s", sid, oname))
          if (dir.exists(model_path)) unlink(model_path, recursive = TRUE)
          PatientLevelPrediction::savePlpModel(res_lr$model, model_path)
          site_models[[sid]][[paste0(oname, "_lr")]] <- model_path
        }
        ev <- evaluate_plp_preds(y_true, y_cdm, as.numeric(pred_te$value), p_orc_vec)
        cat(sprintf("    [%s] %s LR : AUROC(true)=%.4f (Oracle=%.4f, regret=%+.4f) | E/O(orc)=%.3f | slope=%.3f\n",
                    sid, oname, ev$auroc_true,
                    if (is.null(ev$oracle_auroc_true)) NA_real_ else ev$oracle_auroc_true,
                    if (is.null(ev$auroc_regret)) NA_real_ else ev$auroc_regret,
                    if (is.null(ev$eo_vs_oracle)) NA_real_ else ev$eo_vs_oracle,
                    ev$cal_slope_true))
        ev
      }, error = function(e) list(error = conditionMessage(e)))

      out_entry <- list(lasso_lr = fit_lr)

      if (isTRUE(sp$core_transport)) {
        fit_cox <- tryCatch({
          res_cox <- PatientLevelPrediction::runPlp(
            plpData = plp_data, outcomeId = sp$oid, analysisId = paste0(oname, "_cox"),
            populationSettings = pop_surv, splitSettings = split_set,
            preprocessSettings = prep_set, modelSettings = cox_set,
            logSettings = log_set, saveDirectory = save_dir
          )
          pred_te <- res_cox$prediction[res_cox$prediction$evaluationType == "Test", , drop = FALSE]
          sids_te <- as.integer(pred_te$subjectId)
          y_true <- compute_true_y_vec(sids_te, truth_df, oname, landmark, horizon_days)
          y_cdm <- as.numeric(pred_te$outcomeCount > 0)
          orc_cache <- site_oracle_cache[[sid]][[oname]]
          p_orc_vec <- if (!is.null(orc_cache)) {
            orc_cache$p_oracle[match(sids_te, orc_cache$subjectId)]
          } else {
            NULL
          }
          model_path <- file.path(work_dir, sprintf("model_cox_%s_%s", sid, oname))
          if (dir.exists(model_path)) unlink(model_path, recursive = TRUE)
          PatientLevelPrediction::savePlpModel(res_cox$model, model_path)
          site_models[[sid]][[paste0(oname, "_cox")]] <- model_path
          ev <- evaluate_plp_preds(y_true, y_cdm, as.numeric(pred_te$value), p_orc_vec)
          cat(sprintf("    [%s] %s Cox: AUROC(true)=%.4f | E/O(orc)=%.3f | slope=%.3f\n",
                      sid, oname, ev$auroc_true,
                      if (is.null(ev$eo_vs_oracle)) NA_real_ else ev$eo_vs_oracle,
                      ev$cal_slope_true))
          ev
        }, error = function(e) list(error = conditionMessage(e)))
        out_entry$lasso_cox <- fit_cox
      }

      outcomes_out[[oname]] <- out_entry
    }

    # Agniel 2018 lab-timing/presence ablation on hospital_ehr & us_commercial_claims (AMI & CHF)
    agniel_out <- NULL
    if (sid %in% c("hospital_ehr", "us_commercial_claims")) {
      cat(sprintf("  [%s] Running Agniel 2018 lab-presence vs no-labs ablation (AMI, CHF)...\n", sid))
      agniel_out <- list()
      db_det_ag <- PatientLevelPrediction::createDatabaseDetails(
        connectionDetails = cd$connectionDetails,
        cdmDatabaseSchema = cd$qualifiedCdmDatabaseSchema,
        cdmDatabaseName = sid, cdmDatabaseId = sid,
        tempEmulationSchema = cd$qualifiedResultsDatabaseSchema,
        cohortDatabaseSchema = cd$qualifiedResultsDatabaseSchema, cohortTable = "cohort",
        outcomeDatabaseSchema = cd$qualifiedResultsDatabaseSchema, outcomeTable = "cohort",
        targetId = 1L, outcomeIds = c(201L, 204L)
      )
      for (arm_name in c("no_labs", "lab_presence_only")) {
        cs <- if (arm_name == "no_labs") cov_no_labs else cov_labs_presence_only
        pd_ag <- PatientLevelPrediction::getPlpData(databaseDetails = db_det_ag, covariateSettings = cs)
        agniel_out[[arm_name]] <- list()
        for (sp_ag in list(list(name = "ami", oid = 201L), list(name = "chf", oid = 204L))) {
          agniel_out[[arm_name]][[sp_ag$name]] <- tryCatch({
            res_ag <- PatientLevelPrediction::runPlp(
              plpData = pd_ag, outcomeId = sp_ag$oid,
              analysisId = paste0("ag_", arm_name, "_", sp_ag$name),
              populationSettings = pop_bin, splitSettings = split_set,
              preprocessSettings = prep_set, modelSettings = lasso_set,
              logSettings = log_set,
              saveDirectory = file.path(work_dir, paste0("plp_ag_", sid, "_", arm_name, "_", sp_ag$name))
            )
            pt <- res_ag$prediction[res_ag$prediction$evaluationType == "Test", , drop = FALSE]
            yt <- compute_true_y_vec(as.integer(pt$subjectId), truth_df, sp_ag$name, landmark, horizon_days)
            yc <- as.numeric(pt$outcomeCount > 0)
            evaluate_plp_preds(yt, yc, as.numeric(pt$value), NULL)
          }, error = function(e) list(error = conditionMessage(e)))
        }
        rm(pd_ag); gc()
      }
    }

    site_res <- list(
      site_id = sid,
      elapsed_seconds = round(proc.time()[["elapsed"]] - t_s, 2),
      fe_seconds = round(fe_sec, 2),
      n_fe_covariates = n_fe_covs,
      outcomes = outcomes_out,
      agniel_ablation = agniel_out
    )
    site_internal_results[[sid]] <- site_res
    write_json_atomic(site_res, file.path(out_dir, sprintf("pillar2_plp_%s.json", sid)))
    rm(plp_data); gc()
  }

  # True 4x4 External Validation Matrix across all 4 core outcomes (AMI, Stroke, GI Bleed, CHF)
  cat("\n--- [Pillar 2] Running 4x4 External Validation Transportability Matrix ---\n")
  core_specs <- Filter(function(x) isTRUE(x$core_transport), PLP_OUTCOMES)
  transport_rows <- list()

  for (tgt_sid in site_ids) {
    plp_tgt <- PatientLevelPrediction::loadPlpData(site_plp_paths[[tgt_sid]])
    truth_tgt <- site_truth_dfs[[tgt_sid]]
    for (sp in core_specs) {
      oname <- sp$name
      pop_tgt_bin <- PatientLevelPrediction::createStudyPopulation(
        plpData = plp_tgt, outcomeId = sp$oid, populationSettings = pop_bin
      )
      pop_tgt_surv <- PatientLevelPrediction::createStudyPopulation(
        plpData = plp_tgt, outcomeId = sp$oid, populationSettings = pop_surv
      )
      # Restrict external evaluation to the target site's held-out Test subjects for apples-to-apples comparison
      te_ids <- site_test_ids[[tgt_sid]][[oname]]
      if (!is.null(te_ids) && length(te_ids) > 0L) {
        pop_tgt_bin <- pop_tgt_bin[pop_tgt_bin$subjectId %in% te_ids, , drop = FALSE]
        pop_tgt_surv <- pop_tgt_surv[pop_tgt_surv$subjectId %in% te_ids, , drop = FALSE]
      }
      orc_cache <- site_oracle_cache[[tgt_sid]][[oname]]

      for (src_sid in site_ids) {
        if (src_sid == tgt_sid) next
        for (mtype in c("lr", "cox")) {
          mpath <- site_models[[src_sid]][[paste0(oname, "_", mtype)]]
          if (is.null(mpath) || !dir.exists(mpath)) next
          key <- sprintf("%s__to__%s__%s__%s", src_sid, tgt_sid, oname, mtype)
          transport_rows[[key]] <- tryCatch({
            mdl <- PatientLevelPrediction::loadPlpModel(mpath)
            pop_use <- if (mtype == "lr") pop_tgt_bin else pop_tgt_surv
            pred_ext <- PatientLevelPrediction::predictPlp(
              plpModel = mdl, plpData = plp_tgt, population = pop_use
            )
            sids_e <- as.integer(pred_ext$subjectId)
            yt <- compute_true_y_vec(sids_e, truth_tgt, oname, landmark, horizon_days)
            yc <- as.numeric(pred_ext$outcomeCount > 0)
            p_orc <- if (!is.null(orc_cache)) orc_cache$p_oracle[match(sids_e, orc_cache$subjectId)] else NULL
            ev <- evaluate_plp_preds(yt, yc, as.numeric(pred_ext$value), p_orc)
            ev$source_site <- src_sid
            ev$target_site <- tgt_sid
            ev$outcome <- oname
            ev$model_type <- mtype
            cat(sprintf("  Ext %s -> %s [%s %s]: AUROC(true)=%.4f | E/O(orc)=%.3f | slope=%.3f\n",
                        src_sid, tgt_sid, oname, mtype, ev$auroc_true,
                        if (is.null(ev$eo_vs_oracle)) NA_real_ else ev$eo_vs_oracle,
                        ev$cal_slope_true))
            ev
          }, error = function(e) {
            list(source_site = src_sid, target_site = tgt_sid, outcome = oname,
                 model_type = mtype, error = conditionMessage(e))
          })
        }
      }
    }
    rm(plp_tgt); gc()
  }

  transport_payload <- list(
    pillar = "pillar2_plp_transport",
    landmark = landmark,
    horizon_days = horizon_days,
    internal = site_internal_results,
    external_4x4 = transport_rows
  )
  write_json_atomic(transport_payload, file.path(out_dir, "pillar2_plp_transport.json"))
  transport_payload
}

# ==============================================================================
# Main Entry Point
# ==============================================================================
main <- function() {
  opts <- parse_cli_args(commandArgs(trailingOnly = TRUE))
  dir.create(opts$work_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(opts$out_dir, recursive = TRUE, showWarnings = FALSE)

  andromeda_tmp <- file.path(opts$work_dir, "andromeda_tmp")
  dir.create(andromeda_tmp, recursive = TRUE, showWarnings = FALSE)
  options(andromedaTempFolder = andromeda_tmp)

  manifest <- jsonlite::fromJSON(opts$manifest, simplifyVector = FALSE)
  site_ids <- as.character(unlist(manifest$site_order))
  tco_specs <- manifest$tco_specs

  t_all <- proc.time()[["elapsed"]]
  pkg_meta <- list(
    r_version = R.version.string,
    omopsimR_version = as.character(packageVersion("omopsimR")),
    CohortMethod_version = as.character(packageVersion("CohortMethod")),
    EmpiricalCalibration_version = as.character(packageVersion("EmpiricalCalibration")),
    PatientLevelPrediction_version = as.character(packageVersion("PatientLevelPrediction")),
    FeatureExtraction_version = as.character(packageVersion("FeatureExtraction")),
    Cyclops_version = as.character(packageVersion("Cyclops")),
    PatientLevelPrediction_remote_sha = pkg_remote_sha("PatientLevelPrediction"),
    Cyclops_remote_sha = pkg_remote_sha("Cyclops")
  )
  write_json_atomic(pkg_meta, file.path(opts$out_dir, "r_package_versions.json"))

  # Bind zero-copy DuckDB views for all 4 sites once
  site_dirs <- list(); db_paths <- list()
  for (sid in site_ids) {
    sdir <- file.path(opts$network_dir, sid)
    if (!dir.exists(sdir)) stop("Missing site directory: ", sdir)
    site_dirs[[sid]] <- sdir
    db_paths[[sid]] <- prepare_site_duckdb(sid, sdir, opts$work_dir)
  }

  if ("legend" %in% opts$pillars) {
    legend_sites <- list()
    for (sid in site_ids) {
      res_s <- run_legend_one_site(sid, db_paths[[sid]], tco_specs, opts$threads, opts$max_ps_fit)
      legend_sites[[sid]] <- res_s
      write_json_atomic(res_s, file.path(opts$out_dir, sprintf("pillar1_legend_%s.json", sid)))
    }
    meta_res <- run_legend_meta_analysis(legend_sites, tco_specs)
    write_json_atomic(
      list(
        pillar = "pillar1_legend_meta",
        packages = pkg_meta,
        sites = legend_sites,
        meta_analysis = meta_res
      ),
      file.path(opts$out_dir, "pillar1_legend_meta.json")
    )
  }

  if ("plp" %in% opts$pillars) {
    run_plp_all_sites(
      site_ids, site_dirs, db_paths, opts$work_dir, opts$out_dir,
      opts$cli_path, opts$threads, opts$max_oracle_test
    )
  }

  elapsed <- proc.time()[["elapsed"]] - t_all
  cat(sprintf("\nCompleted run_legend_and_plp.R in %.1fs\n", elapsed))
}

main()
