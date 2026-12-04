#!/usr/bin/env Rscript
# Real OHDSI HADES & DARWIN EU End-to-End Validation Benchmark against omopsimR (dgp_version=3)
#
# Exercises:
#   1. CohortMethod (+ FeatureExtraction, Cyclops, EmpiricalCalibration)
#   2. PatientLevelPrediction (LASSO Logistic Regression + LightGBM vs omopsimR Oracle ceiling)
#   3. SelfControlledCaseSeries (Clean + Event-Deferral pre-exposure diagnostic vs Oracle IRR)
#   4. DARWIN EU CDMConnector + IncidencePrevalence + DrugUtilisation (vs Oracle ground truth)
#
# Usage:
#   Rscript benchmarks/r_ohdsi/run_ohdsi_benchmarks.R \
#     --config-dir /path/to/configs \
#     --work-dir   /path/to/scratch_work \
#     --out-dir    /path/to/out_run \
#     --cli-path   /path/to/omopsim-cli \
#     --threads    16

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
  library(SelfControlledCaseSeries)
  library(CDMConnector)
  library(IncidencePrevalence)
  library(DrugUtilisation)
})

parse_cli_args <- function(args) {
  out <- list(
    config_dir = NULL,
    work_dir = NULL,
    out_dir = NULL,
    cli_path = NULL,
    threads = 16L,
    suites = c("cohortmethod", "plp", "sccs", "darwin")
  )
  i <- 1L
  while (i <= length(args)) {
    flag <- args[[i]]
    if (flag %in% c("--config-dir", "--work-dir", "--out-dir", "--cli-path", "--threads", "--suites")) {
      if (i == length(args)) stop("Missing value for ", flag)
      val <- args[[i + 1L]]
      if (flag == "--config-dir") out$config_dir <- val
      if (flag == "--work-dir") out$work_dir <- val
      if (flag == "--out-dir") out$out_dir <- val
      if (flag == "--cli-path") out$cli_path <- val
      if (flag == "--threads") out$threads <- as.integer(val)
      if (flag == "--suites") out$suites <- tolower(trimws(strsplit(val, ",", fixed = TRUE)[[1L]]))
      i <- i + 2L
    } else {
      stop("Unknown argument: ", flag)
    }
  }
  if (is.null(out$config_dir) || is.null(out$work_dir) || is.null(out$out_dir)) {
    stop("--config-dir, --work-dir, and --out-dir are required.")
  }
  out
}

calc_auroc <- function(y, p) {
  y <- as.numeric(y > 0.5)
  p <- as.numeric(p)
  ok <- is.finite(y) & is.finite(p)
  y <- y[ok]; p <- p[ok]
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  r <- rank(p, ties.method = "average")
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

calc_brier <- function(y, p) {
  ok <- is.finite(y) & is.finite(p)
  mean((as.numeric(y[ok]) - as.numeric(p[ok]))^2)
}

calc_cal_slope_intercept <- function(y, p) {
  ok <- is.finite(y) & is.finite(p)
  y <- as.numeric(y[ok] > 0.5)
  p <- pmin(pmax(as.numeric(p[ok]), 1e-6), 1 - 1e-6)
  if (sum(y == 1) < 2 || sum(y == 0) < 2) return(list(intercept = NA_real_, slope = NA_real_))
  lp <- qlogis(p)
  fit <- suppressWarnings(stats::glm(y ~ lp, family = stats::binomial()))
  cf <- stats::coef(fit)
  list(intercept = unname(as.numeric(cf[1L])), slope = unname(as.numeric(cf[2L])))
}

extract_cm_outcome_row <- function(om, true_log_hr) {
  est <- om$outcomeModelTreatmentEstimate
  if (is.null(est) || is.null(est$logRr) || !is.finite(est$logRr)) {
    return(list(
      status = om$outcomeModelStatus,
      log_hr = NA_real_,
      se_log_hr = NA_real_,
      hr = NA_real_,
      ci_95_low = NA_real_,
      ci_95_high = NA_real_,
      bias = NA_real_,
      covered = NA,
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
  list(
    status = om$outcomeModelStatus,
    log_hr = log_rr,
    se_log_hr = se_rr,
    hr = exp(log_rr),
    ci_95_low = exp(ci_lo),
    ci_95_high = exp(ci_hi),
    bias = log_rr - true_log_hr,
    covered = isTRUE(ci_lo <= true_log_hr && true_log_hr <= ci_hi),
    target_subjects = as.integer(om$populationCounts$targetPersons),
    comparator_subjects = as.integer(om$populationCounts$comparatorPersons),
    target_outcomes = as.integer(om$outcomeCounts$targetOutcomes),
    comparator_outcomes = as.integer(om$outcomeCounts$comparatorOutcomes)
  )
}

# ==============================================================================
# 1. REAL OHDSI CohortMethod + FeatureExtraction + Cyclops + EmpiricalCalibration
# ==============================================================================
run_cohortmethod_bench <- function(cfg_path, work_dir, cli_path, threads) {
  cat("\n================ [1/4] OHDSI CohortMethod + EmpiricalCalibration ================\n")
  t0 <- proc.time()[["elapsed"]]
  ds_dir <- file.path(work_dir, "cm_ds")
  ds <- omopsimGenerate(
    outDir = ds_dir,
    configPath = cfg_path,
    format = "duckdb",
    oracle = TRUE,
    threads = threads,
    cliPath = cli_path
  )
  cat(sprintf("Generated GP CDM: %s persons, %s clinical rows\n",
              format(ds$persons, big.mark = ","), format(ds$total_clinical_rows, big.mark = ",")))

  # Read negative control concept IDs directly from oracle_metadata
  orc <- omopsimOracleTables(ds)
  nc_cids <- as.integer(jsonlite::fromJSON(orc$oracle_metadata$negative_control_concepts_json[[1L]]))
  cat(sprintf("Found %d negative control outcomes in oracle_metadata.\n", length(nc_cids)))

  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ds$db_path)
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  # Populate results.cohort with:
  #   1 = Celecoxib (1118084), 2 = Non-Selective NSAIDs (1124300, 1115008, 1177480)
  #   3 = Loratadine (1107830), 4 = Cetirizine (1149196)
  #   100 = GI bleed (192671), 200 = Hemiplegia (374022), 101..(100+K) = Negative Controls
  DBI::dbExecute(con, "DELETE FROM results.cohort")
  DBI::dbExecute(con, "
    INSERT INTO results.cohort (cohort_definition_id, subject_id, cohort_start_date, cohort_end_date)
    SELECT 1, person_id, drug_era_start_date, drug_era_end_date
    FROM main.drug_era WHERE drug_concept_id = 1118084
    UNION ALL
    SELECT 2, person_id, drug_era_start_date, drug_era_end_date
    FROM main.drug_era WHERE drug_concept_id IN (1124300, 1115008, 1177480)
    UNION ALL
    SELECT 3, person_id, drug_era_start_date, drug_era_end_date
    FROM main.drug_era WHERE drug_concept_id = 1107830
    UNION ALL
    SELECT 4, person_id, drug_era_start_date, drug_era_end_date
    FROM main.drug_era WHERE drug_concept_id = 1149196
    UNION ALL
    SELECT 100, person_id, condition_start_date, COALESCE(condition_end_date, condition_start_date)
    FROM main.condition_occurrence WHERE condition_concept_id = 192671
    UNION ALL
    SELECT 200, person_id, condition_start_date, COALESCE(condition_end_date, condition_start_date)
    FROM main.condition_occurrence WHERE condition_concept_id = 374022
  ")
  for (k in seq_along(nc_cids)) {
    DBI::dbExecute(con, sprintf("
      INSERT INTO results.cohort (cohort_definition_id, subject_id, cohort_start_date, cohort_end_date)
      SELECT %d, person_id, condition_start_date, COALESCE(condition_end_date, condition_start_date)
      FROM main.condition_occurrence WHERE condition_concept_id = %d
    ", 100L + k, nc_cids[[k]]))
  }
  DBI::dbDisconnect(con, shutdown = TRUE)
  on.exit(NULL)

  cd <- omopsimConnectionDetails(ds)
  nc_cohort_ids <- 100L + seq_along(nc_cids)

  # --- 1A. OA/NSAID GI Bleed (Celecoxib vs Non-Selective NSAIDs) + 15 Negative Controls ---
  cov_settings_nsaid <- FeatureExtraction::createDefaultCovariateSettings(
    excludedCovariateConceptIds = c(1118084L, 1124300L, 1115008L, 1177480L),
    addDescendantsToExclude = TRUE
  )
  cm_data_nsaid <- CohortMethod::getDbCohortMethodData(
    connectionDetails = cd$connectionDetails,
    cdmDatabaseSchema = cd$qualifiedCdmDatabaseSchema,
    tempEmulationSchema = cd$qualifiedResultsDatabaseSchema,
    targetId = 1L,
    comparatorId = 2L,
    outcomeIds = c(100L, nc_cohort_ids),
    exposureDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
    exposureTable = "cohort",
    outcomeDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
    outcomeTable = "cohort",
    getDbCohortMethodDataArgs = CohortMethod::createGetDbCohortMethodDataArgs(
      removeDuplicateSubjects = "keep first, truncate to second",
      firstExposureOnly = TRUE,
      washoutPeriod = 0L,
      restrictToCommonPeriod = TRUE,
      covariateSettings = cov_settings_nsaid
    )
  )

  pop_args <- CohortMethod::createCreateStudyPopulationArgs(
    removeSubjectsWithPriorOutcome = TRUE,
    priorOutcomeLookback = 99999L,
    minDaysAtRisk = 1L,
    riskWindowStart = 1L,
    startAnchor = "cohort start",
    riskWindowEnd = 0L,
    endAnchor = "cohort end"
  )

  # Fit large-scale Cyclops LASSO propensity score once on the T/C cohort
  base_pop <- CohortMethod::createStudyPopulation(
    cohortMethodData = cm_data_nsaid,
    outcomeId = NULL,
    createStudyPopulationArgs = pop_args
  )
  ps_args <- CohortMethod::createCreatePsArgs(
    maxCohortSizeForFitting = 250000L,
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
  ps_nsaid <- CohortMethod::createPs(
    cohortMethodData = cm_data_nsaid,
    population = base_pop,
    createPsArgs = ps_args
  )
  ps_auc <- as.numeric(CohortMethod::computePsAuc(ps_nsaid))
  ps_eq <- as.numeric(CohortMethod::computeEquipoise(ps_nsaid))

  # Outcome-specific GI bleed population inheriting PS
  pop_gi <- CohortMethod::createStudyPopulation(
    cohortMethodData = cm_data_nsaid,
    population = ps_nsaid,
    outcomeId = 100L,
    createStudyPopulationArgs = pop_args
  )
  match1_args <- CohortMethod::createMatchOnPsArgs(
    caliper = 0.2, caliperScale = "standardized logit", maxRatio = 1L
  )
  match_var_args <- CohortMethod::createMatchOnPsArgs(
    caliper = 0.2, caliperScale = "standardized logit", maxRatio = 10L
  )
  strat10_args <- CohortMethod::createStratifyByPsArgs(
    numberOfStrata = 10L, baseSelection = "all"
  )

  pop_gi_m1 <- CohortMethod::matchOnPs(pop_gi, matchOnPsArgs = match1_args)
  pop_gi_mvar <- CohortMethod::matchOnPs(pop_gi, matchOnPsArgs = match_var_args)
  pop_gi_s10 <- CohortMethod::stratifyByPs(pop_gi, stratifyByPsArgs = strat10_args)

  bal_m1 <- CohortMethod::computeCovariateBalance(pop_gi_m1, cm_data_nsaid)
  bal_s10 <- CohortMethod::computeCovariateBalance(pop_gi_s10, cm_data_nsaid)
  max_smd_before <- max(abs(bal_m1$beforeMatchingStdDiff), na.rm = TRUE)
  max_smd_m1 <- max(abs(bal_m1$afterMatchingStdDiff), na.rm = TRUE)
  max_smd_s10 <- max(abs(bal_s10$afterMatchingStdDiff), na.rm = TRUE)
  n_covs <- nrow(bal_m1)

  fit_unstrat_args <- CohortMethod::createFitOutcomeModelArgs(modelType = "cox", stratified = FALSE)
  fit_strat_args <- CohortMethod::createFitOutcomeModelArgs(modelType = "cox", stratified = TRUE)
  fit_iptw_args <- CohortMethod::createFitOutcomeModelArgs(
    modelType = "cox", stratified = FALSE, inversePtWeighting = TRUE
  )

  true_gi_log_hr <- -0.35
  om_crude <- CohortMethod::fitOutcomeModel(pop_gi, fitOutcomeModelArgs = fit_unstrat_args)
  om_m1 <- CohortMethod::fitOutcomeModel(pop_gi_m1, fitOutcomeModelArgs = fit_unstrat_args)
  om_mvar <- CohortMethod::fitOutcomeModel(pop_gi_mvar, fitOutcomeModelArgs = fit_strat_args)
  om_s10 <- CohortMethod::fitOutcomeModel(pop_gi_s10, fitOutcomeModelArgs = fit_strat_args)
  om_iptw <- CohortMethod::fitOutcomeModel(pop_gi, fitOutcomeModelArgs = fit_iptw_args)

  res_gi_crude <- extract_cm_outcome_row(om_crude, true_gi_log_hr)
  res_gi_m1 <- extract_cm_outcome_row(om_m1, true_gi_log_hr)
  res_gi_mvar <- extract_cm_outcome_row(om_mvar, true_gi_log_hr)
  res_gi_s10 <- extract_cm_outcome_row(om_s10, true_gi_log_hr)
  res_gi_iptw <- extract_cm_outcome_row(om_iptw, true_gi_log_hr)

  # Evaluate all 15 Negative Controls under 1:1 PS Matching & 10-Stratum PS Stratification
  nc_m1_log <- numeric(); nc_m1_se <- numeric(); nc_m1_cov <- logical()
  nc_s10_log <- numeric(); nc_s10_se <- numeric(); nc_s10_cov <- logical()
  for (oid in nc_cohort_ids) {
    pop_nc <- CohortMethod::createStudyPopulation(
      cohortMethodData = cm_data_nsaid,
      population = ps_nsaid,
      outcomeId = oid,
      createStudyPopulationArgs = pop_args
    )
    pm1 <- CohortMethod::matchOnPs(pop_nc, matchOnPsArgs = match1_args)
    om_nc_m1 <- CohortMethod::fitOutcomeModel(pm1, fitOutcomeModelArgs = fit_unstrat_args)
    r1 <- extract_cm_outcome_row(om_nc_m1, 0.0)
    if (is.finite(r1$log_hr) && is.finite(r1$se_log_hr)) {
      nc_m1_log <- c(nc_m1_log, r1$log_hr)
      nc_m1_se <- c(nc_m1_se, r1$se_log_hr)
      nc_m1_cov <- c(nc_m1_cov, r1$covered)
    }

    ps10 <- CohortMethod::stratifyByPs(pop_nc, stratifyByPsArgs = strat10_args)
    om_nc_s10 <- CohortMethod::fitOutcomeModel(ps10, fitOutcomeModelArgs = fit_strat_args)
    r2 <- extract_cm_outcome_row(om_nc_s10, 0.0)
    if (is.finite(r2$log_hr) && is.finite(r2$se_log_hr)) {
      nc_s10_log <- c(nc_s10_log, r2$log_hr)
      nc_s10_se <- c(nc_s10_se, r2$se_log_hr)
      nc_s10_cov <- c(nc_s10_cov, r2$covered)
    }
  }

  null_m1 <- EmpiricalCalibration::fitNull(nc_m1_log, nc_m1_se)
  mod_m1 <- EmpiricalCalibration::convertNullToErrorModel(null_m1)
  cal_m1 <- EmpiricalCalibration::calibrateConfidenceInterval(
    logRr = res_gi_m1$log_hr, seLogRr = res_gi_m1$se_log_hr, model = mod_m1
  )

  null_s10 <- EmpiricalCalibration::fitNull(nc_s10_log, nc_s10_se)
  mod_s10 <- EmpiricalCalibration::convertNullToErrorModel(null_s10)
  cal_s10 <- EmpiricalCalibration::calibrateConfidenceInterval(
    logRr = res_gi_s10$log_hr, seLogRr = res_gi_s10$se_log_hr, model = mod_s10
  )

  # --- 1B. CustomTcoPathway positive control pc_2x (Loratadine vs Cetirizine -> Hemiplegia, HR=2.0) ---
  cov_settings_pc <- FeatureExtraction::createDefaultCovariateSettings(
    excludedCovariateConceptIds = c(1107830L, 1149196L),
    addDescendantsToExclude = TRUE
  )
  cm_data_pc <- CohortMethod::getDbCohortMethodData(
    connectionDetails = cd$connectionDetails,
    cdmDatabaseSchema = cd$qualifiedCdmDatabaseSchema,
    tempEmulationSchema = cd$qualifiedResultsDatabaseSchema,
    targetId = 3L,
    comparatorId = 4L,
    outcomeIds = 200L,
    exposureDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
    exposureTable = "cohort",
    outcomeDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
    outcomeTable = "cohort",
    getDbCohortMethodDataArgs = CohortMethod::createGetDbCohortMethodDataArgs(
      removeDuplicateSubjects = "keep first, truncate to second",
      firstExposureOnly = TRUE,
      washoutPeriod = 0L,
      restrictToCommonPeriod = TRUE,
      covariateSettings = cov_settings_pc
    )
  )
  pop_pc <- CohortMethod::createStudyPopulation(
    cohortMethodData = cm_data_pc,
    outcomeId = 200L,
    createStudyPopulationArgs = pop_args
  )
  ps_pc <- CohortMethod::createPs(
    cohortMethodData = cm_data_pc,
    population = pop_pc,
    createPsArgs = ps_args
  )
  pop_pc_m1 <- CohortMethod::matchOnPs(ps_pc, matchOnPsArgs = match1_args)
  pop_pc_s10 <- CohortMethod::stratifyByPs(ps_pc, stratifyByPsArgs = strat10_args)
  true_pc_log_hr <- log(2.0)
  res_pc_crude <- extract_cm_outcome_row(
    CohortMethod::fitOutcomeModel(pop_pc, fitOutcomeModelArgs = fit_unstrat_args), true_pc_log_hr
  )
  res_pc_m1 <- extract_cm_outcome_row(
    CohortMethod::fitOutcomeModel(pop_pc_m1, fitOutcomeModelArgs = fit_unstrat_args), true_pc_log_hr
  )
  res_pc_s10 <- extract_cm_outcome_row(
    CohortMethod::fitOutcomeModel(pop_pc_s10, fitOutcomeModelArgs = fit_strat_args), true_pc_log_hr
  )

  elapsed <- proc.time()[["elapsed"]] - t0
  cat(sprintf(
    "CohortMethod done in %.1fs | %d FE covariates | PS AUC=%.3f, Equipoise=%.3f | Max|SMD|: %.3f -> %.3f (1:1) / %.3f (strat10)\n",
    elapsed, n_covs, ps_auc, ps_eq, max_smd_before, max_smd_m1, max_smd_s10
  ))
  cat(sprintf(
    "  OA/NSAID GI bleed (true=-0.350): Crude=%+.3f | 1:1 Match=%+.3f (cal=%+.3f) | VarMatch=%+.3f | Strat10=%+.3f (cal=%+.3f) | IPTW=%+.3f\n",
    res_gi_crude$log_hr, res_gi_m1$log_hr, cal_m1$logRr, res_gi_mvar$log_hr,
    res_gi_s10$log_hr, cal_s10$logRr, res_gi_iptw$log_hr
  ))
  cat(sprintf(
    "  pc_2x (true=+0.693): Crude=%+.3f | 1:1 Match=%+.3f | Strat10=%+.3f\n",
    res_pc_crude$log_hr, res_pc_m1$log_hr, res_pc_s10$log_hr
  ))
  cat(sprintf(
    "  15 NCs: Match1 null=(%+.3f, sd=%.3f), cov=%.1f%% (%d/%d) | Strat10 null=(%+.3f, sd=%.3f), cov=%.1f%% (%d/%d)\n",
    null_m1[["mean"]], null_m1[["sd"]], 100 * mean(nc_m1_cov), sum(nc_m1_cov), length(nc_m1_cov),
    null_s10[["mean"]], null_s10[["sd"]], 100 * mean(nc_s10_cov), sum(nc_s10_cov), length(nc_s10_cov)
  ))

  list(
    package_versions = list(
      CohortMethod = as.character(packageVersion("CohortMethod")),
      FeatureExtraction = as.character(packageVersion("FeatureExtraction")),
      Cyclops = as.character(packageVersion("Cyclops")),
      EmpiricalCalibration = as.character(packageVersion("EmpiricalCalibration"))
    ),
    elapsed_seconds = elapsed,
    n_persons = ds$persons,
    n_feature_extraction_covariates = n_covs,
    nsaid_gibleed = list(
      true_log_hr = true_gi_log_hr,
      ps_auc = ps_auc,
      ps_equipoise = ps_eq,
      max_abs_smd_before = max_smd_before,
      max_abs_smd_match1 = max_smd_m1,
      max_abs_smd_strat10 = max_smd_s10,
      crude = res_gi_crude,
      match_1to1 = res_gi_m1,
      match_var10 = res_gi_mvar,
      stratify_10 = res_gi_s10,
      iptw_cox = res_gi_iptw,
      calibrated_match_1to1 = list(
        log_hr = as.numeric(cal_m1$logRr),
        se_log_hr = as.numeric(cal_m1$seLogRr),
        hr = exp(as.numeric(cal_m1$logRr)),
        ci_95_low = exp(as.numeric(cal_m1$logLb95Rr)),
        ci_95_high = exp(as.numeric(cal_m1$logUb95Rr)),
        covered = isTRUE(cal_m1$logLb95Rr <= true_gi_log_hr && true_gi_log_hr <= cal_m1$logUb95Rr)
      ),
      calibrated_stratify_10 = list(
        log_hr = as.numeric(cal_s10$logRr),
        se_log_hr = as.numeric(cal_s10$seLogRr),
        hr = exp(as.numeric(cal_s10$logRr)),
        ci_95_low = exp(as.numeric(cal_s10$logLb95Rr)),
        ci_95_high = exp(as.numeric(cal_s10$logUb95Rr)),
        covered = isTRUE(cal_s10$logLb95Rr <= true_gi_log_hr && true_gi_log_hr <= cal_s10$logUb95Rr)
      )
    ),
    negative_controls = list(
      match_1to1 = list(
        n_evaluated = length(nc_m1_log),
        mean_log_hr = mean(nc_m1_log),
        sd_log_hr = stats::sd(nc_m1_log),
        ci_95_coverage = mean(nc_m1_cov),
        null_mean = as.numeric(null_m1[["mean"]]),
        null_sd = as.numeric(null_m1[["sd"]])
      ),
      stratify_10 = list(
        n_evaluated = length(nc_s10_log),
        mean_log_hr = mean(nc_s10_log),
        sd_log_hr = stats::sd(nc_s10_log),
        ci_95_coverage = mean(nc_s10_cov),
        null_mean = as.numeric(null_s10[["mean"]]),
        null_sd = as.numeric(null_s10[["sd"]])
      )
    ),
    pc_2x = list(
      true_log_hr = true_pc_log_hr,
      crude = res_pc_crude,
      match_1to1 = res_pc_m1,
      stratify_10 = res_pc_s10
    )
  )
}

# ==============================================================================
# 2. REAL OHDSI PatientLevelPrediction (LASSO LR + LightGBM vs omopsimR Oracle)
# ==============================================================================
run_plp_ohdsi_bench <- function(cfg_path, work_dir, cli_path, threads) {
  cat("\n================ [2/4] OHDSI PatientLevelPrediction (LASSO + LightGBM vs Oracle) ================\n")
  t0 <- proc.time()[["elapsed"]]
  ds_dir <- file.path(work_dir, "plp_ds")
  ds <- omopsimGenerate(
    outDir = ds_dir,
    configPath = cfg_path,
    format = "duckdb",
    oracle = TRUE,
    threads = threads,
    cliPath = cli_path
  )
  cat(sprintf("Generated EHR CDM: %s persons, %s clinical rows\n",
              format(ds$persons, big.mark = ","), format(ds$total_clinical_rows, big.mark = ",")))

  landmark <- "2019-01-01"
  horizon_days <- 730L
  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ds$db_path)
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
    UNION ALL
    SELECT 2, person_id, condition_start_date, COALESCE(condition_end_date, condition_start_date)
    FROM main.condition_occurrence WHERE condition_concept_id = 312327
    UNION ALL
    SELECT 3, person_id, condition_start_date, COALESCE(condition_end_date, condition_start_date)
    FROM main.condition_occurrence WHERE condition_concept_id = 443454
  ", landmark, landmark, landmark, landmark, landmark))

  # Pre-extract true biological 2-year outcomes from oracle for exact Oracle regret evaluation
  true_outcomes_df <- DBI::dbGetQuery(con, sprintf("
    WITH ami_first AS (
      SELECT person_id, MIN(true_onset_date) AS onset
      FROM oracle.oracle_disease_onset WHERE condition_concept_id = 312327 GROUP BY person_id
    ),
    stroke_first AS (
      SELECT person_id, MIN(true_onset_date) AS onset
      FROM oracle.oracle_disease_onset WHERE condition_concept_id = 443454 GROUP BY person_id
    )
    SELECT
      op.person_id,
      CASE
        WHEN (op.true_death_date IS NULL OR op.true_death_date > DATE '%s')
         AND a.onset IS NOT NULL AND a.onset > DATE '%s'
         AND a.onset <= DATE '%s' + INTERVAL '%d DAY'
         AND (op.true_death_date IS NULL OR a.onset <= op.true_death_date)
        THEN 1 ELSE 0
      END AS y_true_ami,
      CASE
        WHEN (op.true_death_date IS NULL OR op.true_death_date > DATE '%s')
         AND s.onset IS NOT NULL AND s.onset > DATE '%s'
         AND s.onset <= DATE '%s' + INTERVAL '%d DAY'
         AND (op.true_death_date IS NULL OR s.onset <= op.true_death_date)
        THEN 1 ELSE 0
      END AS y_true_stroke
    FROM oracle.oracle_person op
    LEFT JOIN ami_first a ON a.person_id = op.person_id
    LEFT JOIN stroke_first s ON s.person_id = op.person_id
  ", landmark, landmark, landmark, horizon_days, landmark, landmark, landmark, horizon_days))
  DBI::dbDisconnect(con, shutdown = TRUE)
  on.exit(NULL)

  cd <- omopsimConnectionDetails(ds)
  db_details <- PatientLevelPrediction::createDatabaseDetails(
    connectionDetails = cd$connectionDetails,
    cdmDatabaseSchema = cd$qualifiedCdmDatabaseSchema,
    cdmDatabaseName = "omopsim_ehr",
    cdmDatabaseId = "omopsim_ehr",
    tempEmulationSchema = cd$qualifiedResultsDatabaseSchema,
    cohortDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
    cohortTable = "cohort",
    outcomeDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
    outcomeTable = "cohort",
    targetId = 1L,
    outcomeIds = c(2L, 3L)
  )
  # Include continuous measurement values so both LASSO and LightGBM see HbA1c/SBP/eGFR!
  cov_settings <- FeatureExtraction::createCovariateSettings(
    useDemographicsGender = TRUE,
    useDemographicsAge = TRUE,
    useDemographicsAgeGroup = TRUE,
    useConditionOccurrenceAnyTimePrior = TRUE,
    useConditionGroupEraLongTerm = TRUE,
    useDrugEraLongTerm = TRUE,
    useDrugGroupEraLongTerm = TRUE,
    useMeasurementLongTerm = TRUE,
    useMeasurementValueLongTerm = TRUE,
    useMeasurementValueShortTerm = TRUE,
    useMeasurementRangeGroupLongTerm = TRUE,
    useCharlsonIndex = TRUE
  )
  plp_data <- PatientLevelPrediction::getPlpData(
    databaseDetails = db_details,
    covariateSettings = cov_settings
  )

  # Primary unbiased landmark cohort (requireTimeAtRisk = FALSE avoids includeAllOutcomes selection bias)
  pop_settings <- PatientLevelPrediction::createStudyPopulationSettings(
    binary = TRUE,
    includeAllOutcomes = TRUE,
    removeSubjectsWithPriorOutcome = TRUE,
    priorOutcomeLookback = 99999L,
    requireTimeAtRisk = FALSE,
    minTimeAtRisk = 1L,
    riskWindowStart = 1L,
    startAnchor = "cohort start",
    riskWindowEnd = 730L,
    endAnchor = "cohort start"
  )
  split_settings <- PatientLevelPrediction::createDefaultSplitSetting(
    testFraction = 0.25,
    trainFraction = 0.75,
    splitSeed = 42L,
    nfold = 3L,
    type = "stratified"
  )
  log_settings <- PatientLevelPrediction::createLogSettings(verbosity = "WARN")

  lasso_settings <- PatientLevelPrediction::setLassoLogisticRegression(
    threads = min(threads, 16L),
    seed = 42L
  )
  lgbm_settings <- PatientLevelPrediction::setLightGBM(
    nthread = min(threads, 16L),
    earlyStopRound = 20L,
    numIterations = c(200L),
    numLeaves = c(7L, 15L),
    maxDepth = c(3L, 5L),
    minDataInLeaf = c(50L),
    learningRate = c(0.05),
    lambdaL1 = c(0),
    lambdaL2 = c(10),
    seed = 42L
  )

  outcomes_out <- list()
  outcome_specs <- list(
    list(name = "ami", oid = 2L, y_col = "y_true_ami"),
    list(name = "stroke", oid = 3L, y_col = "y_true_stroke")
  )

  for (sp in outcome_specs) {
    cat(sprintf("  Running PLP LASSO + LightGBM for %s (outcomeId=%d)...\n", sp$name, sp$oid))
    plp_save_dir <- file.path(work_dir, paste0("plp_out_", sp$name))
    dir.create(plp_save_dir, recursive = TRUE, showWarnings = FALSE)
    res_lasso <- PatientLevelPrediction::runPlp(
      plpData = plp_data,
      outcomeId = sp$oid,
      analysisId = paste0(sp$name, "_lasso"),
      populationSettings = pop_settings,
      splitSettings = split_settings,
      modelSettings = lasso_settings,
      logSettings = log_settings,
      saveDirectory = plp_save_dir
    )
    res_lgbm <- PatientLevelPrediction::runPlp(
      plpData = plp_data,
      outcomeId = sp$oid,
      analysisId = paste0(sp$name, "_lgbm"),
      populationSettings = pop_settings,
      splitSettings = split_settings,
      modelSettings = lgbm_settings,
      logSettings = log_settings,
      saveDirectory = plp_save_dir
    )

    pred_lasso <- res_lasso$prediction[res_lasso$prediction$evaluationType == "Test", , drop = FALSE]
    pred_lgbm <- res_lgbm$prediction[res_lgbm$prediction$evaluationType == "Test", , drop = FALSE]

    # Evaluate exact forward-conditioned analytical Oracle risk on the exact same Test cohort
    test_coh <- data.frame(
      person_id = as.integer(pred_lasso$subjectId),
      cohort_start_date = as.Date(pred_lasso$cohortStartDate),
      stringsAsFactors = FALSE
    )
    orc_risk <- omopsimEvaluateOracleRisk(
      ds,
      cohort = test_coh,
      outcome = sp$name,
      horizonDays = horizon_days,
      cliPath = cli_path
    )

    # Align predictions, Oracle risk, and biological truth by subjectId
    merged <- data.frame(
      person_id = as.integer(pred_lasso$subjectId),
      y_cdm = as.numeric(pred_lasso$outcomeCount > 0),
      p_lasso = as.numeric(pred_lasso$value),
      stringsAsFactors = FALSE
    )
    merged$p_lgbm <- pred_lgbm$value[match(merged$person_id, as.integer(pred_lgbm$subjectId))]
    merged$p_oracle <- orc_risk$true_risk[match(merged$person_id, as.integer(orc_risk$person_id))]
    merged$y_true <- true_outcomes_df[[sp$y_col]][match(merged$person_id, as.integer(true_outcomes_df$person_id))]

    eval_one <- function(y_vec, p_vec) {
      cal <- calc_cal_slope_intercept(y_vec, p_vec)
      list(
        auroc = calc_auroc(y_vec, p_vec),
        brier = calc_brier(y_vec, p_vec),
        eo_ratio = mean(p_vec, na.rm = TRUE) / mean(y_vec, na.rm = TRUE),
        cal_intercept = cal$intercept,
        cal_slope = cal$slope
      )
    }

    m_lasso_true <- eval_one(merged$y_true, merged$p_lasso)
    m_lgbm_true <- eval_one(merged$y_true, merged$p_lgbm)
    m_orc_true <- eval_one(merged$y_true, merged$p_oracle)

    m_lasso_cdm <- eval_one(merged$y_cdm, merged$p_lasso)
    m_lgbm_cdm <- eval_one(merged$y_cdm, merged$p_lgbm)
    m_orc_cdm <- eval_one(merged$y_cdm, merged$p_oracle)

    cat(sprintf(
      "  %s (n_test=%d, true_ev=%d, cdm_ev=%d):\n    True Y -> Oracle AUROC=%.4f (E/O=%.3f) | LASSO=%.4f (regret=%+.4f) | LightGBM=%.4f (regret=%+.4f, gain=%+.4f)\n    CDM  Y -> Oracle AUROC=%.4f | LASSO=%.4f | LightGBM=%.4f\n",
      toupper(sp$name), nrow(merged), sum(merged$y_true), sum(merged$y_cdm),
      m_orc_true$auroc, m_orc_true$eo_ratio,
      m_lasso_true$auroc, m_orc_true$auroc - m_lasso_true$auroc,
      m_lgbm_true$auroc, m_orc_true$auroc - m_lgbm_true$auroc,
      m_lgbm_true$auroc - m_lasso_true$auroc,
      m_orc_cdm$auroc, m_lasso_cdm$auroc, m_lgbm_cdm$auroc
    ))

    outcomes_out[[sp$name]] <- list(
      n_test = nrow(merged),
      test_true_events = as.integer(sum(merged$y_true)),
      test_cdm_events = as.integer(sum(merged$y_cdm)),
      on_true_outcome = list(
        oracle = m_orc_true,
        lasso_lr = m_lasso_true,
        lightgbm = m_lgbm_true,
        lasso_auroc_regret = m_orc_true$auroc - m_lasso_true$auroc,
        lightgbm_auroc_regret = m_orc_true$auroc - m_lgbm_true$auroc,
        lightgbm_auroc_gain_vs_lasso = m_lgbm_true$auroc - m_lasso_true$auroc
      ),
      on_cdm_outcome = list(
        oracle = m_orc_cdm,
        lasso_lr = m_lasso_cdm,
        lightgbm = m_lgbm_cdm,
        lightgbm_auroc_gain_vs_lasso = m_lgbm_cdm$auroc - m_lasso_cdm$auroc
      )
    )
  }

  elapsed <- proc.time()[["elapsed"]] - t0
  cat(sprintf("PatientLevelPrediction done in %.1fs\n", elapsed))
  list(
    package_versions = list(
      PatientLevelPrediction = as.character(packageVersion("PatientLevelPrediction")),
      lightgbm = as.character(packageVersion("lightgbm"))
    ),
    elapsed_seconds = elapsed,
    n_persons = ds$persons,
    outcomes = outcomes_out
  )
}

# ==============================================================================
# 3. REAL OHDSI SelfControlledCaseSeries (Clean + Event-Deferral vs Oracle IRR)
# ==============================================================================
run_one_sccs <- function(cfg_path, work_dir, name, cli_path, threads) {
  ds_dir <- file.path(work_dir, paste0("sccs_", name))
  ds <- omopsimGenerate(
    outDir = ds_dir,
    configPath = cfg_path,
    format = "duckdb",
    oracle = TRUE,
    threads = threads,
    cliPath = cli_path
  )

  # Materialize SCCS outcome (4245975) and ingredient exposures (1551099 descendants) in results.cohort
  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ds$db_path)
  DBI::dbExecute(con, "DELETE FROM results.cohort")
  DBI::dbExecute(con, "
    INSERT INTO results.cohort (cohort_definition_id, subject_id, cohort_start_date, cohort_end_date)
    SELECT 1, person_id, condition_start_date, COALESCE(condition_end_date, condition_start_date)
    FROM main.condition_occurrence
    WHERE condition_concept_id = 4245975
    UNION ALL
    SELECT 2, de.person_id, de.drug_exposure_start_date,
           COALESCE(de.drug_exposure_end_date, de.drug_exposure_start_date)
    FROM main.drug_exposure de
    JOIN main.concept_ancestor ca
      ON ca.descendant_concept_id = de.drug_concept_id
     AND ca.ancestor_concept_id = 1551099
  ")
  DBI::dbDisconnect(con, shutdown = TRUE)

  cd <- omopsimConnectionDetails(ds)
  sccs_data <- SelfControlledCaseSeries::getDbSccsData(
    connectionDetails = cd$connectionDetails,
    cdmDatabaseSchema = cd$qualifiedCdmDatabaseSchema,
    tempEmulationSchema = cd$qualifiedResultsDatabaseSchema,
    outcomeDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
    outcomeTable = "cohort",
    outcomeIds = 1L,
    exposureDatabaseSchema = cd$qualifiedResultsDatabaseSchema,
    exposureTable = "cohort",
    getDbSccsDataArgs = SelfControlledCaseSeries::createGetDbSccsDataArgs(
      exposureIds = 2L
    )
  )
  study_pop <- SelfControlledCaseSeries::createStudyPopulation(
    sccsData = sccs_data,
    outcomeId = 1L,
    createStudyPopulationArgs = SelfControlledCaseSeries::createCreateStudyPopulationArgs(
      firstOutcomeOnly = FALSE,
      naivePeriod = 0L
    )
  )
  cov_main <- SelfControlledCaseSeries::createEraCovariateSettings(
    label = "Main risk [1,28]",
    includeEraIds = 2L,
    start = 1L,
    startAnchor = "era start",
    end = 28L,
    endAnchor = "era start",
    exposureOfInterest = FALSE
  )
  cov_pre <- SelfControlledCaseSeries::createEraCovariateSettings(
    label = "Pre-exposure [-14,-1]",
    includeEraIds = 2L,
    start = -14L,
    startAnchor = "era start",
    end = -1L,
    endAnchor = "era start",
    preExposure = TRUE
  )
  interval_data <- SelfControlledCaseSeries::createSccsIntervalData(
    studyPopulation = study_pop,
    sccsData = sccs_data,
    createSccsIntervalDataArgs = SelfControlledCaseSeries::createCreateSccsIntervalDataArgs(
      eraCovariateSettings = list(cov_main, cov_pre),
      endOfObservationEraLength = 0L
    )
  )
  model <- SelfControlledCaseSeries::fitSccsModel(
    sccsIntervalData = interval_data,
    fitSccsModelArgs = SelfControlledCaseSeries::createFitSccsModelArgs(
      prior = Cyclops::createPrior("none"),
      control = Cyclops::createControl(noiseLevel = "quiet", threads = min(threads, 8L))
    )
  )
  est <- model$estimates
  name_col <- if ("covariateName" %in% names(est)) "covariateName" else "name"
  main_row <- est[est[[name_col]] == "Main risk [1,28]", , drop = FALSE]
  pre_row <- est[est[[name_col]] == "Pre-exposure [-14,-1]", , drop = FALSE]

  parse_row <- function(row, true_irr) {
    if (nrow(row) == 0L || !is.finite(row$logRr[[1L]])) {
      return(list(irr = NA_real_, ci_95_low = NA_real_, ci_95_high = NA_real_, log_irr = NA_real_, se = NA_real_, covered = NA))
    }
    lr <- as.numeric(row$logRr[[1L]])
    se <- as.numeric(row$seLogRr[[1L]])
    lb <- as.numeric(row$logLb95[[1L]])
    ub <- as.numeric(row$logUb95[[1L]])
    list(
      irr = exp(lr),
      ci_95_low = exp(lb),
      ci_95_high = exp(ub),
      log_irr = lr,
      se = se,
      covered = isTRUE(exp(lb) <= true_irr && true_irr <= exp(ub))
    )
  }

  m_res <- parse_row(main_row, 2.5)
  p_res <- parse_row(pre_row, 1.0)
  cat(sprintf(
    "  SCCS %-14s: main IRR=%.3f [%.3f, %.3f] (true=2.500) | pre[-14,-1] IRR=%.3f [%.3f, %.3f] (true=1.000)\n",
    name, m_res$irr, m_res$ci_95_low, m_res$ci_95_high, p_res$irr, p_res$ci_95_low, p_res$ci_95_high
  ))
  list(
    n_persons = ds$persons,
    true_irr = 2.5,
    main_risk_1_28 = m_res,
    pre_exposure_neg14_neg1 = p_res
  )
}

run_sccs_ohdsi_bench <- function(cfg_clean, cfg_defer, work_dir, cli_path, threads) {
  cat("\n================ [3/4] OHDSI SelfControlledCaseSeries (Clean + Event Deferral) ================\n")
  t0 <- proc.time()[["elapsed"]]
  res_clean <- run_one_sccs(cfg_clean, work_dir, "clean", cli_path, threads)
  res_defer <- run_one_sccs(cfg_defer, work_dir, "event_deferral", cli_path, threads)
  elapsed <- proc.time()[["elapsed"]] - t0
  cat(sprintf("SelfControlledCaseSeries done in %.1fs\n", elapsed))
  list(
    package_versions = list(
      SelfControlledCaseSeries = as.character(packageVersion("SelfControlledCaseSeries"))
    ),
    elapsed_seconds = elapsed,
    clean = res_clean,
    event_deferral = res_defer
  )
}

# ==============================================================================
# 4. REAL DARWIN EU CDMConnector + IncidencePrevalence + DrugUtilisation
# ==============================================================================
run_darwin_bench <- function(cfg_path, work_dir, cli_path, threads) {
  cat("\n================ [4/4] DARWIN EU CDMConnector + IncidencePrevalence + DrugUtilisation ================\n")
  t0 <- proc.time()[["elapsed"]]
  ds_dir <- file.path(work_dir, "darwin_ds")
  ds <- omopsimGenerate(
    outDir = ds_dir,
    configPath = cfg_path,
    format = "duckdb",
    oracle = TRUE,
    threads = threads,
    cliPath = cli_path
  )
  cat(sprintf("Generated Claims DUS CDM: %s persons, %s clinical rows\n",
              format(ds$persons, big.mark = ","), format(ds$total_clinical_rows, big.mark = ",")))

  # Compute exact oracle ground-truth persistence for Lisinopril (1308216) & Metformin (1503297)
  con_ro <- DBI::dbConnect(duckdb::duckdb(), dbdir = ds$db_path, read_only = TRUE)
  orc_pers <- DBI::dbGetQuery(con_ro, "
    WITH first_tx AS (
      SELECT
        person_id,
        ingredient_concept_id,
        MIN(index_date) AS s0,
        MAX(COALESCE(stop_date, DATE '2024-12-31')) AS e0
      FROM oracle.oracle_treatment
      WHERE ingredient_concept_id IN (1308216, 1503297)
      GROUP BY person_id, ingredient_concept_id
    )
    SELECT
      ingredient_concept_id,
      COUNT(*)::BIGINT AS n_init,
      AVG(CASE WHEN DATE_DIFF('day', s0, e0) >= 180 THEN 1.0 ELSE 0.0 END) AS true_p180,
      AVG(CASE WHEN DATE_DIFF('day', s0, e0) >= 365 THEN 1.0 ELSE 0.0 END) AS true_p365
    FROM first_tx
    WHERE s0 <= DATE '2023-12-31'
    GROUP BY ingredient_concept_id
  ")
  DBI::dbDisconnect(con_ro, shutdown = TRUE)

  con_cdm <- DBI::dbConnect(duckdb::duckdb(), ds$db_path)
  cdm <- CDMConnector::cdmFromCon(con_cdm, cdmSchema = "main", writeSchema = "results")
  on.exit(CDMConnector::cdmDisconnect(cdm), add = TRUE)

  # 4A. IncidencePrevalence: Denominator + AMI / T2DM / Stroke overall incidence
  cdm <- IncidencePrevalence::generateDenominatorCohortSet(
    cdm = cdm,
    name = "denominator",
    cohortDateRange = as.Date(c("2016-01-01", "2024-12-31")),
    daysPriorObservation = 180L
  )
  cdm <- CDMConnector::generateConceptCohortSet(
    cdm = cdm,
    conceptSet = list(ami = 312327L, t2dm = 201826L, stroke = 443454L),
    name = "outcomes",
    limit = "first"
  )
  inc <- IncidencePrevalence::estimateIncidence(
    cdm = cdm,
    denominatorTable = "denominator",
    outcomeTable = "outcomes",
    interval = "overall",
    completeDatabaseIntervals = FALSE,
    outcomeWashout = Inf,
    repeatedEvents = FALSE
  )

  # Extract key IncidencePrevalence numbers cleanly (person_years is under variable_name == "Denominator")
  inc_tbl <- inc |>
    dplyr::filter(
      (variable_name == "Outcome" & estimate_name %in% c("outcome_count", "incidence_100000_pys", "incidence_100000_pys_95CI_lower", "incidence_100000_pys_95CI_upper")) |
      (variable_name == "Denominator" & estimate_name %in% c("denominator_count", "person_years"))
    ) |>
    dplyr::select(group_level, variable_name, estimate_name, estimate_value)
  inc_summary <- list()
  for (g in unique(inc_tbl$group_level)) {
    sub <- inc_tbl[inc_tbl$group_level == g, , drop = FALSE]
    get_est <- function(nm) {
      v <- sub$estimate_value[sub$estimate_name == nm]
      if (length(v) == 0L) NA_real_ else suppressWarnings(as.numeric(v[[1L]]))
    }
    inc_summary[[g]] <- list(
      denominator_count = get_est("denominator_count"),
      outcome_count = get_est("outcome_count"),
      person_years = get_est("person_years"),
      incidence_per_100k_pys = get_est("incidence_100000_pys"),
      incidence_ci_95_low = get_est("incidence_100000_pys_95CI_lower"),
      incidence_ci_95_high = get_est("incidence_100000_pys_95CI_upper")
    )
  }

  # 4B. DrugUtilisation: Ingredient cohorts at gapEra=30 vs gapEra=90 + Proportion of Patients Covered (PPC)
  cdm <- DrugUtilisation::generateIngredientCohortSet(
    cdm = cdm, name = "lisinopril_g30", ingredient = "lisinopril", gapEra = 30L
  )
  cdm <- DrugUtilisation::generateIngredientCohortSet(
    cdm = cdm, name = "lisinopril_g90", ingredient = "lisinopril", gapEra = 90L
  )
  cdm <- DrugUtilisation::generateIngredientCohortSet(
    cdm = cdm, name = "metformin_g30", ingredient = "metformin", gapEra = 30L
  )
  cdm <- DrugUtilisation::generateIngredientCohortSet(
    cdm = cdm, name = "metformin_g90", ingredient = "metformin", gapEra = 90L
  )

  extract_ppc <- function(cohort_tbl) {
    ppc <- DrugUtilisation::summariseProportionOfPatientsCovered(
      cohort = cohort_tbl,
      followUpDays = 365L
    )
    ppc_df <- as.data.frame(ppc)
    get_day <- function(d) {
      rows <- ppc_df[
        ppc_df$estimate_name == "ppc" &
        grepl(sprintf("(^|&&&\\s*)%d($|\\s*&&&)", d), ppc_df$additional_level),
        , drop = FALSE
      ]
      if (nrow(rows) == 0L) NA_real_ else as.numeric(rows$estimate_value[[1L]]) / 100.0
    }
    list(
      ppc_day180 = get_day(180L),
      ppc_day365 = get_day(365L),
      n_records = as.integer(dplyr::pull(dplyr::summarise(cohort_tbl, n = dplyr::n()), n))
    )
  }

  ppc_lis_30 <- extract_ppc(cdm$lisinopril_g30)
  ppc_lis_90 <- extract_ppc(cdm$lisinopril_g90)
  ppc_met_30 <- extract_ppc(cdm$metformin_g30)
  ppc_met_90 <- extract_ppc(cdm$metformin_g90)

  # Also run DrugUtilisation::summariseDrugUtilisation on lisinopril_g90
  du_lis <- DrugUtilisation::summariseDrugUtilisation(
    cohort = cdm$lisinopril_g90,
    ingredientConceptId = 1308216L
  )
  du_df <- as.data.frame(du_lis)
  med_days <- du_df$estimate_value[
    du_df$variable_name %in% c("days exposed", "days_exposed") & du_df$estimate_name == "median"
  ]
  med_days_val <- if (length(med_days) > 0L) suppressWarnings(as.numeric(med_days[[1L]])) else NA_real_

  elapsed <- proc.time()[["elapsed"]] - t0
  cat(sprintf("DARWIN EU done in %.1fs\n", elapsed))
  for (g in names(inc_summary)) {
    r <- inc_summary[[g]]
    cat(sprintf("  IncidencePrevalence %-30s: events=%.0f, py=%.0f, IR=%.1f / 100k py\n",
                g, r$outcome_count, r$person_years, r$incidence_per_100k_pys))
  }
  cat(sprintf(
    "  DrugUtilisation Lisinopril PPC(180d/365d): gap30=%.3f/%.3f vs gap90=%.3f/%.3f (median days_exposed=%.0f)\n",
    ppc_lis_30$ppc_day180, ppc_lis_30$ppc_day365, ppc_lis_90$ppc_day180, ppc_lis_90$ppc_day365, med_days_val
  ))
  cat(sprintf(
    "  DrugUtilisation Metformin  PPC(180d/365d): gap30=%.3f/%.3f vs gap90=%.3f/%.3f\n",
    ppc_met_30$ppc_day180, ppc_met_30$ppc_day365, ppc_met_90$ppc_day180, ppc_met_90$ppc_day365
  ))

  list(
    package_versions = list(
      CDMConnector = as.character(packageVersion("CDMConnector")),
      omopgenerics = as.character(packageVersion("omopgenerics")),
      IncidencePrevalence = as.character(packageVersion("IncidencePrevalence")),
      DrugUtilisation = as.character(packageVersion("DrugUtilisation"))
    ),
    elapsed_seconds = elapsed,
    n_persons = ds$persons,
    incidence_prevalence = inc_summary,
    drug_utilisation = list(
      oracle_persistence = orc_pers,
      lisinopril_gap30 = ppc_lis_30,
      lisinopril_gap90 = ppc_lis_90,
      lisinopril_g90_median_days_exposed = med_days_val,
      metformin_gap30 = ppc_met_30,
      metformin_gap90 = ppc_met_90
    )
  )
}

# ==============================================================================
# MAIN
# ==============================================================================
main <- function() {
  opts <- parse_cli_args(commandArgs(trailingOnly = TRUE))
  dir.create(opts$work_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(opts$out_dir, recursive = TRUE, showWarnings = FALSE)

  andromeda_tmp <- file.path(opts$work_dir, "andromeda_tmp")
  dir.create(andromeda_tmp, recursive = TRUE, showWarnings = FALSE)
  options(andromedaTempFolder = andromeda_tmp)

  t_all <- proc.time()[["elapsed"]]
  results <- list(
    r_version = R.version.string,
    omopsimR_version = as.character(packageVersion("omopsimR")),
    threads = opts$threads,
    suites = list()
  )

  run_safe <- function(key, fn) {
    tryCatch(
      fn(),
      error = function(e) {
        cat(sprintf("ERROR in %s: %s\n", key, conditionMessage(e)))
        list(error = conditionMessage(e))
      }
    )
  }

  if ("cohortmethod" %in% opts$suites) {
    results$suites$cohortmethod <- run_safe("cohortmethod", function() {
      run_cohortmethod_bench(
        file.path(opts$config_dir, "causal_gp.json"), opts$work_dir, opts$cli_path, opts$threads
      )
    })
  }
  if ("plp" %in% opts$suites) {
    results$suites$plp <- run_safe("plp", function() {
      run_plp_ohdsi_bench(
        file.path(opts$config_dir, "plp_ehr.json"), opts$work_dir, opts$cli_path, opts$threads
      )
    })
  }
  if ("sccs" %in% opts$suites) {
    results$suites$sccs <- run_safe("sccs", function() {
      run_sccs_ohdsi_bench(
        file.path(opts$config_dir, "sccs_clean.json"),
        file.path(opts$config_dir, "sccs_deferral.json"),
        opts$work_dir, opts$cli_path, opts$threads
      )
    })
  }
  if ("darwin" %in% opts$suites) {
    results$suites$darwin <- run_safe("darwin", function() {
      run_darwin_bench(
        file.path(opts$config_dir, "dus_claims.json"), opts$work_dir, opts$cli_path, opts$threads
      )
    })
  }

  results$total_elapsed_seconds <- proc.time()[["elapsed"]] - t_all
  out_json <- file.path(opts$out_dir, "ohdsi_benchmark_results.json")
  jsonlite::write_json(results, out_json, auto_unbox = TRUE, pretty = TRUE, na = "null", digits = 6)
  cat(sprintf("\nAll selected OHDSI/DARWIN EU suites completed in %.1fs -> %s\n",
              results$total_elapsed_seconds, out_json))

  failed <- vapply(results$suites, function(x) !is.null(x$error), logical(1))
  if (any(failed)) {
    stop("One or more suites failed: ", paste(names(results$suites)[failed], collapse = ", "))
  }
}

main()
