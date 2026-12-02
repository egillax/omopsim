#!/usr/bin/env Rscript
# Reproducible OHDSI HADES + DataQualityDashboard 2.9.1 validation script for omopsim.
#
# Runs:
#   1. OHDSI DataQualityDashboard (v5.4 & v5.5) across all 4 site profiles (gp, claims, ehr, linked)
#   2. Achilles 1.7.2 characterization on CDM v5.4
#   3. CDMConnector 2.5.1 + PatientLevelPrediction 6.7.0 (1-yr Mortality on 2018 GP landmark cohort + Oracle AUROC ceiling)
#   4. CohortMethod 6.0.2 + EmpiricalCalibration 3.1.4 (Celecoxib vs Non-Selective NSAID on GI Bleed
#      comparing unmeasured_confounding = 0.0 vs 1.0!)
#
# Usage:
#   Rscript benchmarks/run_dqd_and_hades.R [work_dir]

suppressPackageStartupMessages({
  library(DatabaseConnector)
  library(DataQualityDashboard)
  library(Achilles)
  library(CDMConnector)
  library(PatientLevelPrediction)
  library(CohortMethod)
  library(EmpiricalCalibration)
  library(DBI)
  library(duckdb)
})

args <- commandArgs(trailingOnly = TRUE)
skip_dqd <- "--skip-dqd" %in% args
pos_args <- args[!startsWith(args, "--")]
work_dir <- if (length(pos_args) >= 1) pos_args[1] else file.path(tempdir(), "omopsim_hades_bench")
dir.create(work_dir, recursive = TRUE, showWarnings = FALSE)
cat("=== omopsim OHDSI HADES & DQD Benchmark ===\n")
cat("Work dir:", work_dir, "\n\n")

run_py <- function(code) {
  tf <- tempfile(fileext = ".py")
  on.exit(unlink(tf), add = TRUE)
  writeLines(code, tf)
  rc <- system2("uv", c("run", "--no-sync", "python", tf))
  if (rc != 0) stop("Python helper failed with exit code ", rc)
}

if (!skip_dqd) {
# 1. Generate 4 site profiles for CDM v5.4 and v5.5 (N = 2,000 each for DQD)
cat("--- [1/4] DataQualityDashboard 2.9.1 (v5.4 & v5.5 across all 4 sites) ---\n")
for (ver in c("5.4", "5.5")) {
  for (prof in c("gp", "claims", "ehr", "linked")) {
    db_file <- file.path(work_dir, sprintf("dqd_%s_v%s.duckdb", prof, gsub("\\.", "", ver)))
    pq_dir <- file.path(work_dir, sprintf("pq_%s_v%s", prof, gsub("\\.", "", ver)))
    run_py(sprintf(
      "import omopsim as osim; sim = osim.Simulation(population=osim.Population(n=2000), site=osim.SiteProfile.preset('%s'), cdm_version='%s', seed=42); r = sim.generate('%s', oracle=False); c = r.to_duckdb('%s'); c.close(); r.close()",
      prof, ver, pq_dir, db_file
    ))
    cd <- createConnectionDetails(dbms = "duckdb", server = db_file)
    out_dir <- file.path(work_dir, sprintf("dqd_out_%s_v%s", prof, gsub("\\.", "", ver)))
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
    res <- suppressWarnings(executeDqChecks(
      connectionDetails = cd,
      cdmDatabaseSchema = "main",
      resultsDatabaseSchema = "results",
      cdmSourceName = paste0("omopsim_", prof),
      cdmVersion = ver,
      numThreads = 1,
      sqlOnly = FALSE,
      outputFolder = out_dir,
      outputFile = "dqd.json",
      verboseMode = FALSE,
      writeToTable = FALSE
    ))
    cr <- res$CheckResults
    n_passed <- sum(cr$passed == 1, na.rm = TRUE)
    n_failed <- sum(cr$failed == 1, na.rm = TRUE)
    n_err <- if ("isError" %in% names(cr)) sum(cr$isError == 1, na.rm = TRUE) else 0L
    n_eval <- n_passed + n_failed + n_err
    fails <- cr[cr$failed == 1, c("checkName", "cdmTableName", "cdmFieldName", "pctViolatedRows")]
    cat(sprintf(
      "DQD v%s %-6s: %d/%d evaluated passed (%.2f%%) | failed=%d | errors=%d\n",
      ver, prof, n_passed, n_eval,
      100 * n_passed / max(n_eval, 1), n_failed, n_err
    ))
    if (nrow(fails) > 0) {
      print(fails)
    }
    if (n_failed > 0 || n_err > 0) {
      stop(sprintf("DQD v%s %s failed=%d errors=%d", ver, prof, n_failed, n_err))
    }
  }
}

# 2. Achilles 1.7.2 on 5k GP CDM v5.4
cat("\n--- [2/4] Achilles 1.7.2 (5,000 GP patients, CDM v5.4) ---\n")
ach_db <- file.path(work_dir, "achilles_5k.duckdb")
ach_pq <- file.path(work_dir, "achilles_5k_pq")
run_py(sprintf(
  "import omopsim as osim; sim = osim.Simulation(population=osim.Population(n=5000), site=osim.SiteProfile.preset('gp'), cdm_version='5.4', seed=42); r = sim.generate('%s', oracle=False); c = r.to_duckdb('%s'); c.close(); r.close()",
  ach_pq, ach_db
))
# Pre-create lowercase Achilles tables (workaround for Achilles 1.7.2 + duckdb R uppercase insert bug)
con_raw <- dbConnect(duckdb::duckdb(), dbdir = ach_db)
dbExecute(con_raw, "CREATE TABLE IF NOT EXISTS results.achilles_analysis (analysis_id INTEGER, analysis_name VARCHAR, stratum_1_name VARCHAR, stratum_2_name VARCHAR, stratum_3_name VARCHAR, stratum_4_name VARCHAR, stratum_5_name VARCHAR, is_default INTEGER, category VARCHAR)")
dbExecute(con_raw, "CREATE TABLE IF NOT EXISTS results.achilles_results (analysis_id INTEGER, stratum_1 VARCHAR, stratum_2 VARCHAR, stratum_3 VARCHAR, stratum_4 VARCHAR, stratum_5 VARCHAR, count_value BIGINT)")
dbExecute(con_raw, "CREATE TABLE IF NOT EXISTS results.achilles_results_dist (analysis_id INTEGER, stratum_1 VARCHAR, stratum_2 VARCHAR, stratum_3 VARCHAR, stratum_4 VARCHAR, stratum_5 VARCHAR, count_value BIGINT, min_value DOUBLE, max_value DOUBLE, avg_value DOUBLE, stdev_value DOUBLE, median_value DOUBLE, p10_value DOUBLE, p25_value DOUBLE, p75_value DOUBLE, p90_value DOUBLE)")
dbDisconnect(con_raw, shutdown = TRUE)
cd_ach <- createConnectionDetails(dbms = "duckdb", server = ach_db)
default_ids <- Achilles::getAnalysisDetails()$ANALYSIS_ID[Achilles::getAnalysisDetails()$IS_DEFAULT == 1]
suppressWarnings(Achilles::achilles(
  connectionDetails = cd_ach,
  cdmDatabaseSchema = "main",
  resultsDatabaseSchema = "results",
  vocabDatabaseSchema = "main",
  sourceName = "omopsim_gp_5k",
  cdmVersion = "5.4",
  analysisIds = default_ids,
  updateGivenAnalysesOnly = TRUE,
  createTable = FALSE,
  numThreads = 1,
  outputFolder = file.path(work_dir, "achilles_out")
))
con_chk <- dbConnect(duckdb::duckdb(), dbdir = ach_db, read_only = TRUE)
n_ar <- dbGetQuery(con_chk, "SELECT COUNT(*) AS n, COUNT(DISTINCT analysis_id) AS a FROM results.achilles_results")
n_ad <- dbGetQuery(con_chk, "SELECT COUNT(*) AS n, COUNT(DISTINCT analysis_id) AS a FROM results.achilles_results_dist")
cat(sprintf("Achilles results: %d rows (%d analyses), dist: %d rows (%d analyses)\n", n_ar$n, n_ar$a, n_ad$n, n_ad$a))
dbDisconnect(con_chk, shutdown = TRUE)
}

# 3 & 4. CohortMethod + EmpiricalCalibration (gamma_u = 0.0 vs 1.0) & PLP on 40k GP patients
cat("\n--- [3/4 & 4/4] CohortMethod + EmpiricalCalibration (gamma_u=0.0 vs 1.0) & PLP ---\n")
for (gamma_u in c(0.0, 1.0)) {
  tag <- sprintf("g%.0f", gamma_u * 10)
  cm_db <- file.path(work_dir, sprintf("cm_40k_%s.duckdb", tag))
  cm_pq <- file.path(work_dir, sprintf("cm_40k_%s_pq", tag))
  run_py(sprintf(
    "import omopsim as osim; sim = osim.Simulation(population=osim.Population(n=40000), clinical=osim.ClinicalModel.general_population(unmeasured_confounding=%s, background_cloud_size=200), site=osim.SiteProfile.preset('gp'), cdm_version='5.4', seed=2026); r = sim.generate('%s', oracle=True); c = r.to_duckdb('%s'); c.close(); r.close()",
    gamma_u, cm_pq, cm_db
  ))
  # Build Target (1=Celecoxib new users), Comparator (2=Non-Selective NSAID new users),
  # Outcome (3=GI Bleed), and 25 Negative Control cohorts (101..125) in results.cohort
  con_cm <- dbConnect(duckdb::duckdb(), dbdir = cm_db)
  dbExecute(con_cm, "DELETE FROM results.cohort")
  dbExecute(con_cm, "
    WITH first_nsaid AS (
      SELECT de.person_id, de.drug_concept_id, MIN(de.drug_era_start_date) AS idx_date
      FROM main.drug_era de
      WHERE de.drug_concept_id IN (1118084, 1124300, 1115008, 1177480)
      GROUP BY de.person_id, de.drug_concept_id
    ),
    ranked AS (
      SELECT f.person_id, f.drug_concept_id, f.idx_date,
             ROW_NUMBER() OVER (PARTITION BY f.person_id ORDER BY f.idx_date, f.drug_concept_id) AS rn
      FROM first_nsaid f
      JOIN main.observation_period op
        ON op.person_id = f.person_id
       AND f.idx_date >= op.observation_period_start_date + INTERVAL 365 DAY
       AND f.idx_date <= op.observation_period_end_date
    )
    INSERT INTO results.cohort
    SELECT CASE WHEN r.drug_concept_id = 1118084 THEN 1 ELSE 2 END AS cohort_definition_id,
           r.person_id AS subject_id,
           r.idx_date AS cohort_start_date,
           de.drug_era_end_date AS cohort_end_date
    FROM ranked r
    JOIN main.drug_era de
      ON de.person_id = r.person_id
     AND de.drug_concept_id = r.drug_concept_id
     AND de.drug_era_start_date = r.idx_date
    WHERE r.rn = 1
  ")
  # Outcome 3: GI bleed (192671)
  dbExecute(con_cm, "
    INSERT INTO results.cohort
    SELECT 3, person_id, condition_start_date, COALESCE(condition_end_date, condition_start_date)
    FROM main.condition_occurrence WHERE condition_concept_id = 192671
  ")
  # 25 Negative control outcomes (101..125)
  nc_ids <- c(139099, 40568467, 374375, 81151, 373478, 134438, 257007, 4002650, 81878, 194133,
              260139, 380094, 140673, 436070, 318800, 75860, 376382, 318736, 81902, 379019,
              372328, 133141, 139900, 440358, 195562)
  for (i in seq_along(nc_ids)) {
    dbExecute(con_cm, sprintf(
      "INSERT INTO results.cohort SELECT %d, person_id, condition_start_date, COALESCE(condition_end_date, condition_start_date) FROM main.condition_occurrence WHERE condition_concept_id = %d",
      100 + i, nc_ids[i]
    ))
  }
  c_cnt <- dbGetQuery(con_cm, "SELECT cohort_definition_id, COUNT(*) AS n FROM results.cohort WHERE cohort_definition_id IN (1,2,3) GROUP BY 1 ORDER BY 1")
  cat(sprintf("\n[gamma_u=%.1f] Cohort counts (1=Celecoxib, 2=NS-NSAID, 3=GI Bleed):\n", gamma_u))
  print(c_cnt)
  dbDisconnect(con_cm, shutdown = TRUE)

  # Verify CDMConnector 2.5.1 connects cleanly on the DuckDB CDM
  if (gamma_u == 0.0) {
    con_cc <- dbConnect(duckdb::duckdb(), dbdir = cm_db, read_only = FALSE)
    cdm_obj <- CDMConnector::cdmFromCon(
      con = con_cc, cdmSchema = "main", writeSchema = "results", cdmName = "omopsim_gp_40k"
    )
    cat(sprintf("CDMConnector snapshot: cdmVersion=%s, persons=%d\n",
      CDMConnector::cdmVersion(cdm_obj),
      dplyr::tally(cdm_obj$person) |> dplyr::pull(n)
    ))
    dbDisconnect(con_cc, shutdown = TRUE)
  }

  db_cat <- tools::file_path_sans_ext(basename(cm_db))
  cdm_sch <- paste0(db_cat, ".main")
  res_sch <- paste0(db_cat, ".results")
  cd_cm <- createConnectionDetails(dbms = "duckdb", server = cm_db)
  cov_settings <- FeatureExtraction::createDefaultCovariateSettings(
    excludedCovariateConceptIds = c(1118084, 1124300, 1115008, 1177480, 19029025, 40162359, 19019273, 19019072),
    addDescendantsToExclude = TRUE
  )
  cm_data <- suppressWarnings(CohortMethod::getDbCohortMethodData(
    connectionDetails = cd_cm,
    cdmDatabaseSchema = cdm_sch,
    targetId = 1,
    comparatorId = 2,
    outcomeIds = c(3, 101:125),
    exposureDatabaseSchema = res_sch,
    exposureTable = "cohort",
    outcomeDatabaseSchema = res_sch,
    outcomeTable = "cohort",
    getDbCohortMethodDataArgs = CohortMethod::createGetDbCohortMethodDataArgs(
      washoutPeriod = 0,
      firstExposureOnly = TRUE,
      removeDuplicateSubjects = "keep first",
      restrictToCommonPeriod = FALSE,
      covariateSettings = cov_settings
    )
  ))
  pop_gi <- CohortMethod::createStudyPopulation(
    cohortMethodData = cm_data,
    outcomeId = 3,
    createStudyPopulationArgs = CohortMethod::createCreateStudyPopulationArgs(
      removeSubjectsWithPriorOutcome = FALSE,
      riskWindowStart = 1,
      startAnchor = "cohort start",
      riskWindowEnd = 0,
      endAnchor = "cohort end",
      minDaysAtRisk = 1
    )
  )
  ps <- suppressWarnings(CohortMethod::createPs(
    cohortMethodData = cm_data,
    population = pop_gi,
    createPsArgs = CohortMethod::createCreatePsArgs(
      prior = Cyclops::createPrior("laplace", useCrossValidation = TRUE),
      maxCohortSizeForFitting = 0
    )
  ))
  ps_auc <- CohortMethod::computePsAuc(ps)
  matched <- CohortMethod::matchOnPs(
    population = ps,
    matchOnPsArgs = CohortMethod::createMatchOnPsArgs(maxRatio = 1, caliper = 0.2)
  )
  fit_gi <- CohortMethod::fitOutcomeModel(
    population = matched,
    fitOutcomeModelArgs = CohortMethod::createFitOutcomeModelArgs(
      modelType = "cox",
      stratified = FALSE
    )
  )
  # Fit all 25 negative controls on the PS-matched cohort
  nc_log_rr <- c()
  nc_se <- c()
  for (nc_oid in 101:125) {
    pop_nc <- CohortMethod::createStudyPopulation(
      cohortMethodData = cm_data,
      population = ps,
      outcomeId = nc_oid,
      createStudyPopulationArgs = CohortMethod::createCreateStudyPopulationArgs(
        removeSubjectsWithPriorOutcome = TRUE,
        riskWindowStart = 1,
        startAnchor = "cohort start",
        riskWindowEnd = 0,
        endAnchor = "cohort end",
        minDaysAtRisk = 1
      )
    )
    m_nc <- CohortMethod::matchOnPs(
      population = pop_nc,
      matchOnPsArgs = CohortMethod::createMatchOnPsArgs(maxRatio = 1, caliper = 0.2)
    )
    f_nc <- suppressWarnings(CohortMethod::fitOutcomeModel(
      population = m_nc,
      fitOutcomeModelArgs = CohortMethod::createFitOutcomeModelArgs(
        modelType = "cox",
        stratified = FALSE
      )
    ))
    if (!is.null(f_nc$outcomeModelTreatmentEstimate) && !is.na(f_nc$outcomeModelTreatmentEstimate$seLogRr)) {
      nc_log_rr <- c(nc_log_rr, f_nc$outcomeModelTreatmentEstimate$logRr)
      nc_se <- c(nc_se, f_nc$outcomeModelTreatmentEstimate$seLogRr)
    }
  }
  null_dist <- EmpiricalCalibration::fitNull(nc_log_rr, nc_se)
  est <- fit_gi$outcomeModelTreatmentEstimate
  cal <- EmpiricalCalibration::calibrateConfidenceInterval(
    est$logRr, est$seLogRr, EmpiricalCalibration::convertNullToErrorModel(null_dist)
  )
  # Fetch exact structural true HR directly from OracleHandle (zero hardcoded constants!)
  true_hr_file <- file.path(work_dir, sprintf("true_hr_%s.txt", tag))
  run_py(sprintf(
    "import omopsim as osim; o = osim.OracleHandle.open('%s'); open('%s', 'w').write(repr(o.true_hr('gi_bleed', 'celecoxib', 'non_selective_nsaid')) + '\\n')",
    cm_pq, true_hr_file
  ))
  true_hr_val <- as.numeric(trimws(readLines(true_hr_file, n = 1)))
  cat(sprintf(
    "[gamma_u=%.1f] PS AUC=%.4f | True HR=%.4f | Uncal HR=%.4f (95%% CI %.3f-%.3f) | Cal HR=%.4f (95%% CI %.3f-%.3f) | NC null mean=%.4f sd=%.4f (n_nc=%d)\n",
    gamma_u, ps_auc, true_hr_val,
    exp(est$logRr), exp(est$logLb95), exp(est$logUb95),
    exp(cal$logRr), exp(cal$logLb95Rr), exp(cal$logUb95Rr),
    null_dist[1], null_dist[2], length(nc_log_rr)
  ))

  # Run PLP 1-year All-Cause Mortality prediction on gamma_u = 0.0 database (2018-01-01 GP landmark cohort)
  if (gamma_u == 0.0) {
    cat("\n--- [PLP 6.7.0] 1-year Mortality Prediction on 2018-01-01 GP Landmark Cohort ---\n")
    con_plp <- dbConnect(duckdb::duckdb(), dbdir = cm_db)
    dbExecute(con_plp, "
      INSERT INTO results.cohort
      SELECT 10 AS cohort_definition_id,
             op.person_id AS subject_id,
             DATE '2018-01-01' AS cohort_start_date,
             op.observation_period_end_date AS cohort_end_date
      FROM main.observation_period op
      LEFT JOIN main.death d ON d.person_id = op.person_id
      WHERE op.observation_period_start_date <= DATE '2017-01-01'
        AND op.observation_period_end_date >= DATE '2018-01-01'
        AND (d.death_date IS NULL OR d.death_date > DATE '2018-01-01')
    ")
    dbExecute(con_plp, "
      INSERT INTO results.cohort
      SELECT 11 AS cohort_definition_id,
             person_id AS subject_id,
             death_date AS cohort_start_date,
             death_date AS cohort_end_date
      FROM main.death
    ")
    plp_cnt <- dbGetQuery(con_plp, "
      SELECT
        (SELECT COUNT(*) FROM results.cohort WHERE cohort_definition_id = 10) AS n_target,
        (SELECT COUNT(*) FROM results.cohort c10
           JOIN results.cohort c11
             ON c11.subject_id = c10.subject_id
            AND c11.cohort_definition_id = 11
            AND c11.cohort_start_date > c10.cohort_start_date
            AND c11.cohort_start_date <= c10.cohort_start_date + INTERVAL 365 DAY
          WHERE c10.cohort_definition_id = 10) AS n_outcomes_1yr
    ")
    cat(sprintf("PLP landmark cohort: target=%d, 1-yr death outcomes=%d\n", plp_cnt$n_target, plp_cnt$n_outcomes_1yr))
    dbDisconnect(con_plp, shutdown = TRUE)

    plp_db_details <- PatientLevelPrediction::createDatabaseDetails(
      connectionDetails = cd_cm,
      cdmDatabaseSchema = cdm_sch,
      cdmDatabaseName = "omopsim_gp_40k",
      cohortDatabaseSchema = res_sch,
      cohortTable = "cohort",
      outcomeDatabaseSchema = res_sch,
      outcomeTable = "cohort",
      targetId = 10,
      outcomeIds = 11
    )
    plp_data <- suppressWarnings(PatientLevelPrediction::getPlpData(
      databaseDetails = plp_db_details,
      covariateSettings = FeatureExtraction::createDefaultCovariateSettings()
    ))
    plp_res <- suppressWarnings(PatientLevelPrediction::runPlp(
      plpData = plp_data,
      outcomeId = 11,
      analysisId = "death_1yr",
      analysisName = "Mortality 1yr",
      populationSettings = PatientLevelPrediction::createStudyPopulationSettings(
        washoutPeriod = 0,
        riskWindowStart = 1,
        riskWindowEnd = 365,
        requireTimeAtRisk = FALSE
      ),
      splitSettings = PatientLevelPrediction::createDefaultSplitSetting(testFraction = 0.25, splitSeed = 42),
      modelSettings = PatientLevelPrediction::setLassoLogisticRegression(seed = 42),
      saveDirectory = file.path(work_dir, "plp_out")
    ))
    eval_tbl <- plp_res$performanceEvaluation$evaluationStatistics
    test_auc <- eval_tbl$value[eval_tbl$evaluation == "Test" & eval_tbl$metric == "AUROC"]
    cat(sprintf("PLP LassoLogisticRegression Test AUROC (1-yr mortality): %.4f\n", as.numeric(test_auc[1])))

    # Export PLP's exact 25% held-out Test split subjectIds so Oracle AUROC is compared on the
    # EXACT same held-out test split against both observed GP deaths and true biological deaths.
    test_ids_csv <- file.path(work_dir, "plp_test_subject_ids.csv")
    test_preds <- plp_res$prediction[plp_res$prediction$evaluationType == "Test", c("subjectId", "outcomeCount")]
    write.csv(test_preds, test_ids_csv, row.names = FALSE)

    run_py(sprintf("
import csv
import duckdb, numpy as np
import omopsim as osim
with open('%s', newline='') as fh:
    test_rows = list(csv.DictReader(fh))
test_ids = [int(r['subjectId']) for r in test_rows]
con = duckdb.connect('%s', read_only=True)
df = con.sql('''
  SELECT c.subject_id AS person_id, c.cohort_start_date,
         CASE WHEN d.death_date IS NOT NULL
               AND d.death_date > c.cohort_start_date
               AND d.death_date <= c.cohort_start_date + INTERVAL 365 DAY THEN 1 ELSE 0 END AS y_obs,
         CASE WHEN op.true_death_date IS NOT NULL
               AND op.true_death_date > c.cohort_start_date
               AND op.true_death_date <= c.cohort_start_date + INTERVAL 365 DAY THEN 1 ELSE 0 END AS y_true
  FROM results.cohort c
  LEFT JOIN main.death d ON d.person_id = c.subject_id
  LEFT JOIN oracle.oracle_person op ON op.person_id = c.subject_id
  WHERE c.cohort_definition_id = 10
''').to_arrow_table()
con.close()
oracle = osim.OracleHandle.open('%s')
risks = oracle.predict_risk(df.select(['person_id', 'cohort_start_date']), outcome='death', horizon_days=365)
pids = np.asarray(df['person_id'].to_pylist(), dtype=int)
p = np.asarray(risks['true_risk'].to_pylist(), dtype=float)
y_obs = np.asarray(df['y_obs'].to_pylist(), dtype=int)
y_true = np.asarray(df['y_true'].to_pylist(), dtype=int)
def auroc(scores, labels):
    order = np.argsort(scores, kind='mergesort')
    s_sorted = scores[order]
    ranks = np.empty_like(order, dtype=float)
    n = len(s_sorted)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    n1 = int(labels.sum()); n0 = len(labels) - n1
    return (ranks[labels == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
test_set = set(test_ids)
mask = np.array([int(pid) in test_set for pid in pids], dtype=bool)
print(
    f'Oracle biological-death AUROC (exact 25%% PLP Test split, n={int(mask.sum())}): '
    f'vs true bio death (Bayes ceiling)={auroc(p[mask], y_true[mask]):.4f} (O_true={int(y_true[mask].sum())}, E_bio={p[mask].sum():.1f}), '
    f'vs observed GP death={auroc(p[mask], y_obs[mask]):.4f} (O_obs={int(y_obs[mask].sum())})'
)
print(
    f'Oracle biological-death AUROC (full landmark cohort, n={len(pids)}): '
    f'vs true bio death (Bayes ceiling)={auroc(p, y_true):.4f} (O_true={int(y_true.sum())}, E_bio={p.sum():.1f}), '
    f'vs observed GP death={auroc(p, y_obs):.4f} (O_obs={int(y_obs.sum())})'
)
", test_ids_csv, cm_db, cm_pq))
  }
}
cat("\n=== DONE ===\n")
