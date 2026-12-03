test_that("omopsimInfo and zero-Python DuckDB/SQLite generation work end-to-end", {
  info <- omopsimInfo()
  expect_equal(info$default_dgp_version, 2L)
  expect_true(all(c("gp", "claims", "ehr", "linked") %in% info$presets))

  td <- tempfile("omopsimR_test_")
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  ds <- omopsimGenerate(
    outDir = file.path(td, "gp_duck"),
    n = 1000L,
    site = "gp",
    cdmVersion = "5.4",
    seed = 42L,
    format = "duckdb"
  )
  expect_s3_class(ds, "omopsim_dataset")
  expect_equal(ds$persons, 1000L)
  expect_true(file.exists(ds$db_path))

  # Oracle tables load cleanly and stay isolated from main CDM
  orc <- omopsimOracleTables(ds)
  expect_equal(nrow(orc$oracle_person), 1000L)
  expect_equal(orc$oracle_metadata$spec_sha256[1], ds$spec_sha256)
  expect_equal(orc$oracle_metadata$dgp_version[1], 2L)
  expect_true("oracle_coded_event" %in% names(orc))

  # Verify oracle_coded_event row count matches main.condition_occurrence 1-to-1
  dcon <- DBI::dbConnect(duckdb::duckdb(), dbdir = ds$db_path, read_only = TRUE)
  on.exit(if (DBI::dbIsValid(dcon)) DBI::dbDisconnect(dcon, shutdown = TRUE), add = TRUE)
  cond_n <- DBI::dbGetQuery(dcon, "SELECT COUNT(*) AS n FROM main.condition_occurrence")$n[1]
  expect_equal(nrow(orc$oracle_coded_event), as.integer(cond_n))
  DBI::dbDisconnect(dcon, shutdown = TRUE)

  orc_db <- omopsimOracleTables(ds$db_path)
  expect_true("oracle_coded_event" %in% names(orc_db))
  expect_equal(nrow(orc_db$oracle_coded_event), as.integer(cond_n))

  # HADES DatabaseConnector integration
  if (requireNamespace("DatabaseConnector", quietly = TRUE)) {
    hades <- omopsimConnectionDetails(ds)
    con <- DatabaseConnector::connect(hades$connectionDetails)
    on.exit(DatabaseConnector::disconnect(con), add = TRUE)
    cnt <- DatabaseConnector::querySql(con, "SELECT COUNT(*) AS N FROM main.person")
    expect_equal(as.integer(cnt$N[1]), 1000L)
    ach <- DatabaseConnector::querySql(con, "SELECT COUNT(*) AS N FROM results.achilles_results")
    expect_equal(as.integer(ach$N[1]), 0L)
  }

  # DARWIN EU CDMConnector + omopgenerics + IncidencePrevalence live integration!
  if (requireNamespace("CDMConnector", quietly = TRUE) &&
      requireNamespace("omopgenerics", quietly = TRUE)) {
    cdm <- omopsimCdm(ds)
    on.exit(CDMConnector::cdmDisconnect(cdm), add = TRUE)
    expect_true(inherits(cdm, "cdm_reference"))
    expect_equal(CDMConnector::cdmVersion(cdm), "5.4")
    if (requireNamespace("IncidencePrevalence", quietly = TRUE)) {
      cdm <- IncidencePrevalence::generateDenominatorCohortSet(
        cdm = cdm,
        name = "denominator",
        cohortDateRange = as.Date(c("2017-01-01", "2023-12-31")),
        ageGroup = list(c(18, 150)),
        sex = "Both",
        daysPriorObservation = 365L
      )
      expect_gt(nrow(dplyr::collect(cdm$denominator)), 500L)
    }
  }

  # SQLite export works cleanly with RSQLite, DatabaseConnector & Eunomia epoch dates!
  if (requireNamespace("RSQLite", quietly = TRUE)) {
    ds_sq <- omopsimGenerate(
      outDir = file.path(td, "gp_sq"),
      n = 300L,
      site = "gp",
      cdmVersion = "5.4",
      seed = 7L,
      format = "sqlite"
    )
    expect_true(file.exists(ds_sq$db_path))
    if (requireNamespace("DatabaseConnector", quietly = TRUE)) {
      hades_sq <- omopsimConnectionDetails(ds_sq)
      scon <- DatabaseConnector::connect(hades_sq$connectionDetails)
      on.exit(DatabaseConnector::disconnect(scon), add = TRUE)
      op <- DatabaseConnector::querySql(scon, "SELECT * FROM observation_period LIMIT 5")
      expect_equal(nrow(op), 5L)
      expect_true(all(!is.na(op$OBSERVATION_PERIOD_START_DATE)))
    }
  }
})

test_that("omopsimNetwork generates independent and coupled multi-site networks", {
  td <- tempfile("omopsimR_net_test_")
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  target_sites <- c("eu_gp", "us_commercial_claims", "hospital_ehr")

  # Independent mode: distinct case-mix, non-overlapping person_ids, distinct cdm_source_name
  net_ind <- omopsimNetwork(
    outDir = file.path(td, "independent"),
    sites = target_sites,
    nPerSite = 300L,
    mode = "independent",
    format = "duckdb",
    seed = 42L
  )
  expect_s3_class(net_ind, "omopsim_network")
  expect_equal(net_ind$mode, "independent")
  expect_equal(names(net_ind$sites), target_sites)
  expect_true(file.exists(file.path(net_ind$root_dir, "network_manifest.json")))
  expect_output(print(net_ind), "<omopsim_network>")

  cdm_pids <- integer(0)
  orc_pids <- integer(0)
  source_names <- character(0)

  for (sid in target_sites) {
    ds <- net_ind$sites[[sid]]
    expect_s3_class(ds, "omopsim_dataset")
    expect_true(file.exists(ds$db_path))

    orc <- omopsimOracleTables(ds)
    expect_equal(nrow(orc$oracle_person), 300L)
    expect_true("oracle_coded_event" %in% names(orc))
    orc_pids <- c(orc_pids, as.integer(orc$oracle_person$person_id))

    con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ds$db_path, read_only = TRUE)
    pids_s <- DBI::dbGetQuery(con, "SELECT person_id FROM main.person")$person_id
    src_s <- DBI::dbGetQuery(con, "SELECT cdm_source_name FROM main.cdm_source")$cdm_source_name[1]
    DBI::dbDisconnect(con, shutdown = TRUE)

    expect_gt(length(pids_s), 0L)
    cdm_pids <- c(cdm_pids, as.integer(pids_s))
    source_names <- c(source_names, src_s)

    if (requireNamespace("DatabaseConnector", quietly = TRUE)) {
      hades <- omopsimConnectionDetails(ds)
      expect_true(inherits(hades$connectionDetails, "ConnectionDetails"))
      dcon <- DatabaseConnector::connect(hades$connectionDetails)
      cnt <- DatabaseConnector::querySql(dcon, "SELECT COUNT(*) AS N FROM main.person")
      DatabaseConnector::disconnect(dcon)
      expect_equal(as.integer(cnt$N[1]), length(pids_s))
    }
  }

  expect_equal(length(orc_pids), 900L)
  expect_equal(length(unique(orc_pids)), 900L)
  expect_equal(length(unique(cdm_pids)), length(cdm_pids))
  expect_equal(length(unique(source_names)), 3L)

  # Coupled mode: identical Layer-1 biological population (oracle_person) across sites
  net_cpl <- omopsimNetwork(
    outDir = file.path(td, "coupled"),
    sites = target_sites,
    nPerSite = 300L,
    mode = "coupled",
    format = "duckdb",
    seed = 42L
  )
  expect_s3_class(net_cpl, "omopsim_network")
  expect_equal(net_cpl$mode, "coupled")

  bio_shas <- vapply(net_cpl$sites, function(s) s$bio_spec_sha256, character(1))
  expect_equal(length(unique(bio_shas)), 1L)

  orc_gp <- omopsimOracleTables(net_cpl$sites[["eu_gp"]])$oracle_person
  orc_claims <- omopsimOracleTables(net_cpl$sites[["us_commercial_claims"]])$oracle_person
  orc_ehr <- omopsimOracleTables(net_cpl$sites[["hospital_ehr"]])$oracle_person
  expect_equal(orc_gp, orc_claims)
  expect_equal(orc_gp, orc_ehr)

  coupled_sources <- character(0)
  for (sid in target_sites) {
    con <- DBI::dbConnect(duckdb::duckdb(), dbdir = net_cpl$sites[[sid]]$db_path, read_only = TRUE)
    src_s <- DBI::dbGetQuery(con, "SELECT cdm_source_name FROM main.cdm_source")$cdm_source_name[1]
    DBI::dbDisconnect(con, shutdown = TRUE)
    coupled_sources <- c(coupled_sources, src_s)
  }
  expect_equal(length(unique(coupled_sources)), 3L)
})

test_that("omopsimEvaluateOracleRisk evaluates exact observed and counterfactual risks without Python", {
  td <- tempfile("omopsimR_oracle_test_")
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  ds <- omopsimGenerate(
    outDir = file.path(td, "gp_pq"),
    n = 300L,
    site = "gp",
    cdmVersion = "5.4",
    seed = 42L,
    format = "parquet"
  )

  orc <- omopsimOracleTables(ds)
  alive <- orc$oracle_person[is.na(orc$oracle_person$true_death_date) | orc$oracle_person$true_death_date > as.Date("2018-06-01"), ]
  pids <- head(alive$person_id, 25L)
  expect_equal(length(pids), 25L)

  cohort_date <- data.frame(
    person_id = pids,
    cohort_start_date = as.Date("2018-06-01") + seq(0L, 24L) * 15L,
    stringsAsFactors = FALSE
  )

  res_obs <- omopsimEvaluateOracleRisk(
    ds,
    cohort_date,
    outcome = "gi_bleed",
    horizonDays = 365,
    intervention = "observed"
  )
  expect_s3_class(res_obs, "data.frame")
  expect_equal(
    names(res_obs),
    c(
      "person_id",
      "cohort_start_date",
      "true_risk",
      "true_risk_se",
      "true_survival",
      "true_competing_death_risk",
      "true_annual_hazard"
    )
  )
  expect_equal(nrow(res_obs), nrow(cohort_date))
  expect_equal(as.numeric(res_obs$person_id), as.numeric(cohort_date$person_id))
  expect_s3_class(res_obs$cohort_start_date, "Date")
  expect_equal(res_obs$cohort_start_date, cohort_date$cohort_start_date)
  expect_true(all(is.finite(res_obs$true_risk)))
  expect_true(all(res_obs$true_risk >= 0 & res_obs$true_risk <= 1))
  expect_true(all(res_obs$true_survival >= 0 & res_obs$true_survival <= 1))
  expect_true(all(res_obs$true_competing_death_risk >= 0 & res_obs$true_competing_death_risk <= 1))
  expect_true(all(abs(res_obs$true_risk + res_obs$true_survival + res_obs$true_competing_death_risk - 1) < 1e-9))

  # Accepts subject_id / index_date as ISO strings and path to oracle/ or dataset root
  cohort_alt <- data.frame(
    subject_id = pids,
    index_date = format(cohort_date$cohort_start_date, "%Y-%m-%d"),
    stringsAsFactors = FALSE
  )
  res_oracle_path <- omopsimEvaluateOracleRisk(
    file.path(ds$parquet_dir, "oracle"),
    cohort_alt,
    outcome = "gi_bleed",
    horizonDays = 365,
    intervention = "observed"
  )
  res_root_path <- omopsimEvaluateOracleRisk(
    ds$out_dir,
    cohort_alt,
    outcome = "gi_bleed",
    horizonDays = 365,
    intervention = "observed"
  )
  ds_oracle_dir <- structure(
    list(oracle_dir = file.path(ds$parquet_dir, "oracle")),
    class = "omopsim_dataset"
  )
  res_ds_oracle_dir <- omopsimEvaluateOracleRisk(
    ds_oracle_dir,
    cohort_alt,
    outcome = "gi_bleed",
    horizonDays = 365,
    intervention = "observed"
  )
  for (col in c("true_risk", "true_risk_se", "true_survival", "true_competing_death_risk", "true_annual_hazard")) {
    expect_lt(max(abs(res_obs[[col]] - res_oracle_path[[col]])), 1e-12)
    expect_lt(max(abs(res_obs[[col]] - res_root_path[[col]])), 1e-12)
    expect_lt(max(abs(res_obs[[col]] - res_ds_oracle_dir[[col]])), 1e-12)
  }

  # Counterfactual ordering: celecoxib < non_selective_nsaid for GI bleed; peerIntervention disambiguates 'none'
  res_cel <- omopsimEvaluateOracleRisk(ds, cohort_date, outcome = "gi_bleed", horizonDays = 365, intervention = "celecoxib")
  res_ns <- omopsimEvaluateOracleRisk(ds, cohort_date, outcome = "gi_bleed", horizonDays = 365, intervention = "non_selective_nsaid")
  res_none <- omopsimEvaluateOracleRisk(
    ds,
    cohort_date,
    outcome = "gi_bleed",
    horizonDays = 365,
    intervention = "none",
    peerIntervention = "celecoxib"
  )
  expect_true(all(res_cel$true_risk < res_ns$true_risk))
  expect_true(all(res_none$true_risk < res_cel$true_risk))

  # Death and negative control outcomes
  res_death <- omopsimEvaluateOracleRisk(ds, cohort_date, outcome = "death", horizonDays = 365)
  expect_true(all(is.finite(res_death$true_risk) & res_death$true_risk > 0 & res_death$true_risk < 1))
  res_nc_cel <- omopsimEvaluateOracleRisk(ds, cohort_date, outcome = "negative_control:0", intervention = "celecoxib")
  res_nc_ns <- omopsimEvaluateOracleRisk(ds, cohort_date, outcome = "negative_control:0", intervention = "non_selective_nsaid")
  expect_lt(max(abs(res_nc_cel$true_annual_hazard - res_nc_ns$true_annual_hazard)), 1e-12)
  expect_lt(max(abs(res_nc_cel$true_risk - res_nc_ns$true_risk)), 1e-4)

  # Empty cohort returns 0-row typed data.frame
  empty_cohort <- data.frame(person_id = integer(0), cohort_start_date = as.Date(character(0)))
  res_empty <- omopsimEvaluateOracleRisk(ds, empty_cohort, outcome = "gi_bleed")
  expect_equal(nrow(res_empty), 0L)
  expect_s3_class(res_empty$cohort_start_date, "Date")

  # Loud error reporting on invalid inputs / CLI errors
  expect_error(omopsimEvaluateOracleRisk(ds, cohort_date, outcome = "not_a_real_outcome"), "omopsim-cli oracle failed")
  expect_error(omopsimEvaluateOracleRisk(ds, data.frame(id = 1L, dt = as.Date("2018-01-01")), outcome = "gi_bleed"))
  expect_error(omopsimEvaluateOracleRisk(file.path(td, "nonexistent"), cohort_date, outcome = "gi_bleed"))
})
