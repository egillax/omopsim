test_that("omopsimInfo and zero-Python DuckDB/SQLite generation work end-to-end", {
  info <- omopsimInfo()
  expect_equal(info$default_dgp_version, 3L)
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
  expect_equal(orc$oracle_metadata$dgp_version[1], 3L)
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
    if (requireNamespace("IncidencePrevalence", quietly = TRUE) &&
        requireNamespace("dplyr", quietly = TRUE)) {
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

  # Loud error reporting on invalid inputs
  expect_error(omopsimEvaluateOracleRisk(ds, cohort_date, outcome = "not_a_real_outcome"), "unsupported oracle outcome")
  expect_error(omopsimEvaluateOracleRisk(ds, data.frame(id = 1L, dt = as.Date("2018-01-01")), outcome = "gi_bleed"))
  expect_error(omopsimEvaluateOracleRisk(file.path(td, "nonexistent"), cohort_date, outcome = "gi_bleed"))
})


test_that("spaces in paths and shell metacharacters are safely handled in CLI calls", {
  td <- tempfile("omopsimR_shell_test_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  # 1. outDir containing spaces works for both omopsimGenerate and omopsimEvaluateOracleRisk
  spaced_dir <- file.path(td, "my study dir")
  ds <- omopsimGenerate(
    outDir = spaced_dir,
    n = 100L,
    site = "gp",
    cdmVersion = "5.4",
    seed = 42L,
    format = "parquet"
  )
  expect_true(dir.exists(spaced_dir))
  expect_equal(ds$persons, 100L)

  orc <- omopsimOracleTables(ds)
  cohort <- data.frame(
    person_id = head(orc$oracle_person$person_id, 5L),
    cohort_start_date = as.Date("2018-06-01"),
    stringsAsFactors = FALSE
  )
  res <- omopsimEvaluateOracleRisk(ds, cohort, outcome = "gi_bleed", horizonDays = 365)
  expect_equal(nrow(res), 5L)
  expect_true(all(is.finite(res$true_risk)))

  # 2. Shell metacharacters cannot inject commands in outDir, ageDist, or outcome
  pwn_marker <- file.path(td, "pwned_marker")
  evil_dir <- file.path(td, paste0("study; touch ", basename(pwn_marker)))
  ds_meta <- omopsimGenerate(
    outDir = evil_dir,
    n = 50L,
    site = "gp",
    seed = 7L,
    format = "parquet"
  )
  expect_false(file.exists(pwn_marker))
  expect_equal(ds_meta$persons, 50L)

  if (nzchar(Sys.getenv("OMOPSIM_CLI", unset = ""))) {
    expect_error(
      omopsimGenerate(
        outDir = file.path(td, "bad_age"),
        n = 50L,
        ageDist = paste0("general_adult; touch ", shQuote(pwn_marker)),
        format = "parquet",
        cliPath = omopsimCliPath()
      ),
      "omopsim-cli generate failed"
    )
    expect_false(file.exists(pwn_marker))

    expect_error(
      omopsimEvaluateOracleRisk(
        ds,
        cohort,
        outcome = paste0("gi_bleed; touch ", shQuote(pwn_marker)),
        cliPath = omopsimCliPath()
      ),
      "omopsim-cli oracle failed"
    )
    expect_false(file.exists(pwn_marker))
  }
})

test_that("SQL identifiers are validated and rogue parquet files are never loaded", {
  td <- tempfile("omopsimR_sql_test_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  ds <- omopsimGenerate(
    outDir = file.path(td, "base"),
    n = 50L,
    site = "gp",
    seed = 11L,
    format = "parquet"
  )

  # Plant rogue parquet files (both SQL-injection-named and benign-named non-OMOP)
  file.copy(
    file.path(ds$parquet_dir, "cdm", "person.parquet"),
    file.path(ds$parquet_dir, "cdm", "rogue_table.parquet")
  )
  evil_name <- if (.Platform$OS.type == "windows") {
    "evil; DROP TABLE main.person; --.parquet"
  } else {
    'evil"; DROP TABLE main.person; --.parquet'
  }
  file.copy(
    file.path(ds$parquet_dir, "cdm", "person.parquet"),
    file.path(ds$parquet_dir, "cdm", evil_name)
  )
  file.copy(
    file.path(ds$parquet_dir, "oracle", "oracle_person.parquet"),
    file.path(ds$parquet_dir, "oracle", "rogue_oracle.parquet")
  )

  # Malicious schema names are rejected before touching DuckDB
  expect_error(
    omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(td, "bad.duckdb"), resultsSchema = "results; DROP TABLE person"),
    "Invalid SQL identifier"
  )
  expect_error(
    omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(td, "bad2.duckdb"), cdmSchema = "1bad"),
    "Invalid SQL identifier"
  )
  expect_error(
    omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(td, "bad3.duckdb"), oracleSchema = "main"),
    "must be distinct"
  )

  # Valid load ignores rogue parquet files in both DuckDB and SQLite
  ddb <- omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(td, "clean.duckdb"))
  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ddb, read_only = TRUE)
  on.exit(if (DBI::dbIsValid(con)) DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  main_tbls <- DBI::dbGetQuery(con, "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'")$table_name
  orc_tbls <- DBI::dbGetQuery(con, "SELECT table_name FROM information_schema.tables WHERE table_schema = 'oracle'")$table_name
  expect_false("rogue_table" %in% main_tbls)
  expect_false(any(grepl("evil|DROP", main_tbls)))
  expect_false("rogue_oracle" %in% orc_tbls)
  expect_equal(as.integer(DBI::dbGetQuery(con, "SELECT COUNT(*) AS n FROM main.person")$n[1]), 50L)
  DBI::dbDisconnect(con, shutdown = TRUE)

  if (requireNamespace("RSQLite", quietly = TRUE)) {
    sq <- omopsimLoadParquetToSqlite(ds$parquet_dir, file.path(td, "clean.sqlite"))
    scon <- DBI::dbConnect(RSQLite::SQLite(), dbname = sq, flags = RSQLite::SQLITE_RO)
    on.exit(if (DBI::dbIsValid(scon)) DBI::dbDisconnect(scon), add = TRUE)
    sq_tbls <- DBI::dbListTables(scon)
    expect_false("rogue_table" %in% sq_tbls)
    expect_false(any(grepl("evil|DROP", sq_tbls)))
    DBI::dbDisconnect(scon)
  }
})

test_that("64-bit seeds (> 2^31 - 1) work in omopsimGenerate and omopsimNetwork with exact JSON integers", {
  td <- tempfile("omopsimR_u64_test_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  large_seed <- 3000000001
  ds1 <- omopsimGenerate(
    outDir = file.path(td, "gen_num"),
    n = 60L,
    site = "gp",
    seed = large_seed,
    format = "parquet"
  )
  ds2 <- omopsimGenerate(
    outDir = file.path(td, "gen_chr"),
    n = 60L,
    site = "gp",
    seed = "3000000001",
    format = "parquet"
  )
  expect_equal(ds1$spec_sha256, ds2$spec_sha256)
  expect_equal(ds1$persons, 60L)

  if (requireNamespace("bit64", quietly = TRUE)) {
    ds3 <- omopsimGenerate(
      outDir = file.path(td, "gen_i64"),
      n = 60L,
      site = "gp",
      seed = bit64::as.integer64("3000000001"),
      format = "parquet"
    )
    expect_equal(ds1$spec_sha256, ds3$spec_sha256)
  }

  # Full u64 max seed as decimal string
  ds_max <- omopsimGenerate(
    outDir = file.path(td, "gen_u64max"),
    n = 50L,
    site = "gp",
    seed = "18446744073709551615",
    format = "parquet"
  )
  expect_equal(ds_max$persons, 50L)

  # omopsimNetwork with large seed writes exact JSON integer tokens (no scientific notation or .0)
  net <- omopsimNetwork(
    outDir = file.path(td, "net_u64"),
    sites = c("eu_gp", "hospital_ehr"),
    nPerSite = 50L,
    mode = "independent",
    format = "parquet",
    seed = large_seed
  )
  expect_s3_class(net, "omopsim_network")
  manifest_txt <- paste(readLines(net$manifest_path, warn = FALSE), collapse = "\n")
  expect_true(grepl('"seed": 3000000001,', manifest_txt, fixed = TRUE))
  expect_false(grepl('"seed": [0-9.]+[eE]', manifest_txt))
  expect_false(grepl('"seed": [0-9]+\\.0', manifest_txt))
  # Verify Python-exact FNV-1a + SplitMix64 derived site seeds
  gp_cfg <- paste(readLines(file.path(net$root_dir, "eu_gp", "study.json"), warn = FALSE), collapse = "\n")
  ehr_cfg <- paste(readLines(file.path(net$root_dir, "hospital_ehr", "study.json"), warn = FALSE), collapse = "\n")
  expect_true(grepl('"seed": 7687652531335827709,', gp_cfg, fixed = TRUE))
  expect_true(grepl('"seed": 7657372459787962096,', ehr_cfg, fixed = TRUE))
})

test_that("omopsimLoadParquetToSqlite stores strict INTEGER/DATE types via bounded streaming", {
  skip_if_not_installed("RSQLite")
  td <- tempfile("omopsimR_sqlite_types_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  ds <- omopsimGenerate(
    outDir = file.path(td, "pq"),
    n = 120L,
    site = "gp",
    seed = 19L,
    format = "parquet"
  )
  sq_path <- omopsimLoadParquetToSqlite(
    ds$parquet_dir,
    file.path(td, "typed.sqlite"),
    chunkSize = 25L
  )

  scon <- DBI::dbConnect(RSQLite::SQLite(), dbname = sq_path, flags = RSQLite::SQLITE_RO)
  on.exit(if (DBI::dbIsValid(scon)) DBI::dbDisconnect(scon), add = TRUE)

  p_info <- DBI::dbGetQuery(scon, "PRAGMA table_info(person)")
  expect_equal(p_info$type[p_info$name == "person_id"], "INTEGER")
  expect_equal(p_info$type[p_info$name == "year_of_birth"], "INTEGER")
  expect_equal(p_info$type[p_info$name == "birth_datetime"], "REAL")
  expect_equal(p_info$type[p_info$name == "person_source_value"], "TEXT")

  op_info <- DBI::dbGetQuery(scon, "PRAGMA table_info(observation_period)")
  expect_equal(op_info$type[op_info$name == "person_id"], "INTEGER")
  expect_equal(op_info$type[op_info$name == "observation_period_start_date"], "DATE")

  p_types <- DBI::dbGetQuery(scon, "SELECT DISTINCT typeof(person_id) AS t FROM person")$t
  expect_equal(p_types, "integer")
  op_types <- DBI::dbGetQuery(
    scon,
    "SELECT DISTINCT typeof(observation_period_start_date) AS t FROM observation_period"
  )$t
  expect_equal(op_types, "integer")

  # Verify chunked streaming preserved exact row count
  expect_equal(as.integer(DBI::dbGetQuery(scon, "SELECT COUNT(*) AS n FROM person")$n[1]), 120L)
  DBI::dbDisconnect(scon)
})

test_that("omopsimConnectionDetails handles hyphenated and spaced DuckDB filenames", {
  skip_if_not_installed("DatabaseConnector")
  td <- tempfile("omopsimR_hyphen_ddb_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  ds <- omopsimGenerate(
    outDir = file.path(td, "pq"),
    n = 80L,
    site = "gp",
    seed = 23L,
    format = "duckdb",
    dbPath = file.path(td, "gp-10k.duckdb")
  )
  hades <- omopsimConnectionDetails(ds)
  expect_equal(hades$qualifiedCdmDatabaseSchema, '"gp-10k".main')
  expect_equal(hades$qualifiedResultsDatabaseSchema, '"gp-10k".results')

  con <- DatabaseConnector::connect(hades$connectionDetails)
  on.exit(DatabaseConnector::disconnect(con), add = TRUE)
  cnt <- DatabaseConnector::querySql(
    con,
    sprintf("SELECT COUNT(*) AS N FROM %s.person", hades$qualifiedCdmDatabaseSchema)
  )
  expect_equal(as.integer(cnt$N[1]), 80L)
  ach <- DatabaseConnector::querySql(
    con,
    sprintf("SELECT COUNT(*) AS N FROM %s.achilles_results", hades$qualifiedResultsDatabaseSchema)
  )
  expect_equal(as.integer(ach$N[1]), 0L)
})

test_that("omopsimEvaluateOracleRisk preserves non-UTC POSIXct dates and person_id > 2^53", {
  td <- tempfile("omopsimR_oracle_prec_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  # 1. Non-UTC POSIXct date preservation (Europe/Amsterdam 00:30 CEST = previous day 22:30 UTC)
  ds <- omopsimGenerate(
    outDir = file.path(td, "tz_ds"),
    n = 80L,
    site = "gp",
    seed = 42L,
    format = "parquet"
  )
  orc <- omopsimOracleTables(ds)
  alive <- orc$oracle_person[
    is.na(orc$oracle_person$true_death_date) | orc$oracle_person$true_death_date > as.Date("2018-06-15"),
  ]
  pids <- head(alive$person_id, 5L)

  cohort_date <- data.frame(
    person_id = pids,
    cohort_start_date = rep(as.Date("2018-06-15"), length(pids)),
    stringsAsFactors = FALSE
  )
  cohort_ams <- data.frame(
    person_id = pids,
    cohort_start_date = rep(as.POSIXct("2018-06-15 00:30:00", tz = "Europe/Amsterdam"), length(pids)),
    stringsAsFactors = FALSE
  )
  res_date <- omopsimEvaluateOracleRisk(ds, cohort_date, outcome = "gi_bleed", horizonDays = 365)
  res_ams <- omopsimEvaluateOracleRisk(ds, cohort_ams, outcome = "gi_bleed", horizonDays = 365)
  expect_equal(res_ams$cohort_start_date, rep(as.Date("2018-06-15"), length(pids)))
  expect_lt(max(abs(res_ams$true_risk - res_date$true_risk)), 1e-12)

  # 2. person_id > 2^53 precision preservation (9007199254740993 vs 9007199254740992)
  spec_json <- paste0(
    '{\n',
    '  "schema_version": 1,\n',
    '  "dgp_version": 2,\n',
    '  "cdm_version": "5.4",\n',
    '  "seed": 42,\n',
    '  "chunk_size": 8192,\n',
    '  "allow_int64_keys": true,\n',
    '  "population": {\n',
    '    "n": 10,\n',
    '    "calendar_start": "2016-01-01",\n',
    '    "calendar_end": "2024-12-31",\n',
    '    "age_dist": "general_adult",\n',
    '    "female_fraction": 0.51,\n',
    '    "deprivation_std": 1.0,\n',
    '    "age_shift_years": 0.0,\n',
    '    "latent_shift": [0.0, 0.0, 0.0, 0.0, 0.0],\n',
    '    "person_id_offset": 9007199254740992\n',
    '  },\n',
    '  "clinical": {\n',
    '    "model": "general_population",\n',
    '    "unmeasured_confounding": 0.5,\n',
    '    "negative_control_count": 25,\n',
    '    "background_cloud_size": 500,\n',
    '    "baseline_hazard_multiplier": 1.0,\n',
    '    "chronic_recognition_lag_days": 0.0,\n',
    '    "calendar_shocks": [],\n',
    '    "overrides": []\n',
    '  },\n',
    '  "site": {\n',
    '    "name": "gp",\n',
    '    "cdm_source_name": "omopsim_int64",\n',
    '    "observation_mode": "registration",\n',
    '    "median_obs_years": 7.5,\n',
    '    "lab_value_completeness": 0.82,\n',
    '    "inpatient_death_capture": 0.90,\n',
    '    "outpatient_death_capture": 0.82,\n',
    '    "discharge_coding_lag_days": 14.0,\n',
    '    "ltfu_frailty_slope": 0.10,\n',
    '    "baseline_hazard_multiplier": 1.0,\n',
    '    "staggered_entry_fraction": 0.25,\n',
    '    "icd_transition_date": null,\n',
    '    "coding_granularity": 0.55,\n',
    '    "calendar_shocks": [],\n',
    '    "quirks": {\n',
    '      "drop_unit_concept_id": false,\n',
    '      "drop_reference_ranges": false,\n',
    '      "drop_death_table": false,\n',
    '      "truncate_lookback_days": null,\n',
    '      "day0_outcome_leakage_prob": 0.0\n',
    '    },\n',
    '    "misclassification": {\n',
    '      "enabled": false,\n',
    '      "rule_out_fp_per_visit_prob": 0.0,\n',
    '      "reverse_miscode_prob": 0.0,\n',
    '      "ascertainment_scale": 1.0\n',
    '    }\n',
    '  },\n',
    '  "vocab": { "tier": "core", "path": null, "content_sha256": null }\n',
    '}\n'
  )
  cfg_path <- file.path(td, "int64_study.json")
  writeLines(spec_json, cfg_path, useBytes = TRUE)

  ds_i64 <- omopsimGenerate(
    outDir = file.path(td, "i64_ds"),
    configPath = cfg_path,
    format = "parquet"
  )
  big_ids <- c("9007199254740993", "9007199254740994", "9007199254740995")
  cohort_chr <- data.frame(
    person_id = big_ids,
    cohort_start_date = as.Date("2018-06-01"),
    stringsAsFactors = FALSE
  )
  res_chr <- omopsimEvaluateOracleRisk(ds_i64, cohort_chr, outcome = "gi_bleed", horizonDays = 365)
  expect_type(res_chr$person_id, "character")
  expect_equal(res_chr$person_id, big_ids)

  if (requireNamespace("bit64", quietly = TRUE)) {
    cohort_i64 <- data.frame(
      person_id = bit64::as.integer64(big_ids),
      cohort_start_date = as.Date("2018-06-01"),
      stringsAsFactors = FALSE
    )
    res_i64 <- omopsimEvaluateOracleRisk(ds_i64, cohort_i64, outcome = "gi_bleed", horizonDays = 365)
    expect_s3_class(res_i64$person_id, "integer64")
    expect_equal(as.character(res_i64$person_id), big_ids)
    expect_lt(max(abs(res_i64$true_risk - res_chr$true_risk)), 1e-12)
  }
})

test_that("omopsimNetwork is order-independent and matches Python per-site seed derivation", {
  td <- tempfile("omopsimR_net_order_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  fwd_sites <- c("eu_gp", "hospital_ehr")
  rev_sites <- rev(fwd_sites)

  net_fwd <- omopsimNetwork(
    outDir = file.path(td, "fwd"),
    sites = fwd_sites,
    nPerSite = 80L,
    mode = "independent",
    format = "parquet",
    seed = 42L
  )
  net_rev <- omopsimNetwork(
    outDir = file.path(td, "rev"),
    sites = rev_sites,
    nPerSite = 80L,
    mode = "independent",
    format = "parquet",
    seed = 42L
  )

  for (sid in fwd_sites) {
    expect_equal(net_fwd$sites[[sid]]$spec_sha256, net_rev$sites[[sid]]$spec_sha256)
    expect_equal(net_fwd$sites[[sid]]$bio_spec_sha256, net_rev$sites[[sid]]$bio_spec_sha256)
    expect_equal(net_fwd$manifest$sites[[sid]]$seed, net_rev$manifest$sites[[sid]]$seed)
    expect_equal(
      net_fwd$manifest$sites[[sid]]$person_id_offset,
      net_rev$manifest$sites[[sid]]$person_id_offset
    )
    expect_equal(
      omopsimOracleTables(net_fwd$sites[[sid]])$oracle_person,
      omopsimOracleTables(net_rev$sites[[sid]])$oracle_person
    )
  }

  # Exact parity with Python `_derive_site_seed(42, site_id)`
  expect_equal(net_fwd$manifest$sites[["eu_gp"]]$seed, "4409653975017894336")
  expect_equal(net_fwd$manifest$sites[["hospital_ehr"]]$seed, "7066384113496593094")
})

test_that("atomic staging preserves pre-existing DB files on load failure and cleans stage files", {
  td <- tempfile("omopsimR_atomic_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  # Build a corrupt parquet directory that triggers a DuckDB read_parquet error mid-load
  bad_pq <- file.path(td, "corrupt_pq")
  dir.create(file.path(bad_pq, "cdm"), recursive = TRUE)
  writeBin(charToRaw("NOT A VALID PARQUET FILE"), file.path(bad_pq, "cdm", "person.parquet"))

  # DuckDB pre-existing file survives failure untouched
  ddb_path <- file.path(td, "existing.duckdb")
  sentinel <- "ORIGINAL_DUCKDB_SENTINEL_CONTENT"
  writeLines(sentinel, ddb_path)
  expect_error(omopsimLoadParquetToDuckdb(bad_pq, ddb_path, overwrite = TRUE))
  expect_true(file.exists(ddb_path))
  expect_equal(readLines(ddb_path), sentinel)
  expect_equal(length(list.files(td, pattern = "\\.stage\\.", all.files = TRUE)), 0L)

  # SQLite pre-existing file survives failure untouched
  if (requireNamespace("RSQLite", quietly = TRUE)) {
    sq_path <- file.path(td, "existing.sqlite")
    writeLines(sentinel, sq_path)
    expect_error(omopsimLoadParquetToSqlite(bad_pq, sq_path, overwrite = TRUE))
    expect_true(file.exists(sq_path))
    expect_equal(readLines(sq_path), sentinel)
    expect_equal(length(list.files(td, pattern = "\\.stage\\.", all.files = TRUE)), 0L)
  }
})

test_that("omopsimOracleTables errors consistently when missing and reads SQLite oracle files", {
  td <- tempfile("omopsimR_oracle_tbls_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  ds_no_orc <- omopsimGenerate(
    outDir = file.path(td, "no_orc"),
    n = 50L,
    site = "gp",
    seed = 5L,
    oracle = FALSE,
    format = "duckdb"
  )
  expect_error(omopsimOracleTables(ds_no_orc), "No oracle tables found")
  expect_error(omopsimOracleTables(ds_no_orc$db_path), "No oracle tables found")
  expect_error(omopsimOracleTables(ds_no_orc$parquet_dir), "No oracle tables found")

  if (requireNamespace("RSQLite", quietly = TRUE)) {
    sq_no_orc <- omopsimLoadParquetToSqlite(ds_no_orc$parquet_dir, file.path(td, "cdm.sqlite"))
    expect_error(omopsimOracleTables(sq_no_orc), "No oracle tables found in SQLite database")

    # Reading an isolated SQLite oracle database succeeds cleanly via RSQLite
    orc_sq <- file.path(td, "oracle.sqlite")
    scon <- DBI::dbConnect(RSQLite::SQLite(), dbname = orc_sq)
    DBI::dbWriteTable(scon, "oracle_metadata", data.frame(spec_sha256 = "abc123", dgp_version = 2L))
    DBI::dbWriteTable(scon, "oracle_person", data.frame(person_id = 1:3))
    DBI::dbDisconnect(scon)

    loaded <- omopsimOracleTables(orc_sq)
    expect_equal(sort(names(loaded)), c("oracle_metadata", "oracle_person"))
    expect_equal(nrow(loaded$oracle_person), 3L)
  }
})

test_that("omopsimCdm closes DuckDB connection on error and auto-tempdir cleans up on failure", {
  td <- tempfile("omopsimR_cleanup_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  if (requireNamespace("CDMConnector", quietly = TRUE)) {
    ds <- omopsimGenerate(
      outDir = file.path(td, "cdm_ds"),
      n = 50L,
      site = "gp",
      seed = 9L,
      format = "duckdb"
    )
    # Trigger a cdmFromCon failure with a nonexistent writeSchema; must not leak DuckDB write lock
    expect_error(omopsimCdm(ds, writeSchema = "nonexistent_schema_xyz"))
    con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ds$db_path, read_only = FALSE)
    expect_true(DBI::dbIsValid(con))
    DBI::dbDisconnect(con, shutdown = TRUE)
  }

  # Auto-created tempdir for omopsimGenerate() is cleaned up on error
  before_dirs <- list.files(tempdir(), pattern = "^omopsimR_", full.names = TRUE)
  expect_error(
    omopsimGenerate(outDir = NULL, n = 50L, ageDist = "not_a_real_age_dist", format = "parquet"),
    "unknown population\\.age_dist"
  )
  after_dirs <- list.files(tempdir(), pattern = "^omopsimR_", full.names = TRUE)
  expect_equal(setdiff(after_dirs, before_dirs), character(0))
})

test_that("omopsimOracleTables preserves exact person_id > 2^53 and u64::MAX seed with and without bit64", {
  td <- tempfile("omopsimR_orc_u64_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  spec_json <- paste0(
    '{\n',
    '  "schema_version": 1,\n',
    '  "dgp_version": 2,\n',
    '  "cdm_version": "5.4",\n',
    '  "seed": 18446744073709551615,\n',
    '  "chunk_size": 8192,\n',
    '  "allow_int64_keys": true,\n',
    '  "population": {\n',
    '    "n": 10,\n',
    '    "calendar_start": "2016-01-01",\n',
    '    "calendar_end": "2024-12-31",\n',
    '    "age_dist": "general_adult",\n',
    '    "female_fraction": 0.51,\n',
    '    "deprivation_std": 1.0,\n',
    '    "age_shift_years": 0.0,\n',
    '    "latent_shift": [0.0, 0.0, 0.0, 0.0, 0.0],\n',
    '    "person_id_offset": 9007199254740992\n',
    '  },\n',
    '  "clinical": {\n',
    '    "model": "general_population",\n',
    '    "unmeasured_confounding": 0.5,\n',
    '    "negative_control_count": 25,\n',
    '    "background_cloud_size": 500,\n',
    '    "baseline_hazard_multiplier": 1.0,\n',
    '    "chronic_recognition_lag_days": 0.0,\n',
    '    "calendar_shocks": [],\n',
    '    "overrides": []\n',
    '  },\n',
    '  "site": {\n',
    '    "name": "gp",\n',
    '    "cdm_source_name": "omopsim_orc_u64",\n',
    '    "observation_mode": "registration",\n',
    '    "median_obs_years": 7.5,\n',
    '    "lab_value_completeness": 0.82,\n',
    '    "inpatient_death_capture": 0.90,\n',
    '    "outpatient_death_capture": 0.82,\n',
    '    "discharge_coding_lag_days": 14.0,\n',
    '    "ltfu_frailty_slope": 0.10,\n',
    '    "baseline_hazard_multiplier": 1.0,\n',
    '    "staggered_entry_fraction": 0.25,\n',
    '    "icd_transition_date": null,\n',
    '    "coding_granularity": 0.55,\n',
    '    "calendar_shocks": [],\n',
    '    "quirks": {\n',
    '      "drop_unit_concept_id": false,\n',
    '      "drop_reference_ranges": false,\n',
    '      "drop_death_table": false,\n',
    '      "truncate_lookback_days": null,\n',
    '      "day0_outcome_leakage_prob": 0.0\n',
    '    },\n',
    '    "misclassification": {\n',
    '      "enabled": false,\n',
    '      "rule_out_fp_per_visit_prob": 0.0,\n',
    '      "reverse_miscode_prob": 0.0,\n',
    '      "ascertainment_scale": 1.0\n',
    '    }\n',
    '  },\n',
    '  "vocab": { "tier": "core", "path": null, "content_sha256": null }\n',
    '}\n'
  )
  cfg_path <- file.path(td, "u64_study.json")
  writeLines(spec_json, cfg_path, useBytes = TRUE)

  ds <- omopsimGenerate(
    outDir = file.path(td, "u64_ds"),
    configPath = cfg_path,
    format = "duckdb"
  )
  expected_pids <- c(
    "9007199254740993", "9007199254740994", "9007199254740995",
    "9007199254740996", "9007199254740997", "9007199254740998",
    "9007199254740999", "9007199254741000", "9007199254741001",
    "9007199254741002"
  )

  # Parquet reader preserves exact unique person_id > 2^53 and u64::MAX seed as character
  orc_pq <- omopsimOracleTables(ds)
  expect_type(orc_pq$oracle_metadata$seed, "character")
  expect_equal(orc_pq$oracle_metadata$seed[1], "18446744073709551615")
  expect_equal(length(unique(as.character(orc_pq$oracle_person$person_id))), 10L)
  expect_equal(sort(as.character(orc_pq$oracle_person$person_id)), expected_pids)

  # DuckDB reader preserves exact unique person_id > 2^53 and u64::MAX seed as character
  orc_db <- omopsimOracleTables(ds$db_path)
  expect_type(orc_db$oracle_metadata$seed, "character")
  expect_equal(orc_db$oracle_metadata$seed[1], "18446744073709551615")
  expect_equal(length(unique(as.character(orc_db$oracle_person$person_id))), 10L)
  expect_equal(sort(as.character(orc_db$oracle_person$person_id)), expected_pids)

  # Direct round-trip of omopsimOracleTables() person_id into omopsimEvaluateOracleRisk()
  cohort_rt <- data.frame(
    person_id = head(orc_pq$oracle_person$person_id, 4L),
    cohort_start_date = as.Date("2018-06-01"),
    stringsAsFactors = FALSE
  )
  res_rt <- omopsimEvaluateOracleRisk(ds, cohort_rt, outcome = "gi_bleed", horizonDays = 365)
  expect_equal(as.character(res_rt$person_id), as.character(cohort_rt$person_id))
  expect_equal(length(unique(as.character(res_rt$person_id))), 4L)
  expect_true(all(is.finite(res_rt$true_risk)))

  # Fallback path without bit64 casts out-of-double-range BIGINT columns to VARCHAR losslessly
  orc_pq_nob64 <- omopsimR:::.read_oracle_parquet_dir(
    file.path(ds$parquet_dir, "oracle"),
    has_bit64 = FALSE
  )
  expect_type(orc_pq_nob64$oracle_metadata$seed, "character")
  expect_equal(orc_pq_nob64$oracle_metadata$seed[1], "18446744073709551615")
  expect_type(orc_pq_nob64$oracle_person$person_id, "character")
  expect_equal(sort(orc_pq_nob64$oracle_person$person_id), expected_pids)

  cohort_nob64 <- data.frame(
    person_id = head(orc_pq_nob64$oracle_person$person_id, 4L),
    cohort_start_date = as.Date("2018-06-01"),
    stringsAsFactors = FALSE
  )
  res_nob64 <- omopsimEvaluateOracleRisk(ds, cohort_nob64, outcome = "gi_bleed", horizonDays = 365)
  expect_type(res_nob64$person_id, "character")
  expect_equal(res_nob64$person_id, as.character(cohort_rt$person_id))
  expect_lt(max(abs(res_nob64$true_risk - res_rt$true_risk)), 1e-12)

  # DuckDB fallback path without bit64
  dcon <- DBI::dbConnect(duckdb::duckdb(), dbdir = ds$db_path, read_only = TRUE, bigint = "numeric")
  on.exit(if (DBI::dbIsValid(dcon)) DBI::dbDisconnect(dcon, shutdown = TRUE), add = TRUE)
  db_op_nob64 <- omopsimR:::.read_oracle_duckdb_table(
    dcon,
    omopsimR:::.quote_schema_table(dcon, "oracle", "oracle_person"),
    "oracle_person",
    has_bit64 = FALSE
  )
  db_md_nob64 <- omopsimR:::.read_oracle_duckdb_table(
    dcon,
    omopsimR:::.quote_schema_table(dcon, "oracle", "oracle_metadata"),
    "oracle_metadata",
    has_bit64 = FALSE
  )
  DBI::dbDisconnect(dcon, shutdown = TRUE)
  expect_type(db_op_nob64$person_id, "character")
  expect_equal(sort(db_op_nob64$person_id), expected_pids)
  expect_type(db_md_nob64$seed, "character")
  expect_equal(db_md_nob64$seed[1], "18446744073709551615")

  # SQLite oracle reader also returns oracle_metadata.seed as character and preserves > 2^53 person_id
  if (requireNamespace("RSQLite", quietly = TRUE)) {
    orc_sq <- file.path(td, "oracle_u64.sqlite")
    scon <- DBI::dbConnect(RSQLite::SQLite(), dbname = orc_sq)
    DBI::dbExecute(scon, "CREATE TABLE oracle_metadata (spec_sha256 TEXT, seed TEXT)")
    DBI::dbExecute(scon, "INSERT INTO oracle_metadata VALUES ('abc', '18446744073709551615')")
    DBI::dbExecute(scon, "CREATE TABLE oracle_person (person_id INTEGER)")
    DBI::dbExecute(scon, "INSERT INTO oracle_person VALUES (9007199254740993), (9007199254740994)")
    DBI::dbDisconnect(scon)

    sq_loaded <- omopsimOracleTables(orc_sq)
    expect_type(sq_loaded$oracle_metadata$seed, "character")
    expect_equal(sq_loaded$oracle_metadata$seed[1], "18446744073709551615")
    expect_equal(as.character(sq_loaded$oracle_person$person_id), c("9007199254740993", "9007199254740994"))

    scon_ro <- DBI::dbConnect(RSQLite::SQLite(), dbname = orc_sq, flags = RSQLite::SQLITE_RO, bigint = "numeric")
    on.exit(if (DBI::dbIsValid(scon_ro)) DBI::dbDisconnect(scon_ro), add = TRUE)
    sq_op_nob64 <- omopsimR:::.read_oracle_sqlite_table(scon_ro, "oracle_person", has_bit64 = FALSE)
    DBI::dbDisconnect(scon_ro)
    expect_type(sq_op_nob64$person_id, "character")
    expect_equal(sq_op_nob64$person_id, c("9007199254740993", "9007199254740994"))
  }
})

test_that("omopsimLoadParquetToSqlite preserves 64-bit integers with and without bit64", {
  skip_if_not_installed("RSQLite")
  td <- tempfile("omopsimR_sqlite_i64_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  spec_json <- paste0(
    '{\n',
    '  "schema_version": 1,\n',
    '  "dgp_version": 2,\n',
    '  "cdm_version": "5.4",\n',
    '  "seed": 42,\n',
    '  "chunk_size": 8192,\n',
    '  "allow_int64_keys": true,\n',
    '  "population": {\n',
    '    "n": 8,\n',
    '    "calendar_start": "2016-01-01",\n',
    '    "calendar_end": "2024-12-31",\n',
    '    "age_dist": "general_adult",\n',
    '    "female_fraction": 0.51,\n',
    '    "deprivation_std": 1.0,\n',
    '    "age_shift_years": 0.0,\n',
    '    "latent_shift": [0.0, 0.0, 0.0, 0.0, 0.0],\n',
    '    "person_id_offset": 9007199254740992\n',
    '  },\n',
    '  "clinical": {\n',
    '    "model": "general_population",\n',
    '    "unmeasured_confounding": 0.5,\n',
    '    "negative_control_count": 25,\n',
    '    "background_cloud_size": 500,\n',
    '    "baseline_hazard_multiplier": 1.0,\n',
    '    "chronic_recognition_lag_days": 0.0,\n',
    '    "calendar_shocks": [],\n',
    '    "overrides": []\n',
    '  },\n',
    '  "site": {\n',
    '    "name": "gp",\n',
    '    "cdm_source_name": "omopsim_sq_i64",\n',
    '    "observation_mode": "registration",\n',
    '    "median_obs_years": 7.5,\n',
    '    "lab_value_completeness": 0.82,\n',
    '    "inpatient_death_capture": 0.90,\n',
    '    "outpatient_death_capture": 0.82,\n',
    '    "discharge_coding_lag_days": 14.0,\n',
    '    "ltfu_frailty_slope": 0.10,\n',
    '    "baseline_hazard_multiplier": 1.0,\n',
    '    "staggered_entry_fraction": 0.25,\n',
    '    "icd_transition_date": null,\n',
    '    "coding_granularity": 0.55,\n',
    '    "calendar_shocks": [],\n',
    '    "quirks": {\n',
    '      "drop_unit_concept_id": false,\n',
    '      "drop_reference_ranges": false,\n',
    '      "drop_death_table": false,\n',
    '      "truncate_lookback_days": null,\n',
    '      "day0_outcome_leakage_prob": 0.0\n',
    '    },\n',
    '    "misclassification": {\n',
    '      "enabled": false,\n',
    '      "rule_out_fp_per_visit_prob": 0.0,\n',
    '      "reverse_miscode_prob": 0.0,\n',
    '      "ascertainment_scale": 1.0\n',
    '    }\n',
    '  },\n',
    '  "vocab": { "tier": "core", "path": null, "content_sha256": null }\n',
    '}\n'
  )
  cfg_path <- file.path(td, "sq_i64.json")
  writeLines(spec_json, cfg_path, useBytes = TRUE)

  ds <- omopsimGenerate(outDir = file.path(td, "pq"), configPath = cfg_path, format = "parquet")
  sq_path <- omopsimLoadParquetToSqlite(ds$parquet_dir, file.path(td, "i64.sqlite"))

  # 1. End-to-end SQLite load (with bit64 if installed, or fallback without)
  scon <- DBI::dbConnect(RSQLite::SQLite(), dbname = sq_path, flags = RSQLite::SQLITE_RO)
  on.exit(if (DBI::dbIsValid(scon)) DBI::dbDisconnect(scon), add = TRUE)
  res <- DBI::dbGetQuery(
    scon,
    "SELECT CAST(person_id AS TEXT) AS pid_txt, typeof(person_id) AS ty FROM person ORDER BY person_id"
  )
  DBI::dbDisconnect(scon)
  expect_true(all(res$ty == "integer"))
  expect_true("9007199254740993" %in% res$pid_txt)
  expect_equal(length(unique(res$pid_txt)), nrow(res))

  # 2. Direct verification of has_bit64 = FALSE select expressions & SQLite INTEGER/DATE affinity
  dcon <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:", bigint = "numeric")
  on.exit(if (DBI::dbIsValid(dcon)) DBI::dbDisconnect(dcon, shutdown = TRUE), add = TRUE)

  expr_bigint <- omopsimR:::.duckdb_select_expr_for_sqlite(dcon, "person_id", "BIGINT", has_bit64 = FALSE)
  expr_date <- omopsimR:::.duckdb_select_expr_for_sqlite(
    dcon, "observation_period_start_date", "DATE", has_bit64 = FALSE
  )
  expr_huge <- omopsimR:::.duckdb_select_expr_for_sqlite(dcon, "big_val", "HUGEINT", has_bit64 = FALSE)
  expr_ubig <- omopsimR:::.duckdb_select_expr_for_sqlite(dcon, "seed", "UBIGINT", has_bit64 = FALSE)

  q_pid <- as.character(DBI::dbQuoteIdentifier(dcon, "person_id"))
  q_dt <- as.character(DBI::dbQuoteIdentifier(dcon, "observation_period_start_date"))
  q_huge <- as.character(DBI::dbQuoteIdentifier(dcon, "big_val"))
  q_seed <- as.character(DBI::dbQuoteIdentifier(dcon, "seed"))
  expect_equal(expr_bigint, sprintf("CAST(%s AS VARCHAR) AS %s", q_pid, q_pid))
  expect_equal(
    expr_date,
    sprintf("CAST(CAST(EPOCH(%s) AS BIGINT) AS VARCHAR) AS %s", q_dt, q_dt)
  )
  expect_equal(expr_huge, sprintf("CAST(%s AS VARCHAR) AS %s", q_huge, q_huge))
  expect_equal(expr_ubig, sprintf("CAST(%s AS VARCHAR) AS %s", q_seed, q_seed))

  # Stream observation_period.parquet using has_bit64 = FALSE into SQLite and check lossless storage
  op_pq <- file.path(ds$parquet_dir, "cdm", "observation_period.parquet")
  q_path <- omopsimR:::.sql_quote_path(op_pq)
  desc <- DBI::dbGetQuery(dcon, sprintf("DESCRIBE SELECT * FROM read_parquet(%s)", q_path))
  col_names <- as.character(desc$column_name)
  col_types <- as.character(desc$column_type)
  sel_nob64 <- vapply(
    seq_along(col_names),
    function(i) omopsimR:::.duckdb_select_expr_for_sqlite(dcon, col_names[[i]], col_types[[i]], has_bit64 = FALSE),
    character(1)
  )
  chunk <- DBI::dbGetQuery(
    dcon,
    sprintf("SELECT %s FROM read_parquet(%s)", paste(sel_nob64, collapse = ", "), q_path)
  )
  expect_type(chunk$person_id, "character")
  expect_type(chunk$observation_period_start_date, "character")

  scon_mem <- DBI::dbConnect(RSQLite::SQLite(), dbname = ":memory:")
  on.exit(if (DBI::dbIsValid(scon_mem)) DBI::dbDisconnect(scon_mem), add = TRUE)
  col_defs <- vapply(
    seq_along(col_names),
    function(i) {
      paste(
        as.character(DBI::dbQuoteIdentifier(scon_mem, col_names[[i]])),
        omopsimR:::.duckdb_type_to_sqlite(col_types[[i]])
      )
    },
    character(1)
  )
  DBI::dbExecute(scon_mem, sprintf("CREATE TABLE observation_period (%s)", paste(col_defs, collapse = ", ")))
  DBI::dbAppendTable(scon_mem, "observation_period", chunk)

  chk_sq <- DBI::dbGetQuery(
    scon_mem,
    "SELECT CAST(person_id AS TEXT) AS pid_txt, typeof(person_id) AS pid_ty, typeof(observation_period_start_date) AS dt_ty FROM observation_period"
  )
  expect_true(all(chk_sq$pid_ty == "integer"))
  expect_true(all(chk_sq$dt_ty == "integer"))
  expect_true("9007199254740993" %in% chk_sq$pid_txt)
})

test_that("omopsimConnectionDetails handles reserved SQL keyword DuckDB filenames", {
  expect_equal(omopsimR:::.quote_duckdb_catalog("select"), '"select"')
  expect_equal(omopsimR:::.quote_duckdb_catalog('a"b'), '"a""b"')

  skip_if_not_installed("DatabaseConnector")
  td <- tempfile("omopsimR_kw_ddb_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  ds <- omopsimGenerate(
    outDir = file.path(td, "pq"),
    n = 40L,
    site = "gp",
    seed = 29L,
    format = "duckdb",
    dbPath = file.path(td, "select.duckdb")
  )
  hades <- omopsimConnectionDetails(ds)
  expect_equal(hades$qualifiedCdmDatabaseSchema, '"select".main')
  expect_equal(hades$qualifiedResultsDatabaseSchema, '"select".results')

  con <- DatabaseConnector::connect(hades$connectionDetails)
  on.exit(DatabaseConnector::disconnect(con), add = TRUE)
  cnt <- DatabaseConnector::querySql(
    con,
    sprintf("SELECT COUNT(*) AS N FROM %s.person", hades$qualifiedCdmDatabaseSchema)
  )
  expect_equal(as.integer(cnt$N[1]), 40L)
  ach <- DatabaseConnector::querySql(
    con,
    sprintf("SELECT COUNT(*) AS N FROM %s.achilles_results", hades$qualifiedResultsDatabaseSchema)
  )
  expect_equal(as.integer(ach$N[1]), 0L)
})

test_that("omopsimCliPath fails fast on invalid explicit path, .make_stage_path preserves RNG, and > 2^53 - 1 numeric is rejected", {
  td <- tempfile("omopsimR_polish_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  # 1. Explicit nonexistent / directory / non-executable path fails fast (no silent fallback)
  expect_error(
    omopsimCliPath(path = "/nonexistent/omopsim-cli"),
    "does not exist"
  )
  expect_error(
    omopsimCliPath(path = td),
    "does not exist or is a directory"
  )
  if (.Platform$OS.type != "windows") {
    non_exec <- file.path(td, "not_exec_cli")
    writeLines("#!/bin/sh", non_exec)
    Sys.chmod(non_exec, mode = "0644")
    expect_error(
      omopsimCliPath(path = non_exec),
      "not executable"
    )
  }

  # 2. .make_stage_path() never mutates R's global .Random.seed
  set.seed(12345L)
  seed_before <- .Random.seed
  stage_p <- omopsimR:::.make_stage_path(file.path(td, "study.duckdb"))
  expect_identical(.Random.seed, seed_before)
  expect_equal(
    normalizePath(dirname(stage_p), winslash = "/", mustWork = TRUE),
    normalizePath(td, winslash = "/", mustWork = TRUE)
  )
  expect_true(grepl("^\\.study\\.duckdb\\.stage\\.", basename(stage_p)))

  # 3. IEEE-754 double threshold is 2^53 - 1 (9007199254740991); 9007199254740993 is rejected
  expect_equal(omopsimR:::.format_uint64(9007199254740991, "seed"), "9007199254740991")
  expect_error(
    omopsimR:::.format_uint64(9007199254740992, "seed"),
    "exceeds exact IEEE-754 double precision"
  )
  expect_error(
    omopsimR:::.format_uint64(9007199254740993, "seed"),
    "exceeds exact IEEE-754 double precision"
  )
  expect_error(
    omopsimGenerate(outDir = file.path(td, "bad_seed"), n = 10L, seed = 9007199254740993, format = "parquet"),
    "exceeds exact IEEE-754 double precision"
  )
  expect_error(
    omopsimR:::.format_cohort_for_cli(data.frame(
      person_id = 9007199254740993,
      cohort_start_date = as.Date("2018-06-01")
    )),
    "exceed exact IEEE-754 double precision"
  )
  expect_error(
    omopsimR:::.format_cohort_for_cli(data.frame(
      person_id = -9007199254740993,
      cohort_start_date = as.Date("2018-06-01")
    )),
    "exceed exact IEEE-754 double precision"
  )
  expect_type(omopsimR:::.unwrap_json_uint(omopsimR:::.json_uint("9007199254740992", "seed")), "character")
  expect_type(omopsimR:::.unwrap_json_uint(omopsimR:::.json_uint("9007199254740991", "seed")), "double")

  # 4. allowInt64Keys argument validation fails fast on non-logical / NA / vector inputs
  expect_error(
    omopsimGenerate(outDir = file.path(td, "bad_flag1"), n = 10L, allowInt64Keys = NA, format = "parquet"),
    "allowInt64Keys"
  )
  expect_error(
    omopsimGenerate(outDir = file.path(td, "bad_flag2"), n = 10L, allowInt64Keys = "TRUE", format = "parquet"),
    "allowInt64Keys"
  )
  expect_error(
    omopsimGenerate(outDir = file.path(td, "bad_flag3"), n = 10L, allowInt64Keys = c(TRUE, FALSE), format = "parquet"),
    "allowInt64Keys"
  )
})

test_that("omopsimGenerate supports allowInt64Keys for personIdOffset > 2^31 - 1", {
  td <- tempfile("omopsimR_allow_i64_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  ds <- omopsimGenerate(
    outDir = file.path(td, "i64_cli"),
    n = 20L,
    site = "gp",
    seed = 42L,
    personIdOffset = 3000000000,
    allowInt64Keys = TRUE,
    format = "parquet"
  )
  expect_s3_class(ds, "omopsim_dataset")
  expect_equal(ds$persons, 20L)

  orc <- omopsimOracleTables(ds)
  pids <- sort(as.numeric(orc$oracle_person$person_id))
  expect_equal(length(pids), 20L)
  expect_equal(pids[1L], 3000000001)
  expect_equal(pids[20L], 3000000020)
})

test_that("omopsimInstallCli resolves assets, verifies SHA-256, and populates cache discovery", {
  # 1. Cross-platform asset naming matches release.yml artifacts
  expect_equal(omopsimR:::.omopsim_cli_asset_name("Linux", "x86_64"), "omopsim-cli-linux-x86_64")
  expect_equal(omopsimR:::.omopsim_cli_asset_name("Linux", "aarch64"), "omopsim-cli-linux-aarch64")
  expect_equal(omopsimR:::.omopsim_cli_asset_name("Darwin", "arm64"), "omopsim-cli-macos-arm64")
  expect_equal(omopsimR:::.omopsim_cli_asset_name("Darwin", "x86_64"), "omopsim-cli-macos-x86_64")
  expect_equal(omopsimR:::.omopsim_cli_asset_name("Windows", "x86-64"), "omopsim-cli-windows-x86_64.exe")
  expect_error(omopsimR:::.omopsim_cli_asset_name("FreeBSD", "x86_64"), "Unsupported operating system")
  expect_error(omopsimR:::.omopsim_cli_asset_name("Windows", "arm64"), "x86_64 only")

  # 2. Checksum parser handles standard GNU and BSD formats
  fake_hash <- paste(rep("a", 64L), collapse = "")
  expect_equal(
    omopsimR:::.omopsim_parse_checksum(c(paste0(fake_hash, "  dist/omopsim-cli-linux-x86_64")), "omopsim-cli-linux-x86_64"),
    fake_hash
  )
  expect_equal(
    omopsimR:::.omopsim_parse_checksum(c(paste0(toupper(fake_hash), " *omopsim-cli-macos-arm64")), "omopsim-cli-macos-arm64"),
    fake_hash
  )
  expect_null(omopsimR:::.omopsim_parse_checksum(c("# comment"), "omopsim-cli-linux-x86_64"))

  # 3. End-to-end offline install via local file:// mirror with real omopsim-cli binary (when present)
  real_bin <- tryCatch(omopsimCliPath(), error = function(e) NULL)
  skip_if(is.null(real_bin), "standalone omopsim-cli binary not present (in-process extendr build)")
  td <- tempfile("omopsimR_install_cli_")
  mirror_dir <- file.path(td, "mirror")
  dest_dir <- file.path(td, "dest")
  dir.create(mirror_dir, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  asset <- omopsimR:::.omopsim_cli_asset_name()
  staged_asset <- file.path(mirror_dir, asset)
  expect_true(file.copy(real_bin, staged_asset, overwrite = TRUE))
  actual_sha <- omopsimR:::.omopsim_file_sha256(staged_asset)
  expect_true(is.character(actual_sha) && !is.na(actual_sha) && nchar(actual_sha) == 64L)

  sums_path <- file.path(mirror_dir, "SHA256SUMS.txt")
  writeLines(sprintf("%s  %s", actual_sha, asset), sums_path)

  mirror_norm <- normalizePath(mirror_dir, winslash = "/", mustWork = TRUE)
  base_url <- if (startsWith(mirror_norm, "/")) paste0("file://", mirror_norm) else paste0("file:///", mirror_norm)

  installed <- omopsimInstallCli(destDir = dest_dir, baseUrl = base_url, quiet = TRUE)
  expect_true(file.exists(installed))
  info <- omopsimInfo(cliPath = installed)
  expect_true(is.list(info) && nzchar(info$version))

  # 4. Tampered SHA-256 fails fast and never overwrites destination
  writeLines(sprintf("%s  %s", paste(rep("0", 64L), collapse = ""), asset), sums_path)
  expect_error(
    omopsimInstallCli(destDir = dest_dir, baseUrl = base_url, force = TRUE, quiet = TRUE),
    "SHA-256 checksum mismatch"
  )
  expect_true(file.exists(installed))
})

test_that("in-process extendr Rust backend runs with zero CLI and matches CLI bit-for-bit", {
  td <- tempfile("omopsimR_extendr_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE), add = TRUE)

  # Run completely without OMOPSIM_CLI set (in-process extendr!)
  old_cli <- Sys.getenv("OMOPSIM_CLI", unset = NA_character_)
  Sys.unsetenv("OMOPSIM_CLI")
  on.exit({
    if (!is.na(old_cli)) Sys.setenv(OMOPSIM_CLI = old_cli)
  }, add = TRUE)

  info <- omopsimInfo()
  expect_identical(info$backend, "extendr")
  expect_equal(info$default_dgp_version, 3L)

  ds_inproc <- omopsimGenerate(
    outDir = file.path(td, "inproc"),
    n = 150L,
    site = "ehr",
    seed = 77L,
    threads = 2L,
    format = "parquet"
  )
  expect_s3_class(ds_inproc, "omopsim_dataset")
  expect_gt(ds_inproc$persons, 0L)

  # Exact structural HR & marginal effect directly in-process via extendr
  hr_gi <- omopsimTrueHr(ds_inproc, outcome = "gi_bleed", treat1 = "celecoxib", treat0 = "non_selective_nsaid")
  expect_equal(hr_gi, exp(-0.35), tolerance = 1e-12)
  hr_stroke <- omopsimTrueHr(ds_inproc, outcome = "stroke", treat1 = "doac", treat0 = "warfarin")
  expect_equal(hr_stroke, exp(-0.10), tolerance = 1e-12)

  cohort <- data.frame(
    person_id = c(1L, 2L, 3L, 4L, 5L),
    cohort_start_date = as.Date(rep("2019-01-01", 5L))
  )
  risk_inproc <- omopsimEvaluateOracleRisk(ds_inproc, cohort, outcome = "ami", horizonDays = 730L)
  expect_equal(nrow(risk_inproc), 5L)
  expect_true(all(is.finite(risk_inproc$true_risk)))

  me <- omopsimMarginalEffect(
    ds_inproc, cohort, outcome = "gi_bleed",
    treat1 = "celecoxib", treat0 = "non_selective_nsaid", horizonDays = 365L
  )
  expect_true(is.list(me) && all(c("marginal_rd", "marginal_rr", "rmst_diff") %in% names(me)))
  expect_true(is.finite(me$marginal_rd) && me$marginal_rd <= 0)

  # Compare bit-for-bit against standalone CLI if available
  if (!is.na(old_cli) && nzchar(old_cli) && file.exists(old_cli)) {
    ds_cli <- omopsimGenerate(
      outDir = file.path(td, "cli"),
      n = 150L,
      site = "ehr",
      seed = 77L,
      threads = 2L,
      format = "parquet",
      cliPath = old_cli
    )
    expect_identical(ds_inproc$spec_sha256, ds_cli$spec_sha256)
    expect_identical(ds_inproc$bio_spec_sha256, ds_cli$bio_spec_sha256)
    expect_identical(ds_inproc$persons, ds_cli$persons)
    expect_identical(ds_inproc$total_clinical_rows, ds_cli$total_clinical_rows)

    risk_cli <- omopsimEvaluateOracleRisk(ds_cli, cohort, outcome = "ami", horizonDays = 730L, cliPath = old_cli)
    expect_equal(risk_inproc$true_risk, risk_cli$true_risk, tolerance = 1e-12)
    expect_equal(risk_inproc$true_risk_se, risk_cli$true_risk_se, tolerance = 1e-12)
  }
})
