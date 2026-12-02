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
