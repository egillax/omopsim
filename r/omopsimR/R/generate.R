.sql_quote_path <- function(path) {
  p <- normalizePath(path, winslash = "/", mustWork = FALSE)
  paste0("'", gsub("'", "''", p, fixed = TRUE), "'")
}

.init_achilles_duckdb <- function(con, resultsSchema = "results") {
  DBI::dbExecute(con, sprintf(
    "CREATE TABLE IF NOT EXISTS %s.achilles_analysis (analysis_id INTEGER, analysis_name VARCHAR, stratum_1_name VARCHAR, stratum_2_name VARCHAR, stratum_3_name VARCHAR, stratum_4_name VARCHAR, stratum_5_name VARCHAR, is_default INTEGER, category VARCHAR)",
    resultsSchema
  ))
  DBI::dbExecute(con, sprintf(
    "CREATE TABLE IF NOT EXISTS %s.achilles_results (analysis_id INTEGER, stratum_1 VARCHAR, stratum_2 VARCHAR, stratum_3 VARCHAR, stratum_4 VARCHAR, stratum_5 VARCHAR, count_value BIGINT)",
    resultsSchema
  ))
  DBI::dbExecute(con, sprintf(
    "CREATE TABLE IF NOT EXISTS %s.achilles_results_dist (analysis_id INTEGER, stratum_1 VARCHAR, stratum_2 VARCHAR, stratum_3 VARCHAR, stratum_4 VARCHAR, stratum_5 VARCHAR, count_value BIGINT, min_value DOUBLE, max_value DOUBLE, avg_value DOUBLE, stdev_value DOUBLE, median_value DOUBLE, p10_value DOUBLE, p25_value DOUBLE, p75_value DOUBLE, p90_value DOUBLE)",
    resultsSchema
  ))
}

#' Materialize an `omopsim` Parquet directory into a DuckDB database
#'
#' Loads all OMOP CDM Parquet tables into `main`, creates a writable `results`
#' schema (`cohort`, `cohort_definition`, and optional lowercase Achilles tables),
#' and loads `oracle/*.parquet` into an isolated `oracle` schema.
#'
#' @param parquetDir Root directory containing `cdm/` (and optional `oracle/`).
#' @param dbPath Destination `.duckdb` file path.
#' @param materialize If `TRUE`, materialize tables inside DuckDB; if `FALSE`, create views.
#' @param includeOracle If `TRUE` and `oracle/` exists, load into isolated `oracle` schema.
#' @param initAchillesTables If `TRUE`, pre-create lowercase `results.achilles_*` tables.
#' @param overwrite If `TRUE`, replace an existing file at `dbPath`.
#' @return Normalized path to `dbPath`.
#' @export
omopsimLoadParquetToDuckdb <- function(
    parquetDir,
    dbPath,
    materialize = TRUE,
    includeOracle = TRUE,
    initAchillesTables = TRUE,
    overwrite = TRUE) {
  cdmDir <- file.path(parquetDir, "cdm")
  if (!dir.exists(cdmDir)) {
    stop("Expected cdm/ directory under ", parquetDir, call. = FALSE)
  }
  if (file.exists(dbPath)) {
    if (!overwrite) {
      stop("DuckDB path already exists and overwrite=FALSE: ", dbPath, call. = FALSE)
    }
    unlink(dbPath)
    unlink(paste0(dbPath, ".wal"))
  }
  dir.create(dirname(dbPath), recursive = TRUE, showWarnings = FALSE)
  stagePath <- paste0(dbPath, ".stage_", Sys.getpid())
  if (file.exists(stagePath)) unlink(stagePath)
  on.exit(if (file.exists(stagePath)) unlink(stagePath), add = TRUE)

  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = stagePath)
  closed <- FALSE
  on.exit(if (!closed) DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)

  kind <- if (isTRUE(materialize)) "TABLE" else "VIEW"
  cdmFiles <- sort(list.files(cdmDir, pattern = "\\.parquet$", full.names = TRUE))
  if (length(cdmFiles) == 0L) {
    stop("No .parquet files found in ", cdmDir, call. = FALSE)
  }
  for (f in cdmFiles) {
    tbl <- sub("\\.parquet$", "", basename(f))
    DBI::dbExecute(con, sprintf(
      "CREATE %s main.\"%s\" AS SELECT * FROM read_parquet(%s)",
      kind, tbl, .sql_quote_path(f)
    ))
  }

  DBI::dbExecute(con, "CREATE SCHEMA IF NOT EXISTS results")
  cohortPq <- file.path(cdmDir, "cohort.parquet")
  cdefPq <- file.path(cdmDir, "cohort_definition.parquet")
  if (file.exists(cohortPq)) {
    DBI::dbExecute(con, sprintf(
      "CREATE TABLE results.cohort AS SELECT * FROM read_parquet(%s)",
      .sql_quote_path(cohortPq)
    ))
  }
  if (file.exists(cdefPq)) {
    DBI::dbExecute(con, sprintf(
      "CREATE TABLE results.cohort_definition AS SELECT * FROM read_parquet(%s)",
      .sql_quote_path(cdefPq)
    ))
  }
  if (isTRUE(initAchillesTables)) {
    .init_achilles_duckdb(con, "results")
  }

  oracleDir <- file.path(parquetDir, "oracle")
  if (isTRUE(includeOracle) && dir.exists(oracleDir)) {
    orcFiles <- sort(list.files(oracleDir, pattern = "\\.parquet$", full.names = TRUE))
    if (length(orcFiles) > 0L) {
      DBI::dbExecute(con, "CREATE SCHEMA IF NOT EXISTS oracle")
      for (f in orcFiles) {
        tbl <- sub("\\.parquet$", "", basename(f))
        DBI::dbExecute(con, sprintf(
          "CREATE %s oracle.\"%s\" AS SELECT * FROM read_parquet(%s)",
          kind, tbl, .sql_quote_path(f)
        ))
      }
    }
  }

  DBI::dbDisconnect(con, shutdown = TRUE)
  closed <- TRUE
  ok <- file.rename(stagePath, dbPath)
  if (!ok) {
    stop("Failed to move staged DuckDB file into ", dbPath, call. = FALSE)
  }
  normalizePath(dbPath, mustWork = TRUE)
}

#' Materialize an `omopsim` Parquet directory into an Eunomia-compatible SQLite database
#'
#' Requires the suggested `RSQLite` package. Stores dates as ISO-8601 strings
#' (`YYYY-MM-DD`) and creates core OMOP indexes.
#'
#' @param parquetDir Root directory containing `cdm/`.
#' @param dbPath Destination `.sqlite` file path.
#' @param initAchillesTables If `TRUE`, pre-create empty lowercase `achilles_*` tables.
#' @param overwrite If `TRUE`, replace an existing file at `dbPath`.
#' @return Normalized path to `dbPath`.
#' @export
omopsimLoadParquetToSqlite <- function(
    parquetDir,
    dbPath,
    initAchillesTables = TRUE,
    overwrite = TRUE) {
  if (!requireNamespace("RSQLite", quietly = TRUE)) {
    stop("Package `RSQLite` is required for SQLite export.", call. = FALSE)
  }
  cdmDir <- file.path(parquetDir, "cdm")
  if (!dir.exists(cdmDir)) {
    stop("Expected cdm/ directory under ", parquetDir, call. = FALSE)
  }
  if (file.exists(dbPath)) {
    if (!overwrite) {
      stop("SQLite path already exists and overwrite=FALSE: ", dbPath, call. = FALSE)
    }
    unlink(dbPath)
  }
  dir.create(dirname(dbPath), recursive = TRUE, showWarnings = FALSE)
  stagePath <- paste0(dbPath, ".stage_", Sys.getpid())
  if (file.exists(stagePath)) unlink(stagePath)
  on.exit(if (file.exists(stagePath)) unlink(stagePath), add = TRUE)

  dcon <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
  on.exit(DBI::dbDisconnect(dcon, shutdown = TRUE), add = TRUE)
  scon <- DBI::dbConnect(RSQLite::SQLite(), dbname = stagePath)
  s_closed <- FALSE
  on.exit(if (!s_closed) DBI::dbDisconnect(scon), add = TRUE)

  cdmFiles <- sort(list.files(cdmDir, pattern = "\\.parquet$", full.names = TRUE))
  for (f in cdmFiles) {
    tbl <- sub("\\.parquet$", "", basename(f))
    df <- DBI::dbGetQuery(dcon, sprintf("SELECT * FROM read_parquet(%s)", .sql_quote_path(f)))
    # Store DATE / TIMESTAMP as Unix epoch seconds (matching OHDSI Eunomia / DatabaseConnector / SqlRender)
    for (col in names(df)) {
      if (inherits(df[[col]], "Date")) {
        df[[col]] <- as.numeric(df[[col]]) * 86400
      } else if (inherits(df[[col]], "POSIXt")) {
        df[[col]] <- as.numeric(df[[col]])
      }
    }
    DBI::dbWriteTable(scon, tbl, df, overwrite = TRUE)
  }

  if (isTRUE(initAchillesTables)) {
    DBI::dbExecute(scon, "CREATE TABLE IF NOT EXISTS achilles_analysis (analysis_id INTEGER, analysis_name TEXT, stratum_1_name TEXT, stratum_2_name TEXT, stratum_3_name TEXT, stratum_4_name TEXT, stratum_5_name TEXT, is_default INTEGER, category TEXT)")
    DBI::dbExecute(scon, "CREATE TABLE IF NOT EXISTS achilles_results (analysis_id INTEGER, stratum_1 TEXT, stratum_2 TEXT, stratum_3 TEXT, stratum_4 TEXT, stratum_5 TEXT, count_value INTEGER)")
    DBI::dbExecute(scon, "CREATE TABLE IF NOT EXISTS achilles_results_dist (analysis_id INTEGER, stratum_1 TEXT, stratum_2 TEXT, stratum_3 TEXT, stratum_4 TEXT, stratum_5 TEXT, count_value INTEGER, min_value REAL, max_value REAL, avg_value REAL, stdev_value REAL, median_value REAL, p10_value REAL, p25_value REAL, p75_value REAL, p90_value REAL)")
  }

  for (idx_sql in c(
    "CREATE INDEX IF NOT EXISTS idx_person_id ON person (person_id)",
    "CREATE INDEX IF NOT EXISTS idx_op_pid ON observation_period (person_id)",
    "CREATE INDEX IF NOT EXISTS idx_cond_pid ON condition_occurrence (person_id, condition_concept_id)",
    "CREATE INDEX IF NOT EXISTS idx_drug_pid ON drug_exposure (person_id, drug_concept_id)",
    "CREATE INDEX IF NOT EXISTS idx_dera_pid ON drug_era (person_id, drug_concept_id)",
    "CREATE INDEX IF NOT EXISTS idx_meas_pid ON measurement (person_id, measurement_concept_id)",
    "CREATE INDEX IF NOT EXISTS idx_visit_pid ON visit_occurrence (person_id)",
    "CREATE INDEX IF NOT EXISTS idx_concept_id ON concept (concept_id)",
    "CREATE INDEX IF NOT EXISTS idx_ca_anc ON concept_ancestor (ancestor_concept_id, descendant_concept_id)"
  )) {
    try(DBI::dbExecute(scon, idx_sql), silent = TRUE)
  }

  DBI::dbDisconnect(scon)
  s_closed <- TRUE
  ok <- file.rename(stagePath, dbPath)
  if (!ok) stop("Failed to move staged SQLite file into ", dbPath, call. = FALSE)
  normalizePath(dbPath, mustWork = TRUE)
}

#' Generate a synthetic OMOP CDM v5.4/v5.5 database with zero Python dependencies
#'
#' Invokes the standalone Rust `omopsim-cli` binary and optionally materializes
#' the Parquet output into a HADES- and DARWIN-EU-ready DuckDB or SQLite file.
#'
#' @param outDir Directory for generated Parquet tables (defaults to a temp directory).
#' @param n Number of patients to simulate (ignored when `configPath` is supplied).
#' @param site Built-in site preset: `"gp"`, `"claims"`, `"ehr"`, or `"linked"`.
#' @param cdmVersion Target OMOP CDM version: `"5.4"` or `"5.5"`.
#' @param dgpVersion DGP reproducibility version (`1` or `2`).
#' @param seed Deterministic 64-bit master seed.
#' @param calendarStart Study start date (`YYYY-MM-DD`).
#' @param calendarEnd Study end date (`YYYY-MM-DD`).
#' @param ageDist Age pyramid preset (`"general_adult"`, `"us_adult"`, `"eu_gp"`, `"elderly_medicare"`, `"all_ages"`).
#' @param personIdOffset Non-negative writer-only additive offset on emitted `person_id`s.
#' @param backgroundCloud Zipf background concept cloud size.
#' @param athenaDir Optional compiled Tier-1 Athena Parquet directory.
#' @param oracle Whether to generate the isolated `oracle/` sidecar.
#' @param threads Optional Rayon worker thread count.
#' @param configPath Optional path to a shareable `study.json` config file.
#' @param format Output format: `"duckdb"` (default), `"parquet"`, or `"sqlite"`.
#' @param dbPath Optional destination path for `.duckdb` or `.sqlite` file.
#' @param initAchillesTables Pre-create lowercase `achilles_*` tables for Achilles/CodelistGenerator.
#' @param cliPath Optional explicit path to `omopsim-cli`.
#' @return An S3 `omopsim_dataset` object.
#' @export
omopsimGenerate <- function(
    outDir = NULL,
    n = 10000L,
    site = c("gp", "claims", "ehr", "linked"),
    cdmVersion = c("5.4", "5.5"),
    dgpVersion = 2L,
    seed = 42L,
    calendarStart = "2016-01-01",
    calendarEnd = "2024-12-31",
    ageDist = "general_adult",
    personIdOffset = 0L,
    backgroundCloud = 1500L,
    athenaDir = NULL,
    oracle = TRUE,
    threads = NULL,
    configPath = NULL,
    format = c("duckdb", "parquet", "sqlite"),
    dbPath = NULL,
    initAchillesTables = TRUE,
    cliPath = NULL) {
  site <- match.arg(site)
  cdmVersion <- match.arg(cdmVersion)
  format <- match.arg(format)
  bin <- omopsimCliPath(cliPath)

  if (is.null(outDir)) {
    outDir <- tempfile(pattern = "omopsimR_")
  }
  dir.create(outDir, recursive = TRUE, showWarnings = FALSE)
  pqDir <- file.path(outDir, "parquet")

  args <- c("generate", "--out", pqDir)
  if (!is.null(configPath)) {
    args <- c(args, "--config", normalizePath(configPath, mustWork = TRUE))
  } else {
    args <- c(
      args,
      "--n", as.character(as.integer(n)),
      "--site", site,
      "--cdm-version", cdmVersion,
      "--dgp-version", as.character(as.integer(dgpVersion)),
      "--seed", as.character(as.integer(seed)),
      "--calendar-start", calendarStart,
      "--calendar-end", calendarEnd,
      "--age-dist", ageDist,
      "--person-id-offset", as.character(as.integer(personIdOffset)),
      "--background-cloud", as.character(as.integer(backgroundCloud))
    )
  }
  if (!is.null(athenaDir)) {
    args <- c(args, "--athena-dir", normalizePath(athenaDir, mustWork = TRUE))
  }
  if (!isTRUE(oracle)) {
    args <- c(args, "--no-oracle")
  }
  if (!is.null(threads)) {
    args <- c(args, "--threads", as.character(as.integer(threads)))
  }

  out <- system2(bin, args = args, stdout = TRUE, stderr = TRUE)
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    stop("omopsim-cli generate failed:\n", paste(out, collapse = "\n"), call. = FALSE)
  }
  meta <- jsonlite::fromJSON(paste(out, collapse = "\n"), simplifyVector = TRUE)

  resolvedDb <- NULL
  cdmSchema <- "main"
  resultsSchema <- "results"
  oracleSchema <- if (isTRUE(oracle)) "oracle" else NULL

  if (format == "duckdb") {
    if (is.null(dbPath)) {
      dbPath <- file.path(outDir, "omopsim.duckdb")
    }
    resolvedDb <- omopsimLoadParquetToDuckdb(
      pqDir,
      dbPath,
      materialize = TRUE,
      includeOracle = isTRUE(oracle),
      initAchillesTables = isTRUE(initAchillesTables),
      overwrite = TRUE
    )
  } else if (format == "sqlite") {
    if (is.null(dbPath)) {
      dbPath <- file.path(outDir, "omopsim.sqlite")
    }
    resolvedDb <- omopsimLoadParquetToSqlite(
      pqDir,
      dbPath,
      initAchillesTables = isTRUE(initAchillesTables),
      overwrite = TRUE
    )
    resultsSchema <- "main"
    oracleSchema <- NULL
  }

  structure(
    list(
      out_dir = normalizePath(outDir, mustWork = TRUE),
      parquet_dir = normalizePath(pqDir, mustWork = TRUE),
      db_path = resolvedDb,
      format = format,
      cdm_version = meta$cdm_version,
      dgp_version = meta$dgp_version,
      spec_sha256 = meta$spec_sha256,
      bio_spec_sha256 = meta$bio_spec_sha256,
      persons = meta$persons,
      total_clinical_rows = meta$total_clinical_rows,
      cdm_schema = cdmSchema,
      results_schema = resultsSchema,
      oracle_schema = oracleSchema
    ),
    class = "omopsim_dataset"
  )
}

#' @export
print.omopsim_dataset <- function(x, ...) {
  cat(sprintf(
    "<omopsim_dataset> CDM v%s (dgp_version=%s) | %s persons | %s clinical rows | format=%s\n",
    x$cdm_version,
    x$dgp_version,
    format(x$persons, big.mark = ","),
    format(x$total_clinical_rows, big.mark = ","),
    x$format
  ))
  if (!is.null(x$db_path)) {
    cat("  db_path:    ", x$db_path, "\n", sep = "")
  }
  cat("  parquet:    ", x$parquet_dir, "\n", sep = "")
  cat("  spec_sha256:", substr(x$spec_sha256, 1, 16), "...\n", sep = " ")
  invisible(x)
}
