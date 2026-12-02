.resolve_db_path_and_format <- function(x, dbms = NULL) {
  if (inherits(x, "omopsim_dataset")) {
    if (is.null(x$db_path)) {
      stop("omopsim_dataset has format='parquet'; materialize to DuckDB or SQLite first.", call. = FALSE)
    }
    return(list(db_path = x$db_path, dbms = if (is.null(dbms)) x$format else dbms))
  }
  if (is.character(x) && length(x) == 1L) {
    if (!file.exists(x)) {
      stop("Database file does not exist: ", x, call. = FALSE)
    }
    detected <- dbms
    if (is.null(detected)) {
      detected <- if (grepl("\\.(sqlite|sqlite3|db)$", x, ignore.case = TRUE)) "sqlite" else "duckdb"
    }
    return(list(db_path = normalizePath(x, mustWork = TRUE), dbms = detected))
  }
  stop("Expected an `omopsim_dataset` object or path to a .duckdb/.sqlite file.", call. = FALSE)
}

#' Build HADES-ready `DatabaseConnector` connection details and schema names
#'
#' Automatically handles DuckDB's catalog-qualified schemas (`<catalog>.main` and
#' `<catalog>.results`) required by HADES packages such as `CohortMethod`,
#' `PatientLevelPrediction`, `CohortGenerator`, and `Strategus`.
#'
#' @param x An `omopsim_dataset` returned by `omopsimGenerate()`, or path to a `.duckdb`/`.sqlite` file.
#' @param dbms Optional explicit DBMS (`"duckdb"` or `"sqlite"`); auto-detected by default.
#' @param qualifyCatalog If `TRUE` (default for DuckDB), return `<catalog>.main` / `<catalog>.results`
#'   in `qualifiedCdmDatabaseSchema` and `qualifiedResultsDatabaseSchema` alongside plain `"main"`/`"results"`.
#' @return Named list containing `connectionDetails` plus schema identifiers.
#' @export
omopsimConnectionDetails <- function(x, dbms = NULL, qualifyCatalog = TRUE) {
  if (!requireNamespace("DatabaseConnector", quietly = TRUE)) {
    stop("Package `DatabaseConnector` is required for omopsimConnectionDetails().", call. = FALSE)
  }
  info <- .resolve_db_path_and_format(x, dbms)
  cd <- DatabaseConnector::createConnectionDetails(
    dbms = info$dbms,
    server = info$db_path
  )
  cdmSchema <- "main"
  resSchema <- if (info$dbms == "duckdb") "results" else "main"
  orcSchema <- if (info$dbms == "duckdb") "oracle" else NULL

  qualCdm <- cdmSchema
  qualRes <- resSchema
  if (info$dbms == "duckdb" && isTRUE(qualifyCatalog)) {
    catalog <- sub("\\.duckdb$", "", basename(info$db_path), ignore.case = TRUE)
    qualCdm <- paste0(catalog, ".", cdmSchema)
    qualRes <- paste0(catalog, ".", resSchema)
  }

  list(
    connectionDetails = cd,
    dbms = info$dbms,
    dbPath = info$db_path,
    cdmDatabaseSchema = cdmSchema,
    vocabDatabaseSchema = cdmSchema,
    resultsDatabaseSchema = resSchema,
    cohortDatabaseSchema = resSchema,
    qualifiedCdmDatabaseSchema = qualCdm,
    qualifiedResultsDatabaseSchema = qualRes,
    oracleDatabaseSchema = orcSchema
  )
}

#' Open an `omopsim` database as a DARWIN EU `CDMConnector` / `omopgenerics` `cdm_reference`
#'
#' Connects to a DuckDB (or SQLite) `omopsim` database via DBI and wraps it with
#' `CDMConnector::cdmFromCon()`, ready for `IncidencePrevalence`, `DrugUtilisation`,
#' `PatientProfiles`, and `CohortSurvival`.
#'
#' @param x An `omopsim_dataset` returned by `omopsimGenerate()`, or path to a `.duckdb`/`.sqlite` file.
#' @param writeSchema Writable results schema name (default `"results"` for DuckDB, `"main"` for SQLite).
#' @param cdmName Optional custom CDM name (defaults to `cdm_source.cdm_source_name`).
#' @param ... Additional arguments forwarded to `CDMConnector::cdmFromCon()`.
#' @return A `CDMConnector` / `omopgenerics` `cdm_reference` object (call `CDMConnector::cdmDisconnect(cdm)` when done).
#' @export
omopsimCdm <- function(x, writeSchema = NULL, cdmName = NULL, ...) {
  if (!requireNamespace("CDMConnector", quietly = TRUE)) {
    stop("Package `CDMConnector` is required for omopsimCdm().", call. = FALSE)
  }
  info <- .resolve_db_path_and_format(x)
  if (info$dbms == "duckdb") {
    con <- DBI::dbConnect(duckdb::duckdb(), dbdir = info$db_path)
    ws <- if (is.null(writeSchema)) "results" else writeSchema
  } else {
    if (!requireNamespace("RSQLite", quietly = TRUE)) {
      stop("Package `RSQLite` is required to open SQLite CDMs.", call. = FALSE)
    }
    con <- DBI::dbConnect(RSQLite::SQLite(), dbname = info$db_path)
    ws <- if (is.null(writeSchema)) "main" else writeSchema
  }
  args <- list(
    con = con,
    cdmSchema = "main",
    writeSchema = ws
  )
  if (!is.null(cdmName)) {
    args$cdmName <- cdmName
  }
  do.call(CDMConnector::cdmFromCon, c(args, list(...)))
}

#' Read isolated `oracle.*` ground-truth tables from an `omopsim` dataset or DuckDB file
#'
#' @param x An `omopsim_dataset`, Parquet root directory, or `.duckdb` file path.
#' @return Named list of data.frames (`oracle_metadata`, `oracle_person`,
#'   `oracle_disease_onset`, `oracle_treatment`, and `oracle_coded_event` when present).
#' @export
omopsimOracleTables <- function(x) {
  orcTbls <- c(
    "oracle_metadata",
    "oracle_person",
    "oracle_disease_onset",
    "oracle_treatment",
    "oracle_coded_event"
  )
  if (inherits(x, "omopsim_dataset")) {
    pqOrc <- file.path(x$parquet_dir, "oracle")
    if (dir.exists(pqOrc)) {
      con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
      on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
      out <- list()
      for (tbl in orcTbls) {
        f <- file.path(pqOrc, paste0(tbl, ".parquet"))
        if (file.exists(f)) {
          out[[tbl]] <- DBI::dbGetQuery(con, sprintf("SELECT * FROM read_parquet(%s)", .sql_quote_path(f)))
        }
      }
      return(out)
    }
    if (!is.null(x$db_path) && x$format == "duckdb") {
      x <- x$db_path
    } else {
      stop("No oracle tables found in this omopsim_dataset.", call. = FALSE)
    }
  }
  if (is.character(x) && length(x) == 1L && dir.exists(x)) {
    orcDir <- if (dir.exists(file.path(x, "oracle"))) file.path(x, "oracle") else x
    con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
    out <- list()
    for (tbl in orcTbls) {
      f <- file.path(orcDir, paste0(tbl, ".parquet"))
      if (file.exists(f)) {
        out[[tbl]] <- DBI::dbGetQuery(con, sprintf("SELECT * FROM read_parquet(%s)", .sql_quote_path(f)))
      }
    }
    return(out)
  }
  if (is.character(x) && length(x) == 1L && file.exists(x)) {
    con <- DBI::dbConnect(duckdb::duckdb(), dbdir = x, read_only = TRUE)
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
    existing <- DBI::dbGetQuery(
      con,
      "SELECT table_name FROM information_schema.tables WHERE table_schema = 'oracle'"
    )$table_name
    out <- list()
    for (tbl in intersect(orcTbls, existing)) {
      out[[tbl]] <- DBI::dbGetQuery(con, sprintf("SELECT * FROM oracle.%s", tbl))
    }
    return(out)
  }
  stop("Unsupported input to omopsimOracleTables().", call. = FALSE)
}
