.is_sqlite_file <- function(path) {
  if (!is.character(path) || length(path) != 1L || is.na(path) || !file.exists(path) || dir.exists(path)) {
    return(FALSE)
  }
  hdr <- tryCatch(
    readBin(path, what = "raw", n = 16L),
    error = function(e) raw(0)
  )
  sqlite_magic <- c(charToRaw("SQLite format 3"), as.raw(0L))
  if (length(hdr) == 16L) {
    return(identical(hdr, sqlite_magic))
  }
  grepl("\\.(sqlite|sqlite3)$", path, ignore.case = TRUE)
}

.resolve_db_path_and_format <- function(x, dbms = NULL) {
  if (!is.null(dbms)) {
    dbms <- match.arg(dbms, c("duckdb", "sqlite"))
  }
  if (inherits(x, "omopsim_dataset")) {
    if (is.null(x$db_path)) {
      stop("omopsim_dataset has format='parquet'; materialize to DuckDB or SQLite first.", call. = FALSE)
    }
    return(list(db_path = x$db_path, dbms = if (is.null(dbms)) x$format else dbms))
  }
  if (is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x)) {
    if (!file.exists(x) || dir.exists(x)) {
      stop("Database file does not exist: ", x, call. = FALSE)
    }
    detected <- dbms
    if (is.null(detected)) {
      detected <- if (.is_sqlite_file(x)) "sqlite" else "duckdb"
    }
    return(list(db_path = normalizePath(x, mustWork = TRUE), dbms = detected))
  }
  stop("Expected an `omopsim_dataset` object or path to a .duckdb/.sqlite file.", call. = FALSE)
}

.duckdb_catalog_name <- function(db_path) {
  queried <- tryCatch(
    {
      con <- DBI::dbConnect(duckdb::duckdb(), dbdir = db_path, read_only = TRUE)
      on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
      val <- DBI::dbGetQuery(con, "SELECT current_database() AS db")$db
      if (is.character(val) && length(val) == 1L && !is.na(val) && nzchar(val)) {
        val
      } else {
        NULL
      }
    },
    error = function(e) NULL
  )
  if (!is.null(queried)) {
    return(queried)
  }
  tools::file_path_sans_ext(basename(db_path))
}

.quote_duckdb_catalog <- function(catalog) {
  if (grepl("^[A-Za-z_][A-Za-z0-9_]*$", catalog)) {
    catalog
  } else {
    paste0('"', gsub('"', '""', catalog, fixed = TRUE), '"')
  }
}

.read_oracle_parquet_dir <- function(orcDir) {
  if (!dir.exists(orcDir)) {
    return(NULL)
  }
  present <- .OMOP_ORACLE_ALLOWED_TABLES[
    file.exists(file.path(orcDir, paste0(.OMOP_ORACLE_ALLOWED_TABLES, ".parquet")))
  ]
  if (length(present) == 0L) {
    return(NULL)
  }
  con <- DBI::dbConnect(duckdb::duckdb(), dbdir = ":memory:")
  on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
  out <- list()
  for (tbl in present) {
    f <- file.path(orcDir, paste0(tbl, ".parquet"))
    out[[tbl]] <- DBI::dbGetQuery(con, sprintf("SELECT * FROM read_parquet(%s)", .sql_quote_path(f)))
  }
  out
}

#' Build HADES-ready `DatabaseConnector` connection details and schema names
#'
#' Automatically handles DuckDB's catalog-qualified schemas (`<catalog>.main` and
#' `<catalog>.results`, properly double-quoted when filenames contain hyphens,
#' spaces, or other non-identifier characters) required by HADES packages such as
#' `CohortMethod`, `PatientLevelPrediction`, `CohortGenerator`, and `Strategus`.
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
  qualifyCatalog <- .validate_scalar_flag(qualifyCatalog, "qualifyCatalog")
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
    catalog <- .quote_duckdb_catalog(.duckdb_catalog_name(info$db_path))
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
#' `PatientProfiles`, and `CohortSurvival`. Automatically closes the DBI connection
#' if `CDMConnector::cdmFromCon()` fails.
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

  success <- FALSE
  on.exit({
    if (!success && DBI::dbIsValid(con)) {
      if (info$dbms == "duckdb") {
        try(DBI::dbDisconnect(con, shutdown = TRUE), silent = TRUE)
      } else {
        try(DBI::dbDisconnect(con), silent = TRUE)
      }
    }
  }, add = TRUE)

  args <- list(
    con = con,
    cdmSchema = "main",
    writeSchema = ws
  )
  if (!is.null(cdmName)) {
    args$cdmName <- cdmName
  }
  cdm <- do.call(CDMConnector::cdmFromCon, c(args, list(...)))
  success <- TRUE
  cdm
}

#' Read isolated `oracle.*` ground-truth tables from an `omopsim` dataset, directory, or database file
#'
#' Supports `omopsim_dataset` objects, Parquet directories (`<root>/oracle` or `oracle/`),
#' DuckDB databases containing an `oracle` schema, and isolated SQLite oracle databases.
#' Raises an error if no oracle tables exist.
#'
#' @param x An `omopsim_dataset`, Parquet root/`oracle/` directory, or `.duckdb`/`.sqlite` file path.
#' @return Named list of data.frames (`oracle_metadata`, `oracle_person`,
#'   `oracle_disease_onset`, `oracle_treatment`, and `oracle_coded_event` when present).
#' @export
omopsimOracleTables <- function(x) {
  if (inherits(x, "omopsim_dataset")) {
    candidates <- character(0)
    if (!is.null(x$oracle_dir) && is.character(x$oracle_dir) && length(x$oracle_dir) == 1L && nzchar(x$oracle_dir)) {
      candidates <- c(candidates, x$oracle_dir, file.path(x$oracle_dir, "oracle"))
    }
    if (!is.null(x$parquet_dir) && is.character(x$parquet_dir) && length(x$parquet_dir) == 1L && nzchar(x$parquet_dir)) {
      candidates <- c(candidates, file.path(x$parquet_dir, "oracle"))
    }
    if (!is.null(x$out_dir) && is.character(x$out_dir) && length(x$out_dir) == 1L && nzchar(x$out_dir)) {
      candidates <- c(candidates, file.path(x$out_dir, "oracle"), file.path(x$out_dir, "parquet", "oracle"))
    }
    for (cand in unique(candidates)) {
      loaded <- .read_oracle_parquet_dir(cand)
      if (!is.null(loaded)) {
        return(loaded)
      }
    }
    if (!is.null(x$db_path) && is.character(x$db_path) && length(x$db_path) == 1L && file.exists(x$db_path)) {
      x <- x$db_path
    } else {
      stop("No oracle tables found in this omopsim_dataset.", call. = FALSE)
    }
  }

  if (is.character(x) && length(x) == 1L && !is.na(x) && dir.exists(x)) {
    for (cand in unique(c(file.path(x, "oracle"), file.path(x, "parquet", "oracle"), x))) {
      loaded <- .read_oracle_parquet_dir(cand)
      if (!is.null(loaded)) {
        return(loaded)
      }
    }
    stop("No oracle tables found under directory: ", x, call. = FALSE)
  }

  if (is.character(x) && length(x) == 1L && !is.na(x) && file.exists(x)) {
    if (.is_sqlite_file(x) || grepl("\\.(sqlite|sqlite3)$", x, ignore.case = TRUE)) {
      if (!requireNamespace("RSQLite", quietly = TRUE)) {
        stop("Package `RSQLite` is required to read oracle tables from SQLite files.", call. = FALSE)
      }
      con <- DBI::dbConnect(RSQLite::SQLite(), dbname = x, flags = RSQLite::SQLITE_RO)
      on.exit(DBI::dbDisconnect(con), add = TRUE)
      existing <- DBI::dbListTables(con)
      found <- intersect(.OMOP_ORACLE_ALLOWED_TABLES, existing)
      if (length(found) == 0L) {
        stop("No oracle tables found in SQLite database: ", x, call. = FALSE)
      }
      out <- list()
      for (tbl in found) {
        q_tbl <- as.character(DBI::dbQuoteIdentifier(con, tbl))
        out[[tbl]] <- DBI::dbGetQuery(con, sprintf("SELECT * FROM %s", q_tbl))
      }
      return(out)
    }

    con <- DBI::dbConnect(duckdb::duckdb(), dbdir = x, read_only = TRUE)
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
    existing <- DBI::dbGetQuery(
      con,
      "SELECT table_name FROM information_schema.tables WHERE table_schema = 'oracle'"
    )$table_name
    found <- intersect(.OMOP_ORACLE_ALLOWED_TABLES, existing)
    if (length(found) == 0L) {
      stop("No oracle tables found in DuckDB database: ", x, call. = FALSE)
    }
    out <- list()
    for (tbl in found) {
      out[[tbl]] <- DBI::dbGetQuery(con, sprintf("SELECT * FROM %s", .quote_schema_table(con, "oracle", tbl)))
    }
    return(out)
  }

  stop("Unsupported input to omopsimOracleTables().", call. = FALSE)
}
