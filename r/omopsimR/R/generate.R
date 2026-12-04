.OMOP_CDM_ALLOWED_TABLES <- c(
  # Clinical tables
  "cdm_source",
  "person",
  "observation_period",
  "death",
  "visit_occurrence",
  "visit_detail",
  "condition_occurrence",
  "condition_era",
  "drug_exposure",
  "drug_era",
  "measurement",
  "observation",
  "procedure_occurrence",
  "payer_plan_period",
  "location",
  "care_site",
  "provider",
  # Vocabulary tables (CDM v5.4 + v5.5 extra)
  "concept",
  "vocabulary",
  "domain",
  "concept_class",
  "concept_relationship",
  "relationship",
  "concept_synonym",
  "concept_ancestor",
  "drug_strength",
  "pack_content",
  "concept_metadata",
  "concept_relationship_metadata",
  # Stub and cohort tables
  "device_exposure",
  "specimen",
  "note",
  "note_nlp",
  "cost",
  "dose_era",
  "episode",
  "episode_event",
  "fact_relationship",
  "metadata",
  "source_to_concept_map",
  "cohort",
  "cohort_definition"
)

.OMOP_ORACLE_ALLOWED_TABLES <- c(
  "oracle_metadata",
  "oracle_person",
  "oracle_disease_onset",
  "oracle_treatment",
  "oracle_coded_event"
)

.SQLITE_CDM_INDEX_SPECS <- list(
  list(name = "idx_person_id", table = "person", cols = c("person_id")),
  list(name = "idx_obs_period_pid", table = "observation_period", cols = c("person_id")),
  list(name = "idx_visit_pid", table = "visit_occurrence", cols = c("person_id")),
  list(name = "idx_visit_detail_pid", table = "visit_detail", cols = c("person_id", "visit_occurrence_id")),
  list(name = "idx_cond_occ_pid", table = "condition_occurrence", cols = c("person_id", "condition_concept_id")),
  list(name = "idx_cond_era_pid", table = "condition_era", cols = c("person_id", "condition_concept_id")),
  list(name = "idx_drug_exp_pid", table = "drug_exposure", cols = c("person_id", "drug_concept_id")),
  list(name = "idx_drug_era_pid", table = "drug_era", cols = c("person_id", "drug_concept_id")),
  list(name = "idx_meas_pid", table = "measurement", cols = c("person_id", "measurement_concept_id")),
  list(name = "idx_obs_pid", table = "observation", cols = c("person_id", "observation_concept_id")),
  list(name = "idx_proc_pid", table = "procedure_occurrence", cols = c("person_id", "procedure_concept_id")),
  list(name = "idx_death_pid", table = "death", cols = c("person_id")),
  list(name = "idx_concept_id", table = "concept", cols = c("concept_id")),
  list(name = "idx_concept_code_vocab", table = "concept", cols = c("concept_code", "vocabulary_id", "domain_id")),
  list(name = "idx_ca_anc_desc", table = "concept_ancestor", cols = c("ancestor_concept_id", "descendant_concept_id")),
  list(name = "idx_ca_desc", table = "concept_ancestor", cols = c("descendant_concept_id")),
  list(name = "idx_cr_c1", table = "concept_relationship", cols = c("concept_id_1", "relationship_id")),
  list(name = "idx_cr_c2", table = "concept_relationship", cols = c("concept_id_2", "relationship_id"))
)

.validate_sql_ident <- function(name, label = "identifier") {
  if (!is.character(name) || length(name) != 1L || is.na(name) || !grepl("^[A-Za-z_][A-Za-z0-9_]*$", name)) {
    stop(
      sprintf("Invalid SQL identifier for %s: %s", label, paste(deparse(name), collapse = "")),
      call. = FALSE
    )
  }
  name
}

.quote_schema_table <- function(con, schema, table) {
  .validate_sql_ident(schema, "schema")
  .validate_sql_ident(table, "table")
  paste0(
    as.character(DBI::dbQuoteIdentifier(con, schema)),
    ".",
    as.character(DBI::dbQuoteIdentifier(con, table))
  )
}

.sql_quote_path <- function(path) {
  p <- normalizePath(path, winslash = "/", mustWork = FALSE)
  paste0("'", gsub("'", "''", p, fixed = TRUE), "'")
}

.make_stage_path <- function(dbPath) {
  tempfile(pattern = paste0(".", basename(dbPath), ".stage."), tmpdir = dirname(dbPath))
}

.duckdb_type_to_sqlite <- function(duckdb_type) {
  t_up <- toupper(trimws(as.character(duckdb_type)))
  if (t_up %in% c("BIGINT", "INTEGER", "INT", "INT4", "INT8", "SMALLINT", "TINYINT",
                  "HUGEINT", "UINTEGER", "USMALLINT", "UTINYINT", "BOOLEAN", "BOOL")) {
    return("INTEGER")
  }
  if (t_up %in% c("UBIGINT", "UHUGEINT")) {
    # SQLite INTEGER is signed 64-bit; TEXT preserves full unsigned 64-bit values losslessly.
    return("TEXT")
  }
  if (t_up %in% c("DOUBLE", "FLOAT", "REAL", "FLOAT4", "FLOAT8") || grepl("^DECIMAL", t_up)) {
    return("REAL")
  }
  if (t_up == "DATE") {
    # Eunomia-compatible DATE affinity storing integer Unix epoch seconds (days * 86400).
    return("DATE")
  }
  if (t_up %in% c("TIMESTAMP", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS",
                  "TIMESTAMP WITH TIME ZONE", "TIMESTAMPTZ")) {
    return("REAL")
  }
  if (t_up %in% c("VARCHAR", "TEXT", "STRING", "UUID")) {
    return("TEXT")
  }
  stop(sprintf("Unsupported DuckDB column type for SQLite DDL: %s", duckdb_type), call. = FALSE)
}

.duckdb_select_expr_for_sqlite <- function(
    dcon,
    col_name,
    duckdb_type,
    has_bit64 = requireNamespace("bit64", quietly = TRUE)) {
  q_col <- as.character(DBI::dbQuoteIdentifier(dcon, col_name))
  t_up <- toupper(trimws(as.character(duckdb_type)))
  if (t_up == "DATE") {
    if (isTRUE(has_bit64)) {
      return(sprintf("CAST(EPOCH(%s) AS BIGINT) AS %s", q_col, q_col))
    }
    return(sprintf("CAST(CAST(EPOCH(%s) AS BIGINT) AS VARCHAR) AS %s", q_col, q_col))
  }
  if (t_up %in% c("TIMESTAMP", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS",
                  "TIMESTAMP WITH TIME ZONE", "TIMESTAMPTZ")) {
    return(sprintf("CAST(EPOCH(%s) AS DOUBLE) AS %s", q_col, q_col))
  }
  if (t_up %in% c("BOOLEAN", "BOOL")) {
    return(sprintf("CAST(%s AS INTEGER) AS %s", q_col, q_col))
  }
  if (t_up %in% c("UBIGINT", "UHUGEINT", "HUGEINT")) {
    return(sprintf("CAST(%s AS VARCHAR) AS %s", q_col, q_col))
  }
  if (!isTRUE(has_bit64) && t_up %in% c("BIGINT", "INT8")) {
    return(sprintf("CAST(%s AS VARCHAR) AS %s", q_col, q_col))
  }
  q_col
}

.init_achilles_duckdb <- function(con, resultsSchema = "results") {
  .validate_sql_ident(resultsSchema, "resultsSchema")
  q_analysis <- .quote_schema_table(con, resultsSchema, "achilles_analysis")
  q_results <- .quote_schema_table(con, resultsSchema, "achilles_results")
  q_dist <- .quote_schema_table(con, resultsSchema, "achilles_results_dist")

  DBI::dbExecute(con, sprintf(
    "CREATE TABLE IF NOT EXISTS %s (analysis_id INTEGER, analysis_name VARCHAR, stratum_1_name VARCHAR, stratum_2_name VARCHAR, stratum_3_name VARCHAR, stratum_4_name VARCHAR, stratum_5_name VARCHAR, is_default INTEGER, category VARCHAR)",
    q_analysis
  ))
  DBI::dbExecute(con, sprintf(
    "CREATE TABLE IF NOT EXISTS %s (analysis_id INTEGER, stratum_1 VARCHAR, stratum_2 VARCHAR, stratum_3 VARCHAR, stratum_4 VARCHAR, stratum_5 VARCHAR, count_value BIGINT)",
    q_results
  ))
  DBI::dbExecute(con, sprintf(
    "CREATE TABLE IF NOT EXISTS %s (analysis_id INTEGER, stratum_1 VARCHAR, stratum_2 VARCHAR, stratum_3 VARCHAR, stratum_4 VARCHAR, stratum_5 VARCHAR, count_value BIGINT, min_value DOUBLE, max_value DOUBLE, avg_value DOUBLE, stdev_value DOUBLE, median_value DOUBLE, p10_value DOUBLE, p25_value DOUBLE, p75_value DOUBLE, p90_value DOUBLE)",
    q_dist
  ))
}

#' Materialize an `omopsim` Parquet directory into a DuckDB database
#'
#' Loads allowed OMOP CDM v5.4/v5.5 Parquet tables into `cdmSchema` (default `"main"`),
#' creates a writable `resultsSchema` (`cohort`, `cohort_definition`, and optional
#' lowercase Achilles tables), and loads allowed `oracle/*.parquet` tables into an
#' isolated `oracleSchema` (default `"oracle"`). Stages into a temporary sibling file
#' and atomically promotes it so pre-existing databases remain intact on failure.
#'
#' @param parquetDir Root directory containing `cdm/` (and optional `oracle/`).
#' @param dbPath Destination `.duckdb` file path.
#' @param materialize If `TRUE`, materialize tables inside DuckDB; if `FALSE`, create views.
#' @param includeOracle If `TRUE` and `oracle/` exists, load into isolated `oracleSchema`.
#' @param initAchillesTables If `TRUE`, pre-create lowercase `achilles_*` tables in `resultsSchema`.
#' @param overwrite If `TRUE`, replace an existing file at `dbPath`.
#' @param cdmSchema Target DuckDB schema name for OMOP CDM tables (default `"main"`).
#' @param resultsSchema Target DuckDB schema name for OHDSI results/cohort tables (default `"results"`).
#' @param oracleSchema Target DuckDB schema name for isolated oracle tables (default `"oracle"`).
#' @return Normalized path to `dbPath`.
#' @examples
#' out <- tempfile("omopsim_ddb_")
#' ds <- omopsimGenerate(outDir = out, n = 50L, format = "parquet", threads = 1L)
#' ddb <- omopsimLoadParquetToDuckdb(ds$parquet_dir, file.path(out, "cdm.duckdb"))
#' file.exists(ddb)
#' unlink(out, recursive = TRUE)
#' @export
omopsimLoadParquetToDuckdb <- function(
    parquetDir,
    dbPath,
    materialize = TRUE,
    includeOracle = TRUE,
    initAchillesTables = TRUE,
    overwrite = TRUE,
    cdmSchema = "main",
    resultsSchema = "results",
    oracleSchema = "oracle") {
  parquetDir <- .validate_path_scalar(parquetDir, "parquetDir")
  dbPath <- .validate_path_scalar(dbPath, "dbPath")
  materialize <- .validate_scalar_flag(materialize, "materialize")
  includeOracle <- .validate_scalar_flag(includeOracle, "includeOracle")
  initAchillesTables <- .validate_scalar_flag(initAchillesTables, "initAchillesTables")
  overwrite <- .validate_scalar_flag(overwrite, "overwrite")

  .validate_sql_ident(cdmSchema, "cdmSchema")
  .validate_sql_ident(resultsSchema, "resultsSchema")
  .validate_sql_ident(oracleSchema, "oracleSchema")
  if (tolower(cdmSchema) == tolower(oracleSchema)) {
    stop("`cdmSchema` and `oracleSchema` must be distinct.", call. = FALSE)
  }
  if (tolower(resultsSchema) == tolower(oracleSchema)) {
    stop("`resultsSchema` and `oracleSchema` must be distinct.", call. = FALSE)
  }

  cdmDir <- file.path(parquetDir, "cdm")
  if (!dir.exists(cdmDir)) {
    stop("Expected cdm/ directory under ", parquetDir, call. = FALSE)
  }
  if (dir.exists(dbPath)) {
    stop("DuckDB target path is a directory: ", dbPath, call. = FALSE)
  }
  if (file.exists(dbPath) && !isTRUE(overwrite)) {
    stop("DuckDB path already exists and overwrite=FALSE: ", dbPath, call. = FALSE)
  }

  cdmTables <- .OMOP_CDM_ALLOWED_TABLES[
    file.exists(file.path(cdmDir, paste0(.OMOP_CDM_ALLOWED_TABLES, ".parquet")))
  ]
  if (length(cdmTables) == 0L) {
    stop("No valid OMOP CDM .parquet tables found in ", cdmDir, call. = FALSE)
  }

  oracleDir <- file.path(parquetDir, "oracle")
  orcTables <- character(0)
  if (isTRUE(includeOracle) && dir.exists(oracleDir)) {
    orcTables <- .OMOP_ORACLE_ALLOWED_TABLES[
      file.exists(file.path(oracleDir, paste0(.OMOP_ORACLE_ALLOWED_TABLES, ".parquet")))
    ]
  }

  dir.create(dirname(dbPath), recursive = TRUE, showWarnings = FALSE)
  stagePath <- .make_stage_path(dbPath)
  stageSidecars <- c(stagePath, paste0(stagePath, ".wal"), paste0(stagePath, ".tmp"))
  unlink(stageSidecars, force = TRUE)

  con <- NULL
  closed <- TRUE
  promoted <- FALSE
  on.exit({
    if (!closed && !is.null(con) && DBI::dbIsValid(con)) {
      try(DBI::dbDisconnect(con, shutdown = TRUE), silent = TRUE)
    }
    if (!promoted) {
      unlink(stageSidecars, force = TRUE)
    }
  }, add = TRUE)

  con <- .duckdb_connect(dbdir = stagePath)
  closed <- FALSE

  kind <- if (isTRUE(materialize)) "TABLE" else "VIEW"
  if (tolower(cdmSchema) != "main") {
    DBI::dbExecute(con, paste("CREATE SCHEMA IF NOT EXISTS", DBI::dbQuoteIdentifier(con, cdmSchema)))
  }
  for (tbl in cdmTables) {
    f <- file.path(cdmDir, paste0(tbl, ".parquet"))
    q_target <- .quote_schema_table(con, cdmSchema, tbl)
    DBI::dbExecute(con, sprintf(
      "CREATE %s %s AS SELECT * FROM read_parquet(%s)",
      kind, q_target, .sql_quote_path(f)
    ))
  }

  if (tolower(resultsSchema) != "main") {
    DBI::dbExecute(con, paste("CREATE SCHEMA IF NOT EXISTS", DBI::dbQuoteIdentifier(con, resultsSchema)))
  }
  if (tolower(resultsSchema) != tolower(cdmSchema)) {
    cohortPq <- file.path(cdmDir, "cohort.parquet")
    cdefPq <- file.path(cdmDir, "cohort_definition.parquet")
    if (file.exists(cohortPq)) {
      DBI::dbExecute(con, sprintf(
        "CREATE TABLE %s AS SELECT * FROM read_parquet(%s)",
        .quote_schema_table(con, resultsSchema, "cohort"),
        .sql_quote_path(cohortPq)
      ))
    }
    if (file.exists(cdefPq)) {
      DBI::dbExecute(con, sprintf(
        "CREATE TABLE %s AS SELECT * FROM read_parquet(%s)",
        .quote_schema_table(con, resultsSchema, "cohort_definition"),
        .sql_quote_path(cdefPq)
      ))
    }
  }
  if (isTRUE(initAchillesTables)) {
    .init_achilles_duckdb(con, resultsSchema)
  }

  if (length(orcTables) > 0L) {
    DBI::dbExecute(con, paste("CREATE SCHEMA IF NOT EXISTS", DBI::dbQuoteIdentifier(con, oracleSchema)))
    for (tbl in orcTables) {
      f <- file.path(oracleDir, paste0(tbl, ".parquet"))
      q_target <- .quote_schema_table(con, oracleSchema, tbl)
      DBI::dbExecute(con, sprintf(
        "CREATE %s %s AS SELECT * FROM read_parquet(%s)",
        kind, q_target, .sql_quote_path(f)
      ))
    }
  }

  DBI::dbDisconnect(con, shutdown = TRUE)
  closed <- TRUE
  unlink(c(paste0(stagePath, ".wal"), paste0(stagePath, ".tmp")), force = TRUE)

  if (.Platform$OS.type == "windows" && file.exists(dbPath)) {
    unlink(dbPath)
  }
  ok <- file.rename(stagePath, dbPath)
  if (!ok) {
    stop("Failed to move staged DuckDB file into ", dbPath, call. = FALSE)
  }
  promoted <- TRUE
  unlink(c(paste0(dbPath, ".wal"), paste0(dbPath, ".tmp")), force = TRUE)
  normalizePath(dbPath, mustWork = TRUE)
}

#' Materialize an `omopsim` Parquet directory into an Eunomia-compatible SQLite database
#'
#' Requires the suggested `RSQLite` package. Streams allowed OMOP CDM v5.4/v5.5
#' tables in bounded chunks into a staged SQLite database with explicit DDL matching
#' OHDSI `Eunomia`, `DatabaseConnector`, and `SqlRender`: integer/ID columns use
#' `INTEGER`, `DATE` columns use `DATE` affinity storing integer Unix epoch seconds
#' (`days_since_1970 * 86400`), timestamp columns use `REAL` Unix epoch seconds,
#' floating-point columns use `REAL`, and strings use `TEXT`. Creates core OMOP
#' indexes and atomically promotes the staged file on success.
#'
#' @param parquetDir Root directory containing `cdm/`.
#' @param dbPath Destination `.sqlite` file path.
#' @param initAchillesTables If `TRUE`, pre-create empty lowercase `achilles_*` tables.
#' @param overwrite If `TRUE`, replace an existing file at `dbPath`.
#' @param chunkSize Positive integer batch size for bounded-memory streaming (default `50000L`).
#' @return Normalized path to `dbPath`.
#' @examples
#' \donttest{
#' if (requireNamespace("RSQLite", quietly = TRUE)) {
#'   out <- tempfile("omopsim_sq_")
#'   ds <- omopsimGenerate(outDir = out, n = 50L, format = "parquet", threads = 1L)
#'   sq <- omopsimLoadParquetToSqlite(ds$parquet_dir, file.path(out, "cdm.sqlite"))
#'   file.exists(sq)
#'   unlink(out, recursive = TRUE)
#' }
#' }
#' @export
omopsimLoadParquetToSqlite <- function(
    parquetDir,
    dbPath,
    initAchillesTables = TRUE,
    overwrite = TRUE,
    chunkSize = 50000L) {
  if (!requireNamespace("RSQLite", quietly = TRUE)) {
    stop("Package `RSQLite` is required for SQLite export.", call. = FALSE)
  }
  parquetDir <- .validate_path_scalar(parquetDir, "parquetDir")
  dbPath <- .validate_path_scalar(dbPath, "dbPath")
  initAchillesTables <- .validate_scalar_flag(initAchillesTables, "initAchillesTables")
  overwrite <- .validate_scalar_flag(overwrite, "overwrite")
  chunk_n <- as.integer(.format_uint64(chunkSize, "chunkSize", max_str = "2147483647", allow_zero = FALSE))

  cdmDir <- file.path(parquetDir, "cdm")
  if (!dir.exists(cdmDir)) {
    stop("Expected cdm/ directory under ", parquetDir, call. = FALSE)
  }
  if (dir.exists(dbPath)) {
    stop("SQLite target path is a directory: ", dbPath, call. = FALSE)
  }
  if (file.exists(dbPath) && !isTRUE(overwrite)) {
    stop("SQLite path already exists and overwrite=FALSE: ", dbPath, call. = FALSE)
  }

  cdmTables <- .OMOP_CDM_ALLOWED_TABLES[
    file.exists(file.path(cdmDir, paste0(.OMOP_CDM_ALLOWED_TABLES, ".parquet")))
  ]
  if (length(cdmTables) == 0L) {
    stop("No valid OMOP CDM .parquet tables found in ", cdmDir, call. = FALSE)
  }

  dir.create(dirname(dbPath), recursive = TRUE, showWarnings = FALSE)
  stagePath <- .make_stage_path(dbPath)
  stageSidecars <- paste0(stagePath, c("", "-journal", "-wal", "-shm"))
  unlink(stageSidecars, force = TRUE)

  dcon <- NULL
  scon <- NULL
  d_closed <- TRUE
  s_closed <- TRUE
  promoted <- FALSE
  on.exit({
    if (!s_closed && !is.null(scon) && DBI::dbIsValid(scon)) {
      try(DBI::dbDisconnect(scon), silent = TRUE)
    }
    if (!d_closed && !is.null(dcon) && DBI::dbIsValid(dcon)) {
      try(DBI::dbDisconnect(dcon, shutdown = TRUE), silent = TRUE)
    }
    if (!promoted) {
      unlink(stageSidecars, force = TRUE)
    }
  }, add = TRUE)

  has_bit64 <- requireNamespace("bit64", quietly = TRUE)
  bigint_mode <- if (has_bit64) "integer64" else "numeric"
  dcon <- .duckdb_connect(dbdir = ":memory:", bigint = bigint_mode)
  d_closed <- FALSE
  scon <- DBI::dbConnect(RSQLite::SQLite(), dbname = stagePath)
  s_closed <- FALSE

  DBI::dbExecute(scon, "PRAGMA journal_mode = OFF")
  DBI::dbExecute(scon, "PRAGMA synchronous = OFF")
  DBI::dbExecute(scon, "PRAGMA temp_store = MEMORY")
  DBI::dbExecute(scon, "PRAGMA cache_size = -64000")

  for (tbl in cdmTables) {
    .validate_sql_ident(tbl, "table")
    f <- file.path(cdmDir, paste0(tbl, ".parquet"))
    q_path <- .sql_quote_path(f)

    desc <- DBI::dbGetQuery(dcon, sprintf("DESCRIBE SELECT * FROM read_parquet(%s)", q_path))
    if (nrow(desc) == 0L) {
      stop("Parquet table has zero columns: ", f, call. = FALSE)
    }
    col_names <- as.character(desc$column_name)
    col_types <- as.character(desc$column_type)
    for (cn in col_names) {
      .validate_sql_ident(cn, "column")
    }

    col_defs <- vapply(
      seq_along(col_names),
      function(i) {
        q_col <- as.character(DBI::dbQuoteIdentifier(scon, col_names[[i]]))
        sq_type <- .duckdb_type_to_sqlite(col_types[[i]])
        paste(q_col, sq_type)
      },
      character(1)
    )
    q_tbl <- as.character(DBI::dbQuoteIdentifier(scon, tbl))
    DBI::dbExecute(scon, sprintf("DROP TABLE IF EXISTS %s", q_tbl))
    DBI::dbExecute(scon, sprintf("CREATE TABLE %s (\n  %s\n)", q_tbl, paste(col_defs, collapse = ",\n  ")))

    sel_exprs <- vapply(
      seq_along(col_names),
      function(i) .duckdb_select_expr_for_sqlite(dcon, col_names[[i]], col_types[[i]], has_bit64 = has_bit64),
      character(1)
    )
    select_sql <- sprintf("SELECT %s FROM read_parquet(%s)", paste(sel_exprs, collapse = ", "), q_path)

    res <- DBI::dbSendQuery(dcon, select_sql)
    tryCatch(
      DBI::dbWithTransaction(scon, {
        while (!DBI::dbHasCompleted(res)) {
          chunk <- DBI::dbFetch(res, n = chunk_n)
          if (nrow(chunk) > 0L) {
            DBI::dbAppendTable(scon, tbl, chunk)
          }
        }
      }),
      finally = DBI::dbClearResult(res)
    )
  }

  if (isTRUE(initAchillesTables)) {
    DBI::dbExecute(scon, paste0(
      'CREATE TABLE IF NOT EXISTS "achilles_analysis" (',
      '"analysis_id" INTEGER, "analysis_name" TEXT, "stratum_1_name" TEXT, ',
      '"stratum_2_name" TEXT, "stratum_3_name" TEXT, "stratum_4_name" TEXT, ',
      '"stratum_5_name" TEXT, "is_default" INTEGER, "category" TEXT)'
    ))
    DBI::dbExecute(scon, paste0(
      'CREATE TABLE IF NOT EXISTS "achilles_results" (',
      '"analysis_id" INTEGER, "stratum_1" TEXT, "stratum_2" TEXT, ',
      '"stratum_3" TEXT, "stratum_4" TEXT, "stratum_5" TEXT, "count_value" INTEGER)'
    ))
    DBI::dbExecute(scon, paste0(
      'CREATE TABLE IF NOT EXISTS "achilles_results_dist" (',
      '"analysis_id" INTEGER, "stratum_1" TEXT, "stratum_2" TEXT, ',
      '"stratum_3" TEXT, "stratum_4" TEXT, "stratum_5" TEXT, "count_value" INTEGER, ',
      '"min_value" REAL, "max_value" REAL, "avg_value" REAL, "stdev_value" REAL, ',
      '"median_value" REAL, "p10_value" REAL, "p25_value" REAL, "p75_value" REAL, "p90_value" REAL)'
    ))
  }

  for (spec in .SQLITE_CDM_INDEX_SPECS) {
    if (!(spec$table %in% cdmTables)) {
      next
    }
    q_idx <- as.character(DBI::dbQuoteIdentifier(scon, spec$name))
    q_tbl <- as.character(DBI::dbQuoteIdentifier(scon, spec$table))
    q_cols <- paste(
      vapply(spec$cols, function(c) as.character(DBI::dbQuoteIdentifier(scon, c)), character(1)),
      collapse = ", "
    )
    DBI::dbExecute(scon, sprintf("CREATE INDEX IF NOT EXISTS %s ON %s (%s)", q_idx, q_tbl, q_cols))
  }

  DBI::dbExecute(scon, "ANALYZE")
  DBI::dbExecute(scon, "PRAGMA journal_mode = DELETE")
  DBI::dbExecute(scon, "PRAGMA synchronous = FULL")

  DBI::dbDisconnect(scon)
  s_closed <- TRUE
  DBI::dbDisconnect(dcon, shutdown = TRUE)
  d_closed <- TRUE

  unlink(paste0(stagePath, c("-journal", "-wal", "-shm")), force = TRUE)
  if (.Platform$OS.type == "windows" && file.exists(dbPath)) {
    unlink(dbPath)
  }
  ok <- file.rename(stagePath, dbPath)
  if (!ok) {
    stop("Failed to move staged SQLite file into ", dbPath, call. = FALSE)
  }
  promoted <- TRUE
  unlink(paste0(dbPath, c("-journal", "-wal", "-shm")), force = TRUE)
  normalizePath(dbPath, mustWork = TRUE)
}

#' Generate a synthetic OMOP CDM v5.4/v5.5 database in-process
#'
#' Calls the embedded native Rust engine directly via `extendr` and optionally
#' materializes the Parquet output into a HADES- and `CDMConnector`-ready
#' DuckDB or SQLite file.
#'
#' @param outDir Directory for generated Parquet tables (defaults to a temp directory).
#' @param n Number of patients to simulate (ignored when `configPath` is supplied).
#' @param site Built-in site preset: `"gp"`, `"claims"`, `"ehr"`, or `"linked"`.
#' @param cdmVersion Target OMOP CDM version: `"5.4"` or `"5.5"`.
#' @param dgpVersion Data generating process reproducibility version (`1`, `2`, or `3`).
#' @param seed Deterministic 64-bit master seed (numeric up to `2^53 - 1`, `bit64::integer64`,
#'   or non-negative base-10 digit string up to `2^64 - 1`).
#' @param calendarStart Study start date (`YYYY-MM-DD`).
#' @param calendarEnd Study end date (`YYYY-MM-DD`).
#' @param ageDist Age pyramid preset (`"general_adult"`, `"us_adult"`, `"us_commercial"`, `"eu_gp"`, `"elderly_medicare"`, `"all_ages"`).
#' @param personIdOffset Non-negative writer-only additive offset on emitted `person_id`s
#'   (numeric up to `2^53 - 1`, `bit64::integer64`, or base-10 digit string up to `2^63 - 1`).
#' @param allowInt64Keys Logical flag; when `TRUE`, allows emitted `person_id` and
#'   event primary keys to exceed signed 32-bit `INT32_MAX` (`2147483647`). Cannot be
#'   combined with `configPath` (set `allow_int64_keys` inside the JSON spec instead).
#' @param backgroundCloud Zipf background concept cloud size.
#' @param athenaDir Optional compiled Tier-1 Athena Parquet directory (cannot be combined
#'   with `configPath`; set `vocab.tier` and `vocab.path` inside the JSON spec instead).
#' @param oracle Whether to generate the isolated `oracle/` sidecar.
#' @param threads Optional Rayon worker thread count (automatically capped at 2 under
#'   `R CMD check` core limits).
#' @param configPath Optional path to a shareable `study.json` config file.
#' @param format Output format: `"duckdb"` (default), `"parquet"`, or `"sqlite"`.
#' @param dbPath Optional destination path for `.duckdb` or `.sqlite` file.
#' @param initAchillesTables Pre-create lowercase `achilles_*` tables for OHDSI results schemas.
#' @return An S3 `omopsim_dataset` object.
#' @examples
#' out <- tempfile("omopsim_gen_")
#' ds <- omopsimGenerate(outDir = out, n = 50L, site = "gp", seed = 42L, threads = 1L)
#' print(ds)
#' unlink(out, recursive = TRUE)
#' @export
omopsimGenerate <- function(
    outDir = NULL,
    n = 10000L,
    site = c("gp", "claims", "ehr", "linked"),
    cdmVersion = c("5.4", "5.5"),
    dgpVersion = 3L,
    seed = 42L,
    calendarStart = "2016-01-01",
    calendarEnd = "2024-12-31",
    ageDist = "general_adult",
    personIdOffset = 0L,
    allowInt64Keys = FALSE,
    backgroundCloud = 1500L,
    athenaDir = NULL,
    oracle = TRUE,
    threads = NULL,
    configPath = NULL,
    format = c("duckdb", "parquet", "sqlite"),
    dbPath = NULL,
    initAchillesTables = TRUE) {
  site <- match.arg(site)
  cdmVersion <- match.arg(cdmVersion)
  format <- match.arg(format)
  allowInt64Keys <- .validate_scalar_flag(allowInt64Keys, "allowInt64Keys")
  oracle <- .validate_scalar_flag(oracle, "oracle")
  initAchillesTables <- .validate_scalar_flag(initAchillesTables, "initAchillesTables")
  if (!is.null(dbPath)) {
    dbPath <- .validate_path_scalar(dbPath, "dbPath")
  }

  athena_norm <- NULL
  threads_int <- NULL
  if (!is.null(configPath)) {
    configPath <- .validate_path_scalar(configPath, "configPath")
    config_norm <- normalizePath(configPath, mustWork = TRUE)
    if (!is.null(athenaDir)) {
      stop("Cannot combine `configPath` with `athenaDir`; configure `vocab` inside the JSON spec.", call. = FALSE)
    }
    if (isTRUE(allowInt64Keys)) {
      stop("Cannot combine `configPath` with `allowInt64Keys = TRUE`; set `allow_int64_keys` inside the JSON spec.", call. = FALSE)
    }
  } else {
    n_str <- .format_uint64(n, "n", allow_zero = FALSE)
    dgp_str <- .format_uint64(dgpVersion, "dgpVersion", max_str = "4294967295", allow_zero = FALSE)
    seed_str <- .format_uint64(seed, "seed", max_str = "18446744073709551615", allow_zero = TRUE)
    offset_str <- .format_uint64(personIdOffset, "personIdOffset", max_str = "9223372036854775807", allow_zero = TRUE)
    bg_str <- .format_uint64(backgroundCloud, "backgroundCloud", allow_zero = TRUE)
    cal_start <- .validate_iso_date(calendarStart, "calendarStart")
    cal_end <- .validate_iso_date(calendarEnd, "calendarEnd")
    if (as.Date(cal_start) >= as.Date(cal_end)) {
      stop("`calendarStart` must precede `calendarEnd`.", call. = FALSE)
    }
    age_dist <- .validate_non_empty_scalar_chr(ageDist, "ageDist")
    if (!is.null(athenaDir)) {
      athenaDir <- .validate_path_scalar(athenaDir, "athenaDir")
      athena_norm <- normalizePath(athenaDir, mustWork = TRUE)
    }
  }
  if (!is.null(threads)) {
    threads_str <- .format_uint64(threads, "threads", max_str = "2147483647", allow_zero = FALSE)
    threads_int <- as.integer(threads_str)
  }

  auto_out_dir <- is.null(outDir)
  if (auto_out_dir) {
    outDir <- tempfile(pattern = "omopsimR_")
  } else {
    outDir <- .validate_path_scalar(outDir, "outDir")
  }
  succeeded <- FALSE
  if (auto_out_dir) {
    on.exit(if (!succeeded) unlink(outDir, recursive = TRUE, force = TRUE), add = TRUE)
  }

  dir.create(outDir, recursive = TRUE, showWarnings = FALSE)
  pqDir <- file.path(outDir, "parquet")

  meta_json <- if (!is.null(configPath)) {
    rust_generate_from_config(
      config_path = config_norm,
      out_dir = pqDir,
      write_oracle = isTRUE(oracle),
      threads = threads_int
    )
  } else {
    rust_generate_from_preset(
      out_dir = pqDir,
      n_str = n_str,
      site = site,
      cdm_version = cdmVersion,
      dgp_version_str = dgp_str,
      seed_str = seed_str,
      cal_start = cal_start,
      cal_end = cal_end,
      age_dist = age_dist,
      person_id_offset_str = offset_str,
      bg_cloud_str = bg_str,
      athena_dir = athena_norm,
      write_oracle = isTRUE(oracle),
      allow_int64_keys = isTRUE(allowInt64Keys),
      threads = threads_int
    )
  }
  meta <- jsonlite::fromJSON(meta_json, simplifyVector = TRUE)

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

  res <- structure(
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
  succeeded <- TRUE
  res
}

#' Print an `omopsim_dataset` summary
#'
#' @param x An `omopsim_dataset` object returned by [omopsimGenerate()].
#' @param ... Additional arguments (ignored).
#' @return Invisibly returns `x`.
#' @examples
#' out <- tempfile("omopsim_pr_")
#' ds <- omopsimGenerate(outDir = out, n = 25L, format = "parquet", threads = 1L)
#' print(ds)
#' unlink(out, recursive = TRUE)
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
