.OMOP_ORACLE_TABLES <- c(
  "oracle_metadata",
  "oracle_person",
  "oracle_disease_onset",
  "oracle_treatment",
  "oracle_coded_event"
)

.validate_sql_ident <- function(name, label = "identifier") {
  if (!is.character(name) || length(name) != 1L || is.na(name) || !grepl("^[A-Za-z_][A-Za-z0-9_]*$", name)) {
    stop(sprintf("Invalid SQL identifier for %s: %s", label, paste(deparse(name), collapse = "")), call. = FALSE)
  }
  name
}

.quote_schema_table <- function(con, schema, table) {
  .validate_sql_ident(schema, "schema")
  .validate_sql_ident(table, "table")
  paste0(as.character(DBI::dbQuoteIdentifier(con, schema)), ".", as.character(DBI::dbQuoteIdentifier(con, table)))
}

.sql_quote_path <- function(path) {
  p <- normalizePath(path, winslash = "/", mustWork = FALSE)
  paste0("'", gsub("'", "''", p, fixed = TRUE), "'")
}

#' Materialize an `omopsim` Parquet directory into a DuckDB database
#'
#' Loads OMOP CDM v5.4/v5.5 Parquet tables from `cdm/` into `cdmSchema` (default
#' `"main"`), initializes a writable `resultsSchema` (`cohort` and
#' `cohort_definition`), and loads `oracle/*.parquet` tables into an isolated
#' `oracleSchema` (default `"oracle"`).
#'
#' @param parquetDir Root directory containing `cdm/` (and optional `oracle/`).
#' @param dbPath Destination `.duckdb` file path.
#' @param materialize If `TRUE`, materialize tables inside DuckDB; if `FALSE`, create views.
#' @param includeOracle If `TRUE` and `oracle/` exists, load into isolated `oracleSchema`.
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
    overwrite = TRUE,
    cdmSchema = "main",
    resultsSchema = "results",
    oracleSchema = "oracle") {
  parquetDir <- .validate_path_scalar(parquetDir, "parquetDir")
  dbPath <- .validate_path_scalar(dbPath, "dbPath")
  materialize <- .validate_scalar_flag(materialize, "materialize")
  includeOracle <- .validate_scalar_flag(includeOracle, "includeOracle")
  overwrite <- .validate_scalar_flag(overwrite, "overwrite")

  .validate_sql_ident(cdmSchema, "cdmSchema")
  .validate_sql_ident(resultsSchema, "resultsSchema")
  .validate_sql_ident(oracleSchema, "oracleSchema")
  if (tolower(cdmSchema) == tolower(oracleSchema) || tolower(resultsSchema) == tolower(oracleSchema)) {
    stop("`oracleSchema` must be distinct from `cdmSchema` and `resultsSchema`.", call. = FALSE)
  }

  cdmDir <- file.path(parquetDir, "cdm")
  if (!dir.exists(cdmDir)) stop("Expected cdm/ directory under ", parquetDir, call. = FALSE)
  if (dir.exists(dbPath)) stop("DuckDB target path is a directory: ", dbPath, call. = FALSE)
  if (file.exists(dbPath) && !overwrite) {
    stop("DuckDB path already exists and overwrite = FALSE: ", dbPath, call. = FALSE)
  }

  cdmTables <- sub("\\.parquet$", "", sort(list.files(cdmDir, pattern = "\\.parquet$")))
  if (length(cdmTables) == 0L) stop("No .parquet tables found in ", cdmDir, call. = FALSE)
  for (tbl in cdmTables) .validate_sql_ident(tbl, "table")

  oracleDir <- file.path(parquetDir, "oracle")
  orcTables <- if (includeOracle && dir.exists(oracleDir)) {
    .OMOP_ORACLE_TABLES[file.exists(file.path(oracleDir, paste0(.OMOP_ORACLE_TABLES, ".parquet")))]
  } else {
    character(0)
  }

  dir.create(dirname(dbPath), recursive = TRUE, showWarnings = FALSE)
  sidecars <- c(dbPath, paste0(dbPath, ".wal"), paste0(dbPath, ".tmp"))
  unlink(sidecars, force = TRUE)

  con <- NULL
  succeeded <- FALSE
  on.exit({
    if (!is.null(con) && DBI::dbIsValid(con)) {
      try(DBI::dbDisconnect(con, shutdown = TRUE), silent = TRUE)
    }
    if (!succeeded) unlink(sidecars, force = TRUE)
  }, add = TRUE)

  con <- .duckdb_connect(dbdir = dbPath)
  kind <- if (materialize) "TABLE" else "VIEW"

  if (tolower(cdmSchema) != "main") {
    DBI::dbExecute(con, paste("CREATE SCHEMA IF NOT EXISTS", DBI::dbQuoteIdentifier(con, cdmSchema)))
  }
  for (tbl in cdmTables) {
    DBI::dbExecute(con, sprintf(
      "CREATE %s %s AS SELECT * FROM read_parquet(%s)",
      kind, .quote_schema_table(con, cdmSchema, tbl),
      .sql_quote_path(file.path(cdmDir, paste0(tbl, ".parquet")))
    ))
  }

  if (tolower(resultsSchema) != "main") {
    DBI::dbExecute(con, paste("CREATE SCHEMA IF NOT EXISTS", DBI::dbQuoteIdentifier(con, resultsSchema)))
  }
  if (tolower(resultsSchema) != tolower(cdmSchema)) {
    for (tbl in c("cohort", "cohort_definition")) {
      f <- file.path(cdmDir, paste0(tbl, ".parquet"))
      if (file.exists(f)) {
        DBI::dbExecute(con, sprintf(
          "CREATE TABLE %s AS SELECT * FROM read_parquet(%s)",
          .quote_schema_table(con, resultsSchema, tbl), .sql_quote_path(f)
        ))
      }
    }
  }

  if (length(orcTables) > 0L) {
    DBI::dbExecute(con, paste("CREATE SCHEMA IF NOT EXISTS", DBI::dbQuoteIdentifier(con, oracleSchema)))
    for (tbl in orcTables) {
      DBI::dbExecute(con, sprintf(
        "CREATE %s %s AS SELECT * FROM read_parquet(%s)",
        kind, .quote_schema_table(con, oracleSchema, tbl),
        .sql_quote_path(file.path(oracleDir, paste0(tbl, ".parquet")))
      ))
    }
  }

  DBI::dbDisconnect(con, shutdown = TRUE)
  succeeded <- TRUE
  normalizePath(dbPath, mustWork = TRUE)
}

.DRUG_ALIAS_MAP <- c(
  lisinopril = 1308216L, acei = 1308216L,
  losartan = 1367500L, arb = 1367500L,
  amlodipine = 1332418L, ccb = 1332418L,
  hydrochlorothiazide = 974166L, hctz = 974166L, thz = 974166L,
  metformin = 1503297L, glipizide = 1560171L, su = 1560171L,
  empagliflozin = 45774751L, sglt2i = 45774751L,
  sitagliptin = 1580747L, dpp4i = 1580747L,
  semaglutide = 793143L, glp1ra = 793143L,
  atorvastatin = 1545958L, statin = 1545958L,
  metoprolol = 1307046L, furosemide = 956874L, aspirin = 1112807L,
  warfarin = 1310149L, apixaban = 43013024L, rivaroxaban = 40241331L,
  celecoxib = 1118084L, diclofenac = 1124300L, naproxen = 1115008L,
  ibuprofen = 1177480L, omeprazole = 923645L, ppi = 923645L,
  sertraline = 739138L, fluoxetine = 755695L, citalopram = 797617L,
  venlafaxine = 743670L, albuterol = 1154343L, tiotropium = 1106776L,
  prednisone = 1551099L, amoxicillin = 1713332L, azithromycin = 1734104L,
  donepezil = 715997L, memantine = 701322L
)

.OUTCOME_ALIAS_MAP <- c(
  death = 0L, all_cause_death = 0L, mortality = 0L,
  ami = 312327L, mi = 312327L, acute_myocardial_infarction = 312327L,
  chf = 316139L, hf = 316139L, heart_failure = 316139L,
  stroke = 443454L, ischemic_stroke = 443454L,
  ckd = 46271022L, chronic_kidney_disease = 46271022L,
  gibleed = 192671L, gi_bleed = 192671L, gi_hemorrhage = 192671L,
  pneumonia = 255848L, dementia = 4182210L, nausea = 31967L,
  hypokalemia = 437833L, hyponatremia = 435515L, hyperkalemia = 434610L,
  cough = 254761L, angioedema = 432791L, aki = 197320L,
  acute_kidney_injury = 197320L, gout = 440674L, hypotension = 317002L,
  syncope = 4206148L
)

.resolve_alias_cid <- function(val, alias_map, field_name, allow_zero = FALSE) {
  if (is.numeric(val) && length(val) == 1L && is.finite(val) && val == floor(val)) {
    iv <- as.integer(val)
    if (iv > 0L || (allow_zero && iv == 0L)) return(iv)
  }
  if (is.character(val) && length(val) == 1L && !is.na(val) && nzchar(trimws(val))) {
    k <- tolower(trimws(val))
    if (k %in% names(alias_map)) return(unname(alias_map[[k]]))
    if (grepl("^[0-9]+$", k)) {
      iv <- as.integer(k)
      if (!is.na(iv) && (iv > 0L || (allow_zero && iv == 0L))) return(iv)
    }
  }
  stop(sprintf("Unknown or invalid `%s` in `effects`: %s", field_name, as.character(val)), call. = FALSE)
}

.normalize_effects_json <- function(effects) {
  if (is.null(effects)) return(NULL)
  items <- if (is.data.frame(effects)) {
    if (nrow(effects) == 0L) return(NULL)
    lapply(seq_len(nrow(effects)), function(i) as.list(effects[i, , drop = FALSE]))
  } else if (is.list(effects)) {
    if (length(effects) == 0L) return(NULL)
    effects
  } else {
    stop("`effects` must be NULL, a data.frame, or a list of named effect lists.", call. = FALSE)
  }
  out <- vector("list", length(items))
  for (i in seq_along(items)) {
    e <- items[[i]]
    if (!is.list(e)) stop("Each entry in `effects` must be a named list.", call. = FALSE)
    raw_drug <- if (!is.null(e$ingredient_concept_id)) e$ingredient_concept_id else e$drug
    raw_out <- if (!is.null(e$outcome_concept_id)) e$outcome_concept_id else e$outcome
    ing_cid <- .resolve_alias_cid(raw_drug, .DRUG_ALIAS_MAP, "drug", allow_zero = FALSE)
    out_cid <- .resolve_alias_cid(raw_out, .OUTCOME_ALIAS_MAP, "outcome", allow_zero = TRUE)
    has_hr <- !is.null(e$hr) && !is.na(e$hr)
    has_lhr <- !is.null(e$log_hr) && !is.na(e$log_hr)
    if (has_hr == has_lhr) {
      stop("Each `effects` entry must provide exactly one of `hr` or `log_hr`.", call. = FALSE)
    }
    lhr <- if (has_hr) {
      hr_v <- as.numeric(e$hr)
      if (!is.finite(hr_v) || hr_v <= 0) stop("`hr` in `effects` must be finite and > 0.", call. = FALSE)
      log(hr_v)
    } else {
      as.numeric(e$log_hr)
    }
    entry <- list(
      ingredient_concept_id = ing_cid,
      outcome_concept_id = out_cid,
      log_hr = lhr
    )
    if (!is.null(e$baseline_annual_rate) && !is.na(e$baseline_annual_rate)) {
      entry$baseline_annual_rate <- as.numeric(e$baseline_annual_rate)
    }
    out[[i]] <- entry
  }
  jsonlite::toJSON(out, auto_unbox = TRUE, digits = NA)
}

#' Generate a synthetic OMOP CDM v5.4/v5.5 database in-process
#'
#' Calls the embedded native Rust engine directly via `extendr` and optionally
#' materializes the Parquet output into a DuckDB database.
#'
#' @param outDir Directory for generated Parquet tables (defaults to a temp directory).
#' @param n Number of patients to simulate (ignored when `configPath` is supplied).
#' @param site Built-in site preset: `"gp"`, `"claims"`, `"ehr"`, or `"linked"`.
#' @param cdmVersion Target OMOP CDM version: `"5.4"` or `"5.5"`.
#' @param seed Deterministic 64-bit master seed (numeric up to `2^53 - 1`, `integer64`,
#'   or non-negative base-10 digit string up to `2^64 - 1`).
#' @param calendarStart Study start date (`YYYY-MM-DD`).
#' @param calendarEnd Study end date (`YYYY-MM-DD`).
#' @param ageDist Age pyramid preset (`"general_adult"`, `"us_adult"`, `"us_commercial"`,
#'   `"eu_gp"`, `"elderly_medicare"`, `"all_ages"`).
#' @param personIdOffset Non-negative additive offset on emitted `person_id`s
#'   (numeric up to `2^53 - 1`, `integer64`, or base-10 digit string up to `2^63 - 1`).
#' @param allowInt64Keys Logical flag; when `TRUE`, allows emitted `person_id` and
#'   event primary keys to exceed `2147483647`. Cannot be combined with `configPath`.
#' @param backgroundCloud Zipf background concept cloud size.
#' @param athenaDir Optional compiled Tier-1 Athena Parquet directory (cannot be combined
#'   with `configPath`).
#' @param oracle Whether to generate the isolated `oracle/` sidecar.
#' @param threads Optional Rayon worker thread count (automatically capped at 2 under
#'   `R CMD check` core limits).
#' @param configPath Optional path to a canonical `study.json` config file.
#' @param format Output format: `"duckdb"` (default) or `"parquet"`.
#' @param dbPath Optional destination path for the `.duckdb` file.
#' @param effects Optional declarative drug-to-outcome causal effects (`data.frame` or list of
#'   lists with `drug`/`ingredient_concept_id`, `outcome`/`outcome_concept_id`, `hr`/`log_hr`,
#'   and optional `baseline_annual_rate`). Cannot be combined with `configPath`.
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
    format = c("duckdb", "parquet"),
    dbPath = NULL,
    effects = NULL) {
  site <- match.arg(site)
  cdmVersion <- match.arg(cdmVersion)
  format <- match.arg(format)
  allowInt64Keys <- .validate_scalar_flag(allowInt64Keys, "allowInt64Keys")
  oracle <- .validate_scalar_flag(oracle, "oracle")
  if (!is.null(dbPath)) dbPath <- .validate_path_scalar(dbPath, "dbPath")
  threads_int <- if (!is.null(threads)) .as_pos_int(threads, "threads") else NULL
  effects_json <- .normalize_effects_json(effects)

  if (!is.null(configPath)) {
    config_norm <- normalizePath(.validate_path_scalar(configPath, "configPath"), mustWork = TRUE)
    if (!is.null(athenaDir)) {
      stop("Cannot combine `configPath` with `athenaDir`; configure `vocab` inside the JSON spec.", call. = FALSE)
    }
    if (allowInt64Keys) {
      stop("Cannot combine `configPath` with `allowInt64Keys = TRUE`; set `allow_int64_keys` inside the JSON spec.", call. = FALSE)
    }
    if (!is.null(effects_json)) {
      stop("Cannot combine `configPath` with `effects`; configure `clinical.effects` inside the JSON spec.", call. = FALSE)
    }
  } else {
    n_int <- .as_pos_int(n, "n")
    seed_str <- .as_int64_str(seed, "seed")
    offset_str <- .as_int64_str(personIdOffset, "personIdOffset")
    bg_int <- .as_pos_int(backgroundCloud, "backgroundCloud", allow_zero = TRUE)
    cal_start <- .validate_non_empty_scalar_chr(calendarStart, "calendarStart")
    cal_end <- .validate_non_empty_scalar_chr(calendarEnd, "calendarEnd")
    age_dist <- .validate_non_empty_scalar_chr(ageDist, "ageDist")
    athena_norm <- if (!is.null(athenaDir)) {
      normalizePath(.validate_path_scalar(athenaDir, "athenaDir"), mustWork = TRUE)
    } else {
      NULL
    }
  }

  auto_out_dir <- is.null(outDir)
  outDir <- if (auto_out_dir) tempfile(pattern = "omopsimR_") else .validate_path_scalar(outDir, "outDir")
  succeeded <- FALSE
  if (auto_out_dir) {
    on.exit(if (!succeeded) unlink(outDir, recursive = TRUE, force = TRUE), add = TRUE)
  }

  dir.create(outDir, recursive = TRUE, showWarnings = FALSE)
  pqDir <- file.path(outDir, "parquet")

  meta <- if (!is.null(configPath)) {
    rust_generate_from_config(config_path = config_norm, out_dir = pqDir, write_oracle = oracle, threads = threads_int)
  } else {
    rust_generate_from_preset(
      out_dir = pqDir, n = n_int, site = site, cdm_version = cdmVersion,
      seed_str = seed_str, cal_start = cal_start, cal_end = cal_end, age_dist = age_dist,
      person_id_offset_str = offset_str, bg_cloud = bg_int, athena_dir = athena_norm,
      write_oracle = oracle, allow_int64_keys = allowInt64Keys, threads = threads_int,
      effects_json = effects_json
    )
  }

  resolvedDb <- if (format == "duckdb") {
    if (is.null(dbPath)) dbPath <- file.path(outDir, "omopsim.duckdb")
    omopsimLoadParquetToDuckdb(pqDir, dbPath, materialize = TRUE, includeOracle = oracle, overwrite = TRUE)
  } else {
    NULL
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
      cdm_schema = "main",
      results_schema = "results",
      oracle_schema = if (oracle) "oracle" else NULL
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
    x$cdm_version, x$dgp_version,
    format(x$persons, big.mark = ","), format(x$total_clinical_rows, big.mark = ","), x$format
  ))
  if (!is.null(x$db_path)) cat("  db_path:    ", x$db_path, "\n", sep = "")
  cat("  parquet:    ", x$parquet_dir, "\n", sep = "")
  cat("  spec_sha256:", substr(x$spec_sha256, 1, 16), "...\n", sep = " ")
  invisible(x)
}
