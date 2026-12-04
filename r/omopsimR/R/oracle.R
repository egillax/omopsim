.resolve_oracle_dir <- function(x) {
  candidates <- if (inherits(x, "omopsim_dataset")) {
    c(file.path(x$parquet_dir, "oracle"), file.path(x$out_dir, "oracle"), file.path(x$out_dir, "parquet", "oracle"))
  } else if (is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x)) {
    c(x, file.path(x, "oracle"), file.path(x, "parquet", "oracle"))
  } else {
    stop("Expected an `omopsim_dataset` or a path to an `oracle/` directory or dataset root.", call. = FALSE)
  }
  for (cand in unique(candidates[nzchar(candidates)])) {
    if (dir.exists(cand) && file.exists(file.path(cand, "oracle_metadata.parquet"))) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }
  stop("Could not locate `oracle_metadata.parquet` under the supplied dataset/path.", call. = FALSE)
}

.validate_outcome <- function(outcome) {
  if (is.character(outcome) && length(outcome) == 1L && !is.na(outcome) && nzchar(trimws(outcome))) {
    return(trimws(outcome))
  }
  if ((is.numeric(outcome) || inherits(outcome, "integer64")) && length(outcome) == 1L && !is.na(outcome)) {
    s <- .as_int64_str(outcome, "outcome")
    if (s != "0") return(s)
  }
  stop("`outcome` must be a non-empty character string or positive integer concept_id.", call. = FALSE)
}

.format_cohort_input <- function(cohort) {
  if (!is.data.frame(cohort)) {
    stop("`cohort` must be a data.frame with `person_id`/`subject_id` and `cohort_start_date`/`index_date`.", call. = FALSE)
  }
  cols <- tolower(names(cohort))
  pid_pos <- match(c("person_id", "subject_id"), cols, nomatch = 0L)
  pid_pos <- pid_pos[pid_pos > 0L]
  if (length(pid_pos) == 0L) stop("`cohort` must contain a `person_id` or `subject_id` column.", call. = FALSE)
  date_pos <- match(c("cohort_start_date", "index_date"), cols, nomatch = 0L)
  date_pos <- date_pos[date_pos > 0L]
  if (length(date_pos) == 0L) stop("`cohort` must contain a `cohort_start_date` or `index_date` column.", call. = FALSE)

  raw_pid <- cohort[[pid_pos[1L]]]
  raw_date <- cohort[[date_pos[1L]]]
  if (is.factor(raw_pid)) raw_pid <- as.character(raw_pid)

  if (nrow(cohort) == 0L) {
    return(list(raw_pid = raw_pid, pid_str = character(0), dates = as.Date(character(0)), start_days = integer(0)))
  }
  if (anyNA(raw_pid)) stop("`cohort` person_id/subject_id column cannot contain NA values.", call. = FALSE)
  if (anyNA(raw_date)) stop("`cohort` cohort_start_date/index_date column cannot contain NA values.", call. = FALSE)

  pid_str <- if (inherits(raw_pid, "integer64") || is.integer(raw_pid)) {
    as.character(raw_pid)
  } else if (is.numeric(raw_pid)) {
    if (any(!is.finite(raw_pid)) || any(raw_pid != floor(raw_pid))) {
      stop("`cohort` person_id/subject_id column must contain integer values.", call. = FALSE)
    }
    if (any(abs(raw_pid) > 9007199254740991)) {
      stop("`cohort` numeric person_id values exceed exact IEEE-754 double precision (2^53 - 1); pass character strings instead.", call. = FALSE)
    }
    sprintf("%.0f", raw_pid)
  } else if (is.character(raw_pid)) {
    trimws(raw_pid)
  } else {
    stop("`cohort` person_id/subject_id column must be integer, numeric, integer64, or character.", call. = FALSE)
  }

  dates <- if (inherits(raw_date, "Date")) {
    raw_date
  } else if (inherits(raw_date, "POSIXt")) {
    as.Date(format(raw_date, "%Y-%m-%d"))
  } else if (is.character(raw_date) || is.factor(raw_date)) {
    d_chr <- trimws(as.character(raw_date))
    parsed <- as.Date(d_chr, format = "%Y-%m-%d")
    if (anyNA(parsed) || any(format(parsed, "%Y-%m-%d") != d_chr)) {
      stop("`cohort` date character values must be valid ISO 'YYYY-MM-DD' dates.", call. = FALSE)
    }
    parsed
  } else {
    stop("`cohort` date column must be Date, POSIXt, or ISO 'YYYY-MM-DD' character.", call. = FALSE)
  }

  list(raw_pid = raw_pid, pid_str = pid_str, dates = dates, start_days = as.integer(dates))
}

.read_oracle_table <- function(con, src_sql, tbl) {
  sql <- if (identical(tbl, "oracle_metadata")) {
    sprintf("SELECT * REPLACE (CAST(seed AS VARCHAR) AS seed) FROM %s", src_sql)
  } else {
    sprintf("SELECT * FROM %s", src_sql)
  }
  DBI::dbGetQuery(con, sql)
}

.quote_duckdb_catalog <- function(catalog) {
  paste0('"', gsub('"', '""', catalog, fixed = TRUE), '"')
}

#' Evaluate exact forward-conditioned analytical oracle risk in-process
#'
#' Evaluates cause-specific cumulative incidence (`true_risk`), Monte Carlo
#' standard error (`true_risk_se`), event-free survival (`true_survival`),
#' competing mortality risk (`true_competing_death_risk`), and annual hazard
#' (`true_annual_hazard`) conditioned strictly on history `<= cohort_start_date`
#' directly in-process via the embedded native Rust engine.
#'
#' @param x An `omopsim_dataset` returned by [omopsimGenerate()], or a path to an
#'   `oracle/` directory or dataset root.
#' @param cohort A `data.frame` containing `person_id` (or `subject_id`) and
#'   `cohort_start_date` (or `index_date`) as `Date`, `POSIXt`, or ISO `YYYY-MM-DD` strings.
#' @param outcome Target outcome name or standard OMOP `concept_id`.
#' @param horizonDays Positive numeric forward prediction horizon in days (default `365`).
#' @param intervention `"observed"` (default) or a sustained counterfactual intervention.
#' @param peerIntervention Optional peer intervention string used to disambiguate `"none"`.
#' @param threads Optional Rayon worker thread count (capped at 2 under `R CMD check`).
#' @return A `data.frame` with columns `person_id`, `cohort_start_date` (`Date`),
#'   `true_risk`, `true_risk_se`, `true_survival`, `true_competing_death_risk`,
#'   and `true_annual_hazard`.
#' @examples
#' out <- tempfile("omopsim_risk_")
#' ds <- omopsimGenerate(outDir = out, n = 50L, format = "parquet", threads = 1L)
#' cohort <- data.frame(person_id = 1:5, cohort_start_date = as.Date("2018-01-01"))
#' risk <- omopsimEvaluateOracleRisk(ds, cohort, outcome = "gi_bleed", horizonDays = 365, threads = 1L)
#' head(risk)
#' unlink(out, recursive = TRUE)
#' @export
omopsimEvaluateOracleRisk <- function(
    x,
    cohort,
    outcome,
    horizonDays = 365,
    intervention = "observed",
    peerIntervention = NULL,
    threads = NULL) {
  oracle_dir <- .resolve_oracle_dir(x)
  formatted <- .format_cohort_input(cohort)
  outcome_str <- .validate_outcome(outcome)
  if (!is.numeric(horizonDays) || length(horizonDays) != 1L || !is.finite(horizonDays) || horizonDays <= 0) {
    stop("`horizonDays` must be a finite positive numeric scalar.", call. = FALSE)
  }
  intervention_str <- .validate_non_empty_scalar_chr(intervention, "intervention")
  peer_str <- if (!is.null(peerIntervention)) .validate_non_empty_scalar_chr(peerIntervention, "peerIntervention") else NULL
  threads_int <- if (!is.null(threads)) .as_pos_int(threads, "threads") else NULL

  raw <- rust_evaluate_oracle_risk(
    oracle_dir = oracle_dir, person_ids = formatted$pid_str, start_days = formatted$start_days,
    outcome = outcome_str, horizon_days = as.numeric(horizonDays),
    intervention = intervention_str, peer_intervention = peer_str, threads = threads_int
  )
  data.frame(
    person_id = formatted$raw_pid,
    cohort_start_date = formatted$dates,
    true_risk = as.numeric(raw$true_risk),
    true_risk_se = as.numeric(raw$true_risk_se),
    true_survival = as.numeric(raw$true_survival),
    true_competing_death_risk = as.numeric(raw$true_competing_death_risk),
    true_annual_hazard = as.numeric(raw$true_annual_hazard),
    stringsAsFactors = FALSE
  )
}

#' Evaluate exact closed-form structural hazard ratio (`true_hr`) in-process
#'
#' Returns the exact constant structural hazard ratio comparing sustained
#' intervention `treat1` versus `treat0` for `outcome`.
#'
#' @param x An `omopsim_dataset` returned by [omopsimGenerate()], or a path to an
#'   `oracle/` directory or dataset root.
#' @param outcome Target outcome name or standard OMOP `concept_id`.
#' @param treat1 Target intervention string (e.g., `"celecoxib"`, `"doac"`).
#' @param treat0 Comparator intervention string (e.g., `"non_selective_nsaid"`, `"warfarin"`).
#' @return Numeric scalar structural hazard ratio.
#' @examples
#' out <- tempfile("omopsim_hr_")
#' ds <- omopsimGenerate(outDir = out, n = 50L, format = "parquet", threads = 1L)
#' omopsimTrueHr(ds, outcome = "gi_bleed", treat1 = "celecoxib", treat0 = "non_selective_nsaid")
#' unlink(out, recursive = TRUE)
#' @export
omopsimTrueHr <- function(x, outcome, treat1, treat0) {
  rust_true_hr(
    oracle_dir = .resolve_oracle_dir(x),
    outcome = .validate_outcome(outcome),
    treat_1 = .validate_non_empty_scalar_chr(treat1, "treat1"),
    treat_0 = .validate_non_empty_scalar_chr(treat0, "treat0")
  )
}

#' Evaluate cohort marginal causal effects in-process via native Rust
#'
#' Computes counterfactual cohort-level marginal risk difference (`marginal_rd`),
#' risk ratio (`marginal_rr`), restricted mean survival time difference (`rmst_diff`),
#' and pseudo-true marginal Cox hazard ratio directly in-process via `extendr`.
#'
#' @param x An `omopsim_dataset` returned by [omopsimGenerate()], or a path to an
#'   `oracle/` directory or dataset root.
#' @param cohort A `data.frame` containing `person_id`/`subject_id` and
#'   `cohort_start_date`/`index_date`.
#' @param outcome Target outcome name or standard OMOP `concept_id`.
#' @param treat1 Target intervention string (e.g., `"celecoxib"`).
#' @param treat0 Comparator intervention string (e.g., `"non_selective_nsaid"`).
#' @param horizonDays Positive numeric forward horizon in days (default `365`).
#' @param threads Optional Rayon worker thread count (capped at 2 under `R CMD check`).
#' @return Named list of marginal causal effect summaries.
#' @examples
#' out <- tempfile("omopsim_me_")
#' ds <- omopsimGenerate(outDir = out, n = 50L, format = "parquet", threads = 1L)
#' cohort <- data.frame(person_id = 1:20, cohort_start_date = as.Date("2018-01-01"))
#' me <- omopsimMarginalEffect(
#'   ds, cohort, outcome = "gi_bleed",
#'   treat1 = "celecoxib", treat0 = "non_selective_nsaid",
#'   horizonDays = 365, threads = 1L
#' )
#' me$marginal_rd
#' unlink(out, recursive = TRUE)
#' @export
omopsimMarginalEffect <- function(x, cohort, outcome, treat1, treat0, horizonDays = 365, threads = NULL) {
  oracle_dir <- .resolve_oracle_dir(x)
  formatted <- .format_cohort_input(cohort)
  outcome_str <- .validate_outcome(outcome)
  if (!is.numeric(horizonDays) || length(horizonDays) != 1L || !is.finite(horizonDays) || horizonDays <= 0) {
    stop("`horizonDays` must be a finite positive numeric scalar.", call. = FALSE)
  }
  rust_marginal_effect(
    oracle_dir = oracle_dir,
    person_ids = formatted$pid_str,
    start_days = formatted$start_days,
    outcome = outcome_str,
    treat_1 = .validate_non_empty_scalar_chr(treat1, "treat1"),
    treat_0 = .validate_non_empty_scalar_chr(treat0, "treat0"),
    horizon_days = as.numeric(horizonDays),
    threads = if (!is.null(threads)) .as_pos_int(threads, "threads") else NULL
  )
}

#' Read isolated `oracle.*` ground-truth tables from an `omopsim` dataset, directory, or DuckDB file
#'
#' Reads `oracle_metadata` (with `seed` cast to character to preserve full 64-bit
#' precision), `oracle_person`, `oracle_disease_onset`, `oracle_treatment`, and
#' `oracle_coded_event` from a Parquet `oracle/` directory or DuckDB `oracle` schema.
#'
#' @param x An `omopsim_dataset`, Parquet root/`oracle/` directory, or `.duckdb` file path.
#' @return Named list of data.frames.
#' @examples
#' out <- tempfile("omopsim_orc_")
#' ds <- omopsimGenerate(outDir = out, n = 50L, format = "parquet", threads = 1L)
#' orc <- omopsimOracleTables(ds)
#' names(orc)
#' unlink(out, recursive = TRUE)
#' @export
omopsimOracleTables <- function(x) {
  read_dir <- function(d) {
    present <- .OMOP_ORACLE_TABLES[file.exists(file.path(d, paste0(.OMOP_ORACLE_TABLES, ".parquet")))]
    if (length(present) == 0L) return(NULL)
    con <- .duckdb_connect()
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
    out <- list()
    for (tbl in present) {
      out[[tbl]] <- .read_oracle_table(con, sprintf("read_parquet(%s)", .sql_quote_path(file.path(d, paste0(tbl, ".parquet")))), tbl)
    }
    out
  }

  if (inherits(x, "omopsim_dataset")) {
    for (d in unique(c(file.path(x$parquet_dir, "oracle"), file.path(x$out_dir, "oracle")))) {
      if (dir.exists(d)) {
        res <- read_dir(d)
        if (!is.null(res)) return(res)
      }
    }
    if (!is.null(x$db_path) && file.exists(x$db_path)) {
      x <- x$db_path
    } else {
      stop("No oracle tables found in this omopsim_dataset.", call. = FALSE)
    }
  }

  if (is.character(x) && length(x) == 1L && !is.na(x) && dir.exists(x)) {
    for (d in unique(c(file.path(x, "oracle"), file.path(x, "parquet", "oracle"), x))) {
      if (dir.exists(d)) {
        res <- read_dir(d)
        if (!is.null(res)) return(res)
      }
    }
    stop("No oracle tables found under directory: ", x, call. = FALSE)
  }

  if (is.character(x) && length(x) == 1L && !is.na(x) && file.exists(x)) {
    con <- .duckdb_connect(dbdir = x, read_only = TRUE)
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE), add = TRUE)
    existing <- DBI::dbGetQuery(
      con, "SELECT table_name FROM information_schema.tables WHERE table_schema = 'oracle'"
    )$table_name
    found <- intersect(.OMOP_ORACLE_TABLES, existing)
    if (length(found) == 0L) stop("No oracle tables found in DuckDB database: ", x, call. = FALSE)
    out <- list()
    for (tbl in found) {
      out[[tbl]] <- .read_oracle_table(con, .quote_schema_table(con, "oracle", tbl), tbl)
    }
    return(out)
  }
  stop("Expected an `omopsim_dataset`, Parquet/oracle directory, or `.duckdb` file.", call. = FALSE)
}

#' Build HADES-ready `DatabaseConnector` connection details for an `omopsim` DuckDB database
#'
#' Automatically quotes DuckDB's catalog-qualified schemas (`"<catalog>".main` and
#' `"<catalog>".results`) so filenames with hyphens, spaces, or SQL keywords work cleanly.
#'
#' @param x An `omopsim_dataset` returned by [omopsimGenerate()], or path to a `.duckdb` file.
#' @param qualifyCatalog If `TRUE` (default), return `"<catalog>".main` / `"<catalog>".results`
#'   in `qualifiedCdmDatabaseSchema` and `qualifiedResultsDatabaseSchema`.
#' @return Named list containing `connectionDetails` plus schema identifiers.
#' @examples
#' if (requireNamespace("DatabaseConnector", quietly = TRUE)) {
#'   out <- tempfile("omopsim_dc_")
#'   ds <- omopsimGenerate(outDir = out, n = 50L, threads = 1L)
#'   hades <- omopsimConnectionDetails(ds)
#'   hades$qualifiedCdmDatabaseSchema
#'   unlink(out, recursive = TRUE)
#' }
#' @export
omopsimConnectionDetails <- function(x, qualifyCatalog = TRUE) {
  if (!requireNamespace("DatabaseConnector", quietly = TRUE)) {
    stop("Package `DatabaseConnector` is required for omopsimConnectionDetails().", call. = FALSE)
  }
  qualifyCatalog <- .validate_scalar_flag(qualifyCatalog, "qualifyCatalog")
  db_path <- if (inherits(x, "omopsim_dataset")) {
    if (is.null(x$db_path)) {
      stop("`omopsim_dataset` has format = 'parquet'; materialize to DuckDB first.", call. = FALSE)
    }
    x$db_path
  } else if (is.character(x) && length(x) == 1L && !is.na(x) && file.exists(x) && !dir.exists(x)) {
    normalizePath(x, mustWork = TRUE)
  } else {
    stop("Expected an `omopsim_dataset` object or path to a `.duckdb` file.", call. = FALSE)
  }

  cd <- DatabaseConnector::createConnectionDetails(dbms = "duckdb", server = db_path)
  qual_cdm <- "main"
  qual_res <- "results"
  if (qualifyCatalog) {
    catalog <- .quote_duckdb_catalog(sub("\\..*$", "", basename(db_path)))
    qual_cdm <- paste0(catalog, ".main")
    qual_res <- paste0(catalog, ".results")
  }
  list(
    connectionDetails = cd,
    dbms = "duckdb",
    dbPath = db_path,
    cdmDatabaseSchema = "main",
    vocabDatabaseSchema = "main",
    resultsDatabaseSchema = "results",
    cohortDatabaseSchema = "results",
    qualifiedCdmDatabaseSchema = qual_cdm,
    qualifiedResultsDatabaseSchema = qual_res,
    oracleDatabaseSchema = "oracle"
  )
}
