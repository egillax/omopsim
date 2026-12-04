.validate_non_empty_scalar_chr <- function(val, name) {
  if (!is.character(val) || length(val) != 1L || is.na(val) || !nzchar(trimws(val))) {
    stop(sprintf("`%s` must be a non-empty character scalar.", name), call. = FALSE)
  }
  trimws(val)
}

.validate_path_scalar <- function(val, name) {
  if (!is.character(val) || length(val) != 1L || is.na(val) || !nzchar(val)) {
    stop(sprintf("`%s` must be a non-empty character file path.", name), call. = FALSE)
  }
  val
}

.validate_scalar_flag <- function(val, name) {
  if (!is.logical(val) || length(val) != 1L || is.na(val)) {
    stop(sprintf("`%s` must be TRUE or FALSE.", name), call. = FALSE)
  }
  val
}

.as_int64_str <- function(val, name) {
  if (is.logical(val) || length(val) != 1L || is.na(val)) {
    stop(sprintf("`%s` must be a non-negative 64-bit integer.", name), call. = FALSE)
  }
  if (inherits(val, "integer64") || is.integer(val)) {
    s <- trimws(as.character(val))
  } else if (is.numeric(val)) {
    if (!is.finite(val) || val < 0 || val != floor(val)) {
      stop(sprintf("`%s` must be a non-negative integer.", name), call. = FALSE)
    }
    if (val > 9007199254740991) {
      stop(
        sprintf("`%s` exceeds exact IEEE-754 double precision (2^53 - 1); pass a character string instead.", name),
        call. = FALSE
      )
    }
    s <- sprintf("%.0f", val)
  } else if (is.character(val)) {
    s <- trimws(val)
  } else {
    stop(sprintf("`%s` must be a non-negative 64-bit integer.", name), call. = FALSE)
  }
  if (!grepl("^[0-9]+$", s)) {
    stop(sprintf("`%s` must be a non-negative integer.", name), call. = FALSE)
  }
  s
}

.as_pos_int <- function(val, name, allow_zero = FALSE) {
  min_val <- if (allow_zero) 0 else 1
  if (!is.numeric(val) || inherits(val, "integer64") || length(val) != 1L ||
      !is.finite(val) || val < min_val || val > 2147483647 || val != floor(val)) {
    stop(sprintf("`%s` must be a single integer >= %d.", name, as.integer(min_val)), call. = FALSE)
  }
  as.integer(val)
}

# Connect to DuckDB without touching ~/.duckdb and honoring R CMD check's 2-core cap.
.duckdb_connect <- function(dbdir = ":memory:", read_only = FALSE) {
  base_args <- list(dbdir = dbdir, read_only = read_only, bigint = "numeric")
  drv_args <- base_args
  drv_formals <- names(formals(duckdb::duckdb))
  if ("shared_home" %in% drv_formals) drv_args$shared_home <- FALSE
  limit_cores <- tolower(trimws(Sys.getenv("_R_CHECK_LIMIT_CORES_", unset = "")))
  if ("config" %in% drv_formals && nzchar(limit_cores) && !(limit_cores %in% c("false", "0"))) {
    drv_args$config <- list(threads = "2")
  }
  drv <- tryCatch(
    do.call(duckdb::duckdb, drv_args),
    error = function(e) {
      if (grepl("already exists", conditionMessage(e), fixed = TRUE)) {
        do.call(duckdb::duckdb, base_args)
      } else {
        stop(e)
      }
    }
  )
  DBI::dbConnect(drv)
}

#' Query version, presets, and bundled vocabulary digest from the embedded Rust engine
#'
#' Queries the in-process native Rust engine compiled directly into `omopsimR`
#' via `extendr`.
#'
#' @return Named list containing `version`, `backend` (`"extendr"`),
#'   `default_dgp_version`, `core_vocab_sha256`, `presets`, and `cdm_versions`.
#' @examples
#' info <- omopsimInfo()
#' info$version
#' info$presets
#' @export
omopsimInfo <- function() {
  rust_info()
}
