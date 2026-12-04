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

.validate_iso_date <- function(val, name) {
  s <- .validate_non_empty_scalar_chr(val, name)
  if (!grepl("^[0-9]{4}-[0-9]{2}-[0-9]{2}$", s)) {
    stop(sprintf("`%s` must be a valid ISO 'YYYY-MM-DD' date string.", name), call. = FALSE)
  }
  parsed <- as.Date(s, format = "%Y-%m-%d")
  if (is.na(parsed) || format(parsed, "%Y-%m-%d") != s) {
    stop(sprintf("`%s` must be a valid ISO 'YYYY-MM-DD' date string.", name), call. = FALSE)
  }
  s
}

.dec_str_le <- function(a, b) {
  na <- nchar(a)
  nb <- nchar(b)
  if (na != nb) {
    return(na < nb)
  }
  a <= b
}

.format_uint64 <- function(val, name, max_str = "18446744073709551615", allow_zero = TRUE) {
  if (is.logical(val) || length(val) != 1L) {
    stop(
      sprintf("`%s` must be a single non-negative 64-bit integer (numeric <= 2^53 - 1, integer64, or digit string).", name),
      call. = FALSE
    )
  }

  s <- NULL
  if (inherits(val, "integer64")) {
    if (is.na(val)) {
      stop(sprintf("`%s` cannot be NA.", name), call. = FALSE)
    }
    if (requireNamespace("bit64", quietly = TRUE)) {
      s <- as.character(val)
    } else {
      stop(sprintf("Package `bit64` is required to format integer64 `%s`.", name), call. = FALSE)
    }
    if (!grepl("^[0-9]+$", s)) {
      stop(sprintf("`%s` must be a non-negative 64-bit integer.", name), call. = FALSE)
    }
  } else if (is.integer(val)) {
    if (is.na(val) || val < 0L) {
      stop(sprintf("`%s` must be a non-negative integer.", name), call. = FALSE)
    }
    s <- as.character(val)
  } else if (is.numeric(val)) {
    if (!is.finite(val) || val < 0 || val != floor(val)) {
      stop(sprintf("`%s` must be a non-negative integer.", name), call. = FALSE)
    }
    if (val > 9007199254740991) {
      stop(
        sprintf(
          "`%s` exceeds exact IEEE-754 double precision (2^53 - 1); pass a character string or bit64::integer64 instead.",
          name
        ),
        call. = FALSE
      )
    }
    s <- sprintf("%.0f", as.numeric(val))
  } else if (is.character(val)) {
    if (is.na(val)) {
      stop(sprintf("`%s` cannot be NA.", name), call. = FALSE)
    }
    s <- trimws(val)
    if (!grepl("^[0-9]+$", s)) {
      stop(sprintf("`%s` must contain only base-10 digits representing a non-negative integer.", name), call. = FALSE)
    }
  } else {
    stop(
      sprintf("`%s` must be a non-negative 64-bit integer (numeric <= 2^53 - 1, integer64, or digit string).", name),
      call. = FALSE
    )
  }

  s <- sub("^0+([0-9])", "\\1", s)
  if (!allow_zero && s == "0") {
    stop(sprintf("`%s` must be a positive integer (>= 1).", name), call. = FALSE)
  }
  if (!.dec_str_le(s, max_str)) {
    stop(sprintf("`%s` exceeds maximum allowed integer value (%s).", name, max_str), call. = FALSE)
  }
  s
}

# Connect to DuckDB without touching ~/.duckdb (CRAN-compliant) and honoring
# R CMD check's 2-core thread limit when `_R_CHECK_LIMIT_CORES_` is active.
.duckdb_connect <- function(dbdir = ":memory:", read_only = FALSE, bigint = "numeric") {
  base_args <- list(dbdir = dbdir, read_only = read_only, bigint = bigint)
  drv_args <- base_args
  drv_formals <- names(formals(duckdb::duckdb))
  if ("shared_home" %in% drv_formals) {
    drv_args$shared_home <- FALSE
  }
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
  jsonlite::fromJSON(rust_info_json(), simplifyVector = TRUE)
}
