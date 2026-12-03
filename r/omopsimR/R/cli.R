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

.run_omopsim_cli <- function(bin, args = character(0), action = "run") {
  if (!is.character(bin) || length(bin) != 1L || is.na(bin) || !nzchar(bin)) {
    stop("Invalid `omopsim-cli` binary path.", call. = FALSE)
  }
  if (!is.character(args) || anyNA(args)) {
    stop("CLI arguments must be a non-NA character vector.", call. = FALSE)
  }
  err_file <- tempfile(pattern = "omopsim_cli_stderr_", fileext = ".log")
  on.exit(unlink(err_file, force = TRUE), add = TRUE)

  # base::system2() quotes `command` via shQuote() on Unix/Windows, but joins `args`
  # unquoted into the shell/command line. Quote every argument element explicitly.
  quoted_args <- if (length(args) > 0L) shQuote(args) else character(0)
  out <- suppressWarnings(
    system2(bin, args = quoted_args, stdout = TRUE, stderr = err_file)
  )
  status <- attr(out, "status")
  err_lines <- if (file.exists(err_file)) {
    readLines(err_file, warn = FALSE)
  } else {
    character(0)
  }
  if (!is.null(status) && status != 0L) {
    details <- c(err_lines, out)
    details <- details[nzchar(trimws(details))]
    msg <- if (length(details) > 0L) {
      paste(details, collapse = "\n")
    } else {
      sprintf("exit status %d", as.integer(status))
    }
    stop(sprintf("omopsim-cli %s failed:\n%s", action, msg), call. = FALSE)
  }
  list(stdout = out, stderr = err_lines)
}

#' Locate the standalone `omopsim-cli` native Rust binary
#'
#' If an explicit `path` is provided, validates that it exists and is executable
#' (failing fast instead of silently falling back). Otherwise searches (in order):
#' `OMOPSIM_CLI` environment variable, `PATH`, and a local source-tree build
#' (`rust/target/release/omopsim-cli`, with `.exe` suffix on Windows).
#'
#' @param path Optional explicit path to the `omopsim-cli` executable.
#' @return Normalized path to the `omopsim-cli` executable.
#' @export
omopsimCliPath <- function(path = NULL) {
  exe <- if (.Platform$OS.type == "windows") "omopsim-cli.exe" else "omopsim-cli"
  if (!is.null(path)) {
    p <- .validate_path_scalar(path, "path")
    if (!file.exists(p) || dir.exists(p)) {
      stop("Explicit `path` to `omopsim-cli` does not exist or is a directory: ", p, call. = FALSE)
    }
    if (.Platform$OS.type != "windows" && file.access(p, 1L) != 0L) {
      stop("Explicit `path` to `omopsim-cli` is not executable: ", p, call. = FALSE)
    }
    return(normalizePath(p, mustWork = TRUE))
  }

  candidates <- character(0)
  env_path <- Sys.getenv("OMOPSIM_CLI", unset = "")
  if (nzchar(env_path)) {
    candidates <- c(candidates, env_path)
  }
  on_path <- Sys.which(exe)
  if (!nzchar(on_path) && .Platform$OS.type == "windows") {
    on_path <- Sys.which("omopsim-cli")
  }
  if (nzchar(on_path)) {
    candidates <- c(candidates, unname(on_path))
  }
  # Check common local checkout locations
  wd_cand <- file.path(getwd(), "rust", "target", "release", exe)
  up_cand <- file.path(getwd(), "..", "..", "rust", "target", "release", exe)
  candidates <- c(candidates, wd_cand, up_cand)

  for (cand in candidates) {
    if (file.exists(cand) && !dir.exists(cand) &&
        (.Platform$OS.type == "windows" || file.access(cand, 1L) == 0L)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }
  stop(
    "Could not locate the standalone `omopsim-cli` binary. ",
    "Build it via `cargo build --release --bin omopsim-cli` in `rust/` ",
    "or set the `OMOPSIM_CLI` environment variable.",
    call. = FALSE
  )
}

#' Query version, presets, and bundled Tier-0 vocabulary hash from `omopsim-cli`
#'
#' @param cliPath Optional explicit path to `omopsim-cli`.
#' @return Named list parsed from `omopsim-cli info`.
#' @export
omopsimInfo <- function(cliPath = NULL) {
  bin <- omopsimCliPath(cliPath)
  res <- .run_omopsim_cli(bin, args = "info", action = "info")
  jsonlite::fromJSON(paste(res$stdout, collapse = "\n"), simplifyVector = TRUE)
}
