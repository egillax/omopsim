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

.omopsim_cli_exe <- function() {
  if (.Platform$OS.type == "windows") "omopsim-cli.exe" else "omopsim-cli"
}

.omopsim_cli_cache_dir <- function() {
  file.path(tools::R_user_dir("omopsimR", "cache"), "bin")
}

.omopsim_cli_asset_name <- function(
  sysname = Sys.info()[["sysname"]],
  machine = Sys.info()[["machine"]]
) {
  os_raw <- tolower(trimws(if (is.null(sysname) || length(sysname) == 0L || is.na(sysname)) "" else as.character(sysname)[1L]))
  arch_raw <- tolower(trimws(if (is.null(machine) || length(machine) == 0L || is.na(machine)) "" else as.character(machine)[1L]))

  os <- if (os_raw == "linux") {
    "linux"
  } else if (os_raw == "darwin") {
    "macos"
  } else if (grepl("^win", os_raw)) {
    "windows"
  } else {
    stop(
      sprintf(
        "Unsupported operating system '%s' for precompiled `omopsim-cli`. Build from source with `cargo build --release --bin omopsim-cli`.",
        sysname
      ),
      call. = FALSE
    )
  }

  arch <- if (arch_raw %in% c("x86_64", "x86-64", "amd64", "x64")) {
    "x86_64"
  } else if (arch_raw %in% c("aarch64", "arm64")) {
    if (os == "macos") "arm64" else "aarch64"
  } else {
    stop(
      sprintf(
        "Unsupported CPU architecture '%s' on '%s' for precompiled `omopsim-cli`. Build from source with `cargo build --release --bin omopsim-cli`.",
        machine,
        sysname
      ),
      call. = FALSE
    )
  }

  if (os == "windows" && arch != "x86_64") {
    stop(
      sprintf(
        "Precompiled Windows `omopsim-cli` is published for x86_64 only (detected '%s'). Build from source with `cargo build --release --bin omopsim-cli`.",
        machine
      ),
      call. = FALSE
    )
  }

  suffix <- if (os == "windows") ".exe" else ""
  sprintf("omopsim-cli-%s-%s%s", os, arch, suffix)
}

.omopsim_parse_checksum <- function(lines, asset) {
  for (ln in lines) {
    s <- trimws(ln)
    if (!nzchar(s) || startsWith(s, "#")) next
    m <- regexec("^([0-9a-fA-F]{64})\\s+\\*?(.+)$", s)
    parts <- regmatches(s, m)[[1L]]
    if (length(parts) == 3L && basename(trimws(parts[3L])) == asset) {
      return(tolower(parts[2L]))
    }
  }
  NULL
}

.omopsim_file_sha256 <- function(path) {
  if (exists("sha256sum", envir = asNamespace("tools"), inherits = FALSE)) {
    fn <- get("sha256sum", envir = asNamespace("tools"))
    res <- tolower(unname(as.character(fn(path))[1L]))
    if (grepl("^[0-9a-f]{64}$", res)) {
      return(res)
    }
  }
  if (.Platform$OS.type != "windows") {
    if (nzchar(Sys.which("sha256sum"))) {
      out <- suppressWarnings(system2("sha256sum", shQuote(path), stdout = TRUE, stderr = FALSE))
      if (length(out) >= 1L) {
        tok <- tolower(strsplit(trimws(out[1L]), "\\s+")[[1L]][1L])
        if (grepl("^[0-9a-f]{64}$", tok)) return(tok)
      }
    }
    if (nzchar(Sys.which("shasum"))) {
      out <- suppressWarnings(system2("shasum", c("-a", "256", shQuote(path)), stdout = TRUE, stderr = FALSE))
      if (length(out) >= 1L) {
        tok <- tolower(strsplit(trimws(out[1L]), "\\s+")[[1L]][1L])
        if (grepl("^[0-9a-f]{64}$", tok)) return(tok)
      }
    }
  } else if (nzchar(Sys.which("certutil"))) {
    out <- suppressWarnings(system2("certutil", c("-hashfile", shQuote(path), "SHA256"), stdout = TRUE, stderr = FALSE))
    for (ln in out) {
      tok <- tolower(gsub("\\s+", "", ln))
      if (grepl("^[0-9a-f]{64}$", tok)) return(tok)
    }
  }
  NA_character_
}

#' Locate the standalone `omopsim-cli` native Rust binary
#'
#' If an explicit `path` is provided, validates that it exists and is executable
#' (failing fast instead of silently falling back). Otherwise searches (in order):
#' `OMOPSIM_CLI` environment variable, `PATH`, the `omopsimR` user cache populated
#' by [omopsimInstallCli()], and a local source-tree build
#' (`rust/target/release/omopsim-cli`, with `.exe` suffix on Windows).
#'
#' @param path Optional explicit path to the `omopsim-cli` executable.
#' @return Normalized path to the `omopsim-cli` executable.
#' @export
omopsimCliPath <- function(path = NULL) {
  exe <- .omopsim_cli_exe()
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
  # Check cached binary installed via omopsimInstallCli()
  cache_cand <- file.path(.omopsim_cli_cache_dir(), exe)
  candidates <- c(candidates, cache_cand)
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
    "Run `omopsimR::omopsimInstallCli()` to download the precompiled release binary, ",
    "build from source via `cargo build --release --bin omopsim-cli` in `rust/`, ",
    "or set the `OMOPSIM_CLI` environment variable.",
    call. = FALSE
  )
}

#' Download and install the precompiled `omopsim-cli` native binary
#'
#' Downloads the platform-specific standalone Rust `omopsim-cli` binary from
#' GitHub Releases (or a custom mirror via `baseUrl`), verifies its SHA-256
#' checksum against `SHA256SUMS.txt`, installs it into the `omopsimR` user cache
#' directory (`tools::R_user_dir("omopsimR", "cache")/bin`), and verifies the
#' installed executable via `omopsim-cli info`. Zero Python or Rust toolchain
#' installation is required.
#'
#' @param version Release tag to install (e.g. `"latest"`, `"v0.1.0"`, or `"0.1.0"`).
#' @param destDir Optional destination directory. Defaults to
#'   `file.path(tools::R_user_dir("omopsimR", "cache"), "bin")`.
#' @param repo GitHub repository slug `"owner/repo"`. Defaults to `"egillax/omopsim"`.
#' @param force Logical; if `TRUE`, overwrites an existing installed binary.
#' @param verifyChecksum Logical; if `TRUE` (default), verifies the downloaded
#'   binary against `SHA256SUMS.txt` from the same release.
#' @param baseUrl Optional base URL override (e.g. an internal mirror or local
#'   `file://` directory) from which `<asset>` and `SHA256SUMS.txt` are fetched.
#' @param quiet Logical; suppress download progress and informational messages.
#' @return Invisibly returns the normalized path to the installed `omopsim-cli` binary.
#' @export
omopsimInstallCli <- function(
  version = "latest",
  destDir = NULL,
  repo = "egillax/omopsim",
  force = FALSE,
  verifyChecksum = TRUE,
  baseUrl = NULL,
  quiet = FALSE
) {
  ver <- .validate_non_empty_scalar_chr(version, "version")
  repo <- .validate_non_empty_scalar_chr(repo, "repo")
  force <- .validate_scalar_flag(force, "force")
  verifyChecksum <- .validate_scalar_flag(verifyChecksum, "verifyChecksum")
  quiet <- .validate_scalar_flag(quiet, "quiet")

  dest_dir <- if (is.null(destDir)) {
    .omopsim_cli_cache_dir()
  } else {
    .validate_path_scalar(destDir, "destDir")
  }
  exe <- .omopsim_cli_exe()
  dest_path <- file.path(dest_dir, exe)

  if (file.exists(dest_path) && !dir.exists(dest_path) && !force) {
    if (!quiet) {
      message("`omopsim-cli` is already installed at: ", normalizePath(dest_path, mustWork = TRUE))
    }
    return(invisible(normalizePath(dest_path, mustWork = TRUE)))
  }

  asset <- .omopsim_cli_asset_name()
  release_base <- if (!is.null(baseUrl)) {
    sub("/+$", "", .validate_non_empty_scalar_chr(baseUrl, "baseUrl"))
  } else if (identical(tolower(ver), "latest")) {
    sprintf("https://github.com/%s/releases/latest/download", repo)
  } else {
    tag <- if (startsWith(ver, "v")) ver else paste0("v", ver)
    sprintf("https://github.com/%s/releases/download/%s", repo, tag)
  }

  if (!dir.exists(dest_dir)) {
    dir.create(dest_dir, recursive = TRUE, showWarnings = FALSE)
  }
  if (!dir.exists(dest_dir)) {
    stop("Failed to create destination directory: ", dest_dir, call. = FALSE)
  }

  bin_url <- paste0(release_base, "/", asset)
  tmp_ext <- if (.Platform$OS.type == "windows") ".exe" else ""
  tmp_bin <- tempfile(pattern = ".omopsim-cli-stage-", tmpdir = dest_dir, fileext = tmp_ext)
  on.exit(if (file.exists(tmp_bin)) unlink(tmp_bin, force = TRUE), add = TRUE)

  if (!quiet) {
    message("Downloading ", asset, " from ", bin_url, " ...")
  }
  dl_status <- tryCatch(
    utils::download.file(bin_url, destfile = tmp_bin, mode = "wb", quiet = quiet),
    error = function(e) {
      stop(sprintf("Failed to download `%s` from %s: %s", asset, bin_url, conditionMessage(e)), call. = FALSE)
    }
  )
  if (!identical(as.integer(dl_status), 0L) || !file.exists(tmp_bin) || file.info(tmp_bin)$size <= 0) {
    stop(sprintf("Download of `%s` from %s did not produce a valid file.", asset, bin_url), call. = FALSE)
  }

  if (verifyChecksum) {
    sums_url <- paste0(release_base, "/SHA256SUMS.txt")
    tmp_sums <- tempfile(pattern = "omopsim-sha256-", fileext = ".txt")
    on.exit(if (file.exists(tmp_sums)) unlink(tmp_sums, force = TRUE), add = TRUE)
    sums_status <- tryCatch(
      utils::download.file(sums_url, destfile = tmp_sums, mode = "wb", quiet = TRUE),
      error = function(e) {
        stop(
          sprintf("Failed to download SHA256SUMS.txt from %s: %s", sums_url, conditionMessage(e)),
          call. = FALSE
        )
      }
    )
    if (!identical(as.integer(sums_status), 0L) || !file.exists(tmp_sums)) {
      stop(sprintf("Could not download checksum manifest from %s.", sums_url), call. = FALSE)
    }
    expected <- .omopsim_parse_checksum(readLines(tmp_sums, warn = FALSE), asset)
    if (is.null(expected)) {
      stop(sprintf("Asset `%s` was not found in SHA256SUMS.txt.", asset), call. = FALSE)
    }
    actual <- .omopsim_file_sha256(tmp_bin)
    if (is.na(actual)) {
      warning("No SHA-256 utility found on this system; skipping checksum comparison.", call. = FALSE)
    } else if (!identical(actual, expected)) {
      stop(
        sprintf(
          "SHA-256 checksum mismatch for `%s`: expected %s, got %s.",
          asset,
          expected,
          actual
        ),
        call. = FALSE
      )
    }
  }

  if (.Platform$OS.type != "windows") {
    Sys.chmod(tmp_bin, mode = "0755")
  }
  # Verify the downloaded binary executes cleanly before moving it into place
  .run_omopsim_cli(tmp_bin, args = "info", action = "info")

  if (file.exists(dest_path)) {
    unlink(dest_path, force = TRUE)
  }
  moved <- file.rename(tmp_bin, dest_path)
  if (!isTRUE(moved)) {
    copied <- file.copy(tmp_bin, dest_path, overwrite = TRUE)
    unlink(tmp_bin, force = TRUE)
    if (!isTRUE(copied)) {
      stop("Failed to install `omopsim-cli` into: ", dest_path, call. = FALSE)
    }
  }
  if (.Platform$OS.type != "windows") {
    Sys.chmod(dest_path, mode = "0755")
  }
  installed <- normalizePath(dest_path, mustWork = TRUE)
  if (!quiet) {
    message("Installed `omopsim-cli` to: ", installed)
  }
  invisible(installed)
}

#' Query version, presets, and bundled Tier-0 vocabulary hash from the native Rust engine
#'
#' Uses the embedded in-process `extendr` Rust engine by default (`cliPath = NULL`).
#' Pass an explicit `cliPath` to query a standalone `omopsim-cli` executable instead.
#'
#' @param cliPath Optional explicit path to a standalone `omopsim-cli` binary.
#' @return Named list parsed from the native Rust engine info JSON.
#' @export
omopsimInfo <- function(cliPath = NULL) {
  if (is.null(cliPath)) {
    return(jsonlite::fromJSON(rust_info_json(), simplifyVector = TRUE))
  }
  bin <- omopsimCliPath(cliPath)
  res <- .run_omopsim_cli(bin, args = "info", action = "info")
  jsonlite::fromJSON(paste(res$stdout, collapse = "\n"), simplifyVector = TRUE)
}
