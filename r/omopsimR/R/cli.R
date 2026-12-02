#' Locate the standalone `omopsim-cli` native Rust binary
#'
#' Searches (in order): explicit `path`, `OMOPSIM_CLI` environment variable,
#' `PATH`, and a local source-tree build (`rust/target/release/omopsim-cli`).
#'
#' @param path Optional explicit path to the `omopsim-cli` executable.
#' @return Normalized path to the `omopsim-cli` executable.
#' @export
omopsimCliPath <- function(path = NULL) {
  candidates <- character(0)
  if (!is.null(path) && nzchar(path)) {
    candidates <- c(candidates, path)
  }
  env_path <- Sys.getenv("OMOPSIM_CLI", unset = "")
  if (nzchar(env_path)) {
    candidates <- c(candidates, env_path)
  }
  on_path <- Sys.which("omopsim-cli")
  if (nzchar(on_path)) {
    candidates <- c(candidates, unname(on_path))
  }
  # Check common local checkout locations
  wd_cand <- file.path(getwd(), "rust", "target", "release", "omopsim-cli")
  up_cand <- file.path(getwd(), "..", "..", "rust", "target", "release", "omopsim-cli")
  candidates <- c(candidates, wd_cand, up_cand)

  for (cand in candidates) {
    if (file.exists(cand) && !dir.exists(cand)) {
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
  out <- system2(bin, args = "info", stdout = TRUE, stderr = TRUE)
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    stop("omopsim-cli info failed:\n", paste(out, collapse = "\n"), call. = FALSE)
  }
  jsonlite::fromJSON(paste(out, collapse = "\n"), simplifyVector = TRUE)
}
