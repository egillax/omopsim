msrv <- "1.85.0"

user_home <- if (.Platform[["OS.type"]] == "windows") {
  hp <- Sys.getenv("USERPROFILE", unset = "")
  if (nzchar(hp)) hp else Sys.getenv("HOME", unset = "")
} else {
  Sys.getenv("HOME", unset = "")
}
if (nzchar(user_home)) {
  Sys.setenv(PATH = paste(Sys.getenv("PATH"), file.path(user_home, ".cargo", "bin"), sep = .Platform[["path.sep"]]))
}

run_ver <- function(cmd) {
  out <- tryCatch(system2(cmd, "--version", stdout = TRUE, stderr = TRUE), error = function(e) NULL)
  status <- attr(out, "status")
  if (is.null(out) || (!is.null(status) && status != 0L) || length(out) == 0L) {
    stop(sprintf("'%s' not found on PATH.\nInstall Rust >= %s from https://www.rust-lang.org/tools/install", cmd, msrv), call. = FALSE)
  }
  out[[1L]]
}

rustc_ver <- run_ver("rustc")
cargo_ver <- run_ver("cargo")
ver_match <- regmatches(rustc_ver, regexpr("[0-9]+\\.[0-9]+(\\.[0-9]+)?", rustc_ver))
if (length(ver_match) != 1L || utils::compareVersion(msrv, ver_match) > 0L) {
  stop(sprintf("rustc >= %s is required (found: %s).\nUpdate Rust from https://www.rust-lang.org/tools/install", msrv, rustc_ver), call. = FALSE)
}
message("Using ", cargo_ver, " / ", rustc_ver)

if (file.exists("src/rust/vendor.tar.xz") && !dir.exists("src/vendor")) {
  message("Unpacking vendored Rust crates from `src/rust/vendor.tar.xz`.")
  if (!identical(utils::untar("src/rust/vendor.tar.xz", exdir = "src", tar = "internal"), 0L)) {
    stop("Failed to unpack `src/rust/vendor.tar.xz`.", call. = FALSE)
  }
}
vendor_exists <- dir.exists("src/vendor") || file.exists("src/rust/vendor.tar.xz")
if (dir.exists("src/vendor") && file.exists("src/rust/vendor-config.toml")) {
  dir.create("src/.cargo", recursive = TRUE, showWarnings = FALSE)
  file.copy("src/rust/vendor-config.toml", "src/.cargo/config.toml", overwrite = TRUE)
}

is_debug <- nzchar(Sys.getenv("DEBUG"))
is_not_cran <- is_debug || nzchar(Sys.getenv("NOT_CRAN"))
cran_flags <- paste(c(if (!is_not_cran) "-j 2", if (vendor_exists) c("--offline", "--locked")), collapse = " ")
profile <- if (is_debug) "" else "--release"
clean_target <- if (is_debug) "" else "$(TARGET_DIR)"
libdir <- if (is_debug) "debug" else "release"

is_windows <- .Platform[["OS.type"]] == "windows"
mv_in <- if (is_windows) "src/Makevars.win.in" else "src/Makevars.in"
mv_out <- if (is_windows) "src/Makevars.win" else "src/Makevars"

txt <- readLines(mv_in) |>
  gsub("@CRAN_FLAGS@", cran_flags, x = _, fixed = TRUE) |>
  gsub("@PROFILE@", profile, x = _, fixed = TRUE) |>
  gsub("@CLEAN_TARGET@", clean_target, x = _, fixed = TRUE) |>
  gsub("@LIBDIR@", libdir, x = _, fixed = TRUE)

con <- file(mv_out, open = "wb")
writeLines(txt, con, sep = "\n")
close(con)
